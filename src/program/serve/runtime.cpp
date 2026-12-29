// src/program/serve/runtime.cpp - lifecycle of the persistent engine.
#include "state.hpp"

#include "granite/core/on_device.hpp"

namespace granite::program::serve {

void Runtime::start_guard() {
    granite::platform::stop_memory_watchdog();
    guard_floor = granite::platform::ram_reserve();
    if (guard_floor > 0) granite::platform::start_ram_guard(guard_floor);
    disk_floor = guard_floor + (1ull << 30);
    // what a stop's error compares against, to tell the engine's own growth from other programs'
    ready_avail = granite::platform::available_memory();
    ready_rss = (uint64_t) granite::platform::process_memory().rss_mib << 20;
    shed_drop = 0;
}

void Runtime::shed_if_low() {
    if (granite::platform::ram_guard_level() == granite::platform::RamLevel::Ok) return;
    const uint64_t drop = granite::platform::ram_guard_drops();
    if (drop == shed_drop) return;
    shed_drop = drop;
    if (conversations) {
        const size_t parked = conversations->size();
        const size_t freed = conversations->clear();
        size_t to_disk = 0;
        for (auto& sc : conversations->take_spilled())
            if (disk.enabled() && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.edit_from) &&
                disk.put(std::move(sc), kDiskQueueCap))
                ++to_disk;
        if (freed > 0)
            granite::log::info("granite serve", "RAM guard: %zu parked conversations (%zu MiB) leave RAM, %zu of them "
                              "to disk", parked, freed >> 20, to_disk);
    }
    if (const size_t pooled = granite::core::CheckpointBytes::allocator_type::release_pooled(); pooled > 0)
        granite::log::info("granite serve", "RAM guard: freed %zu MiB of checkpoint blocks kept for reuse",
                          pooled >> 20);
    const uint64_t before = granite::platform::available_memory();
    granite::platform::release_free_heap();
    const uint64_t after = granite::platform::available_memory();
    granite::log::info("granite serve", "RAM guard: free heap returned to the OS, %lld MiB free now (%+lld MiB)",
                      (long long) (after >> 20), ((long long) after - (long long) before) / (1ll << 20));
}

const void* Runtime::ckd_pending() const { return ckd.pending() ? ckd.pending() : ckd_peer.pending(); }

void Runtime::ckd_finish() {
    const void* dst = ckd_pending();
    if (dst == nullptr) return;
    std::string ce, pe;
    const bool first = ckd.finish(ce);
    bool second = true;
    if (ckd_peer.pending()) {
        const granite::core::OnDevice on(ckd_peer_dev);
        second = ckd_peer.finish(pe);
    }
    if (first && second) return;
    granite::log::error("granite serve", "%s", (first ? pe : ce).c_str());
    checks.erase(std::remove_if(checks.begin(), checks.end(),
                                [&](const ConvCheckpoint& k) { return k.state_a.data() == dst; }), checks.end());
}

bool Runtime::touch_check(int64_t to, ConvCheckpoint::Source source) {
    for (ConvCheckpoint& c : checks)
        if ((int64_t) c.ids.size() == to) {   // a turn end or the root outranks a stride that landed on it
            c.used = ++check_clock;
            if (source > c.source) c.source = source;
            return true;
        }
    return false;
}

void Runtime::keep_check(ConvCheckpoint&& c) {
    c.used = ++check_clock;
    checks.push_back(std::move(c));
    ConvCheckpoint* before = nullptr;
    for (ConvCheckpoint& k : checks)
        if ((int64_t) k.ids.size() <= turn_from && (before == nullptr || k.ids.size() > before->ids.size())) before = &k;
    if (before != nullptr) before->used = check_clock;
    while ((int) checks.size() > o.prompt_cache) {
        std::vector<uint64_t> stamps;
        stamps.reserve(checks.size());
        for (const ConvCheckpoint& k : checks) stamps.push_back(k.used);
        const size_t victim = granite::program::conv_cache::eviction_victim(stamps.data(), stamps.size(), o.prompt_cache);
        if (checks[victim].state_a.data() == ckd_pending()) {
            ckd_finish();   // a failed save drops its own checkpoint: look again
            continue;
        }
        checks.erase(checks.begin() + (std::ptrdiff_t) victim);
    }
}

int Runtime::execute() {
    if (const int code = init_before_input()) return code;
    if (const int code = init_protocol()) return code;
    if (const int code = announce()) return code;
    if (const int code = init_after_input()) return code;
    return run_requests();
}

int Runtime::run_requests() {
    for (;;) {
        const Flow flow = dispatch();
        if (flow == Flow::error) {
            if (granite::core::gpu_left_running().load()) {   // the teardown would wait for the stuck window forever
                granite::log::error("granite serve", "the GPU did not finish a released window: ending without the CUDA teardown");
                std::fflush(stdout);
                std::_Exit(1);
            }
            return 1;
        }
        if (flow == Flow::quit) return shutdown();
    }
}

// Whether the disk tier needs no new copy of a conversation: it is short (below the disk's minimum, or below
// --conversation-cache-min-tokens when that is higher), or a stored prefix of it reaches within
// kDiskStaleTokens of the chain's deepest checkpoint (the point its next turn goes on from; a restore
// from that copy reads the rest again).  Each turn of a growing conversation is not written again in full.
bool Runtime::disk_has(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, int64_t from) {
    if ((int64_t) ids.size() < std::max<int64_t>(disk_min_tokens(), o.conversation_cache_min_tokens)) return true;
    int64_t deepest = 0;
    for (const ConvCheckpoint& c : cks) deepest = std::max<int64_t>(deepest, (int64_t) c.ids.size());
    if (deepest <= 0) deepest = (int64_t) ids.size();
    const auto m = disk.best(ids.data(), ids.size(), imgs, from);
    return m.tokens > 0 && m.tokens + kDiskStaleTokens >= deepest;
}

int Runtime::shutdown() {
    // the conversations this process holds go to the disk tier before it ends
    if (disk.enabled()) {
        const auto t0 = Clock::now();
        const size_t written = spill_to_disk(true, SIZE_MAX);
        const auto st = disk.stats();
        granite::log::info("granite serve", "conversation cache: %zu conversations written to disk at exit in %.0f ms; "
                          "on disk %zu (%.2f GiB); since the start written %zu (%.2f GiB, %.2f GiB with the shared "
                          "files they reuse), read back %zu (%.2f GiB), evicted %zu, dropped %zu", written,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), st.files,
                          (double) st.bytes / 1073741824.0, st.written, (double) st.written_bytes / 1073741824.0,
                          (double) st.whole_bytes / 1073741824.0, st.restored, (double) st.read_bytes / 1073741824.0,
                          st.evicted, st.dropped);
    }
    return 0;
}

}  // namespace granite::program::serve
