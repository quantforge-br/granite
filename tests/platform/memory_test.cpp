// tests/platform/memory_test.cpp - lock_resident on 256 MiB (or what the locked-memory limit allows), the RAM floor, the
// file cache decisions and the read-ahead hint on a mapped file view (CPU only, no GPU, no model; one temp file).
#include "granite/platform/memory.hpp"

#include "granite/platform/file.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

namespace {
uint64_t gib(double g) { return (uint64_t) (g * 1073741824.0); }

// The file tier's unbuffered choice (true = the file cache keeps its reads, so they stay buffered)
int file_cache_keeps_cases() {
    using granite::platform::file_cache_keeps;
    struct Case { const char* what; double avail, arena, read; bool keeps; };
    const double experts = 71.7;   // routed experts of a large model
    const Case cases[] = {
        // passing the budget asked for and every shard's bytes (103.7 GiB) goes unbuffered although the experts
        // outside the copy would fit the cache
        {"96 GB, budget 72, all shards' bytes", 83.0, 72.0, 103.7, false},
        {"96 GB, budget 72, before the copy (arena = all experts)", 83.0, experts, 0.0, true},
        {"96 GB, budget 72, copy built (48.94 resident)", 83.0 - 48.94, 0.0, experts - 48.94, true},
        {"96 GB, budget 40, before the copy", 83.0, 40.0, experts - 40.0, true},
        {"96 GB, budget 40, copy built", 83.0 - 40.0, 0.0, experts - 40.0, true},
        // low-RAM machines stay unbuffered
        {"64 GB, budget 40, before the copy", 55.0, 40.0, experts - 40.0, false},
        {"64 GB, budget 40, copy built", 15.0, 0.0, experts - 40.0, false},
        {"32 GB, budget 16, before the copy", 26.0, 16.0, experts - 16.0, false},
        {"32 GB, budget 16, copy built", 10.0, 0.0, experts - 16.0, false},
        {"32 GB, Q2_0 experts (34 GiB), budget 8", 26.0, 8.0, 34.0 - 8.0, false},
        {"nothing available", 0.0, 0.0, 1.0, false},
        {"arena larger than the RAM", 10.0, 20.0, 0.0, true},
    };
    int fail = 0;
    for (const Case& c : cases) {
        const bool got = file_cache_keeps(gib(c.avail), gib(c.arena), gib(c.read));
        std::printf("file_cache_keeps %-58s -> %s%s\n", c.what, got ? "buffered" : "unbuffered",
                    got == c.keeps ? "" : "   <-- WRONG");
        fail |= got != c.keeps;
    }
    return fail;
}
// The reserve and the serve guard's decision, on injected MemAvailable readings
int ram_reserve_cases() {
    using namespace granite::platform;
    int fail = 0;
    auto check = [&](const char* what, double got, double want) {
        const bool ok = got > want - 0.01 && got < want + 0.01;
        std::printf("ram reserve %-60s %8.2f GiB%s\n", what, got, ok ? "" : "   <-- WRONG");
        fail |= !ok;
    };
    const double G = 1073741824.0;
    check("the default reserve", ram_reserve() / G, 2.0);
    set_ram_reserve(gib(3));
    check("--ram-reserve-mib 3072", ram_reserve() / G, 3.0);
    set_ram_reserve(kDefaultRamReserveBytes);
    const uint64_t reserve = ram_reserve();
    struct Case { const char* what; double avail; bool low; };
    const Case cases[] = {
        {"well above the reserve", 20.0, false},
        {"exactly at the reserve", 2.0, false},
        {"just below the reserve", 1.99, true},
        {"unknown (0)", 0.0, false},
    };
    for (const Case& c : cases) {
        const bool got = ram_below_floor(gib(c.avail), reserve);
        std::printf("ram guard %-62s -> %s%s\n", c.what, got ? "stop" : "run", got == c.low ? "" : "   <-- WRONG");
        fail |= got != c.low;
    }
    return fail;
}
// The read-ahead seam on a real mapped file view. Whether the OS actually prefetched is not what the seam promises, so
// what is checked is that every range shape returns without faulting and that the mapping's bytes stay as written.
int read_ahead_cases() {
    using namespace granite::platform;
    int fail = 0;
    const uint64_t bytes = 256ull << 10;   // spans more than one 128 KiB hint window
    std::vector<uint8_t> pattern(bytes);
    for (uint64_t i = 0; i < bytes; ++i) pattern[i] = (uint8_t) (i * 13u + (i >> 8) * 7u);
    const std::string path = (std::filesystem::temp_directory_path() / "granite_memory_test_view.bin").string();
    {
        std::ofstream f(path, std::ios::binary);
        f.write((const char*) pattern.data(), (std::streamsize) bytes);
        if (!f) {
            std::printf("read-ahead %-58s   <-- cannot write %s\n", "temp file", path.c_str());
            return fail | 1;
        }
    }
    // mapped the way the engine maps its file views: whole file, read-only
    const uint8_t* base = nullptr;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        void* view = mmap(nullptr, (size_t) bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (view != MAP_FAILED) base = (const uint8_t*) view;
    }
    if (base == nullptr) {
        std::printf("read-ahead %-58s   <-- cannot map %s\n", "read-only view", path.c_str());
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return fail | 1;
    }
    auto spots_intact = [&](const char* when) {
        bool ok = true;
        for (const uint64_t off : {(uint64_t) 0, (uint64_t) 1234, bytes / 2, bytes - 1}) ok &= base[off] == pattern[off];
        std::printf("read-ahead %-58s -> %s%s\n", when, ok ? "bytes intact" : "bytes CHANGED", ok ? "" : "   <-- WRONG");
        fail |= !ok;
    };
    spots_intact("view reads back as written, before the hints");
    struct HintCase { const char* what; const void* p; uint64_t n; };
    const HintCase cases[] = {
        {"whole view", base, bytes},
        {"page-unaligned interior range", base + 1234, 8ull << 10},
        {"one-byte range", base + bytes / 2, 1},
        {"range running past the end of the view", base + bytes - 100, 1ull << 20},
        {"null pointer", nullptr, 4096},
        {"zero length", base, 0},
    };
    for (const HintCase& c : cases) {
        // the hint is void and silent: reaching the print at all (no fault) and the identical read-back after the
        // whole sequence are what these cases assert
        advise_willneed(c.p, c.n);
        std::printf("read-ahead %-58s -> returned\n", c.what);
    }
    spots_intact("view reads back as written, after every hint");
    munmap((void*) base, (size_t) bytes);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return fail;
}
// drop_mapped_view on a real mapped view: ranges of every shape return, bad ranges are refused, and the bytes read
// back as written after the pages were given up (they are re-read from the file when touched again).
int drop_view_cases() {
    using namespace granite::platform;
    int fail = 0;
    const uint64_t bytes = 1ull << 20;
    std::vector<uint8_t> pattern(bytes);
    for (uint64_t i = 0; i < bytes; ++i) pattern[i] = (uint8_t) (i * 31u + (i >> 9) * 5u);
    const std::string path = (std::filesystem::temp_directory_path() / "granite_memory_test_drop.bin").string();
    {
        std::ofstream f(path, std::ios::binary);
        f.write((const char*) pattern.data(), (std::streamsize) bytes);
        if (!f) return 1;
    }
    const uint8_t* base = nullptr;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        void* view = mmap(nullptr, (size_t) bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (view != MAP_FAILED) base = (const uint8_t*) view;
    }
    if (base == nullptr) {
        std::printf("drop view %-58s   <-- cannot map\n", "read-only view");
        std::filesystem::remove(path);
        return 1;
    }
    auto intact = [&]() {
        for (uint64_t i = 0; i < bytes; i += 997) if (base[i] != pattern[i]) return false;
        return base[bytes - 1] == pattern[bytes - 1];
    };
    struct Case { const char* what; uint64_t off, n; bool want; };
    const Case cases[] = {
        {"whole view", 0, bytes, true},
        {"page-unaligned interior range", 1234, 300ull << 10, true},
        {"one byte", bytes / 2, 1, true},
        {"the last byte", bytes - 1, 1, true},
        {"zero length", 5, 0, true},
        {"range past the end of the view", bytes - 100, 200, false},
        {"offset past the end of the view", bytes + 1, 1, false},
    };
    for (const Case& c : cases) {
        volatile uint8_t sink = 0;
        for (uint64_t i = 0; i < bytes; i += 4096) sink = (uint8_t) (sink + base[i]);   // pages in, so there is something to give up
        const bool got = drop_mapped_view(base, bytes, c.off, c.n);
        const bool ok = got == c.want && intact();
        std::printf("drop view %-58s -> %s%s\n", c.what, got ? "ok" : "refused", ok ? "" : "   <-- WRONG");
        fail |= !ok;
    }
    const bool null_ok = drop_mapped_view(nullptr, 0, 0, 4096);
    std::printf("drop view %-58s -> %s%s\n", "null base", null_ok ? "ok" : "refused", null_ok ? "" : "   <-- WRONG");
    fail |= !null_ok;
    munmap((void*) base, (size_t) bytes);
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return fail;
}
// The watchdog's line: the free RAM, and no flag to change.
int exhausted_message_cases() {
    const std::string m = granite::platform::ram_exhausted_message(gib(1.0));
    const bool ok = m.find("1024 MiB free") != std::string::npos && m.find("--") == std::string::npos;
    std::printf("ram message %-56s -> %s%s\n", "1 GiB free", m.c_str(), ok ? "" : "   <-- WRONG");
    return ok ? 0 : 1;
}
// Without a stall reading: samples every 100 ms through BelowFloorClock into ram_level
int ram_level_sustained_cases() {
    using namespace granite::platform;
    int fail = 0;
    const uint64_t floor = gib(3.09), hard = kRamHardFloor;
    const MemoryStalls none{false, 0.0, 0.0}, calm{true, 2.0, 0.0}, busy{true, kStallSomePct, 0.0};
    auto check = [&](const char* what, bool ok) {
        std::printf("ram level %-60s -> %s\n", what, ok ? "ok" : "   <-- WRONG");
        fail |= !ok;
    };
    // a run of `ms` of readings at `gib_avail`, then the level of the last sample
    auto run = [&](BelowFloorClock& clk, int64_t& t, double gib_avail, int64_t ms, const MemoryStalls& st) {
        RamLevel lv = RamLevel::Ok;
        for (int64_t end = t + ms; t <= end; t += 100)
            lv = ram_level(gib(gib_avail), floor, hard, st, clk.update(t, ram_below_floor(gib(gib_avail), floor)));
        return lv;
    };
    {
        BelowFloorClock clk;
        int64_t t = 0;
        check("a 3 s dip below the guard stays low", run(clk, t, 3.05, 3000, none) == RamLevel::Low);
        check("back above the guard: ok", run(clk, t, 5.0, 100, none) == RamLevel::Ok);
        check("a 9.9 s dip after it restarts the run, still low", run(clk, t, 3.05, 9900, none) == RamLevel::Low);
    }
    {
        BelowFloorClock clk;
        int64_t t = 0;
        check("below for 9 s: low", run(clk, t, 3.05, 9000, none) == RamLevel::Low);
        check("below for 10 s: critical", run(clk, t, 3.05, 1000, none) == RamLevel::Critical);
        check("RAM back: ok", run(clk, t, 4.0, 100, none) == RamLevel::Ok);
        check("a new dip is low again", run(clk, t, 3.05, 500, none) == RamLevel::Low);
    }
    {
        BelowFloorClock clk;
        int64_t t = 0;
        check("swinging around the guard every 2 s never goes critical", [&] {
            for (int i = 0; i < 20; i++)
                if (run(clk, t, i % 2 ? 3.2 : 3.05, 2000, none) == RamLevel::Critical) return false;
            return true;
        }());
    }
    {
        BelowFloorClock clk;
        int64_t t = 0;
        check("under the hard floor: critical at the first sample", run(clk, t, 0.9, 0, none) == RamLevel::Critical);
    }
    {
        BelowFloorClock clk;
        int64_t t = 0;
        check("stall reading calm: low however long below", run(clk, t, 3.05, 30000, calm) == RamLevel::Low);
        check("stall reading busy: critical at once", run(clk, t, 3.05, 0, busy) == RamLevel::Critical);
    }
    return fail;
}
// The serve guard's level: below the floor a request runs on unless RAM is under the hard floor or the OS stalls on it
int ram_level_cases() {
    using namespace granite::platform;
    int fail = 0;
    const uint64_t floor = gib(3.09), hard = kRamHardFloor;
    const MemoryStalls calm{true, 2.0, 0.0}, busy{true, kStallSomePct, 0.0}, stalled{true, 5.0, kStallFullPct},
                       none{false, 0.0, 0.0};
    struct Case { const char* what; double avail; MemoryStalls st; RamLevel want; };
    const Case cases[] = {
        {"above the floor", 7.13, calm, RamLevel::Ok},
        {"exactly at the floor", 3.09, calm, RamLevel::Ok},
        {"unknown reading (0)", 0.0, stalled, RamLevel::Ok},
        {"the incident's reading, calm", 3139.0 / 1024, calm, RamLevel::Low},
        {"below the floor, calm", 2.5, calm, RamLevel::Low},
        {"just above the hard floor, calm", 1.01, calm, RamLevel::Low},
        {"under the hard floor, calm", 0.99, calm, RamLevel::Critical},
        {"below the floor, some stalls at the limit", 2.5, busy, RamLevel::Critical},
        {"below the floor, full stalls at the limit", 2.5, stalled, RamLevel::Critical},
        {"above the floor, stalls high", 5.0, stalled, RamLevel::Ok},
        {"below the floor, no stall reading, brief", 2.5, none, RamLevel::Low},
        {"above the floor, no stall reading", 5.0, none, RamLevel::Ok},
    };
    const char* names[] = {"ok", "low", "critical"};
    for (const Case& c : cases) {
        const RamLevel got = ram_level(gib(c.avail), floor, hard, c.st, 0);
        std::printf("ram level %-60s -> %s%s\n", c.what, names[(int) got], got == c.want ? "" : "   <-- WRONG");
        fail |= got != c.want;
    }
    // a hard floor above the guard's own is capped at it
    const bool capped = ram_level(gib(1.5), gib(2.0), gib(4.0), calm, 0) == RamLevel::Critical &&
                        ram_level(gib(2.5), gib(2.0), gib(4.0), calm, 0) == RamLevel::Ok;
    std::printf("ram level %-60s -> %s\n", "hard floor above the guard's", capped ? "capped" : "not capped   <-- WRONG");
    fail |= !capped;
    fail |= ram_level_sustained_cases();
    return fail;
}
// How long a request arriving below the floor waits
// The guard paused (a sleeping engine) judges no reading; unpausing judges a fresh one before it returns.
int guard_pause_cases() {
    using namespace granite::platform;
    if (available_memory() == 0) {
        std::printf("guard pause: SKIPPED, no available-RAM reading here\n");
        return 0;
    }
    int fail = 0;
    auto check = [&](const char* what, bool ok) {
        std::printf("guard pause %-59s %s\n", what, ok ? "ok" : "   <-- WRONG");
        fail |= !ok;
    };
    start_ram_guard(0);
    ram_guard_pause(true);
    ram_guard_pause(false);
    check("floor 0, unpaused: the level is ok", ram_guard_level() == RamLevel::Ok);
    ram_guard_pause(true);
    start_ram_guard(~0ull >> 1);   // every reading below the floor
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    check("paused, readings below the floor: the level stays ok", ram_guard_level() == RamLevel::Ok);
    const uint64_t drops = ram_guard_drops();
    ram_guard_pause(false);
    check("unpaused below the floor: low at once", ram_guard_level() != RamLevel::Ok);
    check("... counted as one drop", ram_guard_drops() == drops + 1);
    start_ram_guard(0);
    ram_guard_pause(true);
    ram_guard_pause(false);
    check("floor 0 again: back to ok", ram_guard_level() == RamLevel::Ok);
    return fail;
}
int admit_wait_cases() {
    using namespace granite::platform;
    int fail = 0;
    auto check = [&](const char* what, bool got, bool want) {
        std::printf("admit wait %-60s %s%s\n", what, got ? "waits" : "starts", got == want ? "" : "   <-- WRONG");
        fail |= got != want;
    };
    check("RAM ok", ram_admit_waits(RamLevel::Ok, 0), false);
    check("low, just arrived", ram_admit_waits(RamLevel::Low, 0), true);
    check("critical, just arrived", ram_admit_waits(RamLevel::Critical, 0), true);
    check("low, the wait nearly over", ram_admit_waits(RamLevel::Low, kRamAdmitWaitMs - 1), true);
    check("low, the wait over", ram_admit_waits(RamLevel::Low, kRamAdmitWaitMs), false);
    check("critical, the wait over", ram_admit_waits(RamLevel::Critical, kRamAdmitWaitMs), false);
    auto cont = [&](const char* what, bool got, bool want) {
        std::printf("admit wait %-60s %s%s\n", what, got ? "continues, no wait" : "a turn, waits",
                    got == want ? "" : "   <-- WRONG");
        fail |= got != want;
    };
    cont("wrap-up after a thinking budget (19 tokens past live)", ram_continues_live(true, 19), true);
    cont("nothing new past live", ram_continues_live(true, 0), true);
    cont("at the continuation limit", ram_continues_live(true, kRamContinueTokens), true);
    cont("one past the continuation limit", ram_continues_live(true, kRamContinueTokens + 1), false);
    cont("a new turn on the live conversation", ram_continues_live(true, 4000), false);
    cont("few tokens, but not from the live conversation", ram_continues_live(false, 19), false);
    cont("a shorter prompt than live", ram_continues_live(true, -5), false);
    return fail;
}
// The pressure file's avg10 figures
int stall_parse_cases() {
    using namespace granite::platform;
    int fail = 0;
    const MemoryStalls a = parse_memory_stalls("some avg10=12.34 avg60=1.00 avg300=0.10 total=123\n"
                                               "full avg10=5.60 avg60=0.50 avg300=0.05 total=45\n");
    const MemoryStalls b = parse_memory_stalls("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n");
    const MemoryStalls c = parse_memory_stalls("");
    const bool ok_a = a.known && a.some > 12.33 && a.some < 12.35 && a.full > 5.59 && a.full < 5.61;
    std::printf("stall parse %-58s -> some %.2f full %.2f%s\n", "both lines", a.some, a.full, ok_a ? "" : "   <-- WRONG");
    std::printf("stall parse %-58s -> %s%s\n", "no full line", b.known ? "known" : "unknown", b.known ? "   <-- WRONG" : "");
    std::printf("stall parse %-58s -> %s%s\n", "empty", c.known ? "known" : "unknown", c.known ? "   <-- WRONG" : "");
    fail |= !ok_a || b.known || c.known;
    const MemoryStalls live = memory_stalls();
    std::printf("stall reading here: %s (some %.2f, full %.2f)\n", live.known ? "known" : "none", live.some, live.full);
    return fail;
}
// The stop's error: the floor it fell under, and the engine's own growth when it took most of the RAM
int stop_message_cases() {
    using namespace granite::platform;
    int fail = 0;
    const uint64_t floor = 3161ull << 20, hard = kRamHardFloor;
    const MemoryStalls calm{true, 1.0, 0.0}, stalled{true, 75.0, 45.0}, none{};
    struct Case { const char* what; double avail; MemoryStalls st; double others, own; const char* has; bool engine; };
    const Case cases[] = {
        {"under the hard floor, other programs", 900.0 / 1024, calm, 2.0, 0.1, "900 MiB free < 1024 MiB hard floor", false},
        {"stalls, other programs", 2.5, stalled, 3.0, 0.5, "and the system stalls on memory (some 75%, full 45%)", false},
        {"no stall reading, the engine grew", 3139.0 / 1024, none, 0.5, 1.5, "RAM low (3139 MiB free < 3161 MiB guard)", true},
        {"other programs' share named", 0.9, calm, 2.0, 0.1, "other programs took 2048 MiB", false},
        {"nothing measured", 0.9, calm, 0.0, 0.0, "request stopped", false},
    };
    for (const Case& c : cases) {
        const std::string m = ram_stop_message(gib(c.avail), floor, hard, c.st, gib(c.others), gib(c.own));
        const bool engine = m.find("the engine took 1536 MiB since it was ready") != std::string::npos;
        const bool ok = m.find(c.has) != std::string::npos && engine == c.engine;
        std::printf("ram stop %-50s -> %s%s\n", c.what, m.c_str(), ok ? "" : "   <-- WRONG");
        fail |= !ok;
    }
    return fail;
}
// The size lock_resident is exercised with: the full 256 MiB where the locked-memory limit allows it, otherwise half
// of what the limit leaves. Zero means the limit is too low to lock anything meaningful.
uint64_t lock_test_bytes(bool& reduced) {
    const uint64_t want = 256ull << 20;
    reduced = false;
    struct rlimit rl {};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0 || rl.rlim_cur == RLIM_INFINITY) return want;
    // headroom for locks the process already holds (the engine's own allocations, thread stacks)
    const uint64_t limit = (uint64_t) rl.rlim_cur;
    if (limit >= want + (want >> 2)) return want;
    reduced = true;
    const uint64_t page = (uint64_t) sysconf(_SC_PAGE_SIZE);
    const uint64_t half = limit / 2 / page * page;
    return half >= 16 * page ? half : 0;
}
}  // namespace

int main() {
    int fail_keeps = file_cache_keeps_cases() | ram_reserve_cases() | read_ahead_cases() | drop_view_cases() |
                    exhausted_message_cases() | ram_level_cases() | admit_wait_cases() | guard_pause_cases() |
                    stall_parse_cases() | stop_message_cases();
    bool reduced = false;
    const uint64_t bytes = lock_test_bytes(reduced);
    if (bytes == 0) {
        std::printf("lock_resident: SKIPPED, the locked-memory limit is too low to lock a region (raise ulimit -l)\n");
        std::printf("platform_memory_test: %s\n", fail_keeps ? "FAILED" : "OK (lock_resident skipped)");
        return fail_keeps;
    }
    if (reduced)
        std::printf("lock_resident: the 256 MiB case is SKIPPED, the locked-memory limit is lower; locking %llu KiB instead\n",
                    (unsigned long long) (bytes >> 10));
    void* p = std::malloc(bytes);
    if (p == nullptr) return 2;
    std::memset(p, 1, bytes);
    const granite::platform::LockResult r = granite::platform::lock_resident(p, bytes);
    std::printf("lock_resident: ok=%d locked=%llu KiB of %llu KiB (%s)\n", (int) r.ok,
                (unsigned long long) (r.locked_bytes >> 10), (unsigned long long) (bytes >> 10), r.note.c_str());
    int fail = !(r.ok && r.locked_bytes == bytes) || fail_keeps;
    granite::platform::unlock_resident(p, bytes);
    // With a progress callback the lock runs in chunks: the counts only rise and the last one is the whole region.
    std::vector<uint64_t> seen;
    const granite::platform::LockResult rp =
        granite::platform::lock_resident(p, bytes, [&](uint64_t done) { seen.push_back(done); });
    bool rising = !seen.empty() && seen.back() == bytes;
    for (size_t i = 1; i < seen.size(); ++i) rising = rising && seen[i] > seen[i - 1];
    std::printf("lock_resident with progress: ok=%d %zu reports%s\n", (int) rp.ok, seen.size(),
                rising ? "" : "   <-- WRONG");
    fail |= !(rp.ok && rp.locked_bytes == bytes && rising);
    granite::platform::unlock_resident(p, bytes);
    std::free(p);
    std::printf("platform_memory_test: %s\n", fail ? "FAILED" : "OK");
    return fail;
}
