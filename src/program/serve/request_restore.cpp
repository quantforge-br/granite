// src/program/serve/request_restore.cpp - request restore operations.
#include "prefix_anchor.hpp"
#include "request.hpp"

#include <utility>

namespace granite::program::serve {

// ---- where this request starts reading: the live session, or a checkpoint, whose tokens and pictures are
// exactly the start of this prompt - at most n - 1 of them, the last token is always the first window
bool Request::starts_with(const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs) {
    const int64_t L = (int64_t) pre.size();
    if (L < 1 || L > n - 1) return false;
    if (!granite::core::conversation_ids_equal(pre.data(), pre.size(), ids32.data())) return false;
    return runtime_.imgs_below(runtime_.req_imgs, L) == pre_imgs;
}

// ---- the rows read ahead after the last reply (after_reply): the live conversation keeps them as far as this prompt
// goes on through them - as ids, or as the bytes respell_prompt takes - and the session drops the rest
void Request::settle_ahead() {
    const int64_t ahead = std::exchange(runtime_.ahead, 0);
    const int64_t held = (int64_t) runtime_.live.size();
    if (ahead <= 0 || ahead > held || !runtime_.live_ok) return;
    const auto bytes = [this](int32_t id) { return runtime_.token_bytes(id); };
    int64_t keep = held - ahead;
    for (int64_t h = held; h > keep; --h)
        if (meet_held(ids32.data(), n, runtime_.live.data(), h, respells(), bytes).held > 0) {
            keep = h;
            break;
        }
    // the exchange this request names may start inside those rows: its checkpoint is taken there
    if (turn_from >= 0) {
        const HeldMeet meet = meet_held(ids32.data(), n, runtime_.live.data(), keep, respells(), bytes);
        const int64_t turn = meet.respelled() ? spliced_at(ids32.data(), runtime_.live.data(), meet, turn_from, bytes) : turn_from;
        if (meet.held > 0 && turn >= held - ahead && turn < keep) keep = turn;
    }
    if (keep < held && goes_back_to(keep)) runtime_.live.resize((size_t) keep);
}

// ---- a reply the model wrote in other pieces than the tokenizer cuts it into: the client sends it back unchanged,
// the prompt is tokenized canonically, and the ids stop matching inside the reply. Where the live conversation holds ids
// that spell exactly the bytes of the prompt's next tokens, ending on a prompt token boundary, the held ids stand for
// those tokens: the request continues them instead of reading the reply again from a checkpoint.
// Not with pictures, when a token has no bytes, or when the longer prompt would leave no room for max_new.
// Of a conversation read with the edit from some token on, a request that reads otherwise continues only the start: the
// ids up to that token, or up to the exchange it reads again, stand for the prompt's in the same way.
void Request::respell_prompt() {
    if (!respells() || !runtime_.live_ok || !runtime_.live_imgs.empty()) return;
    const auto bytes = [this](int32_t id) { return runtime_.token_bytes(id); };
    const std::vector<int32_t>& held = runtime_.live;
    const auto [least, most] = std::minmax(runtime_.edit_from, runtime_.turn_check);
    for (const int64_t h : {(int64_t) held.size(), most, least}) {
        if (h < 1 || h > (int64_t) held.size()) continue;
        const HeldMeet meet = meet_held(ids32.data(), n, held.data(), h, true, bytes);
        if (meet.exact) return;
        if (!meet.respelled()) continue;
        const auto placed = [&](int64_t at) { return at < 0 ? -1 : spliced_at(ids32.data(), held.data(), meet, at, bytes); };
        const int64_t turn = placed(turn_from), edited = placed(edit_from);
        if ((turn < 0) != (turn_from < 0) || (edited < 0) != (edit_from < 0) ||
            !granite::core::same_reading(runtime_.edit_from, edited, h))
            continue;
        const int64_t grown = meet.held + n - meet.resume;
        if (!respell_fits(grown, n, runtime_.admit_slot >= 0 ? runtime_.admit_max_new : (long long) max_new, runtime_.o.max_context)) return;
        const int64_t from = shared_start(held.data(), h, ids32.data(), n);
        splice_held(held.data(), meet, ids32.data(), n, ids);
        ids32 = std::vector<int32_t>(ids.begin(), ids.end());
        runtime_.cur = ids;
        granite::log::info("granite serve", "prompt kept the ids of %s from token %lld on: the same bytes in other pieces "
                          "(%+lld tokens)", own_slot < 0 ? "the live conversation" : ("slot " + std::to_string(own_slot)).c_str(),
                          (long long) from, (long long) (grown - n));
        n = grown;
        turn_from = turn;
        edit_from = edited;
        return;
    }
}

Flow Request::restore() {
    runtime_.ckd_finish();   // a save that a request left behind (an error, a cancel) lands before anything moves
    runtime_.cur = ids;
    // The conversation cache's keys are int32: one narrow view per request, so a parked entry or a checkpoint
    // is matched by one bulk compare over the slice instead of a per-token scan.
    ids32 = std::vector<int32_t>(ids.begin(), ids.end());
    r0 = Clock::now();
    // A request for a slot other than 0 reads its prompt in that slot: the request path works on a view of the
    // solo session that carries the slot's state, with the slot's own conversation bookkeeping swapped in
    // for the request (the solo one is put back after it)
    slot_b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot;
    in_slot = runtime_.slot0_solo() && slot_b > 0;
    solo_req = in_slot && runtime_.solo_slot > 0;   // decoded here, solo-style, on the slot's own state
    if (runtime_.stats.on) {   // the slot's console figures are this request's from here
        runtime_.stats.start(slot_b);
        runtime_.stats_tick(true);
    }

    if (in_slot) {
        solo_book = {std::move(runtime_.live), std::move(runtime_.live_imgs), runtime_.live_ok, runtime_.edit_from, std::move(runtime_.checks)};
        BSlot& sb = runtime_.bs[(size_t) slot_b];
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.checks.clear();
        runtime_.live_ok = false;
        runtime_.edit_from = sb.edit_from;
        if (sb.cached) {
            runtime_.live = sb.ids;
            runtime_.live_imgs = sb.imgs;
            runtime_.live_ok = runtime_.o.prompt_cache > 0;
            runtime_.checks = std::move(sb.checks);
        }
        sb.cached = false;
        sb.checks.clear();
        slot_bind();
    }
    // slot 0 is the solo session: what an idle slot 0 holds is the live conversation, in place
    if (runtime_.slot0_solo() && !in_slot && !runtime_.bs.empty() && runtime_.bs[0].cached && !runtime_.bs[0].active) {
        BSlot& s0 = runtime_.bs[0];
        runtime_.live = std::move(s0.ids);
        runtime_.live_imgs = std::move(s0.imgs);
        runtime_.live_ok = runtime_.o.prompt_cache > 0;
        runtime_.edit_from = s0.edit_from;
        for (ConvCheckpoint& c : s0.checks) runtime_.checks.push_back(std::move(c));
        s0.checks.clear();
        s0.cached = false;
    }
    resume = 0;
    from_live = false;
    // the slot this request reads into: its own conversation is `live` already
    own_slot = in_slot ? slot_b : runtime_.slot0_solo() ? 0 : -1;
    if (!in_slot) settle_ahead();
    if (runtime_.o.prompt_cache > 0) {
        respell_prompt();
        const auto read_alike = [&](int64_t tokens) { return granite::core::same_reading(runtime_.edit_from, edit_from, tokens); };
        if (runtime_.live_ok && read_alike((int64_t) runtime_.live.size()) && starts_with(runtime_.live, runtime_.live_imgs)) { resume = (int64_t) runtime_.live.size(); from_live = true; }
        for (const ConvCheckpoint& c : runtime_.checks)
            if ((int64_t) c.ids.size() > resume && read_alike((int64_t) c.ids.size()) && starts_with(c.ids, c.imgs)) {
                resume = (int64_t) c.ids.size();
                from_live = false;
            }
    }
    parked = runtime_.conversations->best(ids32, runtime_.req_imgs, edit_from);

    in_tokens = parked.tokens;   // where the incoming image continues: the RAM tier's match or the disk's
    in_live = parked.live;
    // the disk tier, when it holds a longer start than every other source: read back cut at its match, after the
    // RAM guard's wait below (the read takes RAM)
    on_disk = runtime_.disk.enabled() ? runtime_.disk.best(ids32.data(), ids32.size(), runtime_.req_imgs, edit_from)
                       : granite::core::ConversationStore::Match{};
    from_disk = on_disk.tokens > std::max(resume, parked.tokens);
    if (!from_disk && parked.tokens > resume) incoming.emplace(runtime_.conversations->take(parked.index));
    // RAM below the guard's floor (another program's peak): shed (after the conversation this request
    // continues is taken out of the cache), then let it come back before the request starts; a STOP ends the
    // wait, and the request then ends as cancelled.  A request that only continues the live conversation by a
    // few tokens (the server's wrap-up after a thinking budget) is part of a reply already streaming: no wait.
    if (!runtime_.batch_on() && granite::platform::ram_guard_level() != granite::platform::RamLevel::Ok) {
        runtime_.shed_if_low();
        if (!granite::platform::ram_continues_live(from_live && !incoming && !from_disk, n - resume)) {
            uint64_t avail = 0, floor = 0;
            (void) granite::platform::ram_guard_level(&avail, &floor);
            granite::log::info("granite serve", "RAM low (%llu MiB free < %llu MiB guard): the request waits up "
                              "to %llu s", (unsigned long long) (avail >> 20), (unsigned long long) (floor >> 20),
                              (unsigned long long) (granite::platform::kRamAdmitWaitMs / 1000));
            granite::core::progress_at("RAM wait");
            const auto w0 = Clock::now();
            auto waited = [&] {
                return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - w0).count();
            };
            while (!runtime_.stop_req.load() && !runtime_.stdin_lost.load() &&
                   granite::platform::ram_admit_waits(granite::platform::ram_guard_level(), waited())) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                granite::core::progress_beat();
            }
            // a STOP during the wait ends the request here, before anything moves for it: the conversation it
            // would continue goes back to the cache, the live one stays as it is (a batch slot's request ends
            // in its prompt read, which hands the slot back)
            if ((runtime_.stop_req.load() || runtime_.stdin_lost.load()) && !in_slot && runtime_.admit_slot < 0) {
                if (incoming && incoming->from_slot) runtime_.conversations->put_slot(std::move(*incoming), runtime_.bs.size());
                else if (incoming) (void) runtime_.conversations->put(std::move(*incoming));
                granite::log::info("granite serve", "RAM wait: the request was stopped after %.1f s",
                                  waited() / 1000.0);
                granite::log::info("granite serve", "prompt %lld tokens = 0 reused + 0 of %lld read in 0 ms "
                                  "(0.0 tok/s), 0 generated in 0 ms (0.0 tok/s), drafts accepted 0 of 0, %zu "
                                  "checkpoints (cancelled)", (long long) n, (long long) n, runtime_.checks.size());
                std::printf("DONE 0 %lld 0.0 0.0 cancel 0 0 0 0 0 0 0 0.0 0 0 0\n", (long long) n);
                std::fflush(stdout);
                return Flow::next;
            }
            const granite::platform::RamLevel level = granite::platform::ram_guard_level(&avail, &floor);
            if (level == granite::platform::RamLevel::Ok)
                granite::log::info("granite serve", "RAM back after %.1f s (%llu MiB free): the request starts",
                                  waited() / 1000.0, (unsigned long long) (avail >> 20));
            else if (!runtime_.stop_req.load() && !runtime_.stdin_lost.load())
                granite::log::warn("granite serve", "RAM still low after %.1f s (%llu MiB free < %llu MiB guard): "
                                  "the request starts", waited() / 1000.0, (unsigned long long) (avail >> 20),
                                  (unsigned long long) (floor >> 20));
            granite::core::progress_at("request");
        }
    }
    if (from_disk) {
        const uint64_t need = runtime_.disk.load_bytes(on_disk);
        const uint64_t floor = std::max<uint64_t>((uint64_t) runtime_.o.conversation_cache_min_free_mib << 20, runtime_.disk_floor);
        const auto t0 = Clock::now();
        granite::core::SavedConversation image;
        std::string de;
        if (!runtime_.capture_admit(need, floor)) {
            granite::log::info("granite serve", "conversation cache: %lld tokens on disk not read (physical RAM "
                              "admission; need %llu MiB)", (long long) on_disk.tokens,
                              (unsigned long long) (need >> 20));
        } else if (!runtime_.disk.load(on_disk, image, de)) {
            granite::log::warn("granite serve", "conversation cache: reading from disk failed (%s)", de.c_str());
        } else {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            granite::log::info("granite serve", "conversation cache: read %lld tokens from disk in %.1f ms "
                              "(%.2f GB of state)", (long long) on_disk.tokens, ms, (double) image.bytes() / 1e9);
            incoming.emplace(std::move(image));
            in_tokens = on_disk.tokens;
            in_live = true;
        }
        if (!incoming) {   // not read: the RAM tier's match, when the shed left one
            const auto again = runtime_.conversations->best(ids32, runtime_.req_imgs, edit_from);
            if (again.tokens > resume) {
                incoming.emplace(runtime_.conversations->take(again.index));
                in_tokens = again.tokens;
                in_live = again.live;
            }
        }
    }
    // Preserve the outgoing branch before any checkpoint rewind, reset,
    // or incoming restore overwrites the positional state it requires.
    if ((!from_live || incoming) && !runtime_.park_current(incoming ? incoming->bytes() : 0, incoming ? 0 : resume)) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    restore_t0 = Clock::now();
    if (incoming) {
        if (const Flow flow = restore_image(); flow != Flow::proceed) return flow;
    }
    if (incoming) {
        runtime_.live = std::move(incoming->live.ids);
        runtime_.live_imgs = std::move(incoming->live.imgs);
        adopt_checkpoints();
        resume = in_tokens;
        from_live = in_live;
        incoming.reset();   // its running state and checkpoints are in the session now
        const double restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - restore_t0).count();
        granite::log::info("granite serve", "conversation cache: restored %lld tokens (%s) in %.1f ms; parked=%zu bytes=%zu",
                     (long long) resume, from_live ? "live" : "checkpoint", restore_ms,
                     runtime_.conversations->size(), runtime_.conversations->bytes());
        runtime_.report_conversations((long long) resume, restore_ms);
    }
    runtime_.ckd_finish();
    // what is reused was read as this request reads it, and so was every checkpoint inside it
    runtime_.edit_from = edit_from;
    runtime_.turn_check = turn_from;
    // this request rewrites every cell from `resume` on, so a checkpoint past it (or not on this prompt's
    // path) no longer has its cells; the ones kept are prefixes of both the old tokens and the new
    runtime_.checks.erase(std::remove_if(runtime_.checks.begin(), runtime_.checks.end(), [&](const ConvCheckpoint& c) {
                     return (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
                 }), runtime_.checks.end());
    runtime_.live_ok = false;   // until this request has finished, the session is in between
    if (resume == 0) {
        runtime_.checks.clear();
    } else if (!from_live) {
        ConvCheckpoint* c = nullptr;
        for (ConvCheckpoint& k : runtime_.checks) if ((int64_t) k.ids.size() == resume) c = &k;
        if (c != nullptr) c->used = ++runtime_.check_clock;   // mounting through it is the use LRU counts
        if (c == nullptr || !checkpoint_mount(*c)) {
            std::printf("ERR restoring a conversation checkpoint failed\n");
            return Flow::error;
        }
    }
    read_from = resume;
    runtime_.conversations->limit_reuse(read_from);
    runtime_.pp_total = n;
    runtime_.pp_from = read_from;
    runtime_.pp_reached = read_from;
    runtime_.pp_t0 = r0;
    std::printf("RESUME %lld\n", (long long) resume);   // before reading: this many prompt tokens are reused
    granite::core::progress_at("reading the prompt, from token", read_from);
    std::fflush(stdout);

    return Flow::proceed;
}

}  // namespace granite::program::serve
