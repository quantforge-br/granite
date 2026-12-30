// src/program/serve/request_prefill.cpp - request read_prompt operations.
#include "prompt_parts.hpp"
#include "request.hpp"

#include <algorithm>
#include <array>

namespace granite::program::serve {

namespace {
constexpr float kLeastTemperature = 1e-30f;   // below it a logit over the temperature leaves a float's range: the best token wins
}

Flow Request::read_prompt() {
    req_sp.greedy = req_temperature < kLeastTemperature;
    req_sp.temperature = req_temperature;
    req_sp.top_p = req_top_p;
    req_sp.top_k = req_top_k;
    req_sp.seed = req_seed_given ? req_seed
                                 : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
    req_sp.draw_drafts = !req_seed_given;   // a given seed fixes the reply at any window (sampler.hpp)
    req_sp.min_p = req_min_p;
    req_sp.penalty_last_n = req_penalty_last_n;   // 0..kPenaltyWindowCap: request_parse refuses a wider window
    req_sp.penalty_repeat = req_penalty_repeat;
    req_sp.penalty_freq = req_penalty_freq;
    req_sp.penalty_present = req_penalty_present;
    req_sp.counter = 0;
    if (const Flow flow = set_sampling(); flow != Flow::proceed) return flow;
    cancelled = false;
    // The prompt is read in two parts when it has a turn boundary past `resume`: up to the last <|im_start|>
    // (the conversation so far), a checkpoint there, then the new turn's header.  The next request of the same
    // chat renders the same history - but not always the same header or the thinking of this reply - so that
    // checkpoint is the one it reuses.
    turn_at = -1;
    if (runtime_.o.prompt_cache > 0 && runtime_.o.turn_token >= 0)
        for (int64_t i = n - 1; i > resume; --i)
            if (ids[(size_t) i] == runtime_.o.turn_token) { turn_at = i; break; }
    if (runtime_.o.prompt_cache > 0 && turn_checkpoint_at_last_token() && n - 1 > resume) turn_at = n - 1;
    // (opt-in) a short turn of --tail-role-token's role right before the new assistant turn (the server's
    // trailing reasoning-effort turn) stays out of the checkpoint, so the next request - another effort, or the
    // next turn of the chat - finds the conversation without it
    if (turn_at > 0 && runtime_.o.tail_role_token >= 0)
        for (int64_t i = turn_at - 1; i > resume; --i)
            if (ids[(size_t) i] == runtime_.o.turn_token) {
                if (ids[(size_t) i + 1] == runtime_.o.tail_role_token) turn_at = i;
                break;
            }
    // A prompt read from token 0 also stops at its first turn boundary: the end of the system prompt (with the
    // tools), which every new chat of the same client shares.  That checkpoint becomes the chain's root, which
    // the retention policy pins (conv_cache.hpp), so the next new chat reads only what comes after it.  Only
    // for a system prompt of --prompt-cache-root tokens or more: a small one is cheaper to read again than the
    // extra part costs.
    root_at = runtime_.o.prompt_cache > 0 && read_from == 0
                  ? root_boundary(ids, turn_at, runtime_.o.turn_token, runtime_.o.reply_role_token, runtime_.o.prompt_cache_root)
                  : -1;
    // A prompt with pictures also stops right after the last picture's rows before the new turn: another question
    // about the same pictures (a new chat, or the turn asked again) then finds them read, in a checkpoint that
    // ends where the question begins.
    media_at = -1;
    if (runtime_.o.prompt_cache > 0 && !runtime_.req_imgs.empty()) {
        auto is_pad = [&](int64_t id) { return id == runtime_.o.image_pad_id || (runtime_.o.video_pad_id >= 0 && id == runtime_.o.video_pad_id); };
        int64_t end = runtime_.req_imgs.back().start;
        while (end < n && is_pad(ids[(size_t) end])) ++end;
        const int64_t last = turn_at > 0 ? turn_at : n - 1;
        // exactly where the picture's rows end: a model that reads a picture as one block of rows can stop a read only
        // at a picture's edge
        if (end > std::max(resume, root_at) && end < last) media_at = end;
    }
    at = read_from;
    // The exchange the request names is read again from the last checkpoint before it, with the edit or without it. The
    // read does not stop for that where it would not otherwise (parts cut elsewhere round otherwise): a conversation that
    // goes on takes one where it goes on.
    hold_at = runtime_.o.prompt_cache > 0 && from_live && turn_from >= at ? at : -1;
    // the first window carries the last prompt token: the first generated token is sampled from it, and the draft
    // layer takes its rows like any accepted window.  A text tail short enough rides in that window too, one pass
    // sooner to the first token; it takes no checkpoint, this close to the stop it follows.
    fold_p0 = n - 1;
    const auto text_from = [&](int64_t from) {
        return std::none_of(runtime_.req_imgs.begin(), runtime_.req_imgs.end(), [&](const ImgKey& k) { return k.start >= from; });
    };
    // no part mixes rows read with the edit and rows read without it
    std::array<int64_t, 6> stops{root_at, media_at, hold_at, edit_from, turn_at, n - 1};
    std::sort(stops.begin(), stops.end());
    const auto stops_end = std::unique(stops.begin(), stops.end());
    for (auto stop = stops.begin(); stop != stops_end; ++stop) {
        const int64_t to = *stop;
        if (to < at || (to == at && to != hold_at)) continue;
        if (to == n - 1 && first_window_at(n, at, tail_rows(), text_from(at), edit_from) == at) {
            fold_p0 = at;
            break;
        }
        if (const Flow flow = set_edit(edit_from >= 0 && at >= edit_from); flow != Flow::proceed) return flow;
        const Flow flow = read_to(to);
        if (flow == Flow::quit) break;   // stopped while reading: the rest of the request runs, and ends as cancelled
        if (flow != Flow::proceed) return flow;
    }
    if (const Flow flow = set_edit(edit_from >= 0); flow != Flow::proceed) return flow;
    prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
    std::printf("REUSED %lld\n", (long long) resume);   // the prompt is read; the first window comes next
    std::fflush(stdout);

    return Flow::proceed;
}

}  // namespace granite::program::serve
