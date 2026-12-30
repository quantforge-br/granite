// src/program/serve/prompt_parts.hpp - which lines are requests, where a prompt's read stops for a checkpoint, and where
// its first window starts (header-only, no GPU).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace granite::program::serve {

/// The chain's root of a prompt read from token 0: its first turn boundary below `below` (the end of the system prompt,
/// with the tools), when at least `min_tokens` precede it; -1 for none.  A boundary whose role is `reply_role` opens
/// the model's own reply: that is the new turn's header (a prompt with no system turn), which no other chat shares, so
/// it is no root and the read is not cut there.  `reply_role` -1: the template's turn token opens no reply.
inline int64_t root_boundary(const std::vector<int64_t>& ids, int64_t below, int64_t turn_token, int64_t reply_role,
                             int64_t min_tokens) {
    if (turn_token < 0 || min_tokens <= 0) return -1;
    for (int64_t i = 1; i < below && i < (int64_t) ids.size(); ++i)
        if (ids[(size_t) i] == turn_token) {
            const bool reply = reply_role >= 0 && i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == reply_role;
            return i >= min_tokens && !reply ? i : -1;
        }
    return -1;
}

/// The position the first window starts at, in a prompt of `n` tokens read up to `at`: `at` when the rows from there to
/// the prompt's end are text (`text`) and fit the `rows` a model's first window may hold; else the last prompt token.
inline int64_t first_window_at(int64_t n, int64_t at, int rows, bool text) {
    return text && at < n - 1 && n - at <= rows ? at : n - 1;
}

/// Whether `line` is a request that writes a reply, by its verb alone: the reader thread counts these to tell which one a
/// STOP is for.
inline bool is_request_line(std::string_view line) {
    for (std::string_view verb : {"GEN", "GENI", "GENT", "SGEN", "SGENI", "SGENT", "BGEN", "BGENI", "BGENT"})
        if (line.size() > verb.size() && line[verb.size()] == ' ' && line.compare(0, verb.size(), verb) == 0) return true;
    return false;
}

}  // namespace granite::program::serve
