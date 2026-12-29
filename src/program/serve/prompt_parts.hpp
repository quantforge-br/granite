// src/program/serve/prompt_parts.hpp - where a prompt's read stops, and where its first window starts
// (header-only, no GPU).
#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string>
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
/// the prompt's end are text (`text`), fit the `rows` a model's first window may hold and are all read alike, with the
/// residual edit or without it (`edit_from`: the first token read with it; -1: none); else the last prompt token.
inline int64_t first_window_at(int64_t n, int64_t at, int rows, bool text, int64_t edit_from) {
    return text && at < n - 1 && n - at <= rows && at >= edit_from ? at : n - 1;
}

/// The position a request's key spells; -2 when `text` is no number.
inline int64_t position_of(std::string_view text) {
    int64_t at = 0;
    const char* const end = text.data() + text.size();
    const auto read = std::from_chars(text.data(), end, at);
    return read.ec == std::errc{} && read.ptr == end ? at : -2;
}

/// Where `key` begins as a field of its own in `line`, at the line's start or after a space; npos when it is only part
/// of a longer word (`xids=` is not `ids=`).
inline size_t field_at(std::string_view line, std::string_view key) {
    for (size_t at = line.find(key); at != std::string_view::npos; at = line.find(key, at + 1))
        if (at == 0 || line[at - 1] == ' ') return at;
    return std::string_view::npos;
}

/// The number of the field `key=<n>`; -1 when the key is not a field of the line, or what follows it is no number.
inline int64_t field_number(std::string_view line, std::string_view key) {
    const size_t at = field_at(line, key);
    if (at == std::string_view::npos) return -1;
    const size_t from = at + key.size();
    return position_of(line.substr(from, line.find(' ', from) - from));
}

/// Whether a question of `rows` rows read from `pos` fits a context of `max_context` positions.
inline bool question_fits(int64_t pos, int64_t rows, int64_t max_context) {
    return pos >= 0 && rows > 0 && pos + rows <= max_context;
}

/// Whether `line` is a request that writes a reply, by its verb alone: the reader thread and the command loop count
/// these to tell which reply a question was asked of, so both must count the same lines.
inline bool is_request_line(std::string_view line) {
    for (std::string_view verb : {"GEN", "GENI", "GENT", "SGEN", "SGENI", "SGENT", "BGEN", "BGENI", "BGENT"})
        if (line.size() > verb.size() && line[verb.size()] == ' ' && line.compare(0, verb.size(), verb) == 0) return true;
    return false;
}

/// The ids of `key=<id,...>` in `line`, a list of its own ending at the next space: false and `error` when the key is
/// not a field of the line, its list is empty, or a number is not an id. Nothing is written to `out` unless every id
/// reads.
inline bool id_list(std::string_view line, std::string_view key, std::vector<int32_t>& out, std::string& error) {
    const size_t at = field_at(line, key);
    if (at == std::string_view::npos) {
        error = "no " + std::string(key);
        return false;
    }
    const size_t from = at + key.size();
    std::string_view text = line.substr(from, line.find(' ', from) - from);
    std::vector<int32_t> ids;
    while (!text.empty()) {
        const size_t comma = text.find(',');
        const int64_t id = position_of(text.substr(0, comma));
        if (id < 0 || id > INT32_MAX) {
            error = "not an id in " + std::string(key) + std::string(text.substr(0, comma));
            return false;
        }
        ids.push_back((int32_t) id);
        if (comma == std::string_view::npos) break;
        text.remove_prefix(comma + 1);
    }
    if (ids.empty()) {
        error = std::string(key) + "is empty";
        return false;
    }
    out = std::move(ids);
    return true;
}

/// The token that starts at byte `at` of the text `ids` spell, `bytes(id)` being the bytes one stands for; -1 when none
/// starts there.
template <class Bytes>
int64_t token_at_byte(const std::vector<int32_t>& ids, size_t at, Bytes bytes) {
    size_t done = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (done >= at) return done == at ? (int64_t) i : -1;
        done += bytes(ids[i]).size();
    }
    return -1;
}

}  // namespace granite::program::serve
