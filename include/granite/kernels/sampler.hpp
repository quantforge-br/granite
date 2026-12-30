// include/granite/kernels/sampler.hpp - the sampler chain, host-callable.
//
//     penalties -> top_k -> top_p -> min_p -> temperature -> pick
//
// llama.cpp's default chain: ONE penalties stage, first, and temperature AFTER the truncation filters;
// top_p cuts before min_p.  `src/kernels/cuda/sampler.cu` has the details and `sampler_parity` pins them.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace granite::kernels {

// The sampled list: top_k as given, 0 (off) or more than the vocabulary the whole vocabulary.  The top_k kernels keep
// lists up to kSamplerNarrowMax; a longer one takes the wide path (sorted rows), whose memory a session reserves.
constexpr int kSamplerNarrowMax = 64;
inline int sampler_list_len(int top_k, int n_vocab) { return (top_k > 0 && top_k < n_vocab) ? top_k : n_vocab; }

struct SamplerParams {
    int top_k = 20;              // sampled path: as given; 0 (off), or more than the vocabulary, keeps every token
    float top_p = 0.95f;         // 1.0 disables the filter
    float min_p = 0.0f;          // 0 disables; keeps tokens with p >= min_p * p_max (a prefix of the top_k list)
    float temperature = 1.0f;    // <= 0 means greedy
    int min_keep = 1;            // top_p keeps at least this many
    int penalty_last_n = 0;      // 0 disables; the window over `history` to count occurrences in
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;           // drives Philox, which is counter-based on (seed, token index)
    uint64_t counter = 0;        // absolute draw index of row 0; advance across decode calls
    const int* draw_at = nullptr;   // optional device array [n_tokens]: row t draws at index counter + draw_at[t] instead
                                    // of counter + t (the rows of a tree of drafts draw at their depths)
    bool greedy = false;
    const float* logit_bias = nullptr;   // optional device array [n_vocab] added to the logits first; -inf bans
    int* top_ids = nullptr;      // optional device array [n_tokens][n_top]: the sampled path's kept list, best first,
    int n_top = 0;               // -1 after it (0..32 ids per row; the greedy and the wide path leave it unwritten)
    // Drawn drafts (speculative sampling), device arrays: rows t < n_drawn carry the draft drafts[t] (the token after
    // row t), drawn from the proposal q_p[t][j] over the ids q_ids[t][j], j < q_n.  Such a row keeps its draft with
    // probability min(1, p(d) / q(d)) and otherwise draws from max(p - q, 0) renormalized: its token has the row's
    // distribution p exactly and is the draft whenever the draft is kept.  The sampled path's narrow lists only (64 or
    // fewer); the greedy path ignores them.
    // The request lets its drafter draw drafts for the rows above.  The reply then has the model's distribution, but which
    // tokens come out depends on the windows the draft policy picked, so a request that fixes its seed (a reproducible
    // reply) leaves this off and its drafts are kept only where the row's own draw is the draft.
    bool draw_drafts = false;
    const int* drafts = nullptr;
    const int* q_ids = nullptr;
    const float* q_p = nullptr;
    int q_n = 0;
    int n_drawn = 0;
};

// logits (n_tokens, n_vocab) -> one sampled token id per row in `out`.
//
// **`logits` AND `out` ARE DEVICE POINTERS.**  This is a CUDA kernel launch, not a host function, and nothing
// in the parameter names or the types says so - `const float* logits` reads exactly like a host buffer.
// Passing host memory for `logits` faults inside the kernel with an ILLEGAL MEMORY ACCESS that is
// reported by whatever synchronising call happens NEXT, which will be somewhere else entirely and will name a
// buffer that has nothing to do with it.  A sticky async fault does not know where it came from.
//
// `history` is (n_tokens, history_len) int32 - ONE ROW PER TOKEN ROW, at a stride of `history_len` - the most
// recent tokens that row's pick follows, with any unused slots set to -1; only the last `p.penalty_last_n` of
// each row are counted, and ids outside [0, n_vocab) are ignored.  Pass nullptr and 0 when no penalties apply.
// A verify window's rows need DIFFERENT histories: row t follows the window's drafts 1..t (`penalty_rows`).
void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream);

// sample_tokens, and on the sampled path also qprob[t] (t < n_query) = the probability of token query[t] under row
// t's final distribution (the chain's survivors after temperature; 0 outside them).  The picks are sample_tokens'
// own.  On the greedy path qprob is not written.  `query` and `qprob` are device (or mapped) pointers.
void sample_tokens_probe(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                         const SamplerParams& p, int* out, const int* query, int n_query, float* qprob, void* stream);

// sample_tokens_probe on a chosen implementation of the sampled path's split, for sampler_parity: 0 the two-launch
// split, 1 the one-launch split with argmax rounds, 2 the one-launch split with bitonic networks (the engine's), 3 the
// wide path (sorted rows; the engine's for a list longer than 64).  All pick the same token and give the same
// probabilities, bit for bit.
void sample_tokens_split(int split, const float* logits, int n_tokens, int n_vocab, const int* history,
                         int history_len, const SamplerParams& p, int* out, const int* query, int n_query, float* qprob,
                         void* stream);

// A row whose logits lie in parts on more than one device (two cards that each hold part of the head): every part goes
// through sample_part on its device, which keeps the first entries of each 4,096 of its logits, the parts' lists are
// brought to one device and sample_parts picks from them.  The picks and the kept lists are sample_tokens' over the
// whole row, bit for bit: the first entries of a row are among the first of its parts.  For a greedy request or a list
// of kSamplerNarrowMax entries at most, with no penalty and no logit bias (sampler_parts_ok); every device array of
// `p` (drawn drafts, draw_at, top_ids) is read by sample_parts alone.
bool sampler_parts_ok(const SamplerParams& p, int n_vocab);
// The entries a list holds, each a pair of int32 (the id, the value's bits), and the lists a part of `span` logits has.
int sampler_part_entries(const SamplerParams& p, int n_vocab);
int sampler_part_lists(int span);
// `n_tokens` rows of `span` logits, `stride` floats apart (DEVICE), the tokens id0 .. id0 + span - 1 of `n_vocab`.  Row
// t's lists go to lists[((t * row_lists + first) * entries + i) * 2], the part's sampler_part_lists(span) lists in
// order: a row holds row_lists lists, every part's, and the parts fill them all.  One launch on `stream`.
void sample_part(const float* logits, size_t stride, int n_tokens, int span, int id0, int n_vocab, const SamplerParams& p,
                 int32_t* lists, int row_lists, int first, void* stream);
// The rows' tokens from their lists (DEVICE, row_lists a row, at most 64).  One launch on `stream`.
void sample_parts(const int32_t* lists, int row_lists, int n_tokens, int n_vocab, const SamplerParams& p, int* out,
                  void* stream);

// The wide path's buffers on `stream`, of the current device, made now: 128 bytes per vocabulary entry (eight rows of 16)
// plus the eight sorts'.  False when the memory cannot be had.  A session reserves them at its start: a stream without them
// gets them at its first draw from a longer list, which ends the process when the card has no memory left.
bool sampler_wide_reserve(int n_vocab, void* stream);

// The penalty-history rows of a verify window, on the host: row t of `out` (T rows of `h` slots) is the last `h`
// tokens of `tail[0..n_tail)` followed by `window[0..t]`, most recent LAST, -1 in the unused front slots.
// `tail` is what the state consumed before the window, `window[0]` the fed-back token and `window[1..]` the
// drafts: row t is exactly the history plain decode counts when it picks the token after `window[t]`, so drafting
// cannot change which tokens are penalised. 
inline void penalty_rows(const int32_t* tail, int64_t n_tail, const int32_t* window, int T, int h, int32_t* out) {
    for (int t = 0; t < T; ++t) {
        int32_t* row = out + (size_t) t * (size_t) h;
        const int64_t avail = n_tail + t + 1;                      // tail + window[0..t]
        const int take = (int) std::min<int64_t>(h, avail);
        std::fill(row, row + (h - take), -1);
        for (int j = 0; j < take; ++j) {
            const int64_t i = avail - take + j;                     // index into (tail, window)
            row[h - take + j] = i < n_tail ? tail[i] : window[i - n_tail];
        }
    }
}

}  // namespace granite::kernels
