// include/granite/kernels/logprobs.hpp - a pick's log probability and its row's likeliest tokens, on the GPU.
//
// For row t of `logits` (n_rows x n_vocab) and its pick picks[t], writes kLogprobStride floats at out + t * stride:
//   [0] the pick's log probability, logits[pick] - logsumexp(row)
//   [1] logsumexp(row)
//   [2 + 2j] the j-th likeliest id (int bits; -1 past the row's end), [3 + 2j] its log probability, j < top
// The likeliest come first, ties to the lower id. The row's raw logits: no temperature, penalty or bias. A row is cut
// into kLogprobChunk-wide chunks (one block each: max, exp sum, top candidates), then one block per row merges them in
// chunk order with the sum in double, so a row's values do not depend on the batch width or its place in it.
//
// `logits` and `scratch` (row_logprobs_scratch_floats) are DEVICE pointers; `picks` and `out` device or mapped host
// pointers. Two launches on `stream`; capturable.
//
// The two launches also come apart, for rows whose logits lie on two cards, each with a part of the head: each card
// runs the chunk stage over the chunks it holds (row_logprobs_chunks_at), the chunks' scratch is brought to one card
// and that card merges (row_logprobs_merge). The chunks are the whole row's, so the values are row_logprobs' bit for bit.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define LOGPROBS_HD __host__ __device__
#else
#define LOGPROBS_HD
#endif

namespace granite::kernels {

constexpr int kLogprobMaxTop = 20;
constexpr int kLogprobStride = 2 + 2 * kLogprobMaxTop;
constexpr int kLogprobChunk = 2048;
constexpr int kLogprobPart = 4 + 2 * kLogprobMaxTop;   ///< a chunk's floats of scratch

LOGPROBS_HD inline int row_logprobs_chunks(int n_vocab) { return (n_vocab + kLogprobChunk - 1) / kLogprobChunk; }
inline size_t row_logprobs_scratch_floats(int n_rows, int n_vocab) {
    return (size_t) n_rows * (size_t) row_logprobs_chunks(n_vocab) * kLogprobPart;
}

void row_logprobs(const float* logits, int n_rows, int n_vocab, const int32_t* picks, int top, float* out, float* scratch,
                  void* stream);

/// The chunk stage over the rows' chunks [c0, c1) of row_logprobs_chunks(n_vocab). `logits` holds each row's tokens
/// from `id0` on, rows `stride` floats apart, and every token of those chunks. Chunk c of row t goes to the
/// kLogprobPart floats at scratch + (t * row_logprobs_chunks(n_vocab) + c) * kLogprobPart: the whole row's layout.
void row_logprobs_chunks_at(const float* logits, size_t stride, int id0, int n_rows, int n_vocab, int c0, int c1, int top,
                            float* scratch, void* stream);
/// The merge of the rows' chunks, every one of them in `scratch`, with the `top` the chunk stages ran with. `logits`
/// (n_rows x n_vocab) is read at the picks alone.
void row_logprobs_merge(const float* logits, int n_rows, int n_vocab, const int32_t* picks, int top, float* out,
                        const float* scratch, void* stream);

}  // namespace granite::kernels
