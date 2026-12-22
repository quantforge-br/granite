// include/granite/models/inkling2/dflash2_kernels.hpp - the kernels of Inkling 2's DFlash 2 drafter that the shared ones do
// not cover: the target's features side by side, a block's input rows, the target head's likeliest tokens of every draft
// row, and the selector's walk with its softcap.
//
// Rows are kWidth (2304) fp32 values, row-major; every pointer is device memory. A row's result never depends on how many
// rows share its call.
#pragma once

#include "granite/models/inkling2/dspark_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace granite::models::inkling2 {

constexpr int kDfBlock = kDsBlock;          ///< rows of a block: the anchor and seven masks
constexpr int kDfDrafts = kDsDrafts;
constexpr int kDfTargets = kDsTargets;      ///< the features a position carries: DSpark's (the inputs of visits 5, 23 and
                                            ///< 41, then the final normed state)
constexpr int kDfContext = kDfTargets * 2304;   ///< a position's features side by side: fc's input
constexpr int kDfRank = 256;                ///< the selector's rank
constexpr int kDfTop = 16;                  ///< a row's candidates
constexpr int kDfShortlist = 64;            ///< the rows of the head scored exactly to find them

/// out[r] = the features of row r side by side (kDfContext values): slot k's row at tap + k * tap_stride + r * kWidth.
/// pos3[r] = {pos[r]} x 3, the rotary positions attn_qk_prepare reads; `bounds` (may be null) = {0, rows}, MMQ's.
void dflash2_context_rows(const float* tap, int64_t tap_stride, int rows, const int32_t* pos, float* out, int32_t* pos3,
                          int32_t* bounds, void* stream);

/// A block's input rows, its anchor and position read from the device (meta = {anchor, pos0}, so a captured block takes
/// any): row 0 = rms(embedding row anchor) * embed_norm (BF16 rows, or Q8_0 rows with embed_q8; device-readable), rows
/// 1 .. rows - 1 = `mask` (the mask token's row made the same way: a call of one row with the mask as its anchor);
/// pos3[t] = {pos0 + t} x 3.
void dflash2_block_inputs(const void* embedding, bool embed_q8, const int32_t* meta, const float* embed_norm, float eps,
                          const float* mask, int rows, float* x, int32_t* pos3, void* stream);

/// Each of `rows` (1 .. kDfDrafts) draft rows' kDfTop largest logits of the target's Q8_0 head (h.head, h.n_vocab rows),
/// largest first, the lower token first among equals: ids[r][k] and raw[r][k] = head[ids[r][k]] . x_r, x_r the q8_1 row r of
/// hq. They are found by the 2-bit copy (`approx`, dspark_head_base's): the kDfShortlist rows it scores best (the lower copy
/// row first among equals) are scored exactly; fewer, its best first, when too many rows crowd around the last of them.
/// Places without a token hold -1 and -infinity.
void dflash2_shortlist(const DsHead& h, const void* hq, const float* approx, int rows, int32_t* ids, float* raw, void* stream);
/// The reference: every token's exact logit (the arithmetic the shortlist rescores with), logits[r][n_vocab].
void dflash2_head_exact(const DsHead& h, const void* hq, int rows, float* logits, void* stream);

/// The selector's path: for rows 0 .. n - 1 in turn, the candidate of largest raw + sum_r pred[prev][r] * s[row][r] *
/// succ[cand][r], the first among equals; prev is the pick before it (*anchor first). pred and succ BF16 [vocab][kDfRank],
/// s fp32 [n][kDfRank]. out_ids[row] = the pick; conf[row] = its share of softmax over the row's candidates of
/// cap tanh(score / cap). From a row without a candidate on, -1 and 0.
void dflash2_path(const int32_t* ids, const float* raw, const float* s, const uint16_t* pred, const uint16_t* succ, float cap,
                  const int32_t* anchor, int n, int32_t* out_ids, float* conf, void* stream);

}  // namespace granite::models::inkling2
