// include/granite/kernels/gqa_attn.hpp - a block drafter's grouped-query attention over its ring cache.
//
// The cache holds one layer's cells as [cell][n_kv][head_dim] fp16, K and V apart, or as int8 codes (KvInt8); query heads
// h and h + 1 ... share KV head h / (n_head / n_kv).  q is fp32 [T][n_head][head_dim], already normed and rotated; out fp32
// [T][n_head][head_dim]; scale 1 / sqrt(head_dim).  The cells are split in chunks over the grid, the products run on the
// tensor cores and a second kernel merges the chunks' partial softmax sums.  A row's output does not depend on T.
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::kernels {

constexpr int kGqaMaxWindow = 16;

/// An int8 K/V cache in place of the fp16 one: codes [cell][n_kv][head_dim], fp16 scales
/// [cell][n_kv][head_dim / 64] (one per 64 values, amax / 127, codes rounded to nearest).  `k` null: the fp16 cache.
struct KvInt8 {
    int8_t* k = nullptr;
    int8_t* v = nullptr;
    uint16_t* ks = nullptr;
    uint16_t* vs = nullptr;
};

/// Scratch floats gqa_window_attn needs for T rows and `max_cells` cells: those its window spans plus the window's rows.
size_t gqa_decode_scratch_floats(int64_t max_cells, int T, int n_head, int head_dim = 256);
/// Attention of a block drafter's rows: head width 128 or 256, row t at position pos0 + t sees positions
/// [pos0 + t - window + 1, hi) (not causal), position p in cache cell p % cap. `block`: every row sees the first row's
/// window, [pos0 - window + 1, hi) (a drafter whose block shares its anchor's window). `causal`: row t sees
/// [pos0 + t - window + 1, pos0 + t + 1) instead (a causal drafter's block; `block` then has no effect). No row sees a
/// position before `from`, the first the cache holds.
void gqa_window_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv, int head_dim,
                     int64_t pos0, int T, int64_t hi, int64_t window, int64_t cap, float* scratch, int64_t scratch_cells,
                     float* out, void* stream, bool block = false, KvInt8 q8 = {}, bool causal = false, int64_t from = 0);

}  // namespace granite::kernels
