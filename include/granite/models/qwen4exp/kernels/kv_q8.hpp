// include/granite/models/qwen4exp/kernels/kv_q8.hpp - 8-bit KV storage for the QSA layers.
//
// K and V are stored as int8 codes with one fp16 scale per 64 values (per cell, per KV head):
//     scale = fp16(max|x| / 127),  code = clamp(rint(x / scale), -127, 127),  x' = code * scale
// Layout: codes `[page][kv_head][page_size][head_dim]`, scales `[page][kv_head][page_size][head_dim / 64]`; cell
// `pos` sits on page `page_table[pos / page_size]` (a negative page holds nothing), row `pos % page_size`.
#pragma once

#include "granite/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

inline constexpr int KV_Q8_GROUP = 64;

/// Bytes per cell (one token, one layer): K and V codes plus their scales.
inline uint64_t kv_q8_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * s.head_dim * 2 + (uint64_t) s.n_head_kv * (s.head_dim / KV_Q8_GROUP) * 2 * 2;
}

/// Append the cell at step[kStepPos] (graph-capturable: position and page come from device memory). A cell whose
/// page is negative is not written.
void kv_append_q8_step(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       const int32_t* step, const float* kcur, const float* vcur, const QsaShapes& s, void* stream);

/// Gather step[kStepWidth] cells named by `ids` into fp16 scratch `[id][kv_head][head_dim]` (zeros for a cell whose
/// page is negative); the grid is sized by `max_ids`, the kernel reads the real count from `step`.
void kv_gather_q8_step(const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale, const uint16_t* v_scale,
                       const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                       const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

}  // namespace granite::models::qwen4exp::kernels
