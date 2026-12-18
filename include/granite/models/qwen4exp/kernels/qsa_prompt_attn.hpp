// include/granite/models/qwen4exp/kernels/qsa_prompt_attn.hpp - the prompt path's attention over the selected cells
// of the INT8 KV cache, eight adjacent rows at a time.
//
// Eight adjacent rows share one walk per KV head over the union of their selections: each union block's keys and
// values are staged and expanded to fp16 once for the eight rows, a cell masked for the rows that did not select it,
// with the query heads as the MMA's columns (fp16 operands, fp32 accumulation). The walk splits into parts whose
// partial softmax states merge with the sigmoid output gate. A row's softmax runs over the union's stages, so its bits
// depend on its neighbours' selections and differ from qsa_dec_attn's by rounding.
#pragma once

#include "granite/models/qwen4exp/kernels/qsa.hpp"
#include "granite/models/qwen4exp/kernels/qsa_dec_attn.hpp"

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

/// Scratch floats qsa_prompt_attn takes for n_q rows of `cap` selected cells.
uint64_t qsa_prompt_attn_scratch_floats(int64_t n_q, int64_t cap, const QsaShapes& s);

/// The gated attention rows attn_gated [n_q][n_head][head_dim] of n_q prompt rows: q [n_q][n_head][head_dim], the
/// gate's raw values the second half of each head of q_full [n_q][n_head][2 head_dim], each row's cells ids
/// [n_q][cap] ascending (steps' widths). On `stream`, no synchronization. Exits on an unsupported geometry.
void qsa_prompt_attn(const float* q, const float* q_full, const QsaAttnPools& pools, const int32_t* ids,
                     const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn_gated,
                     int64_t n_q, void* stream, int64_t full_rows = 0);

}  // namespace granite::models::qwen4exp::kernels
