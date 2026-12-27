// include/granite/models/qwen4exp/kernels/qsa_prompt_attn.hpp - the prompt path's attention over the selected cells
// of the INT8 KV cache, eight adjacent rows at a time.
//
// Eight adjacent rows share one walk per KV head over the union of their selections: each union block's keys and
// values are staged once for the eight rows, and each row multiplies its own cells, with the query heads as the MMA's
// columns. The scores are int8 products, exact over each group of 64: the cache's codes by the queries rounded to int8
// (code = rint(q / s), s = amax / 127 over the head's 64 values of the group); the values are expanded to fp16 (fp32
// accumulation). A call of few rows splits each walk into parts whose softmax states are merged. The rows leave through
// the sigmoid output gate as int8 rows, the form i8_gemm.hpp's products read. A row's softmax runs over the union's
// stages, so its bits depend on its neighbours' selections and differ from qsa_dec_attn's by the rounding above.
#pragma once

#include "granite/models/qwen4exp/kernels/qsa.hpp"
#include "granite/models/qwen4exp/kernels/qsa_dec_attn.hpp"

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

/// Scratch floats qsa_prompt_attn takes for n_q rows of `cap` selected cells.
uint64_t qsa_prompt_attn_scratch_floats(int64_t n_q, int64_t cap, const QsaShapes& s);

/// The gated attention of n_q prompt rows as int8 rows, codes [n_q][n_head * head_dim] (4-byte aligned) and a scale a row:
/// q [n_q][n_head][head_dim], the gate's raw values the second half of each head of q_full [n_q][n_head][2 head_dim],
/// each row's cells ids [n_q][cap] ascending (steps' widths). full_rows: the rows of the whole call when n_q is a batch
/// of it (0: n_q), so that a batch splits its walks as the whole would. On `stream`, no synchronization. Exits on an
/// unsupported geometry.
void qsa_prompt_attn(const float* q, const float* q_full, const QsaAttnPools& pools, const int32_t* ids,
                     const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, int8_t* codes, float* scales,
                     int64_t n_q, void* stream, int64_t full_rows = 0);

}  // namespace granite::models::qwen4exp::kernels
