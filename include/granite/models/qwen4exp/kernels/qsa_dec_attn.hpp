// include/granite/models/qwen4exp/kernels/qsa_dec_attn.hpp - decode attention over the selected cells of an INT8 KV
// cache, for the rows of a verify window or the draft layer's wide window.
//
// Rows of a verify window run on tensor cores (fp16 operands, fp32 accumulation): a row's selection splits into
// 128-entry spans, each one chunk of the merge, and a block takes the rows of one sequence that select their whole
// prefix together, sharing the staged tiles. A row's result depends only on the row, so it is the same bits at any
// window width and beside any other rows. One row with a capacity of 8192 cells or more (the draft layer) runs a
// wider tile per block instead, with its own arithmetic: only the drafter reads it.
//
// The merge walks only the chunks the row's width reaches and can apply the sigmoid output gate and write the gated
// rows' q8_1 blocks (native_quantize_q8_1's).
#pragma once

#include "granite/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

/// The INT8 KV pools (kv_q8.hpp): codes [page][kv_head][page_size][head_dim], fp16 scales
/// [page][kv_head][page_size][head_dim / 64]. Code bases 16-byte aligned, scale bases 8-byte aligned.
struct QsaAttnPools {
    const int8_t* k_q = nullptr;
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;
    const uint16_t* v_scale = nullptr;
    const int32_t* page_table = nullptr;
};

/// Scratch floats per query for `cap` selected cells: partial accumulators, maxima and sums.
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s);

bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s);

/// q [n_q][n_head][head_dim] (normed and rotated); ids [n_q][cap] (ascending cells); steps [n_q][kStepCount];
/// attn [n_q][n_head][head_dim]; scratch qsa_decode_attn_scratch_floats(cap, s) floats per query.
/// q_full / attn_gated non-null: also attn_gated = attn * sigmoid(gate half of q_full) per head.
/// xq non-null (with the gated rows): the merge also writes the gated rows' q8_1 blocks.
/// merge_after non-null: a cudaEvent_t the merge also waits for (the gate half of q_full written on another stream).
void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                  const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                  const float* q_full = nullptr, float* attn_gated = nullptr, void* xq = nullptr,
                  void* merge_after = nullptr);

}  // namespace granite::models::qwen4exp::kernels
