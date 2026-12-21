// include/granite/models/qwen4exp/kernels/shared_expert.hpp - the shared expert of a decode window:
//
//     h = silu(x @ gate_shexp.T) * (x @ up_shexp.T)      silu on the gate projection
//     h = h @ down_shexp.T
//     g = sigmoid(x @ gate_inp_shexp)                     one scalar per token
//     return h * g[:, None]
//
// The result is added to the routed output, not weighted against it.
#pragma once

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

/// The three projections as native MMVQ weights (granite::kernels::native_mmvq types; kI8RowType of dense_i8row.hpp is
/// the fast path) and the caller's q8_1 scratch for n_tok rows of n_embd (granite::kernels::native_q8_1_bytes). The device storage
/// outlives the graph that uses it.
struct NativeSharedWeights {
    int gate_type = -1, up_type = -1, down_type = -1;
    const void* gate_data = nullptr;
    const void* up_data = nullptr;
    const void* down_data = nullptr;
    void* q8_1 = nullptr;
};

/// The shared expert for `n_tok` rows: `x` (n_tok, n_embd) f32, `gate`/`up` (n_tok, n_ff) scratch, `g` n_tok floats,
/// `out` (n_tok, n_embd). x is quantized to q8_1 once; gate and up run in one launch where both are int8 rows (at most
/// 3 rows), and the SwiGLU feeds the down projection in the same launch where it is int8 rows (at most 3 rows). A row's
/// outputs do not depend on the rows beside it. `gate_inp_bf16` (n_embd bf16) is dotted with x for g; null: `g`
/// already holds those dots (bf16_gemv_fp32_mmvf_pair's, beside the router), ready once `g_ready` (an event, optional)
/// is: the stream waits for it before the gate is applied. n_ff <= n_embd. Explicit stream, no allocation.
void shared_expert_multi(int n_tok, const float* x, const NativeSharedWeights& nw, const uint16_t* gate_inp_bf16,
                         float* gate, float* up, float* g, float* out, int64_t n_embd, int64_t n_ff, void* stream,
                         void* g_ready = nullptr);

/// shared_expert_multi's projections alone, for a caller that has x's q8_1 rows (native_quantize_q8_1's) in `nw.q8_1`
/// and applies the per-token gate itself: `out` = down(swiglu(gate, up)), bitwise shared_expert_multi's before its
/// gate. With `stream2` (and `join`, an event) the up projection of non-int8 weights runs there beside the gate
/// projection; stream2 must already follow everything `nw.q8_1`'s rows wait for.
void shared_expert_multi_rows(int n_tok, const NativeSharedWeights& nw, float* gate, float* up, float* out,
                              int64_t n_embd, int64_t n_ff, void* stream, void* stream2 = nullptr, void* join = nullptr);

}  // namespace granite::models::qwen4exp::kernels
