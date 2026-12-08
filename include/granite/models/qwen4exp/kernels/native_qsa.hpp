// include/granite/models/qwen4exp/kernels/native_qsa.hpp - the QSA layers' weighted RMS norm and sigmoid output gate.
#pragma once

namespace granite::models::qwen4exp::kernels {

// Single-token F32 arithmetic of the ggml kernels native_qsa.cu adapts. No allocation or
// synchronization; both functions require a nonnull caller-owned stream and four-byte alignment, positive dimensions
// with n_cols*n_rows (or head_dim*n_head) <= INT_MAX, and finite inputs.

// Contiguous input/output [n_rows][n_cols], gamma[n_cols] broadcast over rows; each row has its own RMS statistics.
// Exact output==input is supported, otherwise all three spans must be disjoint. Epsilon finite and >= 0.
// 256-thread (n_cols < 1024) or 1024-thread XOR reduction, (scale*x)*gamma.
void native_qsa_rms_norm_weighted(const float* input, const float* gamma, float* output,
                                  int n_cols, int n_rows, float epsilon, void* stream);

// attn/output [n_head][head_dim]; q_full [n_head][2*head_dim], each row [query channels, gate channels].
// Output is attn*sigmoid(gate). Exact output==attn is supported; all other spans must be disjoint.
void native_qsa_gate_apply(const float* attn, const float* q_full, float* output,
                           int n_head, int head_dim, void* stream);

}  // namespace granite::models::qwen4exp::kernels
