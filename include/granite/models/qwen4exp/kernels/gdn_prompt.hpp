// include/granite/models/qwen4exp/kernels/gdn_prompt.hpp - the gated delta-net (GDN) layer of a prompt chunk, between its projections.
//
//   gdn_gates            the alpha/beta gates of the chunk's rows from their projections
//   gdn_recurrence_bf16  the conv, the q/k L2 norm, the delta rule and the gated RMS norm into an i8_gemm plane
//
// T tokens at a time, row-major with the token as the slow index.  Geometry: state size 128, conv kernel 4, and key and
// value heads (16, 32) (one card) or (8, 16) (a tensor-parallel card's half); value head h reads key head h % h_k.  The
// state is the decode window's (gdn_window.hpp), read and written in place: [S rows][h_v][S cols] fp32, then the conv
// history [C][3], so a chunk continues from what the previous chunk or decode window left and leaves the state the next
// one reads.  The math is the decode window's (conv + SiLU over [history | rows], q/k scaled by rsqrt(sum of squares +
// eps), g = exp(alpha), o = S^T q / sqrt(S), y = rms_norm(o) * gamma * sigmoid(z)); the recurrence runs in 16-token
// chunks on the tensor cores (q/k, the state's products and the chunk's deltas in BF16, the state kept in FP32), so its
// values are close to the window's, not its bits.  A token's outputs do not depend on the rows after it in the call;
// they depend on where the call's 16-token chunks start.
#pragma once

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

struct GdnPromptArgs {
    float* state = nullptr;          // [S rows][h_v][S cols] fp32, then the conv history [C][3]: read and written
    const uint16_t* qkv = nullptr;   // bf16 raw projections [T][C], C = (2 h_k + h_v) * S
    const float* conv_w = nullptr;   // [C][4]
    const float* gate = nullptr;     // [T][h_v] alpha (log decay), gdn_gates
    const float* beta = nullptr;     // [T][h_v]
    const uint16_t* z = nullptr;     // bf16 [T][h_v * S]
    const float* gamma = nullptr;    // [S]
    void* work = nullptr;            // gdn_work_bytes(T, h_k, h_v) bytes of scratch, 256-byte aligned
    int8_t* yq = nullptr;            // the norm's rows as an i8_gemm plane's codes [T][h_v * S] ...
    float* yq_scale = nullptr;       // ... and scales [T] (i8::quantize of the yn rows, bitwise)
    float* yn = nullptr;             // optional fp32 rows of the norm [T][h_v * S]
    int h_k = 0, h_v = 0;
    float eps = 0.0f;                // the q/k L2 norm's and the RMS norm's
};

/// Whether these kernels take a model's GDN geometry.
bool gdn_prompt_supported(int state, int k_heads, int v_heads, int conv_taps);
/// gate[t][h] = softplus(ab[t][h] + dt[h]) * ssm_a[h];  beta[t][h] = sigmoid(ab[t][v_heads + h])  (ab: [T][2 v_heads])
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, int v_heads,
               void* stream);
/// The bytes of scratch gdn_recurrence_bf16 needs for T tokens.
uint64_t gdn_work_bytes(int64_t T, int k_heads, int v_heads);
/// The GDN over the chunk's T rows: writes the state and conv history after them, a.yq and a.yq_scale (and a.yn when
/// set).  qkv, gate, beta and z are read, not written.
void gdn_recurrence_bf16(const GdnPromptArgs& a, int64_t T, void* stream);
/// Loads these kernels and raises their shared-memory limit on the current device now (their first launch otherwise
/// does it, inside the first prompt).
void gdn_prompt_warm();

}  // namespace granite::models::qwen4exp::kernels
