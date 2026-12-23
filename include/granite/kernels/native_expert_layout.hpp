// include/granite/kernels/native_expert_layout.hpp - the bytes of a GGUF row and of one native expert blob (host only).
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::kernels {

/// A ggml type's block: the values it holds and its bytes.
struct NativeBlock {
    int type, values, bytes;
};
inline constexpr NativeBlock kNativeBlocks[] = {
    {2, 32, 18},     // Q4_0
    {6, 32, 22},     // Q5_0
    {7, 32, 24},     // Q5_1
    {8, 32, 34},     // Q8_0
    {10, 256, 84},   // Q2_K
    {11, 256, 110},  // Q3_K
    {12, 256, 144},  // Q4_K
    {13, 256, 176},  // Q5_K
    {14, 256, 210},  // Q6_K
    {16, 256, 66},   // IQ2_XXS
    {17, 256, 74},   // IQ2_XS
    {18, 256, 98},   // IQ3_XXS
    {19, 256, 50},   // IQ1_S
    {20, 32, 18},    // IQ4_NL
    {21, 256, 110},  // IQ3_S
    {22, 256, 82},   // IQ2_S
    {23, 256, 136},  // IQ4_XS
    {29, 256, 56},   // IQ1_M
    {30, 1, 2},      // BF16: the token embedding only
    {39, 32, 17},    // MXFP4
    {40, 64, 36},    // NVFP4
    {42, 64, 18},    // Q2_0
};
/// The type's block; {type, 1, 0} for a type the table does not hold.
constexpr NativeBlock native_block(int type) noexcept {
    for (const NativeBlock& b : kNativeBlocks)
        if (b.type == type) return b;
    return {type, 1, 0};
}

/// Bytes of one row of `n` values of `ggml_type` (n a multiple of the type's block); 0 for an unknown type.
size_t iq_row_bytes(int ggml_type, int64_t n) noexcept;

/// NVFP4 experts end in a 16-byte tail {s_gate, s_up, s_down, 0}: the FP32 scale of each matrix, on its output.
inline constexpr size_t kNvfp4Tail = 16;

/// The layout of one native expert blob: [gate rows | up rows | down rows], raw GGUF blocks.  Up rows usually have the
/// gate's type; a layer that mixes two (up_type != gu_type) runs the gate rows on gu_type's code and the up rows on
/// up_type's.
struct NativeExpertLayout {
    int gu_type = -1, d_type = -1;
    int up_type = -1;                   // the up rows' type (gu_type when they agree)
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       // bytes per gate row and per down row
    size_t up_row = 0;                  // bytes per up row
    size_t up_off = 0, down_off = 0;    // byte offsets inside the blob
    size_t bytes = 0;                   // the whole blob (NVFP4: with its scale tail)
    float swiglu_limit = 0.0f;          // > 0: native_expert_grouped limits the SwiGLU (gate capped, up clamped to +-limit)
    /// > 0: the softcapped SwiGLU instead, h = gate_softcap tanh(g / gate_softcap) sigmoid(g) up_softcap tanh(u / up_softcap)
    /// (the sigmoid sees the raw gate; the caps bound its linear factor and up). Both set together.
    float gate_softcap = 0.0f, up_softcap = 0.0f;
};
/// `swiglu_limit` rides in the layout, so every caller of `native_expert_grouped` (the VRAM cache,
/// the peer card, the remote tier) applies it without a signature change.
/// `up_type`: the up rows' type (-1: gu_type).
NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, float swiglu_limit = 0.0f,
                                        int up_type = -1);

}  // namespace granite::kernels
