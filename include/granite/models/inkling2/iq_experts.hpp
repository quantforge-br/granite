// include/granite/models/inkling2/iq_experts.hpp - the routed experts whose weights are GGUF's IQ and low-bit types or NVFP4.
//
// The card holds an expert as [gate rows | up rows | down rows | the scale tail of an NVFP4 one], the bytes of its GGUF
// blocks in tiles of 16 rows (granite/kernels/iq_tile_pack.hpp): a lane reads its share of a tile in whole 16-byte words.
// The same tiles serve a decode window (q8_1 activations, exact integer sums per 32 columns, per 16 for NVFP4, on the int8
// tensor cores) and a prompt's chunk (fp16 activations, fp32 sums on the fp16 tensor cores). Both take the softcapped
// SwiGLU inside the gate and up kernel.
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::models::inkling2 {

struct TiledExperts {
    int gu_type = -1, d_type = -1;
    int n_ff = 0;                      ///< the blobs' width: the experts', or a card's half
    size_t up_off = 0, down_off = 0;   ///< bytes inside a blob
    size_t bytes = 0;                  ///< a blob's: its GGUF blocks'
    float gate_softcap = 0.0f, up_softcap = 0.0f;   ///< h = cg tanh(g / cg) sigmoid(g) cu tanh(u / cu)
};

/// Whether these kernels run a layer of these types at this width: gate and up IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or
/// IQ3_S, down IQ4_NL or Q2_0, or all three NVFP4; n_ff 576 or 1152.
bool tiled_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;
TiledExperts tiled_layout(int gu_type, int d_type, int64_t n_ff, float gate_softcap, float up_softcap);

/// Puts `n` blobs at `experts` + e * stride (16-byte aligned), as GGUF holds them, into tiles, in place.
void tile_experts(const TiledExperts& L, uint8_t* experts, size_t stride, int n, void* stream);

/// Bytes of scratch tiled_experts needs for `pairs` (row, slot) pairs.
size_t tiled_scratch_bytes(int64_t pairs, int64_t n_ff);
/// A decode window's experts, native_expert_grouped's contract: group g's blob at ptr[g] and its entries
/// [start[g], start[g + 1]), entry e reading row tok[e] of `x_q8_1` and writing row dst[e] of `out` (kWidth floats). A
/// group's entries are different rows of the window (`rows` <= kDecodeRows). A row's result does not depend on the others.
void tiled_experts(const TiledExperts& L, const unsigned long long* ptr, const int32_t* start, const int32_t* n_groups,
                   const int32_t* dst, const int32_t* tok, int cap_groups, int rows, const void* x_q8_1, void* scratch,
                   float* out, void* stream);

/// fp32 rows -> fp16, held to its finite range.
void rows_to_f16(const float* x, int64_t n, uint16_t* out, void* stream);
/// A chunk's experts: `pairs` entries sorted by expert, expert e's at [bounds[e], bounds[e + 1]), entry i reading row
/// tok[i] of `x` (fp16 [rows][kWidth]) and writing row dst[i] of `out` (fp32 [pairs][kWidth]). `h`: fp16 [pairs][n_ff].
void tiled_experts_prompt(const TiledExperts& L, const uint8_t* experts, size_t stride, int n_expert, const int32_t* bounds,
                          const int32_t* tok, const int32_t* dst, int pairs, const uint16_t* x, uint16_t* h, float* out,
                          void* stream);

}  // namespace granite::models::inkling2
