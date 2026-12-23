// include/granite/kernels/iq_kernels.hpp - the i-quant formats (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
// IQ4_NL) and Q2_0 on the GPU for the IQ2_XS / IQ3_XXS model files, and Q4_K / Q5_K / Q5_1 / Q8_0 for Unsloth's
// UD-Q4_K_XL (gate/up Q4_K or Q5_K, down Q5_1 or Q8_0, a Q8_0 embedding).
//
// The block layouts, codebook grids and dot products are llama.cpp's (ggml-common.h, ggml-cuda/vecdotq.cuh,
// ggml-cuda/dequantize.cuh; MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d, see THIRD_PARTY_LICENSES), so a weight means exactly what it
// means in llama.cpp.  Activations are q8_1 (32 values, fp16 scale and fp16 sum), the llama.cpp CUDA contract.
#pragma once

#include "granite/kernels/native_expert_layout.hpp"

#include <cstddef>
#include <cstdint>

namespace granite::kernels {

/// ggml type ids handled here.
bool iq_supported(int ggml_type) noexcept;
/// The token-embedding types iq_embed_rows and iq_dequant_f32 read: the i-quants above and BF16 (30).
bool embed_type_supported(int ggml_type) noexcept;

/// q8_1 blocks for `n_rows` rows of `n_cols` floats (n_cols a multiple of 32): y is n_rows * n_cols/32 blocks.
void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream);
/// quantize_q8_1_rows that also copies `n_words` 32-bit words from `src` to `dst` in the same launch.  Every pointer
/// may be mapped host memory: the card's SMs read it, so a copy queued on the card's copy engines does not delay it.
void quantize_q8_1_rows_copy(const float* x, int64_t n_rows, int64_t n_cols, void* y, const void* src, void* dst,
                             int n_words, void* stream);

/// y[c][r] = W[r] . x[c] for `ncols` columns of q8_1 activations (x stride n_in/32 blocks per column).
void iq_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

/// Dequantize `n` contiguous values (n a multiple of 256) to fp16 / fp32.  `scale` (device, NVFP4 only): the
/// matrix's FP32 scale, applied in fp32 before the fp16 rounding.
void iq_dequant_f16(int ggml_type, const void* src, int64_t n, uint16_t* dst, void* stream,
                    const float* scale = nullptr);
void iq_dequant_f32(int ggml_type, const void* src, int64_t n, float* dst, void* stream);
/// Rows `tokens[0..n_tok)` (device ids) of a GGUF embedding table (`row_bytes` per row; the table may be mapped
/// host memory) dequantized to fp32, `n_embd` per row (a multiple of 256).  `hot` (optional): a device copy of the
/// table's first `n_hot` rows, read instead of the table for those ids (the same bytes).
void iq_embed_rows(int ggml_type, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok,
                   int64_t n_embd, float* out, void* stream, const void* hot = nullptr, int64_t n_hot = 0);
/// One expert's gate and up matrices (n_ff rows of n_embd each) into the interleaved fp16 layout the prompt path
/// uses: row 2r = gate row r, row 2r+1 = up row r.  `scale` (device, NVFP4 only): {s_gate, s_up}, as iq_dequant_f16.
/// `up_type`: the up rows' type (-1: ggml_type).
void iq_dequant_gu_f16(int ggml_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst,
                       void* stream, const float* scale = nullptr, int up_type = -1);

/// Whether `native_expert_grouped` has kernels for this gate/up and down type pair at these dimensions, and the
/// prompt path's dequantizer takes both (checked for every layer at startup, before anything is allocated).  A layer
/// whose up type differs (`up_type`, -1: the same) is covered only for the mixes the kernels are built for.
bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type = -1) noexcept;

/// Bytes of scratch `native_expert_grouped` needs for `cap_entries` entries.
size_t native_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff);

/// Grouped experts in the native format: group g's blob at device address grp_ptr[g]; its entries
/// [grp_start[g], grp_start[g+1]) read token ent_tok[e]'s q8_1 activation (n_embd/32 blocks per token in x_q8_1)
/// and write row ent_dst[e] of `out` (n_embd floats).  Counts are read on the device.
/// `grid_groups` (1 .. cap_groups; 0 = cap_groups) groups run side by side, a block row each striding over the rest:
/// a call that usually has few groups or none (the verify window's PCIe share) launches less for the ones it does
/// not have.  The results do not depend on it.
void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups = 0);
/// native_expert_grouped with the SwiGLU limited: gate capped above at `swiglu_limit`, up clamped to
/// [-swiglu_limit, swiglu_limit] before the product.  Everything else is the same launches.
void native_expert_grouped_clamped(const NativeExpertLayout& L, float swiglu_limit, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                   const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                                   void* scratch, float* out, void* stream, int64_t grid_groups = 0);
/// A dense gated MLP with the limited SwiGLU (a shared expert): `blob` (device) is [gate rows | up rows | down rows] as a
/// native expert's, `n_tok` (<= cap_tok) q8_1 rows go through it, row t of `out` (n_embd floats) is token t's output.
/// `scratch`: gated_mlp_scratch_bytes(cap_tok, n_ff), caller-owned (nothing is allocated, so it can be captured).
size_t gated_mlp_scratch_bytes(int64_t cap_tok, int64_t n_ff);
void gated_mlp_clamped(const NativeExpertLayout& L, float swiglu_limit, const void* blob, int n_tok, int64_t cap_tok,
                       const void* x_q8_1, void* scratch, float* out, void* stream);
/// [up | down] MXFP4 or IQ3_XXS, capped squared ReLU. Scratch holds entries * n_ff floats and q8_1 values.
void native_gateless(const NativeExpertLayout& layout, const unsigned long long* ptr, const int32_t* start,
                     const int32_t* ng, const int32_t* dst, const int32_t* tok, int groups, int entries,
                     const void* xq, float* hidden, void* hq, float* out, float cap, void* stream);
}  // namespace granite::kernels
