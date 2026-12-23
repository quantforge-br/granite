// include/granite/kernels/iq_kernels.hpp - GGUF experts on the GPU in their native blocks, and the rows of a GGUF token
// embedding.
//
// The block layouts, codebook grids and dot products are llama.cpp's (ggml-common.h, ggml-cuda/vecdotq.cuh,
// ggml-cuda/dequantize.cuh; MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d, see THIRD_PARTY_LICENSES),
// so a weight means exactly what it means in llama.cpp.  Activations are q8_1 (32 values, fp16 scale and fp16 sum), the
// llama.cpp CUDA contract (native_mmvq.hpp quantizes them).
#pragma once

#include "granite/kernels/native_expert_layout.hpp"

#include <cstddef>
#include <cstdint>

namespace granite::kernels {

/// Rows `tokens[0..n_tok)` (device ids) of a GGUF embedding table (`row_bytes` per row; the table may be mapped
/// host memory) dequantized to fp32, `n_embd` per row (a multiple of 256).  `hot` (optional): a device copy of the
/// table's first `n_hot` rows, read instead of the table for those ids (the same bytes).
void iq_embed_rows(int ggml_type, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok,
                   int64_t n_embd, float* out, void* stream, const void* hot = nullptr, int64_t n_hot = 0);

/// Whether `native_expert_grouped` has kernels for this gate/up and down type pair at these dimensions (checked for
/// every layer at startup, before anything is allocated).  A layer whose up type differs (`up_type`, -1: the same) is
/// covered only for the mixes the kernels are built for.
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

}  // namespace granite::kernels
