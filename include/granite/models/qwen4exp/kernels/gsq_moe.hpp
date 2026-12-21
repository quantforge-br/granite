// include/granite/models/qwen4exp/kernels/gsq_moe.hpp - the routed experts of a decode window, in the pack's formats.
//
// An expert is a blob [gate rows | up rows | down rows] of raw GGUF blocks: n_ff gate rows and n_ff up rows of 2048
// values in the layer's gate type (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S), then 2048 down rows of n_ff values
// (IQ2_S, IQ3_XXS or IQ3_S). n_ff is 512, or 256 for a card's half of each expert under tensor parallelism. The
// activations are q8_1 blocks (32 values, an fp16 scale and an fp16 sum), so a weight means what it means in llama.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::models::qwen4exp::kernels {

/// The layout of one expert blob.
struct GsqLayout {
    int gu_type = -1, d_type = -1;      ///< ggml type ids of the gate and up rows, and of the down rows
    int64_t n_ff = 0;
    size_t gu_row = 0, d_row = 0;       ///< bytes of a gate or up row, and of a down row
    size_t up_off = 0, down_off = 0;    ///< byte offsets of the up rows and of the down rows
    size_t bytes = 0;                   ///< the whole blob
};

/// Whether gsq_moe has kernels for a layer of these types at this n_ff.
bool gsq_supported(int gu_type, int d_type, int64_t n_ff) noexcept;
/// The layout for a supported layer; `bytes` is 0 for an unsupported one.
GsqLayout gsq_layout(int gu_type, int d_type, int64_t n_ff) noexcept;

/// Bytes of scratch gsq_moe needs for `cap` entries: the gate values, then the up values (cap * n_ff floats each,
/// rounded up to 256 bytes), then h = silu(gate) * up as q8_1 blocks.
size_t gsq_moe_scratch_bytes(int64_t cap, int64_t n_ff);

/// The routed experts of a window: group g's blob is at device address grp_ptr[g]; its entries
/// [grp_start[g], grp_start[g + 1]) read token ent_tok[e]'s q8_1 activation (64 blocks a token in x_q8_1) and write row
/// ent_dst[e] of `out` (2048 floats): down(silu(gate x) * (up x)). The counts are read on the device; `cap` is the most
/// groups and entries a call can have. A group's values do not depend on the other groups or on its place in the plan.
void gsq_moe(const GsqLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
             const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap, const void* x_q8_1, void* scratch, float* out,
             void* stream);

}  // namespace granite::models::qwen4exp::kernels
