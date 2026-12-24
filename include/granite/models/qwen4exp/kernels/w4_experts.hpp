// include/granite/models/qwen4exp/kernels/w4_experts.hpp - the routed experts whose weights are int4 in groups of 32.
//
// The pack holds an expert as [gate rows | up rows | down rows] of Q4_0 blocks. `tile` gives each run of 16 rows the
// order in which the tensor cores' lanes read it, in place, and every other call here takes those tiles. A step of 32
// columns is one int8 tensor core product, an exact integer, taken to fp32 with the group's scale and the activation's:
// a decode window and a prompt chunk round x and h to the same codes and add the same terms, a chunk in column order, a
// window in four runs of columns that are added in order. An output depends on its own row and expert only.
#pragma once

#include "granite/models/qwen4exp/kernels/expert_blob.hpp"

#include <cstddef>
#include <cstdint>

namespace granite::models::qwen4exp::kernels::w4 {

/// The most rows a window has.
constexpr int kWindowRows = 8;

/// Whether these kernels run a layer of these ggml types at this n_ff: Q4_0 throughout, 512 or a card's half of it.
bool supported(int gu_type, int d_type, int64_t n_ff) noexcept;
/// The layout for a supported n_ff; `bytes` is 0 for another.
ExpertBlob layout(int64_t n_ff) noexcept;
/// Loads the kernels on the current device and raises their shared memory limits; false when the device refuses.
bool warm();

/// Puts `n` blobs, one after another at `experts` (16-byte aligned), from Q4_0 blocks into tiles, in place.
void tile(const ExpertBlob& L, uint8_t* experts, int n, void* stream);

/// Bytes of `rows` rows of `cols` activations (whole groups of 256): the codes and fp16 scales of 32 values each.
size_t row_bytes(int64_t rows, int64_t cols);

/// The routed experts of a window of `rows` rows: group g's blob is at grp_ptr[g]; its entries
/// [grp_start[g], grp_start[g + 1]), different rows of the window, read row ent_tok[e] of x_q8_1 (64 q8_1 blocks a row)
/// and write row ent_dst[e] of `out` (2048 floats): down(silu(gate x) * (up x)). The counts are read on the device; `cap`
/// is the most groups the call can have. scratch: row_bytes(the most entries, n_ff).
void window(const ExpertBlob& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
            const int32_t* ent_dst, const int32_t* ent_tok, int cap, const void* x_q8_1, void* scratch, float* out,
            void* stream);

/// Rounds `rows` rows of 2048 FP16 values into activation rows (row_bytes).
void quantize(const uint16_t* x, void* xq, int64_t rows, void* stream);
/// Entries of `chunk`'s item map for `pairs` pairs over `n_expert` experts.
size_t map_entries(int64_t pairs, int n_expert);
/// A prompt chunk's experts: `pairs` entries sorted by expert, expert e's at [bounds[e], bounds[e + 1]), entry i reading
/// row tok[i] of `xq` (quantize) and writing row dst[i] of `parts` (fp16 [pairs][2048]). Scratch: h, row_bytes(pairs,
/// n_ff), and map, map_entries(pairs, n_expert).
struct Chunk {
    const uint8_t* experts = nullptr;
    int n_expert = 0, pairs = 0;
    const int32_t *bounds = nullptr, *tok = nullptr, *dst = nullptr;
    const void* xq = nullptr;
    void* h = nullptr;
    int32_t* map = nullptr;
    uint16_t* parts = nullptr;
};
void chunk(const ExpertBlob& L, const Chunk& c, void* stream);
/// out[r] = the sum over r's eight parts times their weights, then sigmoid(gate[r]) * shared[r]: native_moe_combine_multi's
/// arithmetic on fp16 parts, the sum in fp16 (half_bits.cuh). Rows of 2048.
void combine(const uint16_t* parts, const float* weights, const float* shared, const float* gate, uint16_t* out, int rows,
             void* stream);

}  // namespace granite::models::qwen4exp::kernels::w4
