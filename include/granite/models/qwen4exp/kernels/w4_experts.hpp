// include/granite/models/qwen4exp/kernels/w4_experts.hpp - the routed experts whose weights are int4 in groups of 32.
//
// The pack holds an expert as [gate rows | up rows | down rows] of Q4_0 blocks. `tile` gives each run of 16 rows the
// order in which the tensor cores' lanes read it, in place, and every other call here takes those tiles. A step of 32
// columns is one int8 tensor core product, an exact integer. A decode window takes each to fp32 with the group's scale and
// the activation's, the terms added in four runs of columns in order. A prompt chunk multiplies int8 weights under one
// scale a row, the codes and group scales folded together, by activation rows of one scale: its sums are exact integers
// over all the columns. An output depends on its own row and expert only.
#pragma once

#include "granite/models/qwen4exp/kernels/expert_blob.hpp"
#include "granite/models/qwen4exp/kernels/expert_plan.hpp"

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

/// The routed experts of a window: an entry of the plan, a group's being different rows of the window, reads its row of
/// x_q8_1 (64 q8_1 blocks a row) and writes its row of `out` (2048 floats): down(silu(gate x) * (up x)). The plan is read on
/// the device; `cap` is the entries it is for, whose groups it fills. scratch: row_bytes(the most entries, n_ff).
void window(const ExpertBlob& L, const ExpertPlan& p, int cap, const void* x_q8_1, void* scratch, float* out, void* stream);

/// Rounds `rows` rows of 2048 FP16 values to int8 under one scale a row, as i8::quantize does: the codes and the scales of
/// an i8_gemm plane, and in xq ([rows][2048]) the same codes in the order `chunk` reads.
void quantize(const uint16_t* x, int8_t* xq, int8_t* codes, float* scales, int64_t rows, void* stream);
/// The largest group scale of each row of `n` blobs of tiles, fp16 without sign: [n][gate, up and down rows], tops_count values.
size_t tops_count(const ExpertBlob& L, int n);
void row_tops(const ExpertBlob& L, const uint8_t* experts, int n, uint16_t* tops, void* stream);
/// Entries of `chunk`'s item map for `pairs` pairs over `n_expert` experts.
size_t map_entries(int64_t pairs, int n_expert);
/// The experts' outputs as `combine` reads them: int8 codes, each run of kPartRun columns under one scale, its largest
/// magnitude being 127.
constexpr int kPartRun = 16;
struct Parts {
    int8_t* codes = nullptr;     ///< [pairs][2048]
    uint16_t* tops = nullptr;    ///< [pairs][2048 / kPartRun]: a run's largest magnitude, fp16
};
/// A prompt chunk's experts: `pairs` entries sorted by expert, expert e's at [bounds[e], bounds[e + 1]), entry i reading
/// row tok[i] of `xq` and `xs` (quantize's scales) and writing row dst[i] of `parts`. `tops`: the
/// experts' (row_tops). Scratch: h, fp16 [pairs][n_ff], and map, map_entries(pairs, n_expert).
struct Chunk {
    const uint8_t* experts = nullptr;
    int n_expert = 0, pairs = 0;
    const int32_t *bounds = nullptr, *tok = nullptr, *dst = nullptr;
    const int8_t* xq = nullptr;
    const float* xs = nullptr;
    const uint16_t* tops = nullptr;
    uint16_t* h = nullptr;
    int32_t* map = nullptr;
    Parts parts;
};
void chunk(const ExpertBlob& L, const Chunk& c, void* stream);
/// out[r] = the sum over r's eight parts times their weights, then sigmoid(gate[r]) * shared[r]: native_moe_combine_multi's
/// arithmetic on the parts' values, `shared` and the sum in fp16 (half_bits.cuh). Rows of 2048.
void combine(const Parts& parts, const float* weights, const uint16_t* shared, const float* gate, uint16_t* out, int rows,
             void* stream);

}  // namespace granite::models::qwen4exp::kernels::w4
