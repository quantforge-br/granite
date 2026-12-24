// include/granite/models/qwen4exp/kernels/gsq_prompt.hpp - the routed experts of a prompt chunk: the plan that groups the
// chunk's (row, slot) pairs by expert, the q8_1 activation blocks and the products of the pack's six weight formats
// against them on the int8 tensor cores.
//
// A product's value is llama.cpp's MMQ value for the same weights and activations, bit for bit: the weight decode,
// the activation rounding and the order of the sums are that kernel's (see gsq_prompt.cuh).
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::models::qwen4exp::kernels::gsq_prompt {

/// Whether `type` (a ggml type id) is one of the pack's six expert formats.
bool supported(int type);

/// Loads the kernels on the current device and raises their shared memory limits; false when the device refuses.
bool warm();

/// Bytes of `sort`'s scratch for `pairs` pairs over `n_expert` experts.
size_t sort_scratch(int pairs, int n_expert);
/// Stable counting sort of a chunk's rows x k (row, slot) pairs by expert (`ids[rows * k]`): bounds[n_expert + 1] are
/// each expert's first entry, and entry i came from pair dst[i] of row tok[i] and expert exp[i].
void sort(const int32_t* ids, int rows, int k, int n_expert, void* scratch, int32_t* bounds, int32_t* tok, int32_t* dst,
          int32_t* exp, void* stream);

/// Bytes of the activation blocks of `rows` rows of `cols` values, with the slack a product reads past them.
size_t q8_bytes(int64_t rows, int64_t cols);
/// Rounds `rows` rows of `cols` values (contiguous, FP32 or FP16) into activation blocks: one scale per 32 values.
void quantize(const float* x, void* xq, int64_t cols, int64_t rows, void* stream);
void quantize(const uint16_t* x, void* xq, int64_t cols, int64_t rows, void* stream);
/// Row r of `dst` takes the blocks of row ids[r] of `src` (`src_rows` rows of `cols` values).
void gather(const void* src, int64_t src_rows, const int32_t* ids, void* dst, int64_t rows, int64_t cols, void* stream);

/// Entries of a product's tile map for `total_rows` entries over `n_expert` experts.
size_t map_entries(int64_t total_rows, int n_expert);

struct Product {
    const void* w = nullptr;          // expert e's matrix starts at w + e * expert_bytes: w_rows rows of w_cols values
    int type = 0;                     // its format
    int64_t w_rows = 0, w_cols = 0;   // w_rows a multiple of 128, w_cols of 256
    size_t expert_bytes = 0;
    int n_expert = 0;
    const void* xq = nullptr;         // the sorted entries' activation blocks (total_rows rows of w_cols values)
    const int32_t* bounds = nullptr;  // [n_expert + 1]
    const int32_t* ids = nullptr;     // entry i's output column
    int64_t total_rows = 0;
    int32_t* map = nullptr;           // scratch: map_entries(total_rows, n_expert)
    float* dst = nullptr;             // column ids[i] takes entry i's w_rows values
    int64_t ld_dst = 0;
};
void product(const Product& p, void* stream);

/// h[r][k] = silu(gu[r][k]) * gu[r][n_ff + k] over `rows` rows.
void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, void* stream);

/// dst[i] = i.
void iota(int32_t* dst, int64_t n, void* stream);

}  // namespace granite::models::qwen4exp::kernels::gsq_prompt
