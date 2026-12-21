// include/granite/models/qwen4exp/kernels/dense_i8row.hpp - the dense trunk's projections on int8 rows against q8_1 activations
// (granite::kernels::native_quantize_q8_1's columns). All pointers are device pointers, at least 4-byte aligned; every
// call enqueues on the explicit non-null CUDA stream. The source builds with --use_fast_math, the contract its parity
// was taken under.
#pragma once

#include "granite/kernels/native_mmvq.hpp"

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

// The int8-row form (kI8RowType as a projection's type): int8 codes [n_out][n_in], then one FP32 scale per row. Each
// output is the four chains of block dots (blocks kb = c, c + 4, .. for chain c, every block's integer dot times its q8_1
// scale, accumulated in order) summed as (c0 + c1) + (c2 + c3), then times the row's scale: bitwise the same at every
// column count, and segments the same as their own calls. n_in a multiple of 256, 1 to 320 columns; past 3 columns
// the rows and the q8_1 columns 16-byte aligned.
constexpr int kI8RowType = 1001;
void i8row_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
/// granite::kernels::native_swiglu_quantize_q8_1 of gate/up and then i8row_mmvq of it in one launch (each block
/// quantizes the input into its shared memory): the same bits as the two. 1 to 3 columns, n_in a multiple of 512 up to
/// 8192.
bool i8row_swiglu_down_supported(int n_in, int ncols, const void* weights);
void i8row_swiglu_down(const float* gate, const float* up, const void* weights, float* y, int n_in, int n_out, int ncols,
                       void* stream);
/// Up to 3 int8-row matrices of one input (each its own allocation, 16-byte aligned) in one launch where the columns are
/// at most 3 and n_in a multiple of 512, else an i8row_mmvq each: the same bits as i8row_mmvq either way.
struct I8RowMat {
    const void* w;
    float* y;
    int n_out;
};
void i8row_mmvq_multi(const I8RowMat* mats, int n, const void* x_q8_1, int n_in, int ncols, void* stream);
/// Up to 3 row ranges of one int8-row matrix of `total_rows` rows (its scales after all of them), each with its own
/// input and output (ld 0 or n_out, no y2): the same bits as each range's own i8row_mmvq.
void i8row_mmvq_segments(const void* weights, int total_rows, const granite::kernels::Q80Segments& seg, int n_in,
                         int ncols, void* stream);

}  // namespace granite::models::qwen4exp::kernels
