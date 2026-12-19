#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::kernels {
/// y[i] = x[i] rounded to BF16 (nearest even), n values: the activations native_mxfp8_mmvq reads.
void native_bf16_rows(const float* x, uint16_t* y, int64_t n, void* stream);
/// y[c][r] = W[r] . x[c] for `cols` columns of BF16 activations (x is [cols][k]) against `n` MXFP8 rows of `k` values
/// (k a multiple of 128, n of 16), on tensor cores with exact weights and fp32 accumulation; column c's outputs start
/// at y + c * ld (ld 0: n). A column's bits do not depend on the other columns or on how many there are, nor a row's
/// on the rows beside it.
void native_mxfp8_mmvq(const void* w, const uint16_t* x, float* y, int k, int n, int cols, void* stream, int64_t ld = 0);
/// The same product, bit rules included, against `n` MXFP6 rows of `k` values: a row's block of 128 values is 4 UE8M0
/// scales, then a 24-byte group of 32 E2M3 codes for each. A group is four little-endian 32-bit words, then four
/// 16-bit ones; word t and half t together hold, from the low bits, the six-bit codes of the group's values 4 t to
/// 4 t + 3 and 16 + 4 t to 19 + 4 t. The outputs have the bits of native_mxfp8_mmvq over the same values.
constexpr int kNativeMxfp6 = 1002;   ///< the layout as a pack's tensor type
void native_mxfp6_mmvq(const void* w, const uint16_t* x, float* y, int k, int n, int cols, void* stream, int64_t ld = 0);
/// The same product, bit rules included, against `n` BF16 rows of `k` values (k a multiple of 32, n of 16).
void native_bf16_mmv(const uint16_t* w, const uint16_t* x, float* y, int k, int n, int cols, void* stream, int64_t ld = 0);

// Native GGUF Q2_0, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL
// and IQ4_XS / CUDA Q8_1 adapters, pinned to llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, generic MMVQ.
// All pointers are device pointers, at least 4-byte aligned, with no overlap.
// All calls enqueue on the explicit non-null CUDA stream; no allocation or wait.
// The translation unit must use --use_fast_math, as the pinned CUDA oracle does.
//
// Shapes use GGUF order: n_in is the contiguous reduction dimension, n_out is
// the weight row count, and ncols is the activation column/token count, 1..8
// (1..320 for the q8_1 quantizers, native_q8_1_bytes and kNativeI8Row). Columns are contiguous: activation column j is x + j * n_in
// (its Q8_1 blocks at j * n_in / 32) and output column j is y + j * n_out. See
// native_mmvq_set_multi_exact for how ncols > 1 relates to ncols == 1.
// n_in must be a positive multiple of 32 for quantization/Q4_0/Q5_0/Q8_0/IQ4_NL,
// 64 for Q2_0, or 256 for the other formats. n_out must be positive. Weights remain
// unmodified row-major GGUF blocks: Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and
// IQ4_XS=136 bytes per 256 elements; Q2_0 is 18 bytes per 64 elements.
// Q4_0/IQ4_NL=18, Q5_0=22, Q8_0=34 bytes per 32 elements.
// Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here.
// Input floats must be finite, and their block scales/sums representable in FP16.
std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

// Layout for ncols > 1. false: llama.cpp's generic multi-column table (upstream), equal to ncols == 1 to
// float rounding, speed not yet measured. true (default): the ncols == 1 layout, every column bitwise equal to a
// single-column call. Set before
// graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_multi_exact(bool exact);
bool native_mmvq_multi_exact();

// MMVQ_MMA=1 (read at startup; the setter overrides it, for tests): ncols > 1 IQ4_XS calls in exact mode
// run on int8 tensor cores where the device has them (int8 MMA), every column still bitwise equal to a
// single-column call. Set before graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_mma(bool on);
bool native_mmvq_mma();
// Whether the current device runs the tensor-core kernel.
bool native_mmvq_mma_available();
// Tensor-core launches so far in this process (tests: proof that the path ran).
long native_mmvq_mma_launches();

// One quantization may serve multiple weight matrices sharing the same input.
// Q8_1 stores FP16 scale and FP16 warp sum of the ORIGINAL float inputs; it does
// not reconstruct that sum from the quantized integers.
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols,
                          void* stream);

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream);

// Up to kQ80Segments row ranges of one Q8_0 matrix in one launch, each with its own input and output: segment i is rows
// [row0[i], row0[i] + n_out[i]) of `weights` times x[i] (ncols columns), column j written to y[i] + j * ld[i] (ld 0:
// n_out[i]) as native_q8_0_mmvq(that range, x[i], ..., n_in, n_out[i], ncols) writes it, the same bits. Shapes whose own
// calls would take different kernels run as those calls, which only segments of stride n_out (or one column) and no y2
// allow. y2[i] set: the segment's output also there, the same layout (another card's memory: the stores go 16 rows at a
// time, the tensor-core layout at any column count, which gives the same bits).
constexpr int kQ80Segments = 8;
struct Q80Segments {
    int n = 0;
    int row0[kQ80Segments] = {};
    int n_out[kQ80Segments] = {};
    int ld[kQ80Segments] = {};
    const void* x[kQ80Segments] = {};
    float* y[kQ80Segments] = {};
    float* y2[kQ80Segments] = {};
};
void native_q8_0_mmvq_segments(const void* weights, const Q80Segments& seg, int n_in, int ncols, void* stream);

// The int8-row form (kNativeI8Row as a native type): int8 codes [n_out][n_in], then one FP32 scale per row. Each output
// is the four chains of block dots (blocks kb = c, c + 4, .. for chain c, every block's integer dot times its q8_1
// scale, accumulated in order) summed as (c0 + c1) + (c2 + c3), then times the row's scale: bitwise the same at every
// column count, and segments the same as their own calls. n_in a multiple of 256, 1 to 320 columns; past 3 columns
// the rows and the q8_1 columns 16-byte aligned.
constexpr int kNativeI8Row = 1001;
void native_i8row_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
/// native_swiglu_quantize_q8_1 of gate/up and then native_i8row_mmvq of it in one launch (each block quantizes the
/// input into its shared memory): the same bits as the two.  1 to 3 columns, n_in a multiple of 512 up to 8192.
bool native_i8row_swiglu_down_supported(int n_in, int ncols, const void* weights);
void native_i8row_swiglu_down(const float* gate, const float* up, const void* weights, float* y, int n_in, int n_out,
                              int ncols, void* stream);
/// Up to 3 int8-row matrices of one input (each its own allocation, 16-byte aligned) in one launch where the columns are
/// at most 3 and n_in a multiple of 512, else a native_i8row_mmvq each: the same bits as native_i8row_mmvq either way.
struct I8RowMat {
    const void* w;
    float* y;
    int n_out;
};
void native_i8row_mmvq_multi(const I8RowMat* mats, int n, const void* x_q8_1, int n_in, int ncols, void* stream);
/// Up to 3 row ranges of one int8-row matrix of `total_rows` rows (its scales after all of them), each with its own
/// input and output (ld 0 or n_out, no y2): the same bits as each range's own native_i8row_mmvq.
void native_i8row_mmvq_segments(const void* weights, int total_rows, const Q80Segments& seg, int n_in, int ncols,
                                void* stream);

// native_q8_0_mmvq at one column with the weights read cache-streaming (first in line for L2 eviction): for a
// matrix read once per use, so it does not push out what the kernels around it read again. The same bits.
void native_q8_0_mmvq_stream(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, void* stream);

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

// Convenience composition: caller owns scratch sized by native_q8_1_bytes.
void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);
/// One column of native_q6_k_mmvq over selected rows: y[r] is weight row rows[r] (>= 0) times x, the same bits as that
/// row's output of native_q6_k_mmvq.
void native_q6_k_mmvq_rows(const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in, int n_out,
                           void* stream);

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

// Storage/dispatch helpers take stable GGML type IDs, avoiding a ggml runtime
// dependency in the engine: Q4_0=2, Q5_0=6, Q8_0=8, Q3_K=11, Q4_K=12, Q5_K=13,
// Q6_K=14, IQ4_NL=20, IQ4_XS=23, Q2_0=42, and kNativeI8Row. Unsupported IDs throw in the byte-count
// and launch helpers; only the
// capability query returns false.
bool native_mmvq_supported(int ggml_type) noexcept;
std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out);
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream);

} // namespace granite::kernels
