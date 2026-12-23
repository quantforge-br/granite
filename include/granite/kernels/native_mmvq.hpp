#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::kernels {
// GGUF Q8_0 rows times CUDA Q8_1 activations, and the Q8_1 quantizers, pinned to llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d.
// All pointers are device pointers, at least 4-byte aligned, with no overlap.
// All calls enqueue on the explicit non-null CUDA stream; no allocation or wait.
// The translation unit must use --use_fast_math, as the pinned CUDA oracle does.
//
// Shapes use GGUF order: n_in is the contiguous reduction dimension, a positive multiple of 32, n_out is the weight
// row count, and ncols is the activation column/token count, 1..8 (1..320 for the q8_1 quantizers and
// native_q8_1_bytes). Columns are contiguous: activation column j is x + j * n_in (its Q8_1 blocks at j * n_in / 32)
// and output column j is y + j * n_out, bitwise equal to a one-column call on it.
// Weights are unmodified row-major Q8_0 blocks of 34 bytes per 32 elements. Q8_1 scratch has 36 bytes per 32
// elements, with no extra row padding here.
// Input floats must be finite, and their block scales/sums representable in FP16.
std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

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

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

} // namespace granite::kernels
