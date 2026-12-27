// include/granite/models/qwen4exp/kernels/f16_gemm.hpp - the prompt path's products against BF16 matrices (the router and
// the shared expert's gate, the GDN's alpha and beta, the indexer's projections, the n-gram embedding's) on the FP16
// tensor cores.
//
//   y[t][j] = sum_k x[t][k] w[j][k]      x FP16 [T][K], w an F16Matrix [n][K], y FP32 [T][n]
//
// FP16's 11 bits hold a BF16 value whole once its row's exponents are brought into FP16's range, so f16_matrix takes a
// power of two out of every row and the product multiplies the matrix's own values: for an FP16 x only the FP32 sums
// round. FP32 rows go through f16_rows first, which keeps 11 bits of each value.
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::models::qwen4exp::kernels {

/// A matrix as the products read it: FP16 rows, and the power of two each row's sums are multiplied by.
struct F16Matrix {
    const uint16_t* w = nullptr;     ///< [n][K]
    const float* scale = nullptr;    ///< [n]
    int64_t n = 0;
};
/// Bytes an F16Matrix of n rows of K values takes.
size_t f16_matrix_bytes(int64_t n, int64_t K);
/// The rows of BF16 [n0][K] w0, then those of BF16 [n1][K] w1 (n1 may be 0), as one matrix at `at` (16-byte aligned,
/// f16_matrix_bytes(n0 + n1, K) bytes). A value under 2^-31 of its row's largest rounds.
F16Matrix f16_matrix(const uint16_t* w0, int64_t n0, const uint16_t* w1, int64_t n1, int64_t K, void* at, void* stream);

/// FP32 rows [T][K] as FP16 rows y and a power of two a row, scale[T].
void f16_rows(const float* x, int64_t K, int64_t T, uint16_t* y, float* scale, void* stream);

/// Where a matrix's columns land: its first n rows' outputs at y, rows ldy floats apart.
struct F16Out {
    float* y = nullptr;
    int64_t ldy = 0, n = 0;
};
/// One launch: m's first a.n rows into a, the rest (b.n of them, may be 0) into b. x_scale (f16_rows' scales) may be null.
/// K a multiple of 64, x and m.w 16-byte aligned; any T >= 1. A row's outputs do not depend on T or on the row's place.
/// Throws std::invalid_argument on bad arguments.
void f16_gemm(const uint16_t* x, const float* x_scale, const F16Matrix& m, int64_t K, const F16Out& a, const F16Out& b,
              int64_t T, void* stream);

}  // namespace granite::models::qwen4exp::kernels
