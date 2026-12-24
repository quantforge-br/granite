// include/granite/models/qwen4exp/kernels/bf16_gemm.hpp - the prompt path's products against BF16 matrices (the router,
// the shared expert's gate, the GDN's alpha and beta, the indexer's projections, the n-gram embedding's) on the BF16
// tensor cores.
//
//   y[t][j] = sum_k x[t][k] w[j][k]      x FP32 or FP16 [T][K], w BF16 [n][K], y FP32 [T][n]
//
// x splits into two BF16 terms, hi = bf16(x) and lo = bf16(x - hi), each multiplied on the tensor cores with FP32
// accumulation: the products keep 16 of x's bits, which is all of an FP16 x, close to the decode's FP32 dots (not their bits).
#pragma once

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

/// x rows `ldx` floats apart, y rows `ldy` floats apart; K a multiple of 32, x and w 16-byte aligned with ldx a multiple
/// of 4. Any T >= 1 and n >= 1. Throws std::invalid_argument on bad arguments.
void bf16_gemm(const float* x, int64_t ldx, const uint16_t* w, int64_t n, int64_t K, float* y, int64_t ldy, int64_t T,
               void* stream);
/// Two matrices of one FP16 input in one launch: w0's n0 rows into y0, w1's n1 rows into y1; each output the bits of its own
/// bf16_gemm call on the same values.
void bf16_gemm_pair(const uint16_t* x, int64_t ldx, const uint16_t* w0, int64_t n0, float* y0, int64_t ldy0, const uint16_t* w1,
                    int64_t n1, float* y1, int64_t ldy1, int64_t K, int64_t T, void* stream);

}  // namespace granite::models::qwen4exp::kernels
