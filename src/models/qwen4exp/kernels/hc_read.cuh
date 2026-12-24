// src/models/qwen4exp/kernels/hc_read.cuh - the arithmetic that the decode read (hc_read.cu) and the prompt read
// (hc_prompt.cu) of the hyper-connection share. No kernel here; gr.cu takes the write's gate from here.
//
// The arithmetic is the E4M3 gated-residual mix's: activations rounded to E4M3 against amax / 448 (xn per 512 values,
// lo per row), exact E4M3 products summed in FP32 per segment, the segments' partials times their scales summed in
// segment order, the BF16 row scales applied to the sums. The products run on f16 tensor cores: an E4M3 byte becomes an
// f16 holding its value times 2^-8 with two bit operations, exact for every finite code, and the 2^16 the product
// carries is folded into the FP32 activation scale.
#pragma once

#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/q8_1_finite.hpp"
#include "granite/models/qwen4exp/kernels/hc_read.hpp"
#include "granite/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace granite::models::qwen4exp::hc {
namespace {

constexpr int kH = kA3b.embd;            // one stream's width
constexpr int kS = kHcStreams;           // streams
constexpr int kD = kH * kS;              // the four streams of a row
constexpr int kLr = kA3b.lr;             // the low rank
constexpr int kThreads = 512;
constexpr int kSeg = 512;                // xn values per E4M3 scale
constexpr int kSegs = kD / kSeg;
constexpr float kProdScale = 65536.f;    // 2^16: the f16 operands carry 2^-8 each
static_assert(kH == 2048 && kS == 4 && kLr == 256, "the read's tiling is built for kA3b");

// ---- math ------------------------------------------------------------------------------------------------------------

/// 1 / (1 + e^-x) with the division's bits, by one Newton step on the reciprocal: 1 + e^-x is never subnormal.
__device__ __forceinline__ float hc_sigmoid(float x) {
    const float d = 1.0f + expf(-x);
    if (d > 1e37f) return 1.0f / d;
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return fmaf(r, fmaf(-r, d, 1.0f), r);
}
__device__ __forceinline__ float hc_silu(float x) { return x / (1.0f + expf(-x)); }
/// The weight of a block output added to a stream: 2 sigmoid(inject / 4), 1 at a zero injection.
__device__ __forceinline__ float hc_gate(float inj) { return 2.f * hc_sigmoid(inj * .25f); }

/// The E4M3 code (bias 7, 448 the largest finite) of a finite v: rounded to nearest, ties to even, clamped to +-448.
__device__ __forceinline__ uint32_t e4m3_code(float v) {
    const uint32_t sign = (__float_as_uint(v) >> 24) & 0x80u;
    const float a = fabsf(v);
    uint32_t code;
    if (a < 0x1p-6f) {
        code = (uint32_t) __float2int_rn(a * 512.f);   // subnormal steps of 2^-9; 8 is the smallest normal
    } else {
        uint32_t b = __float_as_uint(a);
        b += 0x7FFFFu + ((b >> 20) & 1u);              // the mantissa to 3 bits, ties to even
        code = min((b >> 20) - 960u, 0x7Eu);
    }
    return sign | code;
}

/// Bytes 1 and 3 of w (E4M3 codes) as an f16 pair holding their values times 2^-8: the sign stays, exponent and mantissa
/// move down one bit, which puts E4M3 normals and subnormals exactly on f16 values.
__device__ __forceinline__ uint32_t e4m3_odd(uint32_t w) { return (w & 0x80008000u) | ((w >> 1) & 0x3F803F80u); }
/// Bytes 0 and 2 of w, the same way.
__device__ __forceinline__ uint32_t e4m3_even(uint32_t w) { return e4m3_odd(w << 8); }

// D += A * B, m16n8k16, f16 operands, f32 accumulators.
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// A thread's 4 bytes of an A row (or B column) feed logical k {2q, 2q+1} with bytes 0 and 2 and {2q+8, 2q+9} with bytes 1
// and 3; A and B take the same bytes the same way, so every product pairs the right two codes.
__device__ __forceinline__ uint32_t word(const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }

template <int Width = 32>
__device__ __forceinline__ float sum_down(float x) {
#pragma unroll
    for (int o = Width / 2; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffffu, x, o, Width);
    return x;
}
__device__ __forceinline__ float sum_xor(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
// Magnitudes have the order of their bits. As in fmaxf, any number
// beats NaN and an all-NaN warp returns a NaN.
__device__ __forceinline__ float warp_amax(float x) {
    const int bits = __float_as_int(x);
    const int v = bits > 0x7f800000 ? -1 : bits;
    return __int_as_float(__reduce_max_sync(0xffffffffu, v) & 0x7fffffff);
}

// ---- memory and ordering -----------------------------------------------------------------------------------------------

// Weights: read once a read, kept out of L1.
__device__ __forceinline__ uint4 ld_weights(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ void load8(const float* p, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
__device__ __forceinline__ void store8(float* p, const float (&v)[8]) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

// ---- stages ----------------------------------------------------------------------------------------------------------

// The write's edit on one row's b, a half block of 8 warps over its 2048 values, 8 from d a thread: b - scale (b . E) E^T.
// The dots are summed per warp, then over the half's warps in warp order, so both halves and both cards hold the same
// bits. Every thread of the block calls it, `active` or not: it holds a barrier.
__device__ __forceinline__ void edit_write(float (&b)[8], const float* __restrict__ basis, float scale, int d, int half,
                                           int hw, int lane, bool active) {
    static_assert(kEditRank == 2, "the edit takes two dots");
    __shared__ float s_dot[2][8][kEditRank];
    float e[16];
    if (active) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 x = reinterpret_cast<const float4*>(basis + (size_t) d * kEditRank)[j];
            e[4 * j] = x.x; e[4 * j + 1] = x.y; e[4 * j + 2] = x.z; e[4 * j + 3] = x.w;
        }
        float p0 = 0.f, p1 = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            p0 = fmaf(b[k], e[2 * k], p0);
            p1 = fmaf(b[k], e[2 * k + 1], p1);
        }
        p0 = sum_xor(p0);
        p1 = sum_xor(p1);
        if (lane == 0) {
            s_dot[half][hw][0] = p0;
            s_dot[half][hw][1] = p1;
        }
    }
    __syncthreads();
    if (!active) return;
    float p0 = 0.f, p1 = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        p0 += s_dot[half][w][0];
        p1 += s_dot[half][w][1];
    }
    p0 *= scale;
    p1 *= scale;
#pragma unroll
    for (int k = 0; k < 8; ++k) b[k] = fmaf(-p1, e[2 * k + 1], fmaf(-p0, e[2 * k], b[k]));
}

/// xn = bf16(v inverse wn), as floats and as bf16 pairs; returns the warp's largest magnitude.
__device__ __forceinline__ float norm_values(const float (&v)[8], const float (&wn)[8], float inverse, float (&x)[8],
                                             uint32_t (&xb)[4]) {
    float maximum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k += 2) {
        const uint16_t h0 = granite::kernels::bf16_from_f32(v[k] * inverse * wn[k]);
        const uint16_t h1 = granite::kernels::bf16_from_f32(v[k + 1] * inverse * wn[k + 1]);
        xb[k / 2] = (uint32_t) h0 | ((uint32_t) h1 << 16);
        x[k] = granite::kernels::f32_from_bf16(h0);
        x[k + 1] = granite::kernels::f32_from_bf16(h1);
        maximum = fmaxf(maximum, fmaxf(fabsf(x[k]), fabsf(x[k + 1])));
    }
    return warp_amax(maximum);
}
/// A thread's 8 products of an injection dot, in order; w its BF16 weights, two a word.
__device__ __forceinline__ float inject_dot(const uint4& w, const float (&x)[8]) {
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        acc = fmaf(x[2 * p], granite::kernels::f32_from_bf16((uint16_t) (ww[p] & 0xFFFFu)), acc);
        acc = fmaf(x[2 * p + 1], granite::kernels::f32_from_bf16((uint16_t) (ww[p] >> 16)), acc);
    }
    return acc;
}

}  // namespace
}  // namespace granite::models::qwen4exp::hc
