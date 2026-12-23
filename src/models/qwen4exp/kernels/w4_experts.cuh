// src/models/qwen4exp/kernels/w4_experts.cuh - what the int4 experts' kernels share (w4_experts.hpp): the tiles, the
// activation rows and the product of a step.
//
// A tile is 16 rows by 64 columns in 576 bytes. Lane 4 g + t holds, of rows g and g + 8, columns 8 t .. 8 t + 7 of both
// steps of 32 columns: 16 bytes of codes, words {g step 0, g + 8 step 0, g step 1, g + 8 step 1}. Byte j of a word has
// column 8 t + j in its high nibble and column 8 t + 4 + j in its low one, as two's complement, so a mask makes four
// int8 operands that are 16 times the codes. The rows' fp16 scales follow, {g, g + 8} for step 0 and for step 1.
//
// A product adds onto 1.5 2^23 instead of zero. Its sum c, below 2^22 in size, then has the bits of the float
// 1.5 2^23 + c, and one fused multiply-add takes that to c times the activation's scale, rounded once: no conversion.
#pragma once

#include "granite/kernels/q8_1_finite.hpp"
#include "granite/models/qwen4exp/kernels/w4_experts.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace granite::models::qwen4exp::kernels::w4 {

using granite::kernels::q8_1_finite;
using granite::kernels::q8_1_quant;

constexpr int kEmbd = 2048;
constexpr int kTileRows = 16, kUnitCols = 64;
constexpr size_t kUnitBytes = 576;
constexpr size_t kGuTile = kEmbd / kUnitCols * kUnitBytes;   // 16 gate or up rows
constexpr int kEntryTile = 8;                                // entries a product takes
constexpr float kCodeScale = 1.0f / 16.0f;                   // the operands are 16 times the codes
constexpr int kBiasBits = 0x4b400000;                        // 1.5 2^23
constexpr float kBias = 12582912.0f;

void check(const char* what);

/// 256 activations: the codes, then a scale per 32.
struct Rec {
    int8_t q[256];
    uint16_t d[8];
};
static_assert(sizeof(Rec) == 272 && sizeof(Rec) % 16 == 0);

// Weights are read past L1: a block is their only reader on its processor.
__device__ __forceinline__ uint4 weights4(const uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 weights2(const uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ float2 halves(uint32_t v) {
    const half2 h = *reinterpret_cast<const half2*>(&v);
    return make_float2(__low2float(h), __high2float(h));
}

/// A lane's share of a tile.
struct Unit {
    uint4 q;
    uint2 d;
    __device__ __forceinline__ void load(const uint8_t* tile, int lane) {
        q = weights4(tile + lane * 16);
        d = weights2(tile + 512 + (lane >> 2) * 8);
    }
    /// Step S's operands (rows g, g + 8, g, g + 8; columns 8 t + 0 .. 3 twice, then + 4 .. 7) and scales (g, g + 8).
    template <int S>
    __device__ __forceinline__ float2 step(uint32_t (&a)[4]) const {
        constexpr uint32_t kHigh = 0xf0f0f0f0u;
        const uint32_t w0 = S ? q.z : q.x, w1 = S ? q.w : q.y;
        a[0] = w0 & kHigh;
        a[1] = w1 & kHigh;
        a[2] = (w0 << 4) & kHigh;
        a[3] = (w1 << 4) & kHigh;
        return halves(S ? d.y : d.x);
    }
};

/// c = bias + a b on the int8 tensor cores: c[0], c[1] row g by entries 2 t and 2 t + 1, c[2], c[3] row g + 8. b0 and b1
/// are entry g's columns 8 t .. + 3 and + 4 .. + 7.
__device__ __forceinline__ void product(int (&c)[4], const uint32_t (&a)[4], uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(kBiasBits), "r"(kBiasBits),
          "r"(kBiasBits), "r"(kBiasBits));
}

/// f += c d_x d_w, c d_x rounded and then the sum. `dx` holds the scales of entries 2 t and 2 t + 1.
__device__ __forceinline__ void add(float (&f)[4], const int (&c)[4], uint32_t dx, float2 dw) {
    const float2 d = halves(dx);
    const float m0 = __fmul_rn(d.x, -kBias), m1 = __fmul_rn(d.y, -kBias);   // exact: an fp16 times 3 2^22
    f[0] = __fmaf_rn(__fmaf_rn(__int_as_float(c[0]), d.x, m0), dw.x, f[0]);
    f[1] = __fmaf_rn(__fmaf_rn(__int_as_float(c[1]), d.y, m1), dw.x, f[1]);
    f[2] = __fmaf_rn(__fmaf_rn(__int_as_float(c[2]), d.x, m0), dw.y, f[2]);
    f[3] = __fmaf_rn(__fmaf_rn(__int_as_float(c[3]), d.y, m1), dw.y, f[3]);
}

__device__ __forceinline__ float silu_mul(float g, float u) { return __fmul_rn(g / (1.0f + __expf(-g)), u); }

/// The scale of 32 activations of at most `amax`, and its inverse.
struct Scale {
    float d, inv;
    __device__ __forceinline__ explicit Scale(float amax)
        : d(q8_1_finite(amax / 127.0f)), inv(amax == 0.0f ? 0.0f : 1.0f / d) {}
    __device__ __forceinline__ int code(float x) const {
        int q;
        asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q) : "f"(x * inv));
        return q;
    }
    __device__ __forceinline__ uint16_t bits() const { return __half_as_ushort(__float2half_rn(d)); }
};

}  // namespace granite::models::qwen4exp::kernels::w4
