// src/models/nemotron_h/kernels/units.cuh - the products' units (tools/convert/units32.py): 32 rows by 32 columns, two
// steps of int8 `mma m16n8k32` for rows 0 .. 15 and 16 .. 31. Lane 4 g + t has the operands of rows g, g + 8, g + 16 and
// g + 24, columns 8 t .. 8 t + 7: eight words o, o[4 h + 2 k + u] of row 16 h + 8 u + g and columns 8 t + 4 k .. + 3.
//
// A 5-bit unit packs the eight words in five: a value lies in its byte's top five bits, so a mask makes operands of eight
// times the values, and the three bits below hold the other three words. Q5_0's values are code - 16 (int8 operands),
// Q5_1's are the codes (uint8 operands).
//
// A product adds onto 1.5 2^23 instead of zero. Its sum c, below 2^22 in size, then has the bits of the float
// 1.5 2^23 + c, and one fused multiply-add takes that to c times the activations' scale, rounded once: no conversion.
//
// Mamba's projections are FP16 operands of `mma m16n8k16` in 11 bits, a sign, three bits of the exponent and seven of the
// mantissa: 1 / kSmallScale of the values, all below 2 in size. Those under 2^-6 are subnormal, which the products take as they are.
#pragma once

#include "granite/models/nemotron_h/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::nemotron_h {

// prompts.cu: more rows than a window's
void experts_up_prompt(const ExpertWeights& w, const ExpertPlan& plan, int T, const Act8& x, const Act8& hidden, void* stream);
void draft_rows_prompt(const uint8_t* w, int rows, int cols, const Act8& x, int T, float* y, int64_t ld, void* stream);
void experts_down_prompt(const ExpertWeights& w, const ExpertPlan& plan, int T, const Act8& hidden, uint16_t* out, void* stream);

namespace {

constexpr int kBiasBits = 0x4b400000;      // 1.5 2^23
constexpr float kBias = 12582912.0f;

inline void check_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("nemotron_h ") + what + ": " + cudaGetErrorString(e));
}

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
__device__ __forceinline__ uint32_t weights1(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float2 halves(uint32_t v) {
    const half2 h = *reinterpret_cast<const half2*>(&v);
    return make_float2(__low2float(h), __high2float(h));
}

/// What a lane reads of a unit.
template <Units U>
struct Unit {
    static constexpr bool five = U != Units::Q8_0, offset = U == Units::Q5_1;
    static constexpr bool is_unsigned = U == Units::Q5_1;       ///< the operands
    static constexpr float scale = five ? 0.125f : 1.0f;        ///< the operands are 1 / scale times the values
    static constexpr int bytes = (int) unit_bytes(U), scales = five ? 640 : 1024;
    uint4 a, b;      // a 5-bit unit has only b.x
    uint2 d, m;      // rows g, g + 8, g + 16, g + 24
    __device__ __forceinline__ void load(const uint8_t* unit, int lane) {
        const int g = lane >> 2;
        a = weights4(unit + 16 * lane);
        if constexpr (five) b.x = weights1(unit + 512 + 4 * lane);
        else b = weights4(unit + 512 + 16 * lane);
        d = weights2(unit + scales + 8 * g);
        if constexpr (offset) m = weights2(unit + scales + 64 + 8 * g);
    }
    __device__ __forceinline__ void operands(uint32_t (&o)[8]) const {
        if constexpr (!five) {
            o[0] = a.x, o[1] = a.y, o[2] = a.z, o[3] = a.w, o[4] = b.x, o[5] = b.y, o[6] = b.z, o[7] = b.w;
        } else {
            constexpr uint32_t kTop = 0xf8f8f8f8u, kHigh = 0xe0e0e0e0u, kMid = 0x18181818u;
            o[0] = a.x & kTop, o[1] = a.y & kTop, o[2] = a.z & kTop, o[3] = a.w & kTop, o[4] = b.x & kTop;
            o[5] = (a.x << 5 & kHigh) | (a.w << 3 & kMid);
            o[6] = (a.y << 5 & kHigh) | (b.x << 3 & kMid);
            o[7] = (a.z << 5 & kHigh) | (a.w << 2 & 0x10101010u) | (b.x << 1 & 0x08080808u);
        }
    }
};

/// c = bias + a b, sixteen rows of 32 bytes against eight columns: c[0], c[1] row g by entries 2 t and 2 t + 1, c[2], c[3] row
/// g + 8. AU, BU: the operand is uint8. `bias` is kBiasBits four times; one that the compiler cannot see through stays in its
/// registers, where a constant is written anew for every product.
template <bool AU, bool BU>
__device__ __forceinline__ void mma8(int (&c)[4], const uint32_t* a, uint2 b, const int4& bias = {kBiasBits, kBiasBits, kBiasBits, kBiasBits}) {
#define GRANITE_NEMOTRON_MMA(A, B)                                                                                          \
    asm("mma.sync.aligned.m16n8k32.row.col.s32." A "." B ".s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"  \
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])                                                                   \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(bias.x), "r"(bias.y), "r"(bias.z), "r"(bias.w))
    if constexpr (AU && BU) GRANITE_NEMOTRON_MMA("u8", "u8");
    else if constexpr (AU) GRANITE_NEMOTRON_MMA("u8", "s8");
    else if constexpr (BU) GRANITE_NEMOTRON_MMA("s8", "u8");
    else GRANITE_NEMOTRON_MMA("s8", "s8");
#undef GRANITE_NEMOTRON_MMA
}

/// c += a b: a 16 rows by 16 columns, b their values for eight entries, BF16.
__device__ __forceinline__ void mma_bf16(float (&c)[2][2], const uint4& a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[1][0]), "+f"(c[1][1])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
/// The same, FP16.
__device__ __forceinline__ void mma_f16(float (&c)[2][2], const uint32_t* a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[1][0]), "+f"(c[1][1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}
constexpr int kBfUnit = 1024;   // bytes of a BF16 unit: 32 rows by 16 columns, rows 16 .. 31 in its second half

/// What a lane reads of a unit of Mamba's, 16 rows by 64 columns: the operand words of four steps, in eleven. Those hold their two
/// values' sign in bit 15 and the rest in bits 12 .. 3 of each half, and in bits 14, 13 and 2 .. 0 the other five words: 11 + i has
/// bits 9 .. 5 of its values in word 2 i, bits 4 .. 0 in word 2 i + 1 and the signs in word 10.
struct Small {
    static constexpr int bytes = kSmallUnit, rows = 16, cols = 64, steps = 4;
    uint4 a, b;
    uint2 c;
    uint32_t d;
    __device__ __forceinline__ void load(const uint8_t* unit, int lane) {
        a = weights4(unit + 16 * lane), b = weights4(unit + 512 + 16 * lane);
        c = weights2(unit + 1024 + 8 * lane), d = weights1(unit + 1280 + 4 * lane);
    }
    /// The places that word 11 + n has its signs in word 10 below their own.
    static __device__ __forceinline__ constexpr int sign_place(int n) { return n < 2 ? 1 + n : 11 + n; }
    /// The first operands of a step.
    __device__ __forceinline__ void operands(uint32_t* o, int step) const {
        const uint32_t w[11] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, d};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int k = 4 * step + i;
            if (k < 11) {
                o[i] = w[k] & 0x9ff89ff8u;
            } else {
                const int n = k - 11;
                const uint32_t high = w[2 * n], low = w[2 * n + 1];
                o[i] = (high >> 2 & 0x18001800u) | (high << 8 & 0x07000700u) | (low >> 7 & 0x00c000c0u) | (low << 3 & 0x00380038u) | (d << sign_place(n) & 0x80008000u);
            }
        }
    }
    /// The lane's part of a unit from its sixteen words of operands.
    static __device__ __forceinline__ void store(uint8_t* unit, int lane, const uint32_t (&o)[16]) {
        uint32_t w[11];
#pragma unroll
        for (int i = 0; i < 11; ++i) w[i] = o[i];
#pragma unroll
        for (int n = 0; n < 5; ++n) {
            const uint32_t v = o[11 + n];
            w[2 * n] |= (v << 2 & 0x60006000u) | (v >> 8 & 0x00070007u), w[2 * n + 1] |= (v << 7 & 0x60006000u) | (v >> 3 & 0x00070007u);
            w[10] |= (v & 0x80008000u) >> sign_place(n);
        }
        *reinterpret_cast<uint4*>(unit + 16 * lane) = make_uint4(w[0], w[1], w[2], w[3]);
        *reinterpret_cast<uint4*>(unit + 512 + 16 * lane) = make_uint4(w[4], w[5], w[6], w[7]);
        *reinterpret_cast<uint2*>(unit + 1024 + 8 * lane) = make_uint2(w[8], w[9]);
        *reinterpret_cast<uint32_t*>(unit + 1280 + 4 * lane) = w[10];
    }
};

/// A lane's fp32 sums of 32 rows by eight entries: v[r][i] of row 8 r + g and entry 2 t + i.
struct Sums {
    float v[4][2] = {};
    /// Adds a unit's products with the activations b (entry g's columns 8 t .. + 7) under the scales s of entries 2 t and
    /// 2 t + 1; `sum`: the scales times their codes' sums, for weights with offsets.
    template <Units U, bool BU>
    __device__ __forceinline__ void add(const Unit<U>& w, uint2 b, float2 s, float2 sum) {
        uint32_t o[8];
        w.operands(o);
        add<U, BU>(o, w.d, w.m, b, s, sum);
    }
    /// Adds a BF16 unit's.
    __device__ __forceinline__ void add(const uint4 (&a)[2], uint2 b) {
        mma_bf16(*reinterpret_cast<float(*)[2][2]>(v), a[0], b);
        mma_bf16(*reinterpret_cast<float(*)[2][2]>(v + 2), a[1], b);
    }
    /// Adds the products of FP16 operands of 16 columns.
    __device__ __forceinline__ void add(const uint32_t (&o)[8], uint2 b) {
        mma_f16(*reinterpret_cast<float(*)[2][2]>(v), o, b);
        mma_f16(*reinterpret_cast<float(*)[2][2]>(v + 2), o + 4, b);
    }
    template <Units U, bool BU>
    __device__ __forceinline__ void add(const uint32_t (&o)[8], uint2 dw, uint2 mw, uint2 b, float2 s, float2 sum) {
        const float2 e = make_float2(__fmul_rn(s.x, Unit<U>::scale), __fmul_rn(s.y, Unit<U>::scale));
        const float zx = __fmul_rn(e.x, -kBias), zy = __fmul_rn(e.y, -kBias);   // exact: Act8's scales
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int c[4];
            mma8<Unit<U>::is_unsigned, BU>(c, o + 4 * h, b);
            const float2 d = halves(h ? dw.y : dw.x);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                float(&f)[2] = v[2 * h + u];
                const float dr = u ? d.y : d.x;
                f[0] = __fmaf_rn(__fmaf_rn(__int_as_float(c[2 * u]), e.x, zx), dr, f[0]);
                f[1] = __fmaf_rn(__fmaf_rn(__int_as_float(c[2 * u + 1]), e.y, zy), dr, f[1]);
            }
            if constexpr (Unit<U>::offset) {
                const float2 m = halves(h ? mw.y : mw.x);
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    float(&f)[2] = v[2 * h + u];
                    f[0] = __fmaf_rn(sum.x, u ? m.y : m.x, f[0]);
                    f[1] = __fmaf_rn(sum.y, u ? m.y : m.x, f[1]);
                }
            }
        }
    }
};

constexpr int kAhead = 4;   // units on their way to a lane, with the activations they meet: a line of the L2's is as far as one of the memory's

/// use(k, ahead[...]) for the units k = 0 .. N - 1 in order, each loaded by load(k, ahead[...]) kAhead units before.
template <int N, class Held, class Load, class Use>
__device__ __forceinline__ void along(const Load& load, const Use& use) {
    static_assert(N >= kAhead);
    Held ahead[kAhead];
#pragma unroll
    for (int j = 0; j < kAhead; ++j) load(j, ahead[j]);
#pragma unroll 1
    for (int i = 0; i + kAhead <= N; i += kAhead)
#pragma unroll
        for (int j = 0; j < kAhead; ++j) {
            use(i + j, ahead[j]);
            if (i + j + kAhead < N) load(i + j + kAhead, ahead[j]);
        }
#pragma unroll
    for (int j = 0; j < N % kAhead; ++j) use(N - N % kAhead + j, ahead[j]);
}

/// The units of a tile at `w` against a group's entries, units `first` .. first + N - 1 of its columns. `row(e)`: where the
/// activations of the group's entry e are.
template <Units U, bool BU, int N, class Row>
__device__ __forceinline__ void run(Sums& f, const uint8_t* w, const Act8& x, int cols, int first, int entries, int lane, const Row& row) {
    const int g = lane >> 2, t = lane & 3, steps = cols / kUnit;
    const bool mine = g < entries;
    const uint8_t* q = x.q + (size_t) (mine ? row(g) : 0) * cols + 8 * t;
    const bool has[2] = {2 * t < entries, 2 * t + 1 < entries};
    const size_t r0 = (size_t) (has[0] ? row(2 * t) : 0) * steps, r1 = (size_t) (has[1] ? row(2 * t + 1) : 0) * steps;
    struct Held {
        Unit<U> w;
        uint2 b;
        float2 s, sum;
    };
    along<N, Held>(
        [&](int i, Held& to) {
            const int k = first + i;
            to.w.load(w + k * Unit<U>::bytes, lane);
            to.b = mine ? __ldg(reinterpret_cast<const uint2*>(q + 32 * k)) : make_uint2(0u, 0u);
            to.s = make_float2(has[0] ? __ldg(x.s + r0 + k) : 0.0f, has[1] ? __ldg(x.s + r1 + k) : 0.0f);
            if constexpr (Unit<U>::offset) to.sum = make_float2(has[0] ? __ldg(x.sum + r0 + k) : 0.0f, has[1] ? __ldg(x.sum + r1 + k) : 0.0f);
        },
        [&](int, const Held& now) { f.add<U, BU>(now.w, now.b, now.s, now.sum); });
}

/// Where lanes left a tile's sums (Sums::v as [r][i][lane]) that of row `r` of the tile and entry `e` is.
__device__ __forceinline__ float sum_at(const float (&part)[4][2][32], int r, int e) { return part[r >> 3][e & 1][4 * (r & 7) + (e >> 1)]; }

/// The scale of 32 values of at most `amax`, for codes up to `top`, and its inverse.
struct Scale {
    float s, inv;
    __device__ __forceinline__ Scale(float amax, float top) {
        s = __int_as_float(__float_as_int(__fmul_rn(amax, 1.0f / top)) + 3 & ~3);   // amax / top, or a rounding under it
        inv = amax < 1e-30f ? 0.0f : 1.0f / s;
        if (amax < 1e-30f) s = 0.0f;
    }
    __device__ __forceinline__ uint32_t u8(float x) const {
        uint32_t q;
        asm("cvt.rni.sat.u8.f32 %0, %1;" : "=r"(q) : "f"(x * inv));
        return q;
    }
    __device__ __forceinline__ uint32_t s8(float x) const {
        uint32_t q;
        asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q) : "f"(x * inv));
        return q;
    }
};
/// A warp's 128 values, four a lane, as int8 in groups of eight lanes: the lane's go to `at` of `out`.
__device__ __forceinline__ void put8(const float (&x)[4], const Act8& out, size_t at) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 4; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const Scale s(amax, 127.0f);
    uint32_t w = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) w |= (s.s8(x[k]) & 255u) << (8 * k);
    *reinterpret_cast<uint32_t*>(out.q + at) = w;
    if ((threadIdx.x & 7) == 0) out.s[at / kUnit] = s.s;
}

/// Sums of 2 M values over a warp, all at once: a lane keeps half of them at each step and hands the other half over, and is left
/// with y[0], that of its own number. A recursion, since the compiler gives a loop's y memory instead of registers.
template <int M, int N>
__device__ __forceinline__ void cross(float (&y)[N], int lane) {
    const bool high = (lane & M) != 0;
#pragma unroll
    for (int i = 0; i < M; ++i) {
        const float give = high ? y[i] : y[M + i], hold = high ? y[M + i] : y[i];
        y[i] = __fadd_rn(hold, __shfl_xor_sync(0xffffffffu, give, M));
    }
    if constexpr (M > 1) cross<M / 2>(y, lane);
}

}  // namespace
}  // namespace granite::models::nemotron_h
