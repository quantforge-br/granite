#pragma once
// src/models/mistral5/kernels/mx6.cuh - MXFP6 rows as the integer tensor cores read them (mx6_order's layout).
//
// A tile is 16 rows, its blocks one after another. In a block, lane l = 4 g + t of a warp reads 12 words, as three
// 16-byte pieces at 512 j + 16 l: words 3 k to 3 k + 2 hold group k's operands of the product, four of four codes, a code's i
// and p a nibble each: values 4 t.. of rows g and g + 8, then values 16 + 4 t.. of them. The first word has the i of operands 0
// and 1, the second those of 2 and 3, the third the p of 0 and 1, and the three words' fourth bits the p of 2 and 3. At 1536
// comes a float a row, the block's power of two, whose low bit k says that group k's codes count twice.

#include <cstdint>

namespace granite::models::mistral5 {

constexpr int kBlock = 100;           // a row's block of 128 values: 4 UE8M0 scales, then 24 bytes of codes for each 32
constexpr int kTile = 16 * kBlock;    // the same block of 16 rows
constexpr int32_t kBias = 0x4B400000;   // the bits of 1.5 * 2^23: an int32 sum below 2^22 on top of it reads as a float
constexpr float kBiasF = 12582912.0f;

/// d = a b + c: 16 rows of 32 int8 against 8 columns of them.
__device__ __forceinline__ void mma_s8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const int32_t (&c)[4]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

// How the readers take a code: as (E[i] & M[p]) | B[p], where E, M and B are tables of eight bytes, which a permute reads four
// at a time. p is the step of the format and the sign, i the mantissa, whose bits E puts where any step has them.
constexpr uint64_t kE = 0x1F160D041B120900ull, kM = 0x1C0E07071C0E0707ull, kB = 0xC0E0F0F820100800ull;
/// Four entries of a table of eight bytes: a nibble of `at` below 8 each.
__device__ __forceinline__ uint32_t look(uint64_t table, uint32_t at) {
    uint32_t v;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"((uint32_t) table), "r"((uint32_t) (table >> 32)), "r"(at));
    return v;
}
/// Group k's operands from its three words, as int8; ra, rb: the scales of rows g and g + 8, whose bit k doubles a row's.
__device__ __forceinline__ void operands(const uint32_t* w, int k, uint32_t ra, uint32_t rb, uint32_t (&a)[4]) {
    const uint32_t low = 0x77777777u, m[3] = {w[0] & low, w[1] & low, w[2] & low};
    const uint32_t last = ((w[0] >> 3) & 0x11111111u) | ((w[1] >> 2) & 0x22222222u) | ((w[2] >> 1) & 0x44444444u);
    const uint32_t i[4] = {m[0], m[0] >> 16, m[1], m[1] >> 16}, p[4] = {m[2], m[2] >> 16, last, last >> 16};
#pragma unroll
    for (int o = 0; o < 4; ++o) {
        const uint32_t two = ((o & 1 ? rb : ra) >> k) & 1u;
        a[o] = (((look(kE, i[o]) & look(kM, p[o])) | look(kB, p[o])) << two) & ~(two * 0x01010101u);
    }
}
__device__ __forceinline__ float scale_of(uint32_t r) { return __uint_as_float(r & ~15u); }
/// A block's part of an output, short of the weights' power of two: its sum n (on kBias) times s, of 16 significant bits.
__device__ __forceinline__ float part_of(int32_t n, float s) { return __fmaf_rn(__int_as_float(n), s, -kBiasF * s); }

}  // namespace granite::models::mistral5
