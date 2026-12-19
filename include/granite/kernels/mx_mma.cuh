#pragma once
// granite/kernels/mx_mma.cuh - E4M3 and E2M3 codes as exact BF16 operands and the k16 tensor-core product with fp32
// accumulation: a code times its block's power-of-two scale has four significant bits and an fp32 exponent, so every
// finite code is exact.

#include <cstdint>

namespace granite::kernels::mxmma {

/// A block's UE8M0 scale 2^(u - 127) for e4m3x2_bf16x2: the exponent it adds, in both halves, and whether the block
/// counts (a NaN scale, or one past what a bf16 holds with the codes' range, reads as zero).
struct MxScale {
    uint32_t base, keep;
};
__device__ __forceinline__ MxScale mx_scale(uint32_t u) {
    const bool ok = u >= 10u && u <= 240u;
    return {ok ? ((u - 7u) << 7) * 0x00010001u : 0u, ok ? 0xFFFFFFFFu : 0u};
}

/// Two E4M3 codes (the low 16 bits of w, the lower byte the lower half) times the block's scale as a bf16 pair,
/// exactly: a normal code's exponent and mantissa fields shift into place; a subnormal code m 2^-9 is normalised
/// (m = 1: 2^-9; 2, 3: 2^-8 (1, 1.5); 4..7: 2^-7 (1 + (m - 4) / 4)), zero stays zero.
__device__ __forceinline__ uint32_t e4m3x2_bf16x2(uint32_t w, MxScale sc) {
    const uint32_t t = (w & 0xFFu) | ((w & 0xFF00u) << 8);
    const uint32_t a = t & 0x007F007Fu;
    const uint32_t sign = (t & 0x00800080u) << 8;
    const uint32_t normal = (a << 4) + sc.base;
    const uint32_t sub = ((a + 0x00780078u) & 0x00800080u) ^ 0x00800080u;   // bit 7 of a half whose exponent field is zero
    if (sub == 0u) return (normal | sign) & sc.keep;
    constexpr uint32_t kStep = 0xBA986400u;   // nibble m: the normalised code's distance from two exponents down, / 32
    const uint32_t m0 = a & 7u, m1 = (a >> 16) & 7u;
    const uint32_t up = (((kStep >> (4u * m0)) & 0xFu) | (((kStep >> (4u * m1)) & 0xFu) << 16)) << 5;
    const uint32_t nonzero = ((((a & 0x00070007u) + 0x00070007u) & 0x00080008u) >> 3) * 0xFFFFu;
    const uint32_t small = (sc.base - 0x01000100u + up) & nonzero;
    const uint32_t mask = (sub >> 7) * 0xFFFFu;
    return (((normal & ~mask) | (small & mask)) | sign) & sc.keep;
}

/// An E2M3 code (a sign, two exponent bits, three mantissa bits: 0 to 15 eighths, then 16 to 30 by twos and 32 to 60 by
/// fours) as its eighths' bf16 with a zero-based exponent field and bit 0 set; a zero is 0.
__host__ __device__ constexpr uint16_t e2m3_half(uint32_t c) {
    const uint32_t a = c & 31u;
    if (a == 0u) return 0;
    const uint32_t n = a < 16u ? a : ((a & 7u) | 8u) << ((a >> 3) - 1u);
    uint32_t e = 0;
    while ((n >> (e + 1u)) != 0u) ++e;
    return (uint16_t) ((c & 32u) << 10 | e << 7 | ((n << (7u - e)) & 0x7Fu) | 1u);
}
/// e2m3_half of every code: e2m3x2_bf16x2's table, which a block keeps in its shared memory.
struct E2m3Halves {
    uint16_t v[64];
};
__host__ __device__ constexpr E2m3Halves e2m3_halves() {
    E2m3Halves t{};
    for (uint32_t c = 0; c < 64u; ++c) t.v[c] = e2m3_half(c);
    return t;
}

/// A group's UE8M0 scale 2^(u - 127) for e2m3x2_bf16x2, as mx_scale.
__device__ __forceinline__ MxScale mx6_scale(uint32_t u) {
    const bool ok = u >= 10u && u <= 240u;
    return {ok ? ((u - 3u) << 7) * 0x00010001u : 0u, ok ? 0xFFFFFFFFu : 0u};
}

/// Two E2M3 codes (12 bits, the lower code the lower half) times their group's scale as a bf16 pair, exactly.
__device__ __forceinline__ uint32_t e2m3x2_bf16x2(uint32_t pair, MxScale sc, const uint16_t* halves) {
    const uint32_t p = halves[pair & 63u] | (uint32_t) halves[pair >> 6] << 16;
    return (p + sc.base) & ((p & 0x00010001u) * 0xFFFEu) & sc.keep;
}

/// Two fp32 values that a BF16 holds exactly, as a BF16 pair (x the lower half).
__device__ __forceinline__ uint32_t bf16x2(float x, float y) {
    return (__float_as_uint(x) >> 16) | (__float_as_uint(y) & 0xFFFF0000u);
}

/// d = a b + c on mma.m16n8k16 with bf16 operands and fp32 accumulation.
__device__ __forceinline__ void mma_bf16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

}  // namespace granite::kernels::mxmma
