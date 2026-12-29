// src/models/hy_v4_flash/kernels/nibbles.cuh - five of GGUF's block types in an order whose values take a lane a half to a third of the
// instructions. The bytes and the values are the pack's: nibble_order() (nibbles.cu) turns the words of a tile around once they are on the
// card. Device code only.
//
// IQ2_XXS, IQ2_XS, IQ2_S. Two steps of 32 columns, S and S + 1, have four groups of eight values: j = 0 and 1 are step S of rows g and g + 8,
// j = 2 and 3 step S + 1. Of a lane's words the pair has two, one after the other: the groups' grid indices, a byte each, and their signs, bit j
// of nibble i that of value i of group j. The first two types keep seven of a group's signs, whose count is even with the eighth: the word is a t
// whose signs are t ^ rotl(t, 4), so that every t has even counts and a group's bit in the last nibble is free. IQ2_XXS has a bit of the rows'
// scales there: lane 4 g + 2 r + h has those of row g + 8 r and steps 4 h .. 4 h + 3, a nibble each. IQ2_XS has the ninth bit of the index.
// A magnitude of the grids is 8, 25 or 43. The table in shared memory has it as a nibble 0, 1 or 2, the sign becomes the nibble's third bit,
// and a byte permute makes the value of it.
//
// Q1_0. A bit a value, set for +d: 16 a lane and step, four a word of values. Bit j of nibble i is that of value i of word j, so that a byte
// permute by the nibbles' lower three bits makes each of the first three words, and one by the fourth bit the last.
//
// IQ4_XS. Bits 2 and 3 of every code change places. Codes that differ in the new bit 3 alone then have values of one sign, so that the byte
// permute, which gives the sign of a byte for a selector above 7, gives for the half of the values that is not meant what the other half's
// has been stored without (Halves).
#pragma once

#include "granite/models/hy_v4_flash/kernels.hpp"

#include "granite/kernels/iq_tile.cuh"

namespace granite::kernels::iq {

using models::hy_v4_flash::kNibbles;
constexpr int Q1_0 = 41, Q1_0_N = kNibbles + Q1_0;
constexpr int IQ2_XXS_N = kNibbles + IQ2_XXS, IQ2_XS_N = kNibbles + IQ2_XS, IQ2_S_N = kNibbles + IQ2_S, IQ4_XS_N = kNibbles + IQ4_XS;

template <> struct Iq<Q1_0_N> {   // four words a lane, then the rows' two scales, of 128 columns each
    static constexpr int kHalves = 0, kFlush = 4; static constexpr bool kMins = false;
    uint4 q; uint2 dw; float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) { q = ld4(p + lane * 16); dw = ld2(p + 512 + (lane >> 2) * 8); }
    __device__ __forceinline__ void open(int) {}
    __device__ __forceinline__ void open_part(int i) { d[0] = h2f((dw.x >> (16 * i)) & 0xffffu); d[1] = h2f((dw.y >> (16 * i)) & 0xffffu); }
    template <int S> __device__ __forceinline__ void step(const uint32_t*, uint32_t (&a)[4]) const {
        const uint32_t w = (&q.x)[S >> 1] >> (16 * (S & 1)), c = w & 0x7777u;
        a[0] = prmt(0x01ff01ffu, 0x01ff01ffu, c), a[1] = prmt(0x0101ffffu, 0x0101ffffu, c), a[2] = prmt(0xffffffffu, 0x01010101u, c);
        a[3] = prmt(0x01ff01ffu, 0x01ff01ffu, w >> 3 & 0x1111u);
    }
    __device__ __forceinline__ int scale(int, int) const { return 1; }
};

/// Entry i of a grid of eight bytes 8, 25 or 43 an entry as nibbles: a magnitude's own upper one.
__device__ __forceinline__ uint32_t magnitudes(const uint64_t* grid, int i) {
    const uint2 v = reinterpret_cast<const uint2*>(grid)[i];
    const auto four = [](uint32_t x) {
        const uint32_t n = (x >> 4) & 0x0f0f0f0fu, b = (n | n >> 4) & 0x00ff00ffu;
        return (b | b >> 8) & 0xffffu;
    };
    return four(v.x) | four(v.y) << 16;
}
template <> struct Grid<IQ2_XXS_N> { static constexpr int kWords = 256; __device__ static uint32_t at(int i) { return magnitudes(iq2xxs_grid, i); } };
template <> struct Grid<IQ2_XS_N> { static constexpr int kWords = 512; __device__ static uint32_t at(int i) { return magnitudes(iq2xs_grid, i); } };
template <> struct Grid<IQ2_S_N> { static constexpr int kWords = 1024; __device__ static uint32_t at(int i) { return magnitudes(iq2s_grid, i); } };

/// The signs that a word t stands for.
__device__ __forceinline__ uint32_t even_signs(uint32_t t) { return t ^ __funnelshift_l(t, t, 4); }
/// The values of group J, entry i of the grid, with the four groups' signs.
template <int J>
__device__ __forceinline__ void group8(const uint32_t* g, uint32_t i, uint32_t signs, uint32_t& lo, uint32_t& hi) {
    const uint32_t c = g[i] | ((J < 2 ? signs << (2 - J) : signs >> (J - 2)) & 0x44444444u);
    lo = prmt(0x002b1908u, 0x00d5e7f8u, c), hi = prmt(0x002b1908u, 0x00d5e7f8u, c >> 16);
}
/// Step S & 1 of a pair whose words are `at` and `signs`; high(j): group j's index above its byte.
template <int S, class High>
__device__ __forceinline__ void step_of_pair(const uint32_t* g, uint32_t at, uint32_t signs, const High& high, uint32_t (&a)[4]) {
    constexpr int J = 2 * (S & 1);
    group8<J>(g, ((at >> (8 * J)) & 255u) | high(J), signs, a[0], a[2]);
    group8<J + 1>(g, ((at >> (8 * J + 8)) & 255u) | high(J + 1), signs, a[1], a[3]);
}

template <> struct Iq<IQ2_XXS_N> {
    static constexpr int kHalves = 1, kFlush = 8; static constexpr bool kMins = false;
    uint4 q0, q1; uint32_t dw, ls[2]; float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16); dw = ld1(p + 1024 + (lane >> 2) * 4);
    }
    __device__ __forceinline__ void open(int lane) {
        d[0] = 0.125f * h2f(dw & 0xffffu); d[1] = 0.125f * h2f(dw >> 16);
        const uint32_t mine = q0.y >> 28 | (q0.w >> 24 & 0xf0u) | (q1.y >> 20 & 0xf00u) | (q1.w >> 16 & 0xf000u);
        const uint32_t next = __shfl_xor_sync(0xffffffffu, mine, 1), row = lane & 1 ? next | mine << 16 : mine | next << 16;
        const uint32_t other = __shfl_xor_sync(0xffffffffu, row, 2);
        ls[0] = lane & 2 ? other : row; ls[1] = lane & 2 ? row : other;
    }
    template <int S> __device__ __forceinline__ void step(const uint32_t* g, uint32_t (&a)[4]) const {
        const uint4& q = S < 4 ? q0 : q1;
        step_of_pair<S>(g, S & 2 ? q.z : q.x, even_signs(S & 2 ? q.w : q.y), [](int) { return 0u; }, a);
    }
    __device__ __forceinline__ int scale(int j, int r) const { return 2 * (int) ((ls[r] >> (4 * (j >> 1))) & 15u) + 1; }
};
template <> struct Iq<IQ2_XS_N> : Iq<IQ2_XS> {
    template <int S> __device__ __forceinline__ void step(const uint32_t* g, uint32_t (&a)[4]) const {
        const uint4& q = S < 4 ? q0 : q1;
        const uint32_t t = S & 2 ? q.w : q.y;
        step_of_pair<S>(g, S & 2 ? q.z : q.x, even_signs(t), [&](int j) { return (t >> (20 + j)) & 256u; }, a);
    }
};
template <> struct Iq<IQ2_S_N> : Iq<IQ2_S> {
    template <int S> __device__ __forceinline__ void step(const uint32_t* g, uint32_t (&a)[4]) const {
        const uint4& q = S < 4 ? q0 : q1;
        step_of_pair<S>(g, S & 2 ? q.z : q.x, S & 2 ? q.w : q.y, [&](int j) {
            const int from = 8 * (S >> 1) + 2 * j;   // of the lane's word of upper bits, two a group
            return (from < 8 ? hi << (8 - from) : hi >> (from - 8)) & 768u;
        }, a);
    }
};
template <> struct Iq<IQ4_XS_N> : Iq<IQ4_XS> {
    // Halves: the values of codes 0 .. 7, and those of codes 8 .. 15, a negative one as its complement. A code of the other half gets the sign of
    // the value at its place, 0 or -1: for a negative place -1 turns the complement back, and the complement's own sign, 0, leaves the first half's.
    __device__ __forceinline__ static void eight(uint32_t c, uint32_t& lo, uint32_t& hi) {
        const uint32_t f = c ^ 0x88888888u;
        lo = prmt(0xbfad9881u, 0x26190d01u, c) ^ prmt(0x09152230u, 0x71594535u, f);
        hi = prmt(0xbfad9881u, 0x26190d01u, c >> 16) ^ prmt(0x09152230u, 0x71594535u, f >> 16);
    }
    template <int S> __device__ __forceinline__ void step(const uint32_t*, uint32_t (&a)[4]) const {
        const uint4& q = S < 2 ? q0 : S < 4 ? q1 : S < 6 ? q2 : q3;
        eight(S & 1 ? q.z : q.x, a[0], a[2]), eight(S & 1 ? q.w : q.y, a[1], a[3]);
    }
};
/// Types whose steps come in pairs that share their words.
template <int TY> constexpr bool kPaired = TY == IQ2_XXS_N || TY == IQ2_XS_N || TY == IQ2_S_N;

}  // namespace granite::kernels::iq
