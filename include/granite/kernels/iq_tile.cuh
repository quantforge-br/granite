// include/granite/kernels/iq_tile.cuh - a GGUF weight block's values as the int8 tensor cores' first operand.
//
// The weights (in the order of tools/convert/iq_frag.py; iq_tile_pack.hpp gives it to a GGUF's as they load) hold a tile
// of 16 rows and a block of 256 columns as its 32 lanes read it: lane 4 g + t takes columns 8 t .. 8 t + 7 of each step of
// 32, of rows g and g + 8. Iq<TY>::load asks the card's memory for all of a lane's words together; step<S> turns them into
// the four operand words of step S:
//     a[0] row g, columns 8 t .. + 3; a[1] row g + 8, the same; a[2] row g, columns 8 t + 4 .. + 7; a[3] row g + 8
// scale(j, r) is the integer of row g + 8 r's values in the j-th 16 columns, d[r] what multiplies the block's sums.
#pragma once

#define GGML_COMMON_IMPL_CUDA
#include "granite/ggml/ggml_common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace granite::kernels::iq {

enum : int { Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ3_S = 21,
             IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, Q2_0 = 42,
             // a pack's own order of two of them (GGUF's number and 64): a grid index and the signs of its four values are
             // one field, which looks the signed values up
             IQ3_XXS_SIGNED = 82, IQ3_S_SIGNED = 85 };

__host__ __device__ constexpr int block_bytes(int ty) {
    return ty == Q8_0 ? 272 : ty == Q2_K ? 84 : ty == Q3_K ? 110 : ty == Q4_K ? 144 : ty == Q5_K ? 176 : ty == Q6_K ? 210 :
           ty == IQ2_XXS ? 66 : ty == IQ2_XS ? 74 :
           ty == IQ3_XXS ? 98 : ty == IQ1_S ? 50 : ty == IQ3_S ? 110 : ty == IQ2_S ? 82 : ty == IQ4_XS ? 136 : ty == IQ1_M ? 56 :
           ty == Q2_0 ? 72 : ty == IQ3_XXS_SIGNED ? 102 : ty == IQ3_S_SIGNED ? 110 : 0;
}

// a weight word, read past L1: a card's share is read once a call
__device__ __forceinline__ uint4 ld4(const uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ld2(const uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld1(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float h2f(uint32_t b) { return __half2float(__ushort_as_half((unsigned short) b)); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
// g with byte j negated where bit j of nib is set (no byte of a grid word is zero, so none carries)
__device__ __forceinline__ uint32_t negate(uint32_t g, uint32_t nib) {
    const uint32_t b = ((nib & 15u) * 0x204081u) & 0x01010101u;
    return (g ^ (b * 255u)) + b;
}
// the same of odd values held less one: a negative one is the complement, a positive one takes its low bit back
__device__ __forceinline__ uint32_t odd(uint32_t g, uint32_t nib) {
    const uint32_t b = ((nib & 15u) * 0x204081u) & 0x01010101u;
    return (g ^ (b * 255u)) | 0x01010101u;
}
// the eighth sign of a group of 8 that stores seven: their count is even
__device__ __forceinline__ uint32_t signs8(uint32_t s7) { return s7 | (uint32_t) (__popc(s7) & 1) << 7; }
__device__ __forceinline__ int six(uint32_t w, int i) { return (int) (w << (26 - 6 * i)) >> 26; }

// ---- a block's grid in shared memory: kWords words, word i as the lanes look it up ---------------------------------
template <int TY> struct Grid { static constexpr int kWords = 0; };
template <> struct Grid<IQ3_XXS> { static constexpr int kWords = 256; __device__ static uint32_t at(int i) { return iq3xxs_grid[i]; } };
// every value is odd: the word holds them less one, so that a negative value is its complement (odd)
template <> struct Grid<IQ3_S> { static constexpr int kWords = 512; __device__ static uint32_t at(int i) { return iq3s_grid[i] & 0xfefefefeu; } };
template <> struct Grid<IQ3_XXS_SIGNED> { static constexpr int kWords = 4096; __device__ static uint32_t at(int i) { return negate(iq3xxs_grid[i & 255], (uint32_t) i >> 8); } };
template <> struct Grid<IQ3_S_SIGNED> { static constexpr int kWords = 8192; __device__ static uint32_t at(int i) { return negate(iq3s_grid[i & 511], (uint32_t) i >> 9); } };
template <> struct Grid<IQ2_XXS> { static constexpr int kWords = 512; __device__ static uint32_t at(int i) { return reinterpret_cast<const uint32_t*>(iq2xxs_grid)[i]; } };
template <> struct Grid<IQ2_XS> { static constexpr int kWords = 1024; __device__ static uint32_t at(int i) { return reinterpret_cast<const uint32_t*>(iq2xs_grid)[i]; } };
template <> struct Grid<IQ2_S> { static constexpr int kWords = 2048; __device__ static uint32_t at(int i) { return reinterpret_cast<const uint32_t*>(iq2s_grid)[i]; } };
// one bit: a value is g + 1/8 or g - 1/8, g in {-1, 0, 1}. The word holds 8 g + 1 with each byte's top bit flipped, so
// that taking 2 from every byte borrows from none (one_bit).
struct Grid1 {
    static constexpr int kWords = 4096;
    __device__ static uint32_t at(int i) {
        // the table's nibbles are g + 1: the low ones of an entry its first four values, the high ones the other four
        return ((iq1s_grid_gpu[i >> 1] >> (4 * (i & 1))) & 0x0f0f0f0fu) * 8u + 0x79797979u;
    }
};
template <> struct Grid<IQ1_S> : Grid1 {};
template <> struct Grid<IQ1_M> : Grid1 {};
__device__ __forceinline__ uint32_t one_bit(uint32_t g, uint32_t minus) { return (g - minus * 0x02020202u) ^ 0x80808080u; }

// ---- the types ---------------------------------------------------------------------------------------------------------
// kHalves: scales a step of 32 columns has, 0 where step() gives the values times theirs already. kFlush: steps whose
// sums share a floating point scale. kMins: the values have an offset, so the sums take the rows' sums too.
template <int TY> struct Iq;

// two bits a lane and step into the 4-bit scale of a row: lanes 4 g and 4 g + 1 hold row g's, the others row g + 8's
struct SharedNibbles {
    uint32_t lo, hi, lo8, hi8;
    __device__ __forceinline__ void gather(uint32_t mine, int lane) {
        const int g = lane & ~3;
        lo = __shfl_sync(0xffffffffu, mine, g);
        hi = __shfl_sync(0xffffffffu, mine, g + 1);
        lo8 = __shfl_sync(0xffffffffu, mine, g + 2);
        hi8 = __shfl_sync(0xffffffffu, mine, g + 3);
    }
    __device__ __forceinline__ uint32_t at(int s, int r) const {
        return (((r ? lo8 : lo) >> (2 * s)) & 3u) | (((r ? hi8 : hi) >> (2 * s)) & 3u) << 2;
    }
};

template <> struct Iq<IQ3_S> {
    static constexpr int kHalves = 1, kFlush = 8; static constexpr bool kMins = false;
    uint4 q0, q1, sg; uint32_t hi; uint2 sc; uint32_t dw; float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16); sg = ld4(p + 1024 + lane * 16); hi = ld1(p + 1536 + lane * 4);
        sc = ld2(p + 1664 + (lane >> 2) * 8); dw = ld1(p + 1728 + (lane >> 2) * 4);
    }
    __device__ __forceinline__ void open(int) { d[0] = h2f(dw & 0xffffu); d[1] = h2f(dw >> 16); }
    template <int S> __device__ __forceinline__ void step(const uint32_t* g, uint32_t (&a)[4]) const {
        const uint32_t w = (&(S < 4 ? q0 : q1).x)[S & 3], h = hi >> (4 * S), s = (&sg.x)[S >> 1] >> (16 * (S & 1));
        a[0] = odd(g[(w & 255u) | (h & 1u) << 8], s);
        a[2] = odd(g[((w >> 8) & 255u) | (h & 2u) << 7], s >> 4);
        a[1] = odd(g[((w >> 16) & 255u) | (h & 4u) << 6], s >> 8);
        a[3] = odd(g[(w >> 24) | (h & 8u) << 5], s >> 12);
    }
    __device__ __forceinline__ int scale(int j, int r) const { return 2 * (int) (((r ? sc.y : sc.x) >> (4 * (j >> 1))) & 15u) + 1; }
};

template <> struct Iq<IQ3_XXS> {
    static constexpr int kHalves = 1, kFlush = 8; static constexpr bool kMins = false;
    uint4 q0, q1, sg; uint32_t dw; float d[2]; SharedNibbles ls;
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16); sg = ld4(p + 1024 + lane * 16); dw = ld1(p + 1536 + (lane >> 2) * 4);
    }
    __device__ __forceinline__ void open(int lane) {
        d[0] = 0.25f * h2f(dw & 0xffffu); d[1] = 0.25f * h2f(dw >> 16);
        uint32_t m = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) m |= (((&sg.x)[i] >> 14) & 3u) << (4 * i) | ((&sg.x)[i] >> 30) << (4 * i + 2);
        ls.gather(m, lane);
    }
    template <int S> __device__ __forceinline__ void step(const uint32_t* g, uint32_t (&a)[4]) const {
        const uint32_t w = (&(S < 4 ? q0 : q1).x)[S & 3], h = (&sg.x)[S >> 1] >> (16 * (S & 1));
        const uint32_t s0 = signs8(h & 127u), s1 = signs8((h >> 7) & 127u);
        a[0] = negate(g[w & 255u], s0);
        a[2] = negate(g[(w >> 8) & 255u], s0 >> 4);
        a[1] = negate(g[(w >> 16) & 255u], s1);
        a[3] = negate(g[w >> 24], s1 >> 4);
    }
    __device__ __forceinline__ int scale(int j, int r) const { return 2 * (int) ls.at(j >> 1, r) + 1; }
};

// The signed orders: a lane's 32 fields of BITS bits one after the other, a step's four those of a[0], a[2], a[1], a[3];
// then the rows' scales, four bits a step, and their d.
template <int BITS> struct SignedFields {
    static constexpr int kHalves = 1, kFlush = 8, kWords = BITS; static constexpr bool kMins = false;
    static_assert(BITS == 12 || BITS == 13);
    uint4 w0, w1, w2; uint32_t w3; uint2 sc; uint32_t dw; float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        w0 = ld4(p + lane * 16); w1 = ld4(p + 512 + lane * 16); w2 = ld4(p + 1024 + lane * 16);
        if constexpr (kWords > 12) w3 = ld1(p + 1536 + lane * 4);
        const uint8_t* const own = p + kWords * 128;
        sc = ld2(own + (lane >> 2) * 8); dw = ld1(own + 64 + (lane >> 2) * 4);
    }
    template <int I> __device__ __forceinline__ uint32_t word() const {
        return I < 4 ? (&w0.x)[I & 3] : I < 8 ? (&w1.x)[I & 3] : I < 12 ? (&w2.x)[I & 3] : w3;
    }
    // field F's word of the grid: the field is taken out of the lane's words as the byte offset of it
    template <int F> __device__ __forceinline__ uint32_t at(const uint32_t* g) const {
        constexpr int kBit = BITS * F, I = kBit / 32, B = kBit % 32;
        constexpr uint32_t kMask = ((1u << BITS) - 1) << 2;
        uint32_t o;
        if constexpr (B + BITS > 32) o = __funnelshift_r(word<I>(), word<I + 1>(), B - 2);
        else if constexpr (B >= 2) o = word<I>() >> (B - 2);
        else o = word<I>() << (2 - B);
        return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(g) + (o & kMask));
    }
    template <int S> __device__ __forceinline__ void step(const uint32_t* g, uint32_t (&a)[4]) const {
        a[0] = at<4 * S>(g); a[2] = at<4 * S + 1>(g); a[1] = at<4 * S + 2>(g); a[3] = at<4 * S + 3>(g);
    }
    __device__ __forceinline__ int scale(int j, int r) const { return 2 * (int) (((r ? sc.y : sc.x) >> (4 * (j >> 1))) & 15u) + 1; }
};
template <> struct Iq<IQ3_S_SIGNED> : SignedFields<13> {
    __device__ __forceinline__ void open(int) { d[0] = h2f(dw & 0xffffu); d[1] = h2f(dw >> 16); }
};
template <> struct Iq<IQ3_XXS_SIGNED> : SignedFields<12> {
    __device__ __forceinline__ void open(int) { d[0] = 0.25f * h2f(dw & 0xffffu); d[1] = 0.25f * h2f(dw >> 16); }
};

// 8 values a grid entry, two words
__device__ __forceinline__ void pair8(const uint32_t* g, uint32_t i, uint32_t s8, uint32_t& lo, uint32_t& hi) {
    const uint2 v = reinterpret_cast<const uint2*>(g)[i];
    lo = negate(v.x, s8);
    hi = negate(v.y, s8 >> 4);
}

template <> struct Iq<IQ2_XXS> {
    static constexpr int kHalves = 1, kFlush = 8; static constexpr bool kMins = false;
    uint4 q0, q1; uint32_t dw; float d[2]; SharedNibbles ls;
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16); dw = ld1(p + 1024 + (lane >> 2) * 4);
    }
    __device__ __forceinline__ void open(int lane) {
        d[0] = 0.125f * h2f(dw & 0xffffu); d[1] = 0.125f * h2f(dw >> 16);
        uint32_t m = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w = (&(i < 4 ? q0 : q1).x)[i & 3];
            m |= ((w >> 15) & 1u) << (2 * i) | (w >> 31) << (2 * i + 1);
        }
        ls.gather(m, lane);
    }
    template <int S> __device__ __forceinline__ void step(const uint32_t* g, uint32_t (&a)[4]) const {
        const uint32_t w = (&(S < 4 ? q0 : q1).x)[S & 3];
        pair8(g, w & 255u, signs8((w >> 8) & 127u), a[0], a[2]);
        pair8(g, (w >> 16) & 255u, signs8((w >> 24) & 127u), a[1], a[3]);
    }
    __device__ __forceinline__ int scale(int j, int r) const { return 2 * (int) ls.at(j >> 1, r) + 1; }
};

template <> struct Iq<IQ2_XS> {
    static constexpr int kHalves = 2, kFlush = 8; static constexpr bool kMins = false;
    uint4 q0, q1, sc; uint32_t dw; float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16);
        sc = ld4(p + 1024 + (lane >> 2) * 16); dw = ld1(p + 1152 + (lane >> 2) * 4);
    }
    __device__ __forceinline__ void open(int) { d[0] = 0.125f * h2f(dw & 0xffffu); d[1] = 0.125f * h2f(dw >> 16); }
    template <int S> __device__ __forceinline__ void step(const uint32_t* g, uint32_t (&a)[4]) const {
        const uint32_t w = (&(S < 4 ? q0 : q1).x)[S & 3];
        pair8(g, w & 511u, signs8((w >> 9) & 127u), a[0], a[2]);
        pair8(g, (w >> 16) & 511u, signs8(w >> 25), a[1], a[3]);
    }
    __device__ __forceinline__ int scale(int j, int r) const { return 2 * (int) (((&sc.x)[2 * r + (j >> 3)] >> (4 * (j & 7))) & 15u) + 1; }
};

template <> struct Iq<IQ2_S> {
    static constexpr int kHalves = 2, kFlush = 8; static constexpr bool kMins = false;
    uint4 q0, q1, sc; uint32_t hi, dw; float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16); hi = ld1(p + 1024 + lane * 4);
        sc = ld4(p + 1152 + (lane >> 2) * 16); dw = ld1(p + 1280 + (lane >> 2) * 4);
    }
    __device__ __forceinline__ void open(int) { d[0] = 0.125f * h2f(dw & 0xffffu); d[1] = 0.125f * h2f(dw >> 16); }
    template <int S> __device__ __forceinline__ void step(const uint32_t* g, uint32_t (&a)[4]) const {
        const uint32_t w = (&(S < 4 ? q0 : q1).x)[S & 3], h = hi >> (4 * S);
        pair8(g, (w & 255u) | (h & 3u) << 8, (w >> 8) & 255u, a[0], a[2]);
        pair8(g, ((w >> 16) & 255u) | (h & 12u) << 6, w >> 24, a[1], a[3]);
    }
    __device__ __forceinline__ int scale(int j, int r) const { return 2 * (int) (((&sc.x)[2 * r + (j >> 3)] >> (4 * (j & 7))) & 15u) + 1; }
};

// one-bit types: a step's 24 bits of a lane, from the block's six words
struct Six24 {
    uint4 q; uint2 u;
    template <int S> __device__ __forceinline__ uint32_t field() const {
        if constexpr (S < 4) return (&q.x)[S] & 0xffffffu;
        else if constexpr (S == 4) return q.x >> 24 | (q.y >> 24) << 8 | (q.z >> 24) << 16;
        else if constexpr (S == 5) return u.x & 0xffffffu;
        else if constexpr (S == 6) return u.y & 0xffffffu;
        else return u.x >> 24 | (u.y >> 24) << 8 | (q.w >> 24) << 16;
    }
    __device__ __forceinline__ void load(const uint8_t* p, int lane) { q = ld4(p + lane * 16); u = ld2(p + 512 + lane * 8); }
};
__device__ __forceinline__ void pair1(const uint32_t* g, uint32_t i, uint32_t minus, uint32_t& lo, uint32_t& hi) {
    const uint2 v = reinterpret_cast<const uint2*>(g)[i];
    lo = one_bit(v.x, minus);
    hi = one_bit(v.y, minus);
}

template <> struct Iq<IQ1_S> {
    static constexpr int kHalves = 1, kFlush = 8; static constexpr bool kMins = false;
    Six24 w; uint32_t dw; float d[2]; SharedNibbles ls;
    __device__ __forceinline__ void load(const uint8_t* p, int lane) { w.load(p, lane); dw = ld1(p + 768 + (lane >> 2) * 4); }
    __device__ __forceinline__ void open(int lane) {
        d[0] = 0.125f * h2f(dw & 0xffffu); d[1] = 0.125f * h2f(dw >> 16);
        const uint32_t m = (w.field<0>() >> 22) | (w.field<1>() >> 22) << 2 | (w.field<2>() >> 22) << 4 | (w.field<3>() >> 22) << 6 |
                           (w.field<4>() >> 22) << 8 | (w.field<5>() >> 22) << 10 | (w.field<6>() >> 22) << 12 | (w.field<7>() >> 22) << 14;
        ls.gather(m, lane);
    }
    template <int S> __device__ __forceinline__ void step(const uint32_t* g, uint32_t (&a)[4]) const {
        const uint32_t f = w.field<S>();
        pair1(g, f & 2047u, ls.at(S, 0) >> 3, a[0], a[2]);
        pair1(g, (f >> 11) & 2047u, ls.at(S, 1) >> 3, a[1], a[3]);
    }
    __device__ __forceinline__ int scale(int j, int r) const { return 2 * (int) (ls.at(j >> 1, r) & 7u) + 1; }
};

template <> struct Iq<IQ1_M> {
    static constexpr int kHalves = 2, kFlush = 8; static constexpr bool kMins = false;
    Six24 w; uint4 sc; float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) { w.load(p, lane); sc = ld4(p + 768 + (lane >> 2) * 16); }
    __device__ __forceinline__ static float scale16(uint32_t a, uint32_t b) {   // four bits atop each 16
        return 0.125f * h2f(((a >> 12) & 15u) | (a >> 28) << 4 | ((b >> 12) & 15u) << 8 | (b >> 28) << 12);
    }
    __device__ __forceinline__ void open(int) { d[0] = scale16(sc.x, sc.y); d[1] = scale16(sc.z, sc.w); }
    template <int S> __device__ __forceinline__ void step(const uint32_t* g, uint32_t (&a)[4]) const {
        const uint32_t f = w.field<S>();
        pair1(g, f & 2047u, (f >> 11) & 1u, a[0], a[2]);
        pair1(g, (f >> 12) & 2047u, f >> 23, a[1], a[3]);
    }
    __device__ __forceinline__ int scale(int j, int r) const {
        return 2 * (int) (((&sc.x)[2 * r + (j >> 3)] >> (16 * ((j >> 2) & 1) + 3 * (j & 3))) & 7u) + 1;
    }
};

template <> struct Iq<Q2_K> {
    static constexpr int kHalves = 0, kFlush = 8; static constexpr bool kMins = true;
    uint4 q0, q1, s0, s1; uint2 dw; float d[2], dm[2]; int half;
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16);
        s0 = ld4(p + 1024 + (lane >> 2) * 16); s1 = ld4(p + 1152 + (lane >> 2) * 16); dw = ld2(p + 1280 + (lane >> 2) * 8);
    }
    __device__ __forceinline__ void open(int lane) {
        half = (lane >> 1) & 1;
        d[0] = h2f(dw.x & 0xffffu); dm[0] = h2f(dw.x >> 16); d[1] = h2f(dw.y & 0xffffu); dm[1] = h2f(dw.y >> 16);
    }
    template <int S> __device__ __forceinline__ void step(const uint32_t*, uint32_t (&a)[4]) const {
        const uint32_t w = (&(S < 4 ? q0 : q1).x)[S & 3];
        // at most 3 times 15: no byte carries
        const uint32_t l0 = (uint32_t) scale(2 * S + half, 0), l1 = (uint32_t) scale(2 * S + half, 1);
        a[0] = (w & 0x03030303u) * l0; a[2] = ((w >> 2) & 0x03030303u) * l0;
        a[1] = ((w >> 4) & 0x03030303u) * l1; a[3] = ((w >> 6) & 0x03030303u) * l1;
    }
    __device__ __forceinline__ uint32_t byte(int j, int r) const { return (&(r ? s1 : s0).x)[j >> 2] >> (8 * (j & 3)); }
    __device__ __forceinline__ int scale(int j, int r) const { return (int) (byte(j, r) & 15u); }
    __device__ __forceinline__ int min_scale(int j, int r) const { return (int) ((byte(j, r) >> 4) & 15u); }
};

template <> struct Iq<Q3_K> {
    static constexpr int kHalves = 0, kFlush = 8; static constexpr bool kMins = false;
    uint4 q0, q1, n, s0; uint2 s1a; uint32_t s1b; float d[2]; int half;
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16); n = ld4(p + 1024 + lane * 16);
        s0 = ld4(p + 1536 + (lane >> 2) * 16);
        const uint8_t* b = p + 1664 + (lane >> 2) * 12;
        s1a = make_uint2(ld1(b), ld1(b + 4)); s1b = ld1(b + 8);
    }
    __device__ __forceinline__ void open(int lane) { half = (lane >> 1) & 1; d[0] = -h2f(s0.w & 0xffffu); d[1] = -h2f(s0.w >> 16); }
    // A value v in [-4, 3] times its scale l in [-32, 31], negated, always fits a byte: u = v + 4 is 0..7, and -v l is
    // (7 - u) l - 3 l for l > 0 and u |l| - 4 |l| else. With 128 more no byte is below 0 or above 252, so one 32-bit
    // product makes four of them. The scale d takes the sign back.
    struct Fold {
        uint32_t flip, by, plus;
        __device__ __forceinline__ explicit Fold(int l) {
            const uint32_t m = (uint32_t) (l < 0 ? -l : l);
            flip = l > 0 ? 0x07070707u : 0u;
            by = m;
            plus = (128u - (l > 0 ? 3u : 4u) * m) * 0x01010101u;
        }
        __device__ __forceinline__ uint32_t of(uint32_t q, uint32_t neg) const {
            const uint32_t u = (q & 0x03030303u) | ((~neg & 0x01010101u) << 2);
            return ((u ^ flip) * by + plus) ^ 0x80808080u;
        }
    };
    template <int S> __device__ __forceinline__ void step(const uint32_t*, uint32_t (&a)[4]) const {
        const uint32_t w = (&(S < 4 ? q0 : q1).x)[S & 3], m = (&n.x)[S >> 1] >> (4 * (S & 1));
        const Fold f0(half ? scale(2 * S + 1, 0) : scale(2 * S, 0)), f1(half ? scale(2 * S + 1, 1) : scale(2 * S, 1));
        a[0] = f0.of(w, m); a[2] = f0.of(w >> 2, m >> 1); a[1] = f1.of(w >> 4, m >> 2); a[3] = f1.of(w >> 6, m >> 3);
    }
    __device__ __forceinline__ int scale(int j, int r) const {
        const uint32_t x = r ? s1a.x : s0.x, y = r ? s1a.y : s0.y, z = r ? s1b : s0.z;
        if (j == 15) return (int) ((x >> 30 | (y >> 30) << 2 | (z >> 30) << 4) << 26) >> 26;
        return six(j < 5 ? x : j < 10 ? y : z, j % 5);
    }
};

template <> struct Iq<IQ4_XS> {
    static constexpr int kHalves = 1, kFlush = 8; static constexpr bool kMins = false;
    uint4 q0, q1, q2, q3, sc; float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16); q2 = ld4(p + 1024 + lane * 16); q3 = ld4(p + 1536 + lane * 16);
        sc = ld4(p + 2048 + (lane >> 2) * 16);
    }
    __device__ __forceinline__ void open(int) { d[0] = h2f(sc.w & 0xffffu); d[1] = h2f(sc.w >> 16); }
    // four codes to their values {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}: the byte
    // permute looks up eight of them by a code's low three bits, its top bit picks the eight
    __device__ __forceinline__ static uint32_t val(uint32_t c) {
        const uint32_t s = c & 0x7777u, hi = prmt(0x0000ff00u, 0u, (c >> 3) & 0x1111u);
        const uint32_t lo8 = prmt(0xbfad9881u, 0xf6eaddcfu, s), hi8 = prmt(0x26190d01u, 0x71594535u, s);
        return (lo8 & ~hi) | (hi8 & hi);
    }
    template <int S> __device__ __forceinline__ void step(const uint32_t*, uint32_t (&a)[4]) const {
        const uint4& q = S < 2 ? q0 : S < 4 ? q1 : S < 6 ? q2 : q3;
        const uint32_t w0 = S & 1 ? q.z : q.x, w1 = S & 1 ? q.w : q.y;
        a[0] = val(w0); a[2] = val(w0 >> 16); a[1] = val(w1); a[3] = val(w1 >> 16);
    }
    __device__ __forceinline__ int scale(int j, int r) const {
        const int i = j >> 1;
        const uint32_t x = r ? sc.y : sc.x;
        return i < 5 ? six(x, i) : six(x >> 30 | ((r ? sc.z >> 16 : sc.z) & 0xffffu) << 2, i - 5);
    }
};

template <> struct Iq<Q4_K> {
    static constexpr int kHalves = 1, kFlush = 8; static constexpr bool kMins = true;
    uint4 q0, q1, q2, q3, s0, s1; float d[2], dm[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16); q2 = ld4(p + 1024 + lane * 16); q3 = ld4(p + 1536 + lane * 16);
        s0 = ld4(p + 2048 + (lane >> 2) * 16); s1 = ld4(p + 2176 + (lane >> 2) * 16);
    }
    __device__ __forceinline__ void open(int) {
        d[0] = h2f(s0.w & 0xffffu); dm[0] = h2f(s0.w >> 16); d[1] = h2f(s1.w & 0xffffu); dm[1] = h2f(s1.w >> 16);
    }
    template <int S> __device__ __forceinline__ void step(const uint32_t*, uint32_t (&a)[4]) const {
        const uint4& q = S < 2 ? q0 : S < 4 ? q1 : S < 6 ? q2 : q3;
        const uint32_t w0 = S & 1 ? q.z : q.x, w1 = S & 1 ? q.w : q.y;
        a[0] = w0 & 0x0f0f0f0fu; a[2] = (w0 >> 4) & 0x0f0f0f0fu; a[1] = w1 & 0x0f0f0f0fu; a[3] = (w1 >> 4) & 0x0f0f0f0fu;
    }
    __device__ __forceinline__ int scale(int j, int r) const {
        const uint4& s = r ? s1 : s0;
        const int i = j >> 1, b = 8 * (i & 3);
        return (int) (i < 4 ? (s.x >> b) & 63u : ((s.z >> b) & 15u) | ((s.x >> (b + 6)) & 3u) << 4);
    }
    __device__ __forceinline__ int min_scale(int j, int r) const {
        const uint4& s = r ? s1 : s0;
        const int i = j >> 1, b = 8 * (i & 3);
        return (int) (i < 4 ? (s.y >> b) & 63u : ((s.z >> (b + 4)) & 15u) | ((s.y >> (b + 6)) & 3u) << 4);
    }
};

// Q4_K with a fifth bit: a plane of the lanes' high bits, a byte a row and step
template <> struct Iq<Q5_K> {
    static constexpr int kHalves = 1, kFlush = 8; static constexpr bool kMins = true;
    uint4 q0, q1, q2, q3, h, s0, s1; float d[2], dm[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16); q2 = ld4(p + 1024 + lane * 16); q3 = ld4(p + 1536 + lane * 16);
        h = ld4(p + 2048 + lane * 16); s0 = ld4(p + 5 * 512 + (lane >> 2) * 16); s1 = ld4(p + 2688 + (lane >> 2) * 16);
    }
    __device__ __forceinline__ void open(int) {
        d[0] = h2f(s0.w & 0xffffu); dm[0] = h2f(s0.w >> 16); d[1] = h2f(s1.w & 0xffffu); dm[1] = h2f(s1.w >> 16);
    }
    __device__ __forceinline__ static uint32_t top(uint32_t nib) { return (((nib & 15u) * 0x204081u) & 0x01010101u) << 4; }
    template <int S> __device__ __forceinline__ void step(const uint32_t*, uint32_t (&a)[4]) const {
        const uint4& q = S < 2 ? q0 : S < 4 ? q1 : S < 6 ? q2 : q3;
        const uint32_t w0 = S & 1 ? q.z : q.x, w1 = S & 1 ? q.w : q.y, b = (&h.x)[S >> 1] >> (16 * (S & 1));
        a[0] = (w0 & 0x0f0f0f0fu) | top(b); a[2] = ((w0 >> 4) & 0x0f0f0f0fu) | top(b >> 4);
        a[1] = (w1 & 0x0f0f0f0fu) | top(b >> 8); a[3] = ((w1 >> 4) & 0x0f0f0f0fu) | top(b >> 12);
    }
    __device__ __forceinline__ int scale(int j, int r) const {
        const uint4& s = r ? s1 : s0;
        const int i = j >> 1, b = 8 * (i & 3);
        return (int) (i < 4 ? (s.x >> b) & 63u : ((s.z >> b) & 15u) | ((s.x >> (b + 6)) & 3u) << 4);
    }
    __device__ __forceinline__ int min_scale(int j, int r) const {
        const uint4& s = r ? s1 : s0;
        const int i = j >> 1, b = 8 * (i & 3);
        return (int) (i < 4 ? (s.y >> b) & 63u : ((s.z >> (b + 4)) & 15u) | ((s.y >> (b + 6)) & 3u) << 4);
    }
};

// Q4_K's planes, two of the high bits (a word a step: byte i has two bits of columns i and 4 + i of row g, then of row
// g + 8), a signed byte of scale per 16 columns
template <> struct Iq<Q6_K> {
    static constexpr int kHalves = 2, kFlush = 8; static constexpr bool kMins = false;
    uint4 q0, q1, q2, q3, h0, h1, s0, s1; uint32_t dw; float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16); q2 = ld4(p + 1024 + lane * 16); q3 = ld4(p + 1536 + lane * 16);
        h0 = ld4(p + 2048 + lane * 16); h1 = ld4(p + 5 * 512 + lane * 16);
        s0 = ld4(p + 6 * 512 + (lane >> 2) * 16); s1 = ld4(p + 3200 + (lane >> 2) * 16); dw = ld1(p + 3328 + (lane >> 2) * 4);
    }
    __device__ __forceinline__ void open(int) { d[0] = h2f(dw & 0xffffu); d[1] = h2f(dw >> 16); }
    // a code less 32: the top bit keeps the byte from borrowing
    __device__ __forceinline__ static uint32_t val(uint32_t lo, uint32_t hi) {
        return (((lo & 0x0f0f0f0fu) | (hi & 0x03030303u) << 4 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    }
    template <int S> __device__ __forceinline__ void step(const uint32_t*, uint32_t (&a)[4]) const {
        const uint4& q = S < 2 ? q0 : S < 4 ? q1 : S < 6 ? q2 : q3;
        const uint32_t w0 = S & 1 ? q.z : q.x, w1 = S & 1 ? q.w : q.y, h = (&(S < 4 ? h0 : h1).x)[S & 3];
        a[0] = val(w0, h); a[2] = val(w0 >> 4, h >> 2); a[1] = val(w1, h >> 4); a[3] = val(w1 >> 4, h >> 6);
    }
    __device__ __forceinline__ int scale(int j, int r) const { return (int) ((&(r ? s1 : s0).x)[j >> 2] << (24 - 8 * (j & 3))) >> 24; }
};

template <> struct Iq<Q2_0> {
    static constexpr int kHalves = 1, kFlush = 2; static constexpr bool kMins = false;
    uint4 q0, q1, sc; float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
        q0 = ld4(p + lane * 16); q1 = ld4(p + 512 + lane * 16); sc = ld4(p + 1024 + (lane >> 2) * 16);
    }
    __device__ __forceinline__ void open(int) {}
    __device__ __forceinline__ void open_part(int i) { d[0] = h2f((&sc.x)[i] & 0xffffu); d[1] = h2f((&sc.x)[i] >> 16); }
    // a code less one: the top bit keeps the byte from borrowing
    __device__ __forceinline__ static uint32_t val(uint32_t q) { return (((q & 0x03030303u) | 0x80808080u) - 0x01010101u) ^ 0x80808080u; }
    template <int S> __device__ __forceinline__ void step(const uint32_t*, uint32_t (&a)[4]) const {
        const uint32_t w = (&(S < 4 ? q0 : q1).x)[S & 3];
        a[0] = val(w); a[2] = val(w >> 2); a[1] = val(w >> 4); a[3] = val(w >> 6);
    }
    __device__ __forceinline__ int scale(int, int) const { return 1; }
};

template <> struct Iq<Q8_0> {
    static constexpr int kHalves = 1, kFlush = 1; static constexpr bool kMins = false;
    uint4 q[8], s0, s1; float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane) {
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = ld4(p + 512 * i + lane * 16);
        s0 = ld4(p + 4096 + (lane >> 2) * 16); s1 = ld4(p + 4224 + (lane >> 2) * 16);
    }
    __device__ __forceinline__ void open(int) {}
    __device__ __forceinline__ void open_part(int i) {
        d[0] = h2f(((&s0.x)[i >> 1] >> (16 * (i & 1))) & 0xffffu); d[1] = h2f(((&s1.x)[i >> 1] >> (16 * (i & 1))) & 0xffffu);
    }
    template <int S> __device__ __forceinline__ void step(const uint32_t*, uint32_t (&a)[4]) const {
        a[0] = q[S].x; a[2] = q[S].y; a[1] = q[S].z; a[3] = q[S].w;
    }
    __device__ __forceinline__ int scale(int, int) const { return 1; }
};

}  // namespace granite::kernels::iq
