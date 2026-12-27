// tests/kernels/iq_tiles.hpp - a weight of a GGUF matrix in tiles of 16 rows by 256 columns, for tests: read on the host from the
// packed bytes one value at a time, from the layout's description (tools/convert/iq_frag.py) and the format's own tables. It
// shares nothing with the kernels' decoders. Include it from one file of a program: ggml's tables come with it.
#pragma once

#ifndef GGML_COMMON_IMPL_CPP
#define GGML_COMMON_IMPL_CPP
#endif
#include "granite/ggml/ggml_common.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace granite::iq_tiles {

inline double half(uint32_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return h & 0x8000 ? -v : v;
}

enum { Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ3_S = 21, IQ2_S = 22,
       IQ4_XS = 23, IQ1_M = 29, Q1_0 = 41, Q2_0 = 42, IQ3_XXS_SIGNED = 82, IQ3_S_SIGNED = 85 };
// A tile of 16 rows and 256 columns as packed: a lane's words are planes of four (the last plane what is left), then come
// the words a pair of rows shares.
struct Packed {
    const uint8_t* p;
    int row, col, words;   // words: a lane's
    int g() const { return row & 7; }
    int r() const { return row >> 3; }
    int step() const { return col >> 5; }
    int t() const { return (col & 31) >> 3; }
    int c() const { return col & 7; }
    static uint32_t u32(const uint8_t* q) { uint32_t v; std::memcpy(&v, q, 4); return v; }
    uint32_t lane_word(int i, int lane_t) const {
        const int plane = i / 4, width = std::min(4, words - 4 * plane);
        return u32(p + 512 * plane + (4 * g() + lane_t) * 4 * width + 4 * (i & 3));
    }
    uint32_t lane(int i) const { return lane_word(i, t()); }
    // word i of the pair of rows' `n`, `before` words a pair after the lanes'
    uint32_t pair(int before, int n, int i) const { return u32(p + words * 128 + before * 32 + g() * n * 4 + 4 * i); }
    uint32_t half16(uint32_t w, int i) const { return (w >> (16 * i)) & 0xffff; }
    // two bits a lane: a row's nibble from the lanes 2 r and 2 r + 1
    template <class F> int split(F&& two) const { return two(2 * r()) | two(2 * r() + 1) << 2; }
    int sign7(uint32_t s) const {
        const int bit = c() < 7 ? (s >> c()) & 1 : std::popcount(s & 127) & 1;
        return bit ? -1 : 1;
    }
    // field f of the lane's, `bits` wide, one after the other from its first word's lowest bit
    uint32_t field(int f, int bits) const {
        const int at = f * bits, i = at / 32;
        const uint64_t w = lane(i) | (i + 1 < words ? (uint64_t) lane(i + 1) << 32 : 0);
        return (uint32_t) (w >> (at % 32)) & ((1u << bits) - 1);
    }
    uint32_t six24(int s) const {
        if (s < 4) return lane(s) & 0xffffff;
        if (s == 4) return lane(0) >> 24 | lane(1) >> 24 << 8 | lane(2) >> 24 << 16;
        if (s < 7) return lane(s - 1) & 0xffffff;
        return lane(4) >> 24 | lane(5) >> 24 << 8 | lane(3) >> 24 << 16;
    }
};
inline int words_of(int ty) {
    switch (ty) {
        case Q8_0: return 32;
        case Q4_K: case IQ4_XS: return 16;
        case IQ3_S: case IQ3_S_SIGNED: return 13;
        case Q3_K: case IQ3_XXS: case IQ3_XXS_SIGNED: return 12;
        case IQ2_S: return 9;
        case IQ1_S: case IQ1_M: return 6;
        case Q1_0: return 4;
        default: return 8;
    }
}
inline int byte_of(uint64_t v, int i) { return (int) ((v >> (8 * i)) & 255); }
inline int one_bit(uint32_t i, int c) { return (int8_t) (iq1s_grid[i] >> (8 * c)); }

inline double value(int ty, const uint8_t* tile, int row, int col) {
    const Packed k{tile, row, col, words_of(ty)};
    const int s = k.step(), r = k.r(), c = k.c(), j = col >> 4;
    const auto fine = [&](uint32_t lo, uint32_t hi) { return (int) (((j < 8 ? lo : hi) >> (4 * (j & 7))) & 15); };
    switch (ty) {
        case IQ3_S: {
            const int q = 2 * r + (c >> 2);
            const uint32_t i = ((k.lane(s) >> (8 * q)) & 255) | ((k.lane(12) >> (4 * s + q)) & 1) << 8;
            const int neg = (k.lane(8 + s / 2) >> (16 * (s & 1) + 8 * r + c)) & 1;
            const int ls = (k.pair(0, 2, r) >> (4 * s)) & 15;
            return half(k.half16(k.pair(2, 1, 0), r)) * (2 * ls + 1) * byte_of(iq3s_grid[i], c & 3) * (neg ? -1 : 1);
        }
        case IQ3_XXS: {
            const uint32_t i = (k.lane(s) >> (8 * (2 * r + (c >> 2)))) & 255;
            const int ls = k.split([&](int t) { return (int) (k.half16(k.lane_word(8 + s / 2, t), s & 1) >> 14); });
            return half(k.half16(k.pair(0, 1, 0), r)) * 0.25 * (2 * ls + 1) * byte_of(iq3xxs_grid[i], c & 3) *
                   k.sign7(k.half16(k.lane(8 + s / 2), s & 1) >> (7 * r));
        }
        case IQ3_XXS_SIGNED: case IQ3_S_SIGNED: {
            const bool nine = ty == IQ3_S_SIGNED;
            const uint32_t f = k.field(4 * s + 2 * r + (c >> 2), nine ? 13 : 12), i = f & (nine ? 511 : 255);
            const int neg = (f >> ((nine ? 9 : 8) + (c & 3))) & 1, ls = (k.pair(0, 2, r) >> (4 * s)) & 15;
            return half(k.half16(k.pair(2, 1, 0), r)) * (nine ? 1.0 : 0.25) * (2 * ls + 1) *
                   byte_of(nine ? iq3s_grid[i] : iq3xxs_grid[i], c & 3) * (neg ? -1 : 1);
        }
        case IQ2_XXS: {
            const uint32_t w = k.half16(k.lane(s), r);
            const int ls = k.split([&](int t) { const uint32_t x = k.lane_word(s, t); return (int) ((x >> 15 & 1) | (x >> 31) << 1); });
            return half(k.half16(k.pair(0, 1, 0), r)) * 0.125 * (2 * ls + 1) * byte_of(iq2xxs_grid[w & 255], c) * k.sign7(w >> 8);
        }
        case IQ2_XS: {
            const uint32_t w = k.half16(k.lane(s), r);
            return half(k.half16(k.pair(4, 1, 0), r)) * 0.125 * (2 * fine(k.pair(0, 4, 2 * r), k.pair(0, 4, 2 * r + 1)) + 1) *
                   byte_of(iq2xs_grid[w & 511], c) * k.sign7(w >> 9);
        }
        case IQ2_S: {
            const uint32_t w = k.half16(k.lane(s), r), i = (w & 255) | ((k.lane(8) >> (4 * s + 2 * r)) & 3) << 8;
            return half(k.half16(k.pair(4, 1, 0), r)) * 0.125 * (2 * fine(k.pair(0, 4, 2 * r), k.pair(0, 4, 2 * r + 1)) + 1) *
                   byte_of(iq2s_grid[i], c) * ((w >> (8 + c)) & 1 ? -1 : 1);
        }
        case IQ1_S: {
            const uint32_t f = k.six24(s);
            Packed o = k;
            const int n = k.split([&](int t) { o.col = (col & ~31) + 8 * t; return (int) (o.six24(s) >> 22); });
            return half(k.half16(k.pair(0, 1, 0), r)) * (2 * (n & 7) + 1) * (one_bit((f >> (11 * r)) & 2047, c) + (n & 8 ? -0.125 : 0.125));
        }
        case IQ1_M: {
            const uint32_t f = (k.six24(s) >> (12 * r)) & 4095, a = k.pair(0, 4, 2 * r), b = k.pair(0, 4, 2 * r + 1);
            const uint32_t u[4] = {a & 0xffff, a >> 16, b & 0xffff, b >> 16};
            const double d = half(u[0] >> 12 | u[1] >> 12 << 4 | u[2] >> 12 << 8 | u[3] >> 12 << 12);
            return d * (2 * ((u[j >> 2] >> (3 * (j & 3))) & 7) + 1) * (one_bit(f & 2047, c) + (f >> 11 ? -0.125 : 0.125));
        }
        case Q2_0:
            return half(k.half16(k.pair(0, 4, s >> 1), r)) * ((int) ((k.lane(s) >> (8 * (c & 3) + 2 * (2 * r + (c >> 2)))) & 3) - 1);
        case Q1_0:   // a bit a value, a byte a row and step
            return half(k.half16(k.pair(0, 2, r), s >> 2)) * ((k.lane(s >> 1) >> (16 * (s & 1) + 8 * r + c)) & 1 ? 1 : -1);
        case Q2_K: {
            const int q = (k.lane(s) >> (8 * (c & 3) + 2 * (2 * r + (c >> 2)))) & 3;
            const uint32_t b = k.pair(4 * r, 4, j >> 2) >> (8 * (j & 3)), d = k.pair(8, 2, r);
            return half(d & 0xffff) * (b & 15) * q - half(d >> 16) * ((b >> 4) & 15);
        }
        case Q3_K: {
            int q = (k.lane(s) >> (8 * (c & 3) + 2 * (2 * r + (c >> 2)))) & 3;
            q -= 4 * (int) ((k.lane(8 + s / 2) >> (4 * (s & 1) + 8 * (c & 3) + 2 * r + (c >> 2))) & 1);
            const auto w = [&](int i) { return r ? k.pair(4, 3, i) : k.pair(0, 4, i); };
            uint32_t l = j < 15 ? (w(j / 5) >> (6 * (j % 5))) & 63 : w(0) >> 30 | w(1) >> 30 << 2 | w(2) >> 30 << 4;
            return half(k.half16(k.pair(0, 4, 3), r)) * ((int) l - (l & 32 ? 64 : 0)) * q;
        }
        case IQ4_XS: {
            const int q = (k.lane(2 * s + r) >> (4 * c)) & 15;
            const uint32_t x = k.pair(0, 4, r), y = x >> 30 | k.half16(k.pair(0, 4, 2), r) << 2;
            const uint32_t l = s < 5 ? (x >> (6 * s)) & 63 : (y >> (6 * (s - 5))) & 63;
            return half(k.half16(k.pair(0, 4, 3), r)) * ((int) l - (l & 32 ? 64 : 0)) * kvalues_iq4nl[q];
        }
        case Q4_K: {
            const int q = (k.lane(2 * s + r) >> (8 * (c & 3) + 4 * (c >> 2))) & 15, b = 8 * (s & 3);
            const uint32_t d = k.pair(4 * r, 4, 0) >> b, m = k.pair(4 * r, 4, 1) >> b, h = k.pair(4 * r, 4, 2) >> b, u = k.pair(4 * r, 4, 3);
            const int sc = s < 4 ? d & 63 : (h & 15) | ((d >> 6) & 3) << 4, mn = s < 4 ? m & 63 : ((h >> 4) & 15) | ((m >> 6) & 3) << 4;
            return half(u & 0xffff) * sc * q - half(u >> 16) * mn;
        }
        case Q8_0:
            return half(k.half16(k.pair(4 * r, 4, s >> 1), s & 1)) * (int8_t) (k.lane(4 * s + 2 * r + (c >> 2)) >> (8 * (c & 3)));
    }
    return NAN;
}

// Bytes of a tile: ggml's of a block of 256 values, 16 times.
inline size_t tile_size(int ty) {
    switch (ty) {
        case Q8_0: return 16 * 272;
        case Q2_K: return 16 * 84;
        case Q3_K: return 16 * 110;
        case Q4_K: return 16 * 144;
        case IQ2_XXS: return 16 * 66;
        case IQ2_XS: return 16 * 74;
        case IQ3_XXS: return 16 * 98;
        case IQ1_S: return 16 * 50;
        case IQ3_S: return 16 * 110;
        case IQ2_S: return 16 * 82;
        case IQ4_XS: return 16 * 136;
        case IQ1_M: return 16 * 56;
        case Q1_0: return 16 * 36;
        case Q2_0: return 16 * 72;
        case IQ3_XXS_SIGNED: return 16 * 102;
        case IQ3_S_SIGNED: return 16 * 110;
    }
    return 0;
}

// Random bytes with scales a model could hold: what every type keeps in FP16 lands near 2^-10.
inline std::vector<uint8_t> weights(int ty, int64_t rows, int64_t K, std::mt19937& rng) {
    std::vector<uint8_t> w((size_t) (rows / 16 * (K / 256)) * tile_size(ty));
    for (uint8_t& b : w) b = (uint8_t) rng();
    const size_t tile = tile_size(ty), lanes = (size_t) words_of(ty) * 128;
    const auto fp16 = [&](uint8_t* p) { const uint16_t h = (uint16_t) (0x1400 | (rng() & 0x3ff)); std::memcpy(p, &h, 2); };
    for (size_t at = 0; at < w.size(); at += tile)
        for (int g = 0; g < 8; ++g) {
            uint8_t* s = w.data() + at + lanes;
            const auto pair = [&](int before, int n, int i) { return s + before * 32 + g * n * 4 + 4 * i; };
            switch (ty) {
                case IQ3_S: case IQ3_S_SIGNED: case IQ3_XXS_SIGNED: fp16(pair(2, 1, 0)); fp16(pair(2, 1, 0) + 2); break;
                case IQ3_XXS: case IQ2_XXS: case IQ1_S: fp16(pair(0, 1, 0)); fp16(pair(0, 1, 0) + 2); break;
                case IQ2_XS: case IQ2_S: fp16(pair(4, 1, 0)); fp16(pair(4, 1, 0) + 2); break;
                case IQ1_M:
                    for (int r = 0; r < 2; ++r) {
                        const uint16_t h = (uint16_t) (0x1400 | (rng() & 0x3ff));
                        for (int i = 0; i < 4; ++i) {
                            uint8_t* top = pair(0, 4, 2 * r) + 2 * i + 1;
                            *top = (uint8_t) ((*top & 15) | ((h >> (4 * i)) & 15) << 4);
                        }
                    }
                    break;
                case Q2_0: for (int i = 0; i < 8; ++i) fp16(pair(0, 4, 0) + 2 * i); break;
                case Q1_0: for (int i = 0; i < 4; ++i) fp16(pair(0, 2, 0) + 2 * i); break;
                case Q2_K: for (int i = 0; i < 4; ++i) fp16(pair(8, 2, 0) + 2 * i); break;
                case Q3_K: case IQ4_XS: fp16(pair(0, 4, 3)); fp16(pair(0, 4, 3) + 2); break;
                case Q4_K: for (int r = 0; r < 2; ++r) { fp16(pair(4 * r, 4, 3)); fp16(pair(4 * r, 4, 3) + 2); } break;
                case Q8_0: for (int r = 0; r < 2; ++r) for (int i = 0; i < 8; ++i) fp16(pair(4 * r, 4, 0) + 2 * i); break;
            }
        }
    return w;
}

}  // namespace granite::iq_tiles
