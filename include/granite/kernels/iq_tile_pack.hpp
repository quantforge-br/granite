// include/granite/kernels/iq_tile_pack.hpp - GGUF weight blocks in the order iq_tile.cuh's lanes read them.
//
// pack_tile<TY> takes 16 rows by one unit of columns (256 values; 64 for the types whose blocks are 32 or 64 values) and
// writes the same number of bytes: tools/convert/iq_frag.py's order for the types it has, and for IQ4_NL and Q2_0 units
// of 64 columns, so that rows of a multiple of 64 values pack too:
//     IQ4_NL: [32 lanes][4 words] codes (lane 4 g + t: row g and row g + 8's columns 8 t .. + 7 of the unit's first 32,
//             then of its last 32, a nibble each), then [8 g][2 words] the fp16 scales of rows g and g + 8, a word per 32
//     Q2_0:   [32 lanes][2 words] codes (a word per 32 columns: byte i holds columns i and 4 + i of row g, then of row
//             g + 8, two bits each), then [8 g][1 word] the rows' fp16 scales
// Plain C++ for the host and the device alike.
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define GRANITE_TILE_FN __host__ __device__ inline
#else
#define GRANITE_TILE_FN inline
#endif

namespace granite::kernels::iq {

/// A type's unit: its columns and a row's bytes of them; cols 0 for a type with no order here.
struct TileUnit {
    int cols = 0, bytes = 0;
};
GRANITE_TILE_FN constexpr TileUnit tile_unit(int ty) {
    return ty == 16 ? TileUnit{256, 66} : ty == 17 ? TileUnit{256, 74} : ty == 18 ? TileUnit{256, 98} : ty == 19 ? TileUnit{256, 50} :
           ty == 21 ? TileUnit{256, 110} : ty == 22 ? TileUnit{256, 82} : ty == 20 ? TileUnit{64, 36} : ty == 42 ? TileUnit{64, 18} : TileUnit{};
}

namespace tile_detail {
GRANITE_TILE_FN uint32_t u16(const uint8_t* p) { return (uint32_t) p[0] | (uint32_t) p[1] << 8; }
GRANITE_TILE_FN uint32_t u32(const uint8_t* p) { return u16(p) | u16(p + 2) << 16; }
/// Word `w` of a lane that reads `n`: whole planes of four words a lane, then a plane of what is left.
GRANITE_TILE_FN uint32_t& lane_word(uint32_t* o, int n, int lane, int w) {
    const int p = w >> 2, k = n - 4 * p < 4 ? n - 4 * p : 4;
    return o[128 * p + lane * k + (w & 3)];
}
/// A step's 4-bit scales of rows g and g + 8 as two bits a lane: lanes t = 0, 1 the first row's, 2, 3 the second's.
GRANITE_TILE_FN uint32_t share(uint32_t l0, uint32_t l1, int t) { return ((t < 2 ? l0 : l1) >> (2 * (t & 1))) & 3u; }
}  // namespace tile_detail

/// `src`: row r's unit at src + r * row_bytes; `out`: 16 * tile_unit(TY).bytes bytes, not over `src`.
template <int TY>
GRANITE_TILE_FN void pack_tile(const uint8_t* src, size_t row_bytes, uint32_t* out) {
    using namespace tile_detail;
    constexpr TileUnit U = tile_unit(TY);
    static_assert(U.cols > 0, "a type with a tile order");
    for (int i = 0; i < 4 * U.bytes; ++i) out[i] = 0;
    for (int g = 0; g < 8; ++g) {
        const uint8_t* const a = src + (size_t) g * row_bytes;
        const uint8_t* const b = src + (size_t) (g + 8) * row_bytes;
        for (int t = 0; t < 4; ++t) {
            const int lane = 4 * g + t;
            if constexpr (TY == 20) {
                for (int s = 0; s < 2; ++s)
                    for (int r = 0; r < 2; ++r) {
                        const uint8_t* q = (r ? b : a) + 18 * s + 2;   // values 0..15 the low nibbles, 16..31 the high
                        uint32_t w = 0;
                        for (int i = 0; i < 8; ++i) {
                            const int c = 8 * t + i;
                            w |= (uint32_t) ((q[c & 15] >> (c & 16 ? 4 : 0)) & 15) << (4 * i);
                        }
                        lane_word(out, 4, lane, 2 * s + r) = w;
                    }
            } else if constexpr (TY == 42) {
                for (int s = 0; s < 2; ++s) {
                    uint32_t w = 0;
                    for (int r = 0; r < 2; ++r) {
                        const uint8_t* q = (r ? b : a) + 2 + 8 * s + 2 * t;
                        for (int i = 0; i < 8; ++i) w |= (uint32_t) ((q[i >> 2] >> (2 * (i & 3))) & 3) << (8 * (i & 3) + 4 * r + 2 * (i >> 2));
                    }
                    out[2 * lane + s] = w;
                }
            } else {
                uint32_t f[8] = {};   // IQ1_S: a step's 24 bits
                uint32_t high = 0;    // IQ3_S, IQ2_S: a step's four bits
                for (int s = 0; s < 8; ++s) {
                    if constexpr (TY == 21 || TY == 18) {
                        const uint8_t *qa = a + 2 + 8 * s + 2 * t, *qb = b + 2 + 8 * s + 2 * t;
                        lane_word(out, TY == 21 ? 13 : 12, lane, s) = u16(qa) | u16(qb) << 16;
                        uint32_t h;
                        if constexpr (TY == 21) {
                            h = (uint32_t) a[74 + 4 * s + t] | (uint32_t) b[74 + 4 * s + t] << 8;
                            high |= (((uint32_t) a[66 + s] >> (2 * t)) & 3u) << (4 * s) | (((uint32_t) b[66 + s] >> (2 * t)) & 3u) << (4 * s + 2);
                        } else {
                            const uint32_t xa = u32(a + 66 + 4 * s), xb = u32(b + 66 + 4 * s);
                            h = ((xa >> (7 * t)) & 127u) | ((xb >> (7 * t)) & 127u) << 7 | share(xa >> 28, xb >> 28, t) << 14;
                        }
                        lane_word(out, TY == 21 ? 13 : 12, lane, 8 + (s >> 1)) |= h << (16 * (s & 1));
                    } else if constexpr (TY == 16) {
                        const uint32_t xa = u32(a + 2 + 8 * s + 4), xb = u32(b + 2 + 8 * s + 4), n = share(xa >> 28, xb >> 28, t);
                        const uint32_t ha = (uint32_t) a[2 + 8 * s + t] | ((xa >> (7 * t)) & 127u) << 8 | (n & 1u) << 15;
                        const uint32_t hb = (uint32_t) b[2 + 8 * s + t] | ((xb >> (7 * t)) & 127u) << 8 | (n >> 1) << 15;
                        lane_word(out, 8, lane, s) = ha | hb << 16;
                    } else if constexpr (TY == 17) {
                        lane_word(out, 8, lane, s) = u16(a + 2 + 8 * s + 2 * t) | u16(b + 2 + 8 * s + 2 * t) << 16;
                    } else if constexpr (TY == 22) {
                        const uint32_t ha = (uint32_t) a[2 + 4 * s + t] | (uint32_t) a[34 + 4 * s + t] << 8;
                        const uint32_t hb = (uint32_t) b[2 + 4 * s + t] | (uint32_t) b[34 + 4 * s + t] << 8;
                        lane_word(out, 9, lane, s) = ha | hb << 16;
                        high |= (((uint32_t) a[66 + s] >> (2 * t)) & 3u) << (4 * s) | (((uint32_t) b[66 + s] >> (2 * t)) & 3u) << (4 * s + 2);
                    } else {   // IQ1_S
                        const uint32_t ha = u16(a + 34 + 2 * s), hb = u16(b + 34 + 2 * s);
                        f[s] = ((uint32_t) a[2 + 4 * s + t] | ((ha >> (3 * t)) & 7u) << 8) |
                               ((uint32_t) b[2 + 4 * s + t] | ((hb >> (3 * t)) & 7u) << 8) << 11 | share(ha >> 12, hb >> 12, t) << 22;
                    }
                }
                if constexpr (TY == 21) lane_word(out, 13, lane, 12) = high;
                if constexpr (TY == 22) lane_word(out, 9, lane, 8) = high;
                if constexpr (TY == 19) {
                    for (int s = 0; s < 3; ++s) lane_word(out, 6, lane, s) = f[s] | ((f[4] >> (8 * s)) & 255u) << 24;
                    lane_word(out, 6, lane, 3) = f[3] | (f[7] >> 16) << 24;
                    lane_word(out, 6, lane, 4) = f[5] | (f[7] & 255u) << 24;
                    lane_word(out, 6, lane, 5) = f[6] | ((f[7] >> 8) & 255u) << 24;
                }
            }
        }
        // what a pair of rows shares, after the lanes' planes
        uint32_t* const tail = out + 4 * U.bytes;
        if constexpr (TY == 20) {
            for (int s = 0; s < 2; ++s) tail[-16 + 2 * g + s] = u16(a + 18 * s) | u16(b + 18 * s) << 16;
        } else {
            tail[-8 + g] = u16(a) | u16(b) << 16;
            if constexpr (TY == 21) {
                tail[-24 + 2 * g] = u32(a + 106);
                tail[-24 + 2 * g + 1] = u32(b + 106);
            } else if constexpr (TY == 17 || TY == 22) {
                constexpr int at = TY == 17 ? 66 : 74;
                for (int k = 0; k < 2; ++k) {
                    tail[-40 + 4 * g + k] = u32(a + at + 4 * k);
                    tail[-40 + 4 * g + 2 + k] = u32(b + at + 4 * k);
                }
            }
        }
    }
}

}  // namespace granite::kernels::iq
