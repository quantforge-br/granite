#pragma once
// src/models/mistral5/kernels/experts.cuh - what the routed experts' two kernels share: the IQ formats as pieces, and a lane's
// part of a piece decoded into its registers. A window's kernel is in experts.cu, a prompt chunk's in experts_chunk.cu.
//
// A weight is u d (2 s + 1) m: its 256-value block's FP16 d, a 4-bit s of its 32 or 16 values, the format's unit u and a
// codebook magnitude m with a sign. The signed magnitudes are int8 operands and so are the activations, 128 of them under
// one scale (I8Rows), so 128 values add up in int32, each product of 32 (or 16) times its 2 s + 1. The sum enters the
// block's fp32 part times the activations' scale; the block's parts of a row, times u d, are added in their order. An entry's
// values depend on its own activations alone, so a window's row and a prompt chunk's rows get the same bits.
#include "granite/models/mistral5/kernels.hpp"
#include "i8_group.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "granite/ggml/ggml_common.h"

#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {

/// expert_rows for more entries than a window has (experts_chunk.cu).
void expert_chunk(const ExpertRun& r, const I8Rows& x, const I8Rows& hidden, float* out, cudaStream_t stream);

namespace {

enum Iq { kIq2xxs = 16, kIq3xxs = 18, kIq3s = 21, kIq2s = 22 };   // ggml's types

// A format's block, its unit, its codebook's indices and the words of its table: four int8 values under their signs an entry,
// what a lane takes of an index.
template <int F>
struct Format;
template <> struct Format<kIq3xxs> { static constexpr int bytes = sizeof(block_iq3_xxs), indices = 256, table = 256 * 16; static constexpr float unit = 0.25f; };
template <> struct Format<kIq3s> { static constexpr int bytes = sizeof(block_iq3_s), indices = 512, table = 512 * 16; static constexpr float unit = 1.0f; };
template <> struct Format<kIq2xxs> { static constexpr int bytes = sizeof(block_iq2_xxs), indices = 256, table = 2 * 256 * 16; static constexpr float unit = 0.125f; };
template <> struct Format<kIq2s> { static constexpr int bytes = sizeof(block_iq2_s), indices = 1024, table = 2 * 1024; static constexpr float unit = 0.125f; };
static_assert(Format<kIq2xxs>::bytes == expert_block_bytes(kIq2xxs) && Format<kIq3xxs>::bytes == expert_block_bytes(kIq3xxs) &&
                  Format<kIq3s>::bytes == expert_block_bytes(kIq3s) && Format<kIq2s>::bytes == expert_block_bytes(kIq2s),
              "the blocks this reads");

// expert_order's piece: sixteen rows' blocks, 16 bytes(F) in all. Group s is a block's values 32 s to 32 s + 31; lane 4 g + t
// takes values 4 t to 4 t + 3 (h = 0) and 16 + 4 t to 19 + 4 t (h = 1) of rows g and g + 8, and q = 2 g + t / 2 is its pair of
// lanes. Field i = 2 s + h of a row is what the lane, or the pair, has of those values, row g + 8's fields after row g's:
//   IQ3_S: a lane's 13 bits: the four signs, then the index.
//   IQ3_XXS: a lane's 11 bits: three signs, then the index. The pair's word of a row: bit i the parity of the four signs,
//     which is the same for both lanes, then the scales of groups 4 (t / 2) to 4 (t / 2) + 3, 4 bits each.
//   IQ2_XXS: a pair's 15 bits: three signs of its first lane, the index, the parity, three signs of its second lane; after a
//     row's fields, the scales as above.
//   IQ2_S: a pair's 18 bits: the four signs of its first lane, the index, those of its second lane.
// Then the IQ3_S and IQ2_S scales, 4 bits a group (IQ2_S: a half group), and the FP16 d, rows g and g + 8 together.
constexpr int kPieceRows = 16;
template <int F>
struct Fields {
    static constexpr bool pair = F == kIq2xxs || F == kIq2s;
    static constexpr int bits = F == kIq3s ? 13 : F == kIq3xxs ? 11 : F == kIq2xxs ? 15 : 18;
    static constexpr int row = F == kIq2xxs ? 256 : 16 * bits, words = 2 * row / 32;   // a row's bits, two rows' words
    static constexpr int vectors = words / 4, rest = words % 4;
    static constexpr int after = 4 * words * (pair ? 16 : 32);                          // the bytes of them all
    static constexpr int scales = F == kIq3s || F == kIq2s ? after : F == kIq3xxs ? after + 128 : after;
    static constexpr int d = scales + (F == kIq3s ? 64 : F == kIq2s ? 128 : 0);
    static_assert(d + 32 == 16 * Format<F>::bytes);
};
/// Where word w of owner o (a lane or a pair of them) is: whole vectors of all the owners, then a pair of words, then one.
template <int F>
__device__ __forceinline__ constexpr int word_at(int w, int o) {
    constexpr int owners = Fields<F>::pair ? 16 : 32, v = Fields<F>::vectors, two = Fields<F>::rest & 2;
    if (w < 4 * v) return 16 * owners * (w / 4) + 16 * o + 4 * (w % 4);
    if (w < 4 * v + two) return 16 * owners * v + 8 * o + 4 * (w - 4 * v);
    return 16 * owners * v + 4 * two * owners + 4 * o;
}
/// d = a b: sixteen rows of 32 int8 against eight columns.
__device__ __forceinline__ void mma_s8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
// Four magnitudes (1 to 127) under four sign bits.
__device__ __forceinline__ uint32_t with_signs(uint32_t m, uint32_t n) {
    const uint32_t s = (n * 0x00204081u) & 0x01010101u;
    return (m ^ (s * 255u)) + s;
}
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// The table a lane's fields point into, from the codebook. With the signs, which lie lowest, since a file's
// indices favour some banks: IQ3_S's [index][signs], and of the three signs a field keeps and their parity, IQ3_XXS's
// [parity][index][signs] and IQ2_XXS's, a half a lane of the pair, as its fields lie.
// IQ2_S's has the magnitudes alone, a half a lane.
template <int F>
__device__ __forceinline__ void table_part(uint32_t* table, int tid, int T) {
#pragma unroll 1
    for (int i = tid; i < Format<F>::indices; i += T) {
        uint32_t m[2] = {};
        if constexpr (F == kIq3xxs) m[0] = iq3xxs_grid[i];
        else if constexpr (F == kIq3s) m[0] = iq3s_grid[i];
        else {
            const uint2 v = reinterpret_cast<const uint2*>(F == kIq2xxs ? (const void*) iq2xxs_grid : (const void*) iq2s_grid)[i];
            m[0] = v.x, m[1] = v.y;
        }
        if constexpr (F == kIq2s) table[i] = m[0], table[1024 + i] = m[1];
        else
#pragma unroll
            for (uint32_t n = 0; n < 16; ++n) {
                const uint32_t all = (n & 7u) | (__popc(n) & 1u) << 3;   // of three signs and the four's parity
                if constexpr (F == kIq3s) table[i << 4 | n] = with_signs(m[0], n);
                else if constexpr (F == kIq3xxs) table[(n >> 3) << 11 | i << 3 | (n & 7u)] = with_signs(m[0], all);
                else table[(n >> 3) << 11 | i << 3 | (n & 7u)] = with_signs(m[0], all),
                     table[4096 | (n & 7u) << 9 | (n >> 3) << 8 | i] = with_signs(m[1], all);
            }
    }
}

// What a lane reads of a piece.
template <int F>
struct Raw {
    using L = Fields<F>;
    uint4 v[L::vectors];
    uint2 two;
    uint32_t one, d;
    uint2 tail;      // IQ3_XXS's parities and scales, IQ3_S's scales
    uint4 halves;    // IQ2_S's
    __device__ __forceinline__ void load(const uint8_t* piece, int lane) {
        const int o = L::pair ? lane >> 1 : lane, g = lane >> 2;
#pragma unroll
        for (int i = 0; i < L::vectors; ++i) v[i] = __ldg(reinterpret_cast<const uint4*>(piece + word_at<F>(4 * i, o)));
        if constexpr (L::rest & 2) two = __ldg(reinterpret_cast<const uint2*>(piece + word_at<F>(4 * L::vectors, o)));
        if constexpr (L::rest & 1) one = __ldg(reinterpret_cast<const uint32_t*>(piece + word_at<F>(L::words - 1, o)));
        if constexpr (F == kIq3xxs) tail = __ldg(reinterpret_cast<const uint2*>(piece + L::after) + (lane >> 1));
        if constexpr (F == kIq3s) tail = __ldg(reinterpret_cast<const uint2*>(piece + L::scales) + g);
        if constexpr (F == kIq2s) halves = __ldg(reinterpret_cast<const uint4*>(piece + L::scales) + g);
        d = __ldg(reinterpret_cast<const uint32_t*>(piece + L::d) + g);
    }
    __device__ __forceinline__ uint32_t at(int i) const {
        if (i < 4 * L::vectors) return word(v[i / 4], i % 4);
        if (i < 4 * L::vectors + (L::rest & 2)) return i % 4 ? two.y : two.x;
        return (L::rest & 1) && i == L::words - 1 ? one : 0u;
    }
    /// Field i of row g + 8 h8, with the next one's bits above it.
    __device__ __forceinline__ uint32_t field(int h8, int i) const {
        const int b = L::row * h8 + L::bits * i;
        return (b & 31) + L::bits <= 32 ? at(b >> 5) >> (b & 31) : __funnelshift_r(at(b >> 5), at((b >> 5) + 1), b & 31);
    }
};
// A lane's part of a row's block: of each 32-value group sb its values 4 t .. 4 t + 3 and 16 + 4 t .. 19 + 4 t, the groups'
// scales s (IQ2_S: one a half) and u d.
template <int F>
struct Part {
    uint32_t w[8][2], s[F == kIq2s ? 2 : 1];
    float d;
    __device__ __forceinline__ int odd(int sb, int half) const {
        const int at = F == kIq2s ? 8 * (sb & 3) + 4 * half : 4 * sb;
        const uint32_t v = s[F == kIq2s ? sb >> 2 : 0];
        return (int) (((at ? v >> (at - 1) : v << 1) & 30u) | 1u);
    }
};
template <int F>
__device__ __forceinline__ void decode(const Raw<F>& r, int h8, int t, const uint32_t* table, Part<F>& o) {
    o.d = Format<F>::unit * __half2float(__ushort_as_half((uint16_t) (r.d >> (16 * h8))));
    const uint32_t tail = h8 ? r.tail.y : r.tail.x;
    const uint32_t* const mine = table + (t & 1) * (F == kIq2s ? 1024 : F == kIq2xxs ? 4096 : 0);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t f = r.field(h8, i);
        uint32_t& w = o.w[i >> 1][i & 1];
        if constexpr (F == kIq3s) w = table[f & 0x1FFFu];
        else if constexpr (F == kIq3xxs) w = table[(f & 0x7FFu) | ((i <= 11 ? tail << (11 - i) : tail >> (i - 11)) & 0x800u)];
        else if constexpr (F == kIq2xxs) w = mine[(f >> (3 * (t & 1))) & 0xFFFu];
        else w = with_signs(mine[(f >> 4) & 1023u], (f >> (14 * (t & 1))) & 15u);
    }
    if constexpr (F == kIq3s) o.s[0] = tail;
    else if constexpr (F == kIq2s) o.s[0] = h8 ? r.halves.z : r.halves.x, o.s[1] = h8 ? r.halves.w : r.halves.y;
    else {   // the pair of lanes beside holds the other four groups'
        const uint32_t mine4 = (F == kIq3xxs ? tail : r.at(8 * h8 + 7)) >> 16, theirs = __shfl_xor_sync(0xffffffffu, mine4, 2);
        o.s[0] = t & 2 ? theirs | mine4 << 16 : mine4 | theirs << 16;
    }
}

/// A plan's arrays (ExpertRun) and the sizes they have at most.
struct Plan {
    const unsigned long long* ptr;
    const int32_t *start, *n_groups, *ent;
    int groups, entries;
};
/// The warp's 128 rows of an entry (lane l has 4 l to 4 l + 3) through the squared ReLU, into group `group` of y.
__device__ __forceinline__ void hidden_group(float (&v)[4], float cap, int lane, const I8Rows& y, size_t group) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float r = fmaxf(cap * tanhf(v[i] / cap), 0.0f);
        v[i] = __fmul_rn(r, r);
    }
    i8_group(v, lane, y.q + 32 * group, y.s + group);
}
void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace
}  // namespace granite::models::mistral5
