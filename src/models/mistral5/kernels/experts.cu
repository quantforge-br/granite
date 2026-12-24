// src/models/mistral5/kernels/experts.cu - the routed experts' IQ rows on the integer tensor cores
// (granite/models/mistral5/kernels.hpp).
//
// A weight is u d (2 s + 1) m: its 256-value block's FP16 d, a 4-bit s of its 32 or 16 values, the format's unit u and a
// codebook magnitude m with a sign. The signed magnitudes are int8 operands and so are the activations, 128 of them under
// one scale (I8Rows), so 128 values add up in int32, each product of 32 (or 16) times its 2 s + 1. The sum enters the
// block's fp32 part times the activations' scale; the block's parts of a row, times u d, are added in their order. An entry's
// values depend on its own activations alone, so a window's row and a prompt chunk's rows get the same bits.
//
// A piece is a 256-value block of sixteen rows, in the order of expert_order: what a lane reads of it lies in whole vectors,
// so its weights go straight into registers. A block of threads goes through its pieces of the plan with the next ones'
// weights and activations on their way while one computes.
#include "granite/models/mistral5/kernels.hpp"
#include "i8_group.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "granite/ggml/ggml_common.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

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
//   IQ3_S: a lane's 13 bits: the index, then the four signs.
//   IQ3_XXS: a lane's 11 bits: the index, then three signs. The pair's word of a row: bit i the parity of the four signs,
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
__device__ __forceinline__ uint32_t word2(const uint8_t* p) {   // a 2-byte aligned word
    const auto* a = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) a[0] | ((uint32_t) a[1] << 16);
}
/// Lane `lane`'s part of a piece from the file's blocks (row r's at in + r * stride) to `out`.
template <int F>
__device__ __forceinline__ void piece_order(const uint8_t* in, int stride, uint8_t* out, int lane) {
    using L = Fields<F>;
    constexpr bool iq3 = F == kIq3xxs || F == kIq3s, xxs = F == kIq3xxs || F == kIq2xxs;
    const int g = lane >> 2, t = lane & 3, l = t >> 1, q = 2 * g + l;
    if (L::pair && (t & 1)) return;
    uint32_t w[L::words + 1] = {}, tail[2] = {}, sc[4] = {}, d = 0;
    const auto put = [&](int at, uint32_t v) {
        w[at >> 5] |= v << (at & 31);
        if (at & 31) w[(at >> 5) + 1] |= v >> (32 - (at & 31));
    };
    for (int h8 = 0; h8 < 2; ++h8) {   // row g, then row g + 8
        const uint8_t* b = in + (size_t) (g + 8 * h8) * stride;
        for (int i = 0; i < 16; ++i) {
            const int s = i >> 1, h = i & 1, at = L::row * h8 + L::bits * i;
            uint32_t n;   // the signs of the pair's eight values
            if constexpr (xxs) {   // a file keeps seven: the eighth makes their number even
                const uint32_t v = (word2(F == kIq3xxs ? b + 66 + 4 * s : b + 6 + 8 * s) >> (7 * (2 * h + l))) & 127u;
                n = v ^ ((__popc(v) & 1u) << 7);
            } else {
                n = b[(F == kIq3s ? 74 : 34) + 4 * s + 2 * h + l];
            }
            const uint32_t mine = (n >> (4 * (t & 1))) & 15u, parity = __popc(n & 15u) & 1u;
            if constexpr (iq3) {
                const uint32_t index = b[2 + 8 * s + 4 * h + t];
                if constexpr (F == kIq3s) put(at, index | (((uint32_t) b[66 + s] >> (4 * h + t)) & 1u) << 8 | mine << 9);
                else put(at, index | (mine & 7u) << 8), tail[h8] |= parity << i;
            } else {
                const uint32_t index = b[2 + (F == kIq2s ? 4 : 8) * s + 2 * h + l];
                if constexpr (F == kIq2s) put(at, (n & 15u) | (index | (((uint32_t) b[66 + s] >> (4 * h + 2 * l)) & 3u) << 8) << 4 | (n >> 4) << 14);
                else put(at, (n & 7u) | index << 3 | parity << 11 | ((n >> 4) & 7u) << 12);
            }
        }
        if constexpr (xxs) {
            uint32_t v = 0;
            for (int s = 0; s < 4; ++s) v |= (word2(F == kIq3xxs ? b + 66 + 4 * (4 * l + s) : b + 6 + 8 * (4 * l + s)) >> 28) << (4 * s);
            if constexpr (F == kIq3xxs) tail[h8] |= v << 16;
            else put(L::row * h8 + 240, v);
        } else if constexpr (F == kIq3s) {
            sc[h8] = word2(b + 106);
        } else {
            sc[2 * h8] = word2(b + 74), sc[2 * h8 + 1] = word2(b + 78);
        }
        d |= (uint32_t) *reinterpret_cast<const uint16_t*>(b) << (16 * h8);
    }
    const auto store = [&](int at, uint32_t v) { *reinterpret_cast<uint32_t*>(out + at) = v; };
    for (int i = 0; i < L::words; ++i) store(word_at<F>(i, L::pair ? q : lane), w[i]);
    if (F == kIq3xxs && !(t & 1)) store(L::after + 8 * q, tail[0]), store(L::after + 8 * q + 4, tail[1]);
    if (t == 0) {
        if constexpr (!xxs)
            for (int i = 0; i < (F == kIq3s ? 2 : 4); ++i) store(L::scales + (F == kIq3s ? 8 : 16) * g + 4 * i, sc[i]);
        store(L::d + 4 * g, d);
    }
}
constexpr int kMostBlocks = 16;   // a row's blocks of 256 values at most
// A block of threads sixteen rows of a matrix, a warp a piece.
template <int F>
__global__ void __launch_bounds__(256) expert_order_kernel(uint8_t* first, int64_t stride, int n, int tiles, int nb) {
    constexpr int B = Format<F>::bytes;
    __shared__ __align__(16) uint32_t in[kPieceRows * kMostBlocks * B / 4];
    const int bytes = kPieceRows * nb * B;
    for (int64_t i = blockIdx.x; i < (int64_t) n * tiles; i += gridDim.x) {
        uint8_t* const at = first + i / tiles * stride + i % tiles * bytes;
        for (int k = threadIdx.x; k < bytes / 4; k += blockDim.x) in[k] = reinterpret_cast<const uint32_t*>(at)[k];
        __syncthreads();
        for (int p = threadIdx.x >> 5; p < nb; p += blockDim.x / 32)
            piece_order<F>(reinterpret_cast<const uint8_t*>(in) + p * B, nb * B, at + (size_t) p * kPieceRows * B, threadIdx.x & 31);
        __syncthreads();
    }
}

/// d = a b: sixteen rows of 32 int8 against eight columns.
__device__ __forceinline__ void mma_s8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
// 16 or 8 bytes of global memory into shared memory, past the thread's registers; copies_wait() before they are read.
__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copy8(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copies_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// Four magnitudes (1 to 127) under four sign bits.
__device__ __forceinline__ uint32_t with_signs(uint32_t m, uint32_t n) {
    const uint32_t s = (n * 0x00204081u) & 0x01010101u;
    return (m ^ (s * 255u)) + s;
}
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// The table a lane's fields point into, from the codebook. With the signs: IQ3_S's [signs][index], and of the three signs a
// field keeps and their parity, IQ3_XXS's [parity, signs][index] and IQ2_XXS's, a half a lane of the pair, as its fields lie.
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
                if constexpr (F == kIq3s) table[n << 9 | i] = with_signs(m[0], n);
                else if constexpr (F == kIq3xxs) table[n << 8 | i] = with_signs(m[0], all);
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

// The pieces: 16 TR rows of a group's matrix, a warp sixteen rows of one 256-value block (NB a row), against the group's
// entries' activations, eight entries a pass, which all the rows share. A block takes every gridDim.x-th of them.
// UP: an entry's activations are row ent[e] of x and its values go through the squared ReLU into y as int8, one group of
// 128 a block; else they are row e of x and its values go to row ent[e] of out, fp32 [.][rows].
struct Plan {
    const unsigned long long* ptr;
    const int32_t *start, *n_groups, *ent;
    int groups, entries;   // at most
};
constexpr int kFewEntries = kRows * 16;   // a window's entries at most: its plan stays in the block's memory
// A window's experts run beside its other kernels: on part of the SMs, and asking for more than half of an SM's shared memory,
// since an SM that holds a small request keeps what fits of it for this kernel's own blocks and none for another's.
constexpr int kWindowBlocks = 50, kRoomBytes = (64 << 10) + 16;
template <int F, int NB, int TR, int BUFS>
struct Smem {
    alignas(16) uint4 x[BUFS][8][16 * NB];
    alignas(16) float xs[BUFS][8][2 * NB];
    float part[8 * 16 * TR][NB];
    uint32_t table[Format<F>::table];
    unsigned long long ptr[kFewEntries];
    int32_t start[kFewEntries + 1], ent[kFewEntries];
};
template <int F, int NB, bool UP, int TR, int BUFS>
__global__ void __launch_bounds__(32 * NB * TR) expert_rows_kernel(const Plan plan, const I8Rows x, size_t w_off, int rows, float cap,
                                                                   const I8Rows y, float* __restrict__ out) {
    constexpr int B = Format<F>::bytes, R = 16 * TR, T = 32 * NB * TR;
    static_assert(!UP || R == 128);
    static_assert(T > kFewEntries);
    extern __shared__ __align__(16) char smem[];
    auto& S = *reinterpret_cast<Smem<F, NB, TR, BUFS>*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, warp = tid >> 5, p = warp % NB, rt = warp / NB;
    const int tiles = rows / R, items = *plan.n_groups * tiles;
    int item = blockIdx.x;
    if (item >= items) return;
    const bool few = plan.entries <= kFewEntries;
    if (few) {
        unsigned long long at = 0;
        int32_t from = 0, e = 0;
        if (tid < plan.groups) at = plan.ptr[tid];
        if (tid < plan.entries) e = plan.ent[tid];
        if (tid <= plan.groups) from = plan.start[tid];
        if (tid < plan.groups) S.ptr[tid] = at;
        if (tid < plan.entries) S.ent[tid] = e;
        if (tid <= plan.groups) S.start[tid] = from;
    }
    table_part<F>(S.table, tid, T);
    __syncthreads();
    const unsigned long long* const ptr = few ? S.ptr : plan.ptr;
    const int32_t *const start = few ? S.start : plan.start, *const ent = few ? S.ent : plan.ent;
    const auto load = [&](Raw<F>& r, int i) {
        r.load(reinterpret_cast<const uint8_t*>(ptr[i / tiles]) + w_off + ((size_t) (i % tiles * TR + rt) * NB + p) * (kPieceRows * B), lane);
    };
    const auto fetch = [&](int e, int e1, int buf) {
        const int ne = min(8, e1 - e);
#pragma unroll 1
        for (int i = tid; i < ne * 16 * NB; i += T) {
            const int c = i / (16 * NB), j = i % (16 * NB);
            copy16(&S.x[buf][c][j], x.q + (size_t) (UP ? ent[e + c] : e + c) * (64 * NB) + 4 * j);
        }
#pragma unroll 1
        for (int i = tid; i < ne * NB; i += T) {
            const int c = i / NB, j = i % NB;
            copy8(&S.xs[buf][c][2 * j], x.s + (size_t) (UP ? ent[e + c] : e + c) * (2 * NB) + 2 * j);
        }
        copies_commit();
    };
    Raw<F> next;
    load(next, item);
    fetch(start[item / tiles], start[item / tiles + 1], 0);
    int buf = 0;
#pragma unroll 1
    while (item < items) {
        const int gi = item / tiles, tile = item % tiles, after = item + gridDim.x, e1 = start[gi + 1];
        Part<F> wr[2];   // rows g and g + 8
        {
            const Raw<F> now = next;
            if (after < items) load(next, after);
#pragma unroll
            for (int h = 0; h < 2; ++h) decode<F>(now, h, t, S.table, wr[h]);
        }
#pragma unroll 1
        for (int e = start[gi]; e < e1; e += 8, buf ^= BUFS - 1) {
            const int ne = min(8, e1 - e);
            const auto ahead = [&] {   // the next pass's activations
                if (e + 8 < e1) fetch(e + 8, e1, buf ^ (BUFS - 1));
                else if (after < items) fetch(start[after / tiles], start[after / tiles + 1], buf ^ (BUFS - 1));
            };
            copies_wait();
            __syncthreads();
            if constexpr (BUFS == 2) ahead();
            float acc[4] = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int32_t sum[4] = {};
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const uint4 b = g < ne ? S.x[buf][g][16 * p + 4 * (2 * half + pair) + t] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int sb = 4 * half + 2 * pair + k;
                        const uint32_t a[4] = {wr[0].w[sb][0], wr[1].w[sb][0], wr[0].w[sb][1], wr[1].w[sb][1]};
                        const uint32_t b0 = k ? b.z : b.x, b1 = k ? b.w : b.y;
                        int32_t c[4];
                        mma_s8(c, a, b0, F == kIq2s ? 0u : b1);
#pragma unroll
                        for (int i = 0; i < 4; ++i) sum[i] += c[i] * wr[i >> 1].odd(sb, 0);
                        if constexpr (F == kIq2s) {   // the group's second half has its own scale
                            mma_s8(c, a, 0u, b1);
#pragma unroll
                            for (int i = 0; i < 4; ++i) sum[i] += c[i] * wr[i >> 1].odd(sb, 1);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    acc[i] = __fmaf_rn((float) sum[i], S.xs[buf][2 * t + (i & 1)][2 * p + half], acc[i]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) S.part[(2 * t + (i & 1)) * R + 16 * rt + 8 * (i >> 1) + g][p] = __fmul_rn(acc[i], wr[i >> 1].d);
            __syncthreads();
            if constexpr (BUFS == 1) ahead();
            const auto total = [&](int i) {
                float v = S.part[i][0];
#pragma unroll
                for (int b = 1; b < NB; ++b) v = __fadd_rn(v, S.part[i][b]);
                return v;
            };
            if constexpr (UP) {
#pragma unroll 1
                for (int c = warp; c < ne; c += T / 32) {
                    float v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float r = fmaxf(cap * tanhf(total(c * R + 4 * lane + i) / cap), 0.0f);
                        v[i] = __fmul_rn(r, r);
                    }
                    const size_t group = (size_t) (e + c) * tiles + tile;
                    i8_group(v, lane, y.q + 32 * group, y.s + group);
                }
            } else {
#pragma unroll 1
                for (int i = tid; i < ne * R; i += T) out[(size_t) ent[e + i / R] * rows + tile * R + i % R] = total(i);
            }
        }
        item = after;
    }
}

template <int F, int NB, bool UP, int TR, int BUFS>
void launch(const ExpertRun& r, const int32_t* ent, const I8Rows& x, size_t off, int rows, const I8Rows& y, float* out, cudaStream_t st) {
    constexpr auto kernel = expert_rows_kernel<F, NB, UP, TR, BUFS>;
    const int bytes = std::max<int>(sizeof(Smem<F, NB, TR, BUFS>), kRoomBytes);
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98 * 1024) != cudaSuccess)
        throw std::runtime_error("mistral5 expert_rows: shared memory");
    // a window's few pieces go to a block an SM, which has the next one on its way; a chunk's many take their turn, some a block
    const int items = r.groups * (rows / (16 * TR)), grid = std::min(items, r.entries <= kFewEntries ? kWindowBlocks : std::max(82, items / 8));
    kernel<<<grid, 32 * NB * TR, bytes, st>>>(Plan{r.ptr, r.start, r.n_groups, ent, r.groups, r.entries}, x, off, rows, r.cap, y, out);
}
template <int F>
void launch_up(const ExpertRun& r, const I8Rows& x, const I8Rows& hidden, cudaStream_t st) {
    launch<F, 3, true, 8, 2>(r, r.tok, x, 0, r.n_ff, hidden, nullptr, st);
}
// Down rows of 2,048 values, or of 4,096, whose activations leave room for one pass's and for sixteen rows.
template <int F>
void launch_down(const ExpertRun& r, const I8Rows& hidden, float* out, cudaStream_t st) {
    const size_t off = (size_t) r.n_ff * 3 * expert_block_bytes(r.up_type);
    if (r.n_ff == 2048) launch<F, 8, false, 3, 2>(r, r.dst, hidden, off, r.n_embd, {}, out, st);
    else launch<F, 16, false, 1, 1>(r, r.dst, hidden, off, r.n_embd, {}, out, st);
}

}  // namespace

void expert_order(void* first, int64_t stride, int n, int rows, int width, int type, void* stream) {
    if (((size_t) first | (size_t) stride) & 15 || rows % kPieceRows || width % 256 || width > 256 * kMostBlocks)
        throw std::invalid_argument("mistral5 expert_order: the matrices' place or shape");
    const auto launch = [&](auto kernel) {
        const int tiles = rows / kPieceRows;
        kernel<<<(unsigned) std::min<int64_t>((int64_t) n * tiles, 1 << 16), 256, 0, (cudaStream_t) stream>>>(static_cast<uint8_t*>(first), stride, n,
                                                                                                              tiles, width / 256);
    };
    switch (type) {
        case kIq2xxs: launch(expert_order_kernel<kIq2xxs>); break;
        case kIq3xxs: launch(expert_order_kernel<kIq3xxs>); break;
        case kIq3s: launch(expert_order_kernel<kIq3s>); break;
        case kIq2s: launch(expert_order_kernel<kIq2s>); break;
        default: throw std::invalid_argument("mistral5 expert_order: the experts' format");
    }
    check("expert_order");
}

void expert_rows(const ExpertRun& r, const I8Rows& x, const I8Rows& hidden, float* out, void* stream) {
    if (r.groups <= 0) return;
    if (r.entries < r.groups) throw std::invalid_argument("mistral5 expert_rows: fewer entries than groups");
    if (r.n_embd != 768 || (r.n_ff != 2048 && r.n_ff != 4096) || !expert_format(r.up_type, true) || !expert_format(r.down_type, false))
        throw std::invalid_argument("mistral5 expert_rows: the experts' shapes or formats");
    const auto st = (cudaStream_t) stream;
    if (r.up_type == kIq3s) launch_up<kIq3s>(r, x, hidden, st);
    else if (r.up_type == kIq3xxs) launch_up<kIq3xxs>(r, x, hidden, st);
    else launch_up<kIq2xxs>(r, x, hidden, st);
    if (r.down_type == kIq3xxs) launch_down<kIq3xxs>(r, hidden, out, st);
    else if (r.down_type == kIq2s) launch_down<kIq2s>(r, hidden, out, st);
    else launch_down<kIq3s>(r, hidden, out, st);
    check("expert_rows");
}

}  // namespace granite::models::mistral5
