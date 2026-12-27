// src/models/muse_glimmer/kernels/iq_products.cu - the products over GGUF's blocks and int8 activations
// (granite/models/muse_glimmer/kernels.hpp iq_rows).
//
// The weights stay as GGUF holds them, in the order the lanes read them (granite/kernels/iq_tile.cuh); a lane turns a step's codes
// into int8 operand words in its registers, and one int8 tensor core product a step of 32 columns (two where the type
// has a scale per 16) gives exact sums in int32. A block's 256 columns are one integer sum,
//     sum = sum_s scale(row, s) * mult(token, s) * dot_s,
// taken to fp32 once: y += (d(row) * sum) * scale(token). Each output adds its blocks in order, so it does not depend
// on the tokens beside it. A chunk over weights with columns apart has two such sums a block, one a step of 128 columns,
// and at the end the products of those columns in fp16.
#include "granite/models/muse_glimmer/kernels.hpp"

#include "granite/kernels/iq_tile.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace granite::models::muse_glimmer {
namespace iq = granite::kernels::iq;
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " + cudaGetErrorString(e));
}

// c += a b: rows g and g + 8 of the tile (c[0], c[1] and c[2], c[3]) by the lane's tokens 2 t and 2 t + 1
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// c += a b over 16 columns in fp16, the sums in fp32: the same rows and tokens, a lane the columns 2 t, 2 t + 1 and those
// eight on
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// The integers a step's four sums (rows g and g + 8, tokens 2 t and 2 t + 1) are multiplied by before they add up.
struct Scales {
    int l0, l1, d0, d1;   // the rows' scale of the step, and with two a step what the first 16 columns have over it
    template <int S, class W> __device__ __forceinline__ static Scales of(const W& w) {
        Scales s{1, 1, 0, 0};
        if constexpr (W::kHalves == 1) { s.l0 = w.scale(2 * S, 0); s.l1 = w.scale(2 * S, 1); }
        if constexpr (W::kHalves == 2) {
            s.l0 = w.scale(2 * S + 1, 0); s.l1 = w.scale(2 * S + 1, 1);
            s.d0 = w.scale(2 * S, 0) - s.l0; s.d1 = w.scale(2 * S, 1) - s.l1;
        }
        return s;
    }
};

// A step of a token tile: the tile's operand b, the tokens' multiples m0 and m1 of it (MULT: they have some), the sums
// into acc.
template <int kHalves, bool MULT = true>
__device__ __forceinline__ void add(const uint32_t (&a)[4], const Scales& s, int lane, uint32_t b0, uint32_t b1, int m0, int m1, int (&acc)[4]) {
    if constexpr (kHalves == 0 && !MULT) {
        mma_s8(acc, a, b0, b1);
        return;
    }
    int c[4] = {0, 0, 0, 0};
    mma_s8(c, a, b0, b1);
    if constexpr (kHalves > 0) { c[0] *= s.l0; c[1] *= s.l0; c[2] *= s.l1; c[3] *= s.l1; }
    if constexpr (kHalves == 2) {
        // l1 times the whole step and l0 - l1 times its first 16, which lanes 4 g + 0, 1 hold
        const uint32_t keep = lane & 2 ? 0u : 0xffffffffu;
        int e[4] = {0, 0, 0, 0};
        mma_s8(e, a, b0 & keep, b1 & keep);
        c[0] += e[0] * s.d0; c[1] += e[1] * s.d0; c[2] += e[2] * s.d1; c[3] += e[3] * s.d1;
    }
    if constexpr (MULT) {
        acc[0] += c[0] * m0; acc[1] += c[1] * m1; acc[2] += c[2] * m0; acc[3] += c[3] * m1;
    } else {
        acc[0] += c[0]; acc[1] += c[1]; acc[2] += c[2]; acc[3] += c[3];
    }
}
__device__ __forceinline__ int nibble(uint32_t w, int i) { return (int) ((w >> (4 * i)) & 15u); }

// One step of a block over NT token tiles: the products' sums by the integers of the rows and the tokens into acc.
template <int S, int NT, class W>
__device__ __forceinline__ void step(const W& w, const uint32_t* grid, int lane, const uint4* ap, size_t tile,
                                     const uint32_t (&mult)[NT][2], int (&acc)[NT][4]) {
    uint32_t a[4];
    w.template step<S>(grid, a);
    const Scales s = Scales::of<S>(w);
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const uint4 b = ap[(size_t) n * tile + (S >> 1) * 32];
        add<W::kHalves>(a, s, lane, S & 1 ? b.z : b.x, S & 1 ? b.w : b.y, nibble(mult[n][0], S), nibble(mult[n][1], S), acc[n]);
    }
}

// Less the rows' offsets times the tokens' sums of 16 columns (sp: the lane's first token's), by the tokens' scales of the
// group, or of its halves (sc[half][token]).
template <bool HALVES, int N, class W>
__device__ __forceinline__ void offsets(const W& b, const int16_t* sp, const float (&sc)[N][2], float (&f)[4]) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint4* q = reinterpret_cast<const uint4*>(sp + t * 16);
        const uint4 q0 = q[0], q1 = q[1];
        int m0 = 0, m1 = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t v = (&(j < 8 ? q0 : q1).x)[(j >> 1) & 3];
            const int s = j & 1 ? (int) v >> 16 : (int) (short) v;
            m0 += b.min_scale(j, 0) * s;
            m1 += b.min_scale(j, 1) * s;
            if (j == 15 || (HALVES && j == 7)) {
                f[t] = __fmaf_rn(__fmul_rn(-b.dm[0], (float) m0), sc[HALVES ? j >> 3 : 0][t], f[t]);
                f[2 + t] = __fmaf_rn(__fmul_rn(-b.dm[1], (float) m1), sc[HALVES ? j >> 3 : 0][t], f[2 + t]);
                m0 = m1 = 0;
            }
        }
    }
}

// X(TY) for every type a part may have.
#define GRANITE_IQ_TYPES(X)                                                                                         \
    X(IQ1_S) X(IQ1_M) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(Q2_K) X(Q2_0) X(IQ3_XXS) X(IQ3_S) X(Q3_K) X(IQ4_XS) X(Q4_K)   \
    X(Q8_0) X(IQ3_XXS_SIGNED) X(IQ3_S_SIGNED)

constexpr int kWarps = 8;
constexpr int kGridWords = 4096;                                   // the largest of GGUF's orders
constexpr int kSignedWords = iq::Grid<iq::IQ3_S_SIGNED>::kWords;   // and of the signed ones
template <int TY> constexpr bool kSignedOrder = TY == iq::IQ3_XXS_SIGNED || TY == iq::IQ3_S_SIGNED;

struct Call {
    Iq part[4];
    int64_t first[4];   // a part's first row
    int parts, K;
    const uint4* frag;
    const uint2* rec;
    const int16_t* sums;
    const uint4* apart;
    float* y;
    int64_t ld, T;
    float mult, cap;
};

// Blocks [g0, g1) of 256 columns of a row tile for NT token tiles from tile0, into the lane's sums f.
template <int TY, int NT>
__device__ __forceinline__ void run(const Call& c, const uint8_t* wp, const uint32_t* grid, int lane, int64_t tile0, int g0, int g1,
                                    float (&f)[NT][4]) {
    using W = iq::Iq<TY>;
    constexpr size_t kBytes = (size_t) iq::block_bytes(TY) * 16;
    const int G = c.K / kWGroup, tg = lane & 3;
    const size_t atile = (size_t) (c.K / 64) * 32;
    const uint4* ap = c.frag + (size_t) tile0 * atile + (size_t) g0 * 4 * 32 + lane;
    const uint2* rp = c.rec + ((size_t) tile0 * G + g0) * 8 + 2 * tg;
    const int16_t* sp = c.sums + (((size_t) tile0 * G + g0) * 8 + 2 * tg) * 16;
    wp += (size_t) g0 * kBytes;
    for (int g = g0; g < g1; ++g, wp += kBytes, ap += 4 * 32, rp += 8, sp += 8 * 16) {
        W b;
        b.load(wp, lane);
        uint32_t mu[NT][2];
        float sc[NT][2];
        int acc[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const uint4 r = *reinterpret_cast<const uint4*>(rp + (size_t) n * G * 8);
            sc[n][0] = __uint_as_float(r.x);
            mu[n][0] = r.y;
            sc[n][1] = __uint_as_float(r.z);
            mu[n][1] = r.w;
            acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0;
        }
        b.open(lane);
        const auto one = [&](auto s) {
            constexpr int S = decltype(s)::value;
            if constexpr (W::kFlush < 8)
                if constexpr (S % W::kFlush == 0) b.open_part(S / W::kFlush);
            step<S, NT>(b, grid, lane, ap, atile, mu, acc);
            if constexpr ((S + 1) % W::kFlush == 0) {
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        f[n][e] = __fmaf_rn(__fmul_rn(b.d[e >> 1], (float) acc[n][e]), sc[n][e & 1], f[n][e]);
                        acc[n][e] = 0;
                    }
            }
        };
        one(std::integral_constant<int, 0>{}); one(std::integral_constant<int, 1>{});
        one(std::integral_constant<int, 2>{}); one(std::integral_constant<int, 3>{});
        one(std::integral_constant<int, 4>{}); one(std::integral_constant<int, 5>{});
        one(std::integral_constant<int, 6>{}); one(std::integral_constant<int, 7>{});
        if constexpr (W::kMins)
#pragma unroll
            for (int n = 0; n < NT; ++n) offsets<false, 1>(b, sp + (size_t) n * G * 8 * 16, {{sc[n][0], sc[n][1]}}, f[n]);
    }
}

template <int TY>
__device__ __forceinline__ void stage_grid(uint32_t* grid, int threads) {
    using Gr = iq::Grid<TY>;
    if constexpr (Gr::kWords > 0) {
        for (int i = threadIdx.x; i < Gr::kWords; i += threads) grid[i] = Gr::at(i);
        __syncthreads();
    }
}

// Block (x, y): kWarps / SL row tiles of one part for the tokens 8 NT y .., SL warps a tile, each a run of its columns.
// All the parts that read one input are one launch, so that a projection of few rows (a card's key and value heads are
// 16 tiles) shares the card with the rest, and a tile's columns are cut among warps, so that the card's memory has
// enough of them asking whatever the rows. The cuts order a row's floating point sums, so a product has the same for
// every window: a row's bits do not depend on the rows beside it. SIGNED: a part is in a signed order, whose table takes
// twice the shared memory, which the calls without one do not pay for.
template <int NT, int SL, bool SIGNED>
__global__ void __launch_bounds__(32 * kWarps) iq_rows_kernel(const Call c) {
    __shared__ __align__(8) uint32_t grid[SIGNED ? kSignedWords : kGridWords];
    __shared__ float sum[kWarps][32][NT * 4];
    constexpr int kTiles = kWarps / SL;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, slice = warp % SL, gid = lane >> 2, tg = lane & 3;
    int64_t x = blockIdx.x;
    int p = 0;
    for (; p + 1 < c.parts; ++p) {
        const int64_t n = (c.part[p].rows / 16 + kTiles - 1) / kTiles;
        if (x < n) break;
        x -= n;
    }
    const Iq& w = c.part[p];
    const int64_t rt = x * kTiles + warp / SL, tile0 = (int64_t) blockIdx.y * NT;
    const bool live = rt * 16 < w.rows;
    const int G = c.K / kWGroup, g0 = slice * G / SL, g1 = live ? (slice + 1) * G / SL : g0;
    float f[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) f[n][0] = f[n][1] = f[n][2] = f[n][3] = 0.0f;
    switch (w.type) {
#define GRANITE_IQ(TY)                                                                                              \
    case iq::TY:                                                                                                    \
        if constexpr (SIGNED || !kSignedOrder<iq::TY>) {                                                            \
            stage_grid<iq::TY>(grid, 32 * kWarps);                                                                  \
            run<iq::TY, NT>(c, w.w + (size_t) rt * G * iq::block_bytes(iq::TY) * 16, grid, lane, tile0, g0, g1, f); \
        }                                                                                                           \
        break;
        GRANITE_IQ_TYPES(GRANITE_IQ)
#undef GRANITE_IQ
    }
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) sum[warp][lane][i] = f[i >> 2][i & 3];
    __syncthreads();
    if (slice || !live) return;
    const int64_t r0 = c.first[p] + rt * 16 + gid;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int64_t t0 = (tile0 + n) * 8 + 2 * tg;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (t0 + e >= c.T) continue;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float v = sum[warp][lane][4 * n + 2 * r + e];
#pragma unroll
                for (int i = 1; i < SL; ++i) v += sum[warp + i][lane][4 * n + 2 * r + e];
                if (c.cap > 0.0f) v = c.cap * tanhf(v * c.mult / c.cap);
                c.y[(size_t) (t0 + e) * c.ld + r0 + 8 * r] = v;
            }
        }
    }
}

constexpr int kChunkTiles = 8;    // row tiles a block of a chunk's product takes, a warp each: a block a processor
constexpr int kChunkRows = 8;     // blocks of row tiles a side of the square of blocks that run together
constexpr int kChunkTokens = 4;   // blocks of tokens the other side
constexpr int kChunkNT = 16;      // token tiles a block
constexpr int kStage = kChunkNT * 4 * 32;   // a group's operands: [token tile][64 columns][lane]

constexpr int kStageRec = kChunkNT * 4;     // its tokens' steps and multiples, two tokens a uint4
constexpr int kStageSums = kChunkNT * 16;   // and their sums of 16 columns, which only the types with offsets read
constexpr int kStageApart = kChunkNT * (kIqApart / 32) * 32;   // the tokens' columns apart
constexpr size_t kApartTile = 16 * kIqApart * 2;               // and a row tile's, in bytes
template <int TY> constexpr int kStageAll = kStage + kStageRec + (iq::Iq<TY>::kMins ? kStageSums : 0);
template <int TY> constexpr size_t kChunkShared = 2 * kStageAll<TY> * sizeof(uint4) + iq::Grid<TY>::kWords * sizeof(uint32_t);

// What a block reads of its tokens for a group of 256 columns, brought a group ahead: the group in hand and the one
// after it.
struct Stage {
    const uint4* at;
    const uint4 *frag, *rec, *sums;   // the block's first token tile, the next group
    size_t frag_tile, rec_tile, sums_tile;   // uint4 between two token tiles
    int me;
    __device__ __forceinline__ static void bring(const uint4* to, const uint4* from) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t) __cvta_generic_to_shared(to)), "l"(from) : "memory");
    }
    template <int TY> __device__ __forceinline__ void fetch(int buf) {
        const uint4* to = at + buf * kStageAll<TY>;
#pragma unroll
        for (int i = me; i < kStage; i += 32 * kChunkTiles) bring(to + i, frag + (size_t) (i >> 7) * frag_tile + (i & 127));
        if (me < kStageRec) bring(to + kStage + me, rec + (size_t) (me >> 2) * rec_tile + (me & 3));
        if (iq::Iq<TY>::kMins && me < kStageSums) bring(to + kStage + kStageRec + me, sums + (size_t) (me >> 4) * sums_tile + (me & 15));
        asm volatile("cp.async.commit_group;" ::: "memory");
        frag += 128;
        rec += 4;
        sums += 16;
    }
    // the columns apart of the block's token tiles, to where the first group's operands stood: [token tile][32 columns][lane]
    __device__ __forceinline__ void fetch_apart(const uint4* from) {
#pragma unroll
        for (int i = me; i < kStageApart; i += 32 * kChunkTiles) bring(at + i, from + i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};
static_assert(kStageSums <= 32 * kChunkTiles && kStageApart <= kStage && iq_act_tokens(17) == 8 * kChunkNT);

// A warp's row tile over a block's tokens. A group's weights are decoded once into registers for all of them. APART: the
// tokens have a step a half of the group and no multiples, and `aw`, the tile's columns apart, follow the groups.
template <int TY, bool APART>
__device__ __forceinline__ void run_chunk(const Call& c, const uint8_t* wp, const uint32_t* grid, Stage& stage, int lane, int64_t tile0,
                                          bool live, float (&f)[kChunkNT][4], const uint8_t* aw) {
    using W = iq::Iq<TY>;
    constexpr size_t kBytes = (size_t) iq::block_bytes(TY) * 16;
    constexpr bool kAhead = TY != iq::Q8_0;   // its group is 32 words: two of them do not fit a thread's registers
    const int G = c.K / kWGroup, tg = lane & 3;
    W b, next;
    stage.template fetch<TY>(0);
    if (kAhead && live) next.load(wp, lane);
    for (int g = 0; g < G; ++g, wp += kBytes) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // this group's operands have landed, and every warp has read those of the group before
        if (g + 1 < G) stage.template fetch<TY>((g + 1) & 1);
        if (!live) continue;
        if (kAhead) {
            b = next;
            if (g + 1 < G) next.load(wp + kBytes, lane);
        } else {
            b.load(wp, lane);
        }
        b.open(lane);
        uint32_t a[8][4];
        Scales s[8];
        const auto decode = [&](auto i) {
            constexpr int S = decltype(i)::value;
            b.template step<S>(grid, a[S]);
            s[S] = Scales::of<S>(b);
        };
        decode(std::integral_constant<int, 0>{}); decode(std::integral_constant<int, 1>{});
        decode(std::integral_constant<int, 2>{}); decode(std::integral_constant<int, 3>{});
        decode(std::integral_constant<int, 4>{}); decode(std::integral_constant<int, 5>{});
        decode(std::integral_constant<int, 6>{}); decode(std::integral_constant<int, 7>{});
        const uint4* ap = stage.at + (g & 1) * kStageAll<TY> + lane;
        const uint4* rp = stage.at + (g & 1) * kStageAll<TY> + kStage + tg;
        const uint4* sp = stage.at + (g & 1) * kStageAll<TY> + kStage + kStageRec + 4 * tg;
#pragma unroll
        for (int n = 0; n < kChunkNT; ++n) {
            const uint4 r = rp[n * 4];
            // the lane's two tokens' scales: the group's, or its first half's and its second's
            const float sc[2][2] = {{__uint_as_float(r.x), __uint_as_float(r.z)}, {__uint_as_float(r.y), __uint_as_float(r.w)}};
            constexpr int kFlush = APART && W::kFlush > 4 ? 4 : W::kFlush;
            int acc[4] = {0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr (W::kFlush < 8)
                    if (i % W::kFlush == 0) b.open_part(i / W::kFlush);
                const uint4 o = ap[(n * 4 + (i >> 1)) * 32];
                add<W::kHalves, !APART>(a[i], s[i], lane, i & 1 ? o.z : o.x, i & 1 ? o.w : o.y, nibble(r.y, i), nibble(r.w, i), acc);
                if ((i + 1) % kFlush == 0)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        f[n][e] = __fmaf_rn(__fmul_rn(b.d[e >> 1], (float) acc[e]), sc[APART ? i >> 2 : 0][e & 1], f[n][e]);
                        acc[e] = 0;
                    }
            }
            if constexpr (W::kMins) offsets<APART>(b, reinterpret_cast<const int16_t*>(sp + n * 16), sc, f[n]);
        }
    }
    if constexpr (APART) {
        constexpr int kSteps = kIqApart / 32;
        __syncthreads();   // every warp has read the last group's operands
        stage.fetch_apart(c.apart + (size_t) tile0 * kIqApart);
        uint4 w[2 * kSteps];
        if (live) {
#pragma unroll
            for (int i = 0; i < 2 * kSteps; ++i) w[i] = iq::ld4(aw + (i * 32 + lane) * 16);
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (!live) return;
#pragma unroll
        for (int n = 0; n < kChunkNT; ++n)
#pragma unroll
            for (int i = 0; i < kSteps; ++i) {
                const uint4 o = stage.at[(n * kSteps + i) * 32 + lane];
                mma_f16(f[n], w[2 * i], o.x, o.y);
                mma_f16(f[n], w[2 * i + 1], o.z, o.w);
            }
    }
}

// A chunk's product. A block takes kChunkTiles row tiles, a warp each, for kChunkNT token tiles, whose operands reach
// every warp through shared memory. Half the warps of fq4_chunk_kernel's blocks and twice their tokens: a step's sums are
// scaled one by one here, and a warp needs the registers to keep that work in flight (16 warps of 8 token tiles run at
// half the speed). The grid's x counts the blocks of a square of kChunkRows row steps by kChunkTokens token steps and its
// y the squares, so that the blocks a card runs together share their weights and their operands. The integers are
// iq_rows_kernel's; a row's columns are not cut among warps, so its floating point sums add in another order and a
// chunk's rows are a decode window's to the last bits, not bit for bit. APART: the weights have columns apart.
template <bool APART>
__global__ void __launch_bounds__(32 * kChunkTiles) iq_chunk_kernel(const Call c, int64_t steps, int squares_x) {
    extern __shared__ uint4 stage[];   // two groups of operands, then the grid (kChunkShared)
    const int lane = threadIdx.x & 31, gid = lane >> 2, tg = lane & 3, warp = threadIdx.x >> 5;
    int64_t x = (int64_t) (blockIdx.y % squares_x) * kChunkRows + blockIdx.x % kChunkRows;
    const int64_t y = (int64_t) (blockIdx.y / squares_x) * kChunkTokens + blockIdx.x / kChunkRows;
    if (x >= steps || y * kChunkNT * 8 >= c.T) return;
    int p = 0;
    for (; p + 1 < c.parts; ++p) {
        const int64_t n = (c.part[p].rows / 16 + kChunkTiles - 1) / kChunkTiles;
        if (x < n) break;
        x -= n;
    }
    const Iq& w = c.part[p];
    const int64_t rt = x * kChunkTiles + warp, tile0 = y * kChunkNT;
    const bool live = rt * 16 < w.rows;
    const int G = c.K / kWGroup;
    const size_t at = (size_t) tile0 * G;
    Stage st{stage, c.frag + at * 128, reinterpret_cast<const uint4*>(c.rec) + at * 4, reinterpret_cast<const uint4*>(c.sums) + at * 16,
             (size_t) G * 128, (size_t) G * 4, (size_t) G * 16, (int) threadIdx.x};
    float f[kChunkNT][4];
#pragma unroll
    for (int n = 0; n < kChunkNT; ++n) f[n][0] = f[n][1] = f[n][2] = f[n][3] = 0.0f;
    switch (w.type) {
#define GRANITE_IQ(TY)                                                                                              \
    case iq::TY: {                                                                                                  \
        uint32_t* grid = reinterpret_cast<uint32_t*>(stage + 2 * kStageAll<iq::TY>);                                \
        stage_grid<iq::TY>(grid, 32 * kChunkTiles);                                                                 \
        run_chunk<iq::TY, APART>(c, w.w + (size_t) (live ? rt : 0) * G * iq::block_bytes(iq::TY) * 16, grid, st, lane, tile0, live, f, \
                                 reinterpret_cast<const uint8_t*>(w.apart) + (size_t) (live ? rt : 0) * kApartTile); \
        break;                                                                                                      \
    }
        GRANITE_IQ_TYPES(GRANITE_IQ)
#undef GRANITE_IQ
    }
    if (!live) return;
    const int64_t r0 = c.first[p] + rt * 16 + gid;
#pragma unroll
    for (int n = 0; n < kChunkNT; ++n) {
        const int64_t t0 = (tile0 + n) * 8 + 2 * tg;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (t0 + e >= c.T) continue;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float v = f[n][2 * r + e];
                if (c.cap > 0.0f) v = c.cap * tanhf(v * c.mult / c.cap);
                c.y[(size_t) (t0 + e) * c.ld + r0 + 8 * r] = v;
            }
        }
    }
}

// The shared memory a chunk's block takes for a part of `type`.
size_t chunk_shared(int type) {
    switch (type) {
#define GRANITE_IQ(TY) case iq::TY: return kChunkShared<iq::TY>;
        GRANITE_IQ_TYPES(GRANITE_IQ)
#undef GRANITE_IQ
    }
    return 0;
}

}  // namespace

size_t iq_bytes(int type, int64_t rows, int64_t K) {
    return chunk_shared(type) ? (size_t) rows * (size_t) (K / kWGroup) * (size_t) iq::block_bytes(type) : 0;
}

void iq_rows(const Iq* w, int parts, const IqAct& a, int64_t T, float* y, int64_t ld, void* stream, float mult, float cap) {
    if (T <= 0) return;
    if (!w || parts < 1 || parts > 4) throw std::runtime_error("muse_glimmer iq_rows: one to four parts");
    Call c{};
    c.parts = parts;
    c.K = (int) w->K;
    int64_t rows = 0;
    for (int i = 0; i < parts; ++i) {
        if (!w[i].w || !chunk_shared(w[i].type) || w[i].rows <= 0 || w[i].rows % 16 || w[i].K <= 0 || w[i].K % kWGroup || w[i].K != w->K)
            throw std::runtime_error("muse_glimmer iq_rows: invalid arguments (GGUF type " + std::to_string(w[i].type) + ")");
        if (!w[i].apart != !w->apart || (w[i].apart && T > 16 && !a.apart))
            throw std::runtime_error("muse_glimmer iq_rows: columns apart in some parts only");
        c.part[i] = w[i];
        c.first[i] = rows;
        rows += w[i].rows;
    }
    c.frag = reinterpret_cast<const uint4*>(a.frag);
    c.rec = reinterpret_cast<const uint2*>(a.rec);
    c.sums = a.sums;
    c.apart = reinterpret_cast<const uint4*>(a.apart);
    c.y = y;
    c.ld = ld ? ld : rows;
    c.T = T;
    c.mult = mult;
    c.cap = cap;
    if (T > 16) {
        int64_t steps = 0;
        for (int i = 0; i < parts; ++i) steps += (w[i].rows / 16 + kChunkTiles - 1) / kChunkTiles;
        const int64_t sx = (steps + kChunkRows - 1) / kChunkRows, sy = ((T + kChunkNT * 8 - 1) / (kChunkNT * 8) + kChunkTokens - 1) / kChunkTokens;
        // more than the 48 KiB a kernel may take unasked, a setting of the kernel on each card
        size_t shared = 0;
        for (int i = 0; i < parts; ++i) shared = std::max(shared, chunk_shared(w[i].type));
        const auto go = [&](auto kernel) {
            if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shared) != cudaSuccess)
                throw std::runtime_error("muse_glimmer iq_rows: no shared memory for a chunk's operands");
            kernel<<<dim3((unsigned) (kChunkRows * kChunkTokens), (unsigned) (sx * sy)), 32 * kChunkTiles, shared, (cudaStream_t) stream>>>(
                c, steps, (int) sx);
        };
        w->apart ? go(iq_chunk_kernel<true>) : go(iq_chunk_kernel<false>);
        check("iq_rows");
        return;
    }
    bool signs = false;
    for (int i = 0; i < parts; ++i) signs = signs || w[i].type == iq::IQ3_XXS_SIGNED || w[i].type == iq::IQ3_S_SIGNED;
    const auto go = [&](auto nt, auto sl) {
        constexpr int NT = decltype(nt)::value, SL = decltype(sl)::value, kTiles = kWarps / SL;
        int64_t blocks = 0;
        for (int i = 0; i < parts; ++i) blocks += (w[i].rows / 16 + kTiles - 1) / kTiles;
        const dim3 grid((unsigned) blocks, (unsigned) (iq_act_tokens(T) / (8 * NT)));
        if (signs) iq_rows_kernel<NT, SL, true><<<grid, 32 * kWarps, 0, (cudaStream_t) stream>>>(c);
        else iq_rows_kernel<NT, SL, false><<<grid, 32 * kWarps, 0, (cudaStream_t) stream>>>(c);
    };
    using One = std::integral_constant<int, 1>;
    using Two = std::integral_constant<int, 2>;
    using Four = std::integral_constant<int, 4>;
    // The warps of a tile wait for the longest cut: where rows are many the tiles alone keep the card busy. The choice
    // must not depend on T, which would change a row's bits with its window.
    const bool many = rows >= 16384;
    if (T <= 8) many ? go(One{}, One{}) : go(One{}, Four{});
    else many ? go(Two{}, One{}) : go(Two{}, Four{});
    check("iq_rows");
}

}  // namespace granite::models::muse_glimmer
