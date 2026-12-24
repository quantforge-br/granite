// src/models/qwen4exp/kernels/i8_gemm.cu - see include/granite/models/qwen4exp/kernels/i8_gemm.hpp.
// Adapted from NInfer (Neroued and the ninfer contributors), Apache-2.0: see THIRD_PARTY_LICENSES. Its files
// src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh, fp8_a8_mma_common.cuh and fp8_schedule.cuh (the row-scaled A8
// schedule): the CTA streams 128-byte-swizzled tiles of the activations and the weights through a ring of cp.async
// stages, the warps ping-pong their ldmatrix fragments over the k32 steps of a stage and accumulate the whole K in
// registers; the token and row scales are applied once at the end.
// Here on the int8 mma (m16n8k32 s8, int32 accumulators: exact over any K the models have).
#include "granite/models/qwen4exp/kernels/i8_gemm.hpp"
#include "granite/models/qwen4exp/kernels/i8_rows.cuh"
#include "granite/kernels/half_bits.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>

#include "granite/log.hpp"

namespace granite::models::qwen4exp::kernels::i8 {
namespace {
using granite::kernels::half_bits;

constexpr int BK = 128;   // K per stage (one 128-byte swizzle row)

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        granite::log::error("granite", "i8 gemm: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Seg {
    const int8_t* w;      // codes [rows][K]
    const float* scale;   // [rows]
    void* dst;            // FP32, BF16 (StoreBF16) or FP16 (StoreF16)
    int64_t ld;
    int rows, tile0;
    const int32_t* ids;   // the few-token form's row map, or null
    int part_off;         // split K: the segment's first row in a split's sums
};
struct Args {
    Seg seg[kMaxSegments];
    const int8_t* act;              // codes [tokens][K]
    const float* a_scale;           // [tokens]
    int* part;                      // split K: the splits' int32 sums [split][tokens][part_ld] (each segment's rows from its
                                    // part_off), or null
    int part_ld;
    int64_t K;
    int nseg, ntok, tok_tiles, k_tiles, epi;
    int tiles, splits;              // the output tiles; the K splits (each k_tiles / splits stages)
    // stream-K (one segment): the CTAs past the tiles' share sk_units = the sk tiles x k_tiles stages evenly, the sk tiles
    // being every row tile of the token tiles from sk_tok0 on; each adds its exact int32 sums into sk [token - sk_tok0 *
    // BT][rows] (zeroed first), and finish_kernel stores them
    int* sk;
    int sk_tok0, sk_ctas, sk_units;
    int persist;   // the tile CTAs loop over the tiles (tile += gridDim.x): the next tile's loads under this one's stores
};
// the stored value of a sum: (float) sum * s_token * s_row, then added to the output (Add)
__device__ __forceinline__ float i8_value(int acc, float sa, float sw) { return __fmul_rn(__fmul_rn((float) acc, sa), sw); }
// two neighbouring outputs (r even) of token tk as the epilogue stores them
__device__ __forceinline__ void i8_store2(void* dst, int64_t ld, int tk, int r, float2 v, int epi) {
    if (epi == (int) Epilogue::StoreBF16) {
        *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(dst) + (int64_t) tk * ld + r) = __floats2bfloat162_rn(v.x, v.y);
        return;
    }
    if (epi == (int) Epilogue::StoreF16) {
        *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(dst) + (int64_t) tk * ld + r) = half_bits(v.x) | half_bits(v.y) << 16;
        return;
    }
    float2* o = reinterpret_cast<float2*>(static_cast<float*>(dst) + (int64_t) tk * ld + r);
    if (epi == (int) Epilogue::Add) {
        const float2 prev = *o;
        v = make_float2(__fadd_rn(prev.x, v.x), __fadd_rn(prev.y, v.y));
    }
    *o = v;
}

// The schedule: a BT x BR output tile per CTA, WT x WR warps, a ring of ST stages of BK columns.
template <int BT_, int BR_, int WT_, int WR_, int ST_>
struct Cfg {
    static constexpr int BT = BT_, BR = BR_, WT = WT_, WR = WR_, ST = ST_;
    static constexpr int NT = WT * WR * 32;
    static constexpr int WTOK = BT / WT, WROW = BR / WR;
    static constexpr int MT = WTOK / 16, MR = WROW / 8;
    static constexpr int ACT = BT * BK, STAGE = (BT + BR) * BK;   // a stage: the activation tile, then the weight tile
    static constexpr int SMEM = ST * STAGE;
    static_assert(WTOK % 16 == 0 && WROW % 16 == 0 && BR <= 256 && BT <= 256 && ST >= 2 && SMEM <= 99 * 1024);
    static_assert((BT * BK / 16) % NT == 0 && (BR * BK / 16) % NT == 0, "every thread copies the same number of chunks");
};
using Big = Cfg<128, 256, 2, 4, 2>;     // 128x256x128, warps 2x4
using Mid = Cfg<128, 128, 4, 2, 3>;     // 128x128x128, warps 4x2
using Small = Cfg<64, 128, 2, 4, 4>;    // 64x128x128, warps 2x4
using Tiny = Cfg<32, 128, 1, 4, 4>;     // a few dozen tokens (batch windows)

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 16 bytes global -> shared, bypassing L1; zeros when !live (src must still be a valid address)
__device__ __forceinline__ void cp16(unsigned dst, const void* src, bool live) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(live ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
// the 128-byte swizzle of a [rows][128] tile: 16-byte chunk c of row r at chunk c ^ (r & 7), so the eight rows an
// ldmatrix matrix reads sit in eight different bank groups
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

// One stage of a CTA's run: the K tile kt of an output tile (segment si's rows from row0, tokens from tok0); first and
// last open and close the tile's sums.
struct Step {
    int si, row0, tok0, kt, split;
    bool first, last;
};
// The CTA's stages in order: a tile CTA's piece (its tile, or its split's share of it; persistent, the same for every
// gridDim.x-th tile after it), or a stream-K CTA's units u0..u1, tile by tile (row tiles fastest). Tiles run tokens
// fastest: the CTAs resident at once read a row tile's weights from L2 for every token tile.
template <class C>
__device__ __forceinline__ Step step_at(const Args& p, int n, bool skc, int u0, int u1, int row_tiles) {
    int row_tile, tok_tile, kt, split = 0;
    bool first, last;
    if (skc) {
        const int u = u0 + n, t = u / p.k_tiles;
        kt = u - t * p.k_tiles;
        row_tile = t % row_tiles;
        tok_tile = p.sk_tok0 + t / row_tiles;
        first = n == 0 || kt == 0;
        last = u + 1 == u1 || kt + 1 == p.k_tiles;
    } else {
        const int kps = p.k_tiles / p.splits, i = n / kps, j = n - i * kps;
        const int b = (int) blockIdx.x + i * (int) gridDim.x;
        split = b / p.tiles;
        const int tile = b - split * p.tiles;
        row_tile = tile / p.tok_tiles;
        tok_tile = tile - row_tile * p.tok_tiles;
        kt = split * kps + j;
        first = j == 0;
        last = j + 1 == kps;
    }
    int si = 0;
    for (int i = 1; i < p.nseg; ++i)
        if (row_tile >= p.seg[i].tile0) si = i;
    return Step{si, (row_tile - p.seg[si].tile0) * C::BR, tok_tile * C::BT, kt, split, first, last};
}

// A stage's tiles into shared memory: each thread copies the same chunks of every stage; rows past the tokens or past the
// segment's rows read as zeros.
template <class C>
__device__ __forceinline__ void load_stage(const Args& p, const Step& s, unsigned char* stage, int tid) {
    const int64_t k0 = (int64_t) s.kt * BK;
#pragma unroll
    for (int j = 0; j < C::BT * BK / 16 / C::NT; ++j) {
        const int i = tid + j * C::NT, row = i >> 3, c = i & 7, tk = s.tok0 + row;
        const bool live = tk < p.ntok;
        cp16(su(stage + sw(row, c * 16)), p.act + (int64_t) (live ? tk : 0) * p.K + k0 + c * 16, live);
    }
    const int8_t* w = p.seg[s.si].w;
    const int rows = p.seg[s.si].rows;
#pragma unroll
    for (int j = 0; j < C::BR * BK / 16 / C::NT; ++j) {
        const int i = tid + j * C::NT, row = i >> 3, c = i & 7, r = s.row0 + row;
        const bool live = r < rows;
        cp16(su(stage + C::ACT + sw(row, c * 16)), w + (int64_t) (live ? r : 0) * p.K + k0 + c * 16, live);
    }
}

template <class C>
__global__ void __launch_bounds__(C::NT, 1) gemm_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(128) unsigned char raw[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / C::WR, wrw = warp % C::WR;
    const int row_tiles = p.tiles / p.tok_tiles;
    const bool skc = !p.persist && (int) blockIdx.x >= p.tiles * p.splits;
    int u0 = 0, u1 = 0, nsteps;
    if (skc) {
        const int j = (int) blockIdx.x - p.tiles * p.splits;
        u0 = (int) ((int64_t) p.sk_units * j / p.sk_ctas);
        u1 = (int) ((int64_t) p.sk_units * (j + 1) / p.sk_ctas);
        nsteps = u1 - u0;
    } else {
        const int kps = p.k_tiles / p.splits;
        nsteps = p.persist ? ((p.tiles - 1 - (int) blockIdx.x) / (int) gridDim.x + 1) * kps : kps;
    }
    // the ring: stage n in slot n % ST, ST - 1 stages in flight ahead of the one the warps multiply
#pragma unroll
    for (int s = 0; s < C::ST - 1; ++s) {
        if (s < nsteps) load_stage<C>(p, step_at<C>(p, s, skc, u0, u1, row_tiles), raw + s * C::STAGE, tid);
        cp_commit();
    }
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    // B: two 8-row tiles a ldmatrix.x4 (matrices: rows 0-7 then 8-15 of the pair, bytes 0-15 then 16-31 of the k32 step)
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    static_assert(C::MR % 2 == 0);
    int acc[C::MT][C::MR][4] = {};
    for (int n = 0; n < nsteps; ++n) {
        cp_wait<C::ST - 2>();
        __syncthreads();   // stage n landed for every thread; slot (n - 1) % ST is free
        if (const int m = n + C::ST - 1; m < nsteps)
            load_stage<C>(p, step_at<C>(p, m, skc, u0, u1, row_tiles), raw + (m % C::ST) * C::STAGE, tid);
        cp_commit();
        const Step pc = step_at<C>(p, n, skc, u0, u1, row_tiles);
        if (pc.first) {
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[mt][mr][e] = 0;
        }
        const unsigned char* as = raw + (n % C::ST) * C::STAGE;
        const unsigned char* ws = as + C::ACT;
        unsigned af[2][C::MT][4], bf[2][C::MR][2];
        auto load = [&](int ks, unsigned (&a)[C::MT][4], unsigned (&b)[C::MR][2]) {
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * C::WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < C::MR; mr += 2)
                ldsm4(b[mr][0], b[mr][1], b[mr + 1][0], b[mr + 1][1], su(ws + sw(wrw * C::WROW + mr * 8 + b_row, ks * 32 + b_col)));
        };
        load(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < BK / 32; ++ks) {
            const int slot = ks & 1;
            if (ks + 1 < BK / 32) load(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr)
                    mma_s8(acc[mt][mr], af[slot][mt][0], af[slot][mt][1], af[slot][mt][2], af[slot][mt][3], bf[slot][mr][0],
                           bf[slot][mr][1]);
        }
        if (!pc.last) continue;
        const Seg& sg = p.seg[pc.si];
        const int g = lane >> 2, c2 = 2 * (lane & 3);
        const int tk0 = pc.tok0 + wtk * C::WTOK + g, r0 = pc.row0 + wrw * C::WROW + c2;   // + mt * 16 + h * 8, + mr * 8
        if (skc || p.part != nullptr) {
#pragma unroll
            for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int tk = tk0 + mt * 16 + h * 8;
                    if (tk >= p.ntok) continue;
                    // stream-K: the share's exact sums, added in any order (int32); split K: the split's exact sums.
                    // finish_kernel adds and scales them
                    int* prow = skc ? p.sk + (int64_t) (tk - p.sk_tok0 * C::BT) * sg.rows
                                    : p.part + ((int64_t) pc.split * p.ntok + tk) * p.part_ld + sg.part_off;
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr) {
                        const int r = r0 + mr * 8;
                        if (r >= sg.rows) continue;   // the segment's last tile past its rows
                        if (skc) {
                            atomicAdd(prow + r, acc[mt][mr][2 * h]);
                            atomicAdd(prow + r + 1, acc[mt][mr][2 * h + 1]);
                        } else {
                            *reinterpret_cast<int2*>(prow + r) = make_int2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                        }
                    }
                }
            continue;
        }
        // every scale first: loads issued after a store could not pass it (the output might alias them)
        float2 swv[C::MR];
        float sa[C::MT][2];
#pragma unroll
        for (int mr = 0; mr < C::MR; ++mr)
            swv[mr] = r0 + mr * 8 < sg.rows ? __ldg(reinterpret_cast<const float2*>(sg.scale + r0 + mr * 8)) : make_float2(0.0f, 0.0f);
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tk0 + mt * 16 + h * 8;
                sa[mt][h] = tk < p.ntok ? __ldg(p.a_scale + tk) : 0.0f;
            }
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tk0 + mt * 16 + h * 8;
                if (tk >= p.ntok) continue;
                float2 v[C::MR];
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr)
                    v[mr] = make_float2(i8_value(acc[mt][mr][2 * h], sa[mt][h], swv[mr].x),
                                        i8_value(acc[mt][mr][2 * h + 1], sa[mt][h], swv[mr].y));
                if (p.epi == (int) Epilogue::Add) {   // the row's previous values first, for the same reason
                    float2 prev[C::MR];
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr)
                        if (r0 + mr * 8 < sg.rows) prev[mr] = *reinterpret_cast<const float2*>(static_cast<const float*>(sg.dst) + (int64_t) tk * sg.ld + r0 + mr * 8);
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr)
                        v[mr] = make_float2(__fadd_rn(prev[mr].x, v[mr].x), __fadd_rn(prev[mr].y, v[mr].y));
                }
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    const int r = r0 + mr * 8;
                    if (r >= sg.rows) continue;   // the segment's last tile past its rows
                    i8_store2(sg.dst, sg.ld, tk, r, v[mr], p.epi == (int) Epilogue::Add ? (int) Epilogue::Store : p.epi);
                }
            }
    }
}

// The splits' sums of a split-K product added (exact in int32, so in any order) and stored as the GEMM's epilogue would:
// the same bits as one CTA over the whole K. Two rows a thread.
__global__ void __launch_bounds__(256) finish_kernel(const int* __restrict__ part, int64_t pld, int splits, int ntok, int rows,
                                                     const float* __restrict__ a_scale, const float* __restrict__ w_scale,
                                                     void* __restrict__ dst, int64_t ld, int epi) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x, half = rows / 2;
    if (i >= (int64_t) ntok * half) return;
    const int tk = (int) (i / half), r = 2 * (int) (i - (int64_t) tk * half);
    int2 s = make_int2(0, 0);
    for (int k = 0; k < splits; ++k) {
        const int2 v = *reinterpret_cast<const int2*>(part + ((int64_t) k * ntok + tk) * pld + r);
        s.x += v.x;
        s.y += v.y;
    }
    const float sa = a_scale[tk];
    const float2 swv = *reinterpret_cast<const float2*>(w_scale + r);
    i8_store2(dst, ld, tk, r, make_float2(i8_value(s.x, sa, swv.x), i8_value(s.y, sa, swv.y)), epi);
}

// The few-token form (decode and verify windows): one warp per weight row, the row read once for every token, the
// exact int32 dot product and then the GEMM's own epilogue arithmetic, so the bits are the GEMM's.
constexpr int GV_WARPS = 8;
template <int T>
__global__ void __launch_bounds__(GV_WARPS * 32) gemv_kernel(const __grid_constant__ Args p) {
    const int lane = threadIdx.x & 31;
    int64_t row = (int64_t) blockIdx.x * GV_WARPS + (threadIdx.x >> 5);
    int si = 0;
    while (si + 1 < p.nseg && row >= p.seg[si].rows) { row -= p.seg[si].rows; ++si; }
    const Seg& sg = p.seg[si];
    if (row >= sg.rows) return;
    const int64_t wrow = sg.ids != nullptr ? (int64_t) max(__ldg(sg.ids + row), 0) : row;
    const int8_t* wr = sg.w + wrow * p.K;
    int sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0;
    for (int64_t off = lane * 16; off < p.K; off += 512) {
        const int4 wv = __ldg(reinterpret_cast<const int4*>(wr + off));
#pragma unroll
        for (int t = 0; t < T; ++t)
            if (t < p.ntok) {
                const int4 av = __ldg(reinterpret_cast<const int4*>(p.act + (int64_t) t * p.K + off));
                sum[t] = __dp4a(wv.x, av.x, sum[t]);
                sum[t] = __dp4a(wv.y, av.y, sum[t]);
                sum[t] = __dp4a(wv.z, av.z, sum[t]);
                sum[t] = __dp4a(wv.w, av.w, sum[t]);
            }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], o);
    if (lane < T && lane < p.ntok) {
        int s = sum[0];
#pragma unroll
        for (int t = 1; t < T; ++t)
            if (lane == t) s = sum[t];
        const float v = i8_value(s, p.a_scale[lane], sg.scale[wrow]);
        if (p.epi == (int) Epilogue::StoreBF16) {
            static_cast<__nv_bfloat16*>(sg.dst)[(int64_t) lane * sg.ld + row] = __float2bfloat16_rn(v);
        } else if (p.epi == (int) Epilogue::StoreF16) {
            static_cast<uint16_t*>(sg.dst)[(int64_t) lane * sg.ld + row] = (uint16_t) half_bits(v);
        } else {
            float* o = static_cast<float*>(sg.dst) + (int64_t) lane * sg.ld + row;
            *o = p.epi == (int) Epilogue::Add ? __fadd_rn(*o, v) : v;
        }
    }
}

// Rows into a plane: one block per row, with i8_rows.cuh's arithmetic (the producers' fused form gives the same bits).
template <class T> __device__ __forceinline__ float4 load4(const T* p);
template <> __device__ __forceinline__ float4 load4<float>(const float* p) { return *reinterpret_cast<const float4*>(p); }
template <> __device__ __forceinline__ float4 load4<__half>(const __half* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
template <> __device__ __forceinline__ float4 load4<__nv_bfloat16>(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
constexpr int QT = 256;
template <class T>
__global__ void __launch_bounds__(QT) quantize_kernel(const T* __restrict__ x, int64_t cols, int64_t ld,
                                                      int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[QT / 32];
    const int64_t r = blockIdx.x;
    const T* xr = x + r * ld;
    float amax = 0.0f;
    for (int64_t c = threadIdx.x * 4; c < cols; c += QT * 4) {
        const float4 v = load4<T>(xr + c);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = block_amax<QT>(amax, red);
    const float s = row_scale(amax), inv = row_inv(amax);
    for (int64_t c = threadIdx.x * 4; c < cols; c += QT * 4) {
        const float4 v = load4<T>(xr + c);
        codes4(codes + r * cols + c, v.x, v.y, v.z, v.w, inv);
    }
    if (threadIdx.x == 0) scales[r] = s;
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

int sm_count() {
    static std::atomic<int> n{0};
    int v = n.load(std::memory_order_relaxed);
    if (v == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        if (v <= 0) v = 1;
        n.store(v, std::memory_order_relaxed);
    }
    return v;
}

void check(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, int64_t& rows) {
    if (nseg > kMaxSegments || w_cols % BK != 0) {
        granite::log::error("granite", "i8 gemm: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    rows = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 128 != 0 || ((uintptr_t) s.w & 15) != 0 || ((uintptr_t) s.dst & 7) != 0 ||
            s.ld_dst % 2 != 0 || s.ld_dst < s.rows) {
            granite::log::error("granite", "i8 gemm: segment %d: [%lld x %lld] matrix, ld %lld, %lld tokens", i,
                                (long long) s.rows, (long long) w_cols, (long long) s.ld_dst, (long long) tokens);
            std::exit(1);
        }
        rows += s.rows;
    }
}

template <class C>
int tiles_of(const Segment* seg, int nseg) {
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) tiles += (int) ((seg[i].rows + C::BR - 1) / C::BR);
    return tiles;
}
// stream-K: the token tiles before sk_tok0 as tiles, the rest shared by sk_ctas CTAs through the int32 sums in sk
struct StreamK {
    int tok0 = 0, ctas = 0;
    int* sums = nullptr;
};
template <class C>
void launch(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, cudaStream_t stream,
            int splits = 1, int* part = nullptr, StreamK sk = {}, bool persist = false) {
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) { granite::log::error("granite", "i8 gemm: device %d out of range", dev); std::exit(1); }
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gemm_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) {
            granite::log::error("granite", "i8 gemm: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    Args p{};
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.seg[i] = {static_cast<const int8_t*>(s.w), s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols),
                    s.dst, s.ld_dst, (int) s.rows, tiles, nullptr, p.part_ld};
        tiles += (int) ((s.rows + C::BR - 1) / C::BR);
        p.part_ld += (int) s.rows;
    }
    p.act = static_cast<const int8_t*>(act);
    p.a_scale = plane_scales(const_cast<void*>(act), tokens, w_cols);
    p.K = w_cols;
    p.nseg = nseg;
    p.ntok = (int) tokens;
    const int tok_all = (int) ((tokens + C::BT - 1) / C::BT);
    p.tok_tiles = sk.ctas > 0 ? sk.tok0 : tok_all;
    p.k_tiles = (int) (w_cols / BK);
    p.epi = (int) epi;
    p.tiles = tiles * p.tok_tiles;
    p.splits = splits;
    p.part = splits > 1 ? part : nullptr;
    if (sk.ctas > 0) {
        p.sk = sk.sums;
        p.sk_tok0 = sk.tok0;
        p.sk_ctas = sk.ctas;
        p.sk_units = tiles * (tok_all - sk.tok0) * p.k_tiles;
        cudaMemsetAsync(sk.sums, 0, (size_t) (tokens - (int64_t) sk.tok0 * C::BT) * (size_t) seg[0].rows * 4, stream);
    }
    p.persist = persist;
    const int64_t grid = persist ? std::min<int64_t>(p.tiles, sm_count()) : (int64_t) p.tiles * splits + sk.ctas;
    gemm_kernel<C><<<(unsigned) grid, C::NT, C::SMEM, stream>>>(p);
    ck("gemm");
    if (sk.ctas > 0) {
        const int64_t t0 = (int64_t) sk.tok0 * C::BT, nt = tokens - t0, n = nt * (seg[0].rows / 2);
        const bool narrow = epi == Epilogue::StoreBF16 || epi == Epilogue::StoreF16;
        void* dst = static_cast<uint8_t*>(seg[0].dst) + t0 * seg[0].ld_dst * (narrow ? 2 : 4);
        finish_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(sk.sums, seg[0].rows, 1, (int) nt, (int) seg[0].rows,
                                                                       p.a_scale + t0, p.seg[0].scale, dst, seg[0].ld_dst, (int) epi);
        ck("finish");
    }
    for (int i = 0; splits > 1 && i < nseg; ++i) {
        const int64_t n = tokens * (seg[i].rows / 2);
        finish_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(part + p.seg[i].part_off, p.part_ld, splits, (int) tokens,
                                                                       (int) seg[i].rows, p.a_scale, p.seg[i].scale, seg[i].dst,
                                                                       seg[i].ld_dst, (int) epi);
        ck("finish");
    }
}

}  // namespace

size_t plane_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * sizeof(float); }
float* plane_scales(void* plane, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(plane) + scale_off(rows, cols));
}

void quantize_into(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, int8_t* codes, float* sc, void* stream) {
    if (rows <= 0) return;
    if (cols % 4 != 0 || ld % 4 != 0) {
        granite::log::error("granite", "i8 gemm: rows of %lld values (ld %lld)", (long long) cols, (long long) ld);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned grid = (unsigned) rows;
    if (in == In::F32)
        quantize_kernel<float><<<grid, QT, 0, s>>>(static_cast<const float*>(x), cols, ld, codes, sc);
    else if (in == In::F16)
        quantize_kernel<__half><<<grid, QT, 0, s>>>(static_cast<const __half*>(x), cols, ld, codes, sc);
    else
        quantize_kernel<__nv_bfloat16><<<grid, QT, 0, s>>>(static_cast<const __nv_bfloat16*>(x), cols, ld, codes, sc);
    ck("quantize");
}

void quantize(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, void* plane, void* stream) {
    quantize_into(x, in, rows, cols, ld, static_cast<int8_t*>(plane), plane_scales(plane, rows, cols), stream);
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    void* ws, size_t ws_bytes) {
    if (tokens <= 0 || nseg < 1) return;
    if (tokens <= kGemvMaxT) return gemv_segmented(seg, nseg, w_cols, act, tokens, epi, stream);
    for (int i = 0; i < nseg; ++i)
        if (seg[i].row_ids != nullptr) {
            granite::log::error("granite", "i8 gemm: a row map over %lld tokens (the few-token form only)", (long long) tokens);
            std::exit(1);
        }
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t sms = sm_count(), k_tiles = w_cols / BK;
    const auto waves = [&](int64_t ctas) { return (ctas + sms - 1) / sms; };
    // K split where the output tiles leave SMs idle (a window of a few hundred tokens): the cost in stage times, a
    // split's waves times its stages plus its ring's fill, and the pass that adds the splits (its int32 sums written and
    // read, in the stages' bytes over every SM)
    const auto split_of = [&](int64_t tiles, int bt, int br) {
        double best = (double) waves(tiles) * (double) (k_tiles + 1);
        int split = 1;
        for (int sp = 2; ws != nullptr && sp <= 16; sp *= 2) {
            if (k_tiles % sp != 0 || k_tiles / sp < 2 || (size_t) sp * (size_t) tokens * (size_t) rows * 4 > ws_bytes) continue;
            const double fin = 8.0 * (double) sp * (double) tokens * (double) rows / ((double) sms * (double) (bt + br) * BK);
            const double c = (double) waves(tiles * sp) * (double) (k_tiles / sp + 1) + fin;
            if (c < 0.85 * best) { best = c; split = sp; }
        }
        return split;
    };
    if (tokens <= 32) {
        const int sp = split_of(tiles_of<Tiny>(seg, nseg) * ((tokens + Tiny::BT - 1) / Tiny::BT), Tiny::BT, Tiny::BR);
        return launch<Tiny>(seg, nseg, w_cols, act, tokens, epi, st, sp, static_cast<int*>(ws));
    }
    if (tokens < 128) {
        const int sp = split_of(tiles_of<Small>(seg, nseg) * ((tokens + Small::BT - 1) / Small::BT), Small::BT, Small::BR);
        return launch<Small>(seg, nseg, w_cols, act, tokens, epi, st, sp, static_cast<int*>(ws));
    }
    // the 128 x 256 tile, or 128 x 128 where it fills the card in fewer waves, and K split (the splits' int32 sums in ws)
    // where the tiles leave SMs idle. The cost in a 128 x 256 tile's stage times: the waves times the stages a CTA runs
    // (plus one to fill its ring); a 128 x 128 stage takes about 0.77 of one.
    const int64_t tok_big = (tokens + Big::BT - 1) / Big::BT;
    const int64_t t_big = tiles_of<Big>(seg, nseg) * tok_big, t_mid = tiles_of<Mid>(seg, nseg) * ((tokens + Mid::BT - 1) / Mid::BT);
    double best = (double) waves(t_big) * (double) (k_tiles + 1);
    int split = 1;
    bool mid = false;
    if (const double c = 0.77 * (double) waves(t_mid) * (double) (k_tiles + 1); c < best) { best = c; mid = true; }
    if (ws != nullptr)
        for (int s = 2; s <= 16; s *= 2) {
            if (k_tiles % s != 0 || k_tiles / s < 2 || (size_t) s * (size_t) tokens * (size_t) rows * 4 > ws_bytes) continue;
            const double c = (double) waves(t_big * s) * (double) (k_tiles / s + 1);
            if (c < 0.85 * best) { best = c; split = s; mid = false; }
        }
    // stream-K where the tiles leave a part wave: the whole waves' token tiles as tiles, the rest shared evenly by every
    // SM (the stages over the SMs, plus the ring's fill and the zeroing and finishing of the shared tiles' sums)
    StreamK sk;
    if (nseg == 1 && ws != nullptr) {
        const int64_t rt = tiles_of<Big>(seg, nseg), dp_tok = t_big / sms * sms / rt;
        const int64_t sk_tiles = t_big - dp_tok * rt, sk_tok = tokens - dp_tok * Big::BT;
        if (dp_tok > 0 && sk_tiles > 0 && (size_t) sk_tok * (size_t) rows * 4 <= ws_bytes) {
            const double c = (double) waves(dp_tok * rt) * (double) (k_tiles + 1) +
                             std::ceil((double) (sk_tiles * k_tiles) / (double) sms) + 2.0 + 8.0 * (double) sk_tiles / (double) sms;
            if (c < 0.85 * best) {
                best = c;
                split = 1;
                mid = false;
                sk = {(int) dp_tok, (int) std::min<int64_t>(sms, sk_tiles * k_tiles), static_cast<int*>(ws)};
            }
        }
    }
    if (sk.ctas > 0) return launch<Big>(seg, nseg, w_cols, act, tokens, epi, st, 1, nullptr, sk);
    if (split > 1) return launch<Big>(seg, nseg, w_cols, act, tokens, epi, st, split, static_cast<int*>(ws));
    if (mid) return launch<Mid>(seg, nseg, w_cols, act, tokens, epi, st);
    // a short K (a few stages a tile) over many waves: persistent CTAs, each tile's stores under the next tile's loads
    launch<Big>(seg, nseg, w_cols, act, tokens, epi, st, 1, nullptr, {}, t_big > sms);
}

void gemv_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream) {
    if (tokens <= 0 || nseg < 1) return;
    if (nseg > kMaxSegments || w_cols % 16 != 0 || tokens > kGemvMaxT) {
        granite::log::error("granite", "i8 gemv: %d segments of %lld columns, %lld tokens", nseg, (long long) w_cols,
                            (long long) tokens);
        std::exit(1);
    }
    Args p{};
    int64_t rows = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.row_ids != nullptr && s.scales == nullptr) {
            granite::log::error("granite", "i8 gemv: a row map takes the weight's own scales");
            std::exit(1);
        }
        p.seg[i] = {static_cast<const int8_t*>(s.w), s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols),
                    s.dst, s.ld_dst, (int) s.rows, 0, s.row_ids, 0};
        rows += s.rows;
    }
    p.act = static_cast<const int8_t*>(act);
    p.a_scale = plane_scales(const_cast<void*>(act), tokens, w_cols);
    p.K = w_cols;
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.epi = (int) epi;
    const unsigned grid = (unsigned) ((rows + GV_WARPS - 1) / GV_WARPS);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (tokens) {
    case 1: gemv_kernel<1><<<grid, GV_WARPS * 32, 0, st>>>(p); break;
    case 2: gemv_kernel<2><<<grid, GV_WARPS * 32, 0, st>>>(p); break;
    case 3: case 4: gemv_kernel<4><<<grid, GV_WARPS * 32, 0, st>>>(p); break;
    default: gemv_kernel<8><<<grid, GV_WARPS * 32, 0, st>>>(p); break;
    }
    ck("gemv");
}

void gemm(const void* w, int64_t w_rows, int64_t w_cols, const void* act, int64_t tokens, float* dst, int64_t ld_dst,
          Epilogue epi, void* stream) {
    const Segment s{w, w_rows, dst, ld_dst, nullptr};
    gemm_segmented(&s, 1, w_cols, act, tokens, epi, stream, nullptr, 0);
}

}  // namespace granite::models::qwen4exp::kernels::i8
