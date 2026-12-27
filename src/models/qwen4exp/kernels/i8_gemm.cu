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
};
struct Args {
    Seg seg[kMaxSegments];
    const int8_t* act;              // codes [tokens][K]
    const float* a_scale;           // [tokens]
    int64_t K;
    int nseg, ntok, tok_tiles, k_tiles, epi;
    int tiles;     // the output tiles; the CTAs loop over them (tile += gridDim.x): the next tile's loads under this one's stores
};
// the stored value of a sum: (float) sum * s_token * s_row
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
    *reinterpret_cast<float2*>(static_cast<float*>(dst) + (int64_t) tk * ld + r) = v;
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
    int si, row0, tok0, kt;
    bool first, last;
};
// The CTA's stages in order: its tile's, then those of every gridDim.x-th tile after it. Tiles run tokens fastest: the
// CTAs resident at once read a row tile's weights from L2 for every token tile.
template <class C>
__device__ __forceinline__ Step step_at(const Args& p, int n) {
    const int i = n / p.k_tiles, kt = n - i * p.k_tiles, tile = (int) blockIdx.x + i * (int) gridDim.x;
    const int row_tile = tile / p.tok_tiles, tok_tile = tile - row_tile * p.tok_tiles;
    int si = 0;
    for (int j = 1; j < p.nseg; ++j)
        if (row_tile >= p.seg[j].tile0) si = j;
    return Step{si, (row_tile - p.seg[si].tile0) * C::BR, tok_tile * C::BT, kt, kt == 0, kt + 1 == p.k_tiles};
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
    const int nsteps = ((p.tiles - 1 - (int) blockIdx.x) / (int) gridDim.x + 1) * p.k_tiles;
    // the ring: stage n in slot n % ST, ST - 1 stages in flight ahead of the one the warps multiply
#pragma unroll
    for (int s = 0; s < C::ST - 1; ++s) {
        if (s < nsteps) load_stage<C>(p, step_at<C>(p, s), raw + s * C::STAGE, tid);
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
            load_stage<C>(p, step_at<C>(p, m), raw + (m % C::ST) * C::STAGE, tid);
        cp_commit();
        const Step pc = step_at<C>(p, n);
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
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    const int r = r0 + mr * 8;
                    if (r >= sg.rows) continue;   // the segment's last tile past its rows
                    i8_store2(sg.dst, sg.ld, tk, r, v[mr], p.epi);
                }
            }
    }
}

// The few-token form: one warp per weight row, the row read once for every token, the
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
    const int8_t* wr = sg.w + row * p.K;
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
        const float v = i8_value(s, p.a_scale[lane], sg.scale[row]);
        if (p.epi == (int) Epilogue::StoreBF16) {
            static_cast<__nv_bfloat16*>(sg.dst)[(int64_t) lane * sg.ld + row] = __float2bfloat16_rn(v);
        } else if (p.epi == (int) Epilogue::StoreF16) {
            static_cast<uint16_t*>(sg.dst)[(int64_t) lane * sg.ld + row] = (uint16_t) half_bits(v);
        } else {
            static_cast<float*>(sg.dst)[(int64_t) lane * sg.ld + row] = v;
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

void check(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens) {
    if (nseg > kMaxSegments || w_cols % BK != 0) {
        granite::log::error("granite", "i8 gemm: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 128 != 0 || ((uintptr_t) s.w & 15) != 0 || ((uintptr_t) s.dst & 7) != 0 ||
            s.ld_dst % 2 != 0 || s.ld_dst < s.rows) {
            granite::log::error("granite", "i8 gemm: segment %d: [%lld x %lld] matrix, ld %lld, %lld tokens", i,
                                (long long) s.rows, (long long) w_cols, (long long) s.ld_dst, (long long) tokens);
            std::exit(1);
        }
    }
}

template <class C>
int tiles_of(const Segment* seg, int nseg) {
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) tiles += (int) ((seg[i].rows + C::BR - 1) / C::BR);
    return tiles;
}

template <class C>
void launch(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, cudaStream_t stream) {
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
                    s.dst, s.ld_dst, (int) s.rows, tiles};
        tiles += (int) ((s.rows + C::BR - 1) / C::BR);
    }
    p.act = static_cast<const int8_t*>(act);
    p.a_scale = plane_scales(const_cast<void*>(act), tokens, w_cols);
    p.K = w_cols;
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.tok_tiles = (int) ((tokens + C::BT - 1) / C::BT);
    p.k_tiles = (int) (w_cols / BK);
    p.epi = (int) epi;
    p.tiles = tiles * p.tok_tiles;
    gemm_kernel<C><<<(unsigned) std::min(p.tiles, sm_count()), C::NT, C::SMEM, stream>>>(p);
    ck("gemm");
}

void launch_gemv(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, cudaStream_t st) {
    if (nseg > kMaxSegments || w_cols % 16 != 0) {
        granite::log::error("granite", "i8 gemv: %d segments of %lld columns, %lld tokens", nseg, (long long) w_cols,
                            (long long) tokens);
        std::exit(1);
    }
    Args p{};
    int64_t rows = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.seg[i] = {static_cast<const int8_t*>(s.w), s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols),
                    s.dst, s.ld_dst, (int) s.rows, 0};
        rows += s.rows;
    }
    p.act = static_cast<const int8_t*>(act);
    p.a_scale = plane_scales(const_cast<void*>(act), tokens, w_cols);
    p.K = w_cols;
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.epi = (int) epi;
    const unsigned grid = (unsigned) ((rows + GV_WARPS - 1) / GV_WARPS);
    switch (tokens) {
    case 1: gemv_kernel<1><<<grid, GV_WARPS * 32, 0, st>>>(p); break;
    case 2: gemv_kernel<2><<<grid, GV_WARPS * 32, 0, st>>>(p); break;
    case 3: case 4: gemv_kernel<4><<<grid, GV_WARPS * 32, 0, st>>>(p); break;
    default: gemv_kernel<8><<<grid, GV_WARPS * 32, 0, st>>>(p); break;
    }
    ck("gemv");
}

}  // namespace

size_t plane_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * sizeof(float); }
float* plane_scales(void* plane, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(plane) + scale_off(rows, cols));
}

void quantize(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, void* plane, void* stream) {
    if (rows <= 0) return;
    if (cols % 4 != 0 || ld % 4 != 0) {
        granite::log::error("granite", "i8 gemm: rows of %lld values (ld %lld)", (long long) cols, (long long) ld);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned grid = (unsigned) rows;
    int8_t* codes = static_cast<int8_t*>(plane);
    float* sc = plane_scales(plane, rows, cols);
    if (in == In::F32)
        quantize_kernel<float><<<grid, QT, 0, s>>>(static_cast<const float*>(x), cols, ld, codes, sc);
    else if (in == In::F16)
        quantize_kernel<__half><<<grid, QT, 0, s>>>(static_cast<const __half*>(x), cols, ld, codes, sc);
    else
        quantize_kernel<__nv_bfloat16><<<grid, QT, 0, s>>>(static_cast<const __nv_bfloat16*>(x), cols, ld, codes, sc);
    ck("quantize");
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream) {
    if (tokens <= 0 || nseg < 1) return;
    const cudaStream_t st = (cudaStream_t) stream;
    if (tokens <= kGemvMaxT) return launch_gemv(seg, nseg, w_cols, act, tokens, epi, st);
    check(seg, nseg, w_cols, tokens);
    const int64_t sms = sm_count();
    const auto waves = [&](int64_t ctas) { return (ctas + sms - 1) / sms; };
    if (tokens <= 32) return launch<Tiny>(seg, nseg, w_cols, act, tokens, epi, st);
    if (tokens < 128) return launch<Small>(seg, nseg, w_cols, act, tokens, epi, st);
    // the 128 x 256 tile, or 128 x 128 where it fills the card in fewer waves; a 128 x 128 stage takes about 0.77 of the
    // other's time
    const int64_t tok_tiles = (tokens + Big::BT - 1) / Big::BT;
    if (0.77 * (double) waves(tiles_of<Mid>(seg, nseg) * tok_tiles) < (double) waves(tiles_of<Big>(seg, nseg) * tok_tiles))
        return launch<Mid>(seg, nseg, w_cols, act, tokens, epi, st);
    launch<Big>(seg, nseg, w_cols, act, tokens, epi, st);
}

}  // namespace granite::models::qwen4exp::kernels::i8
