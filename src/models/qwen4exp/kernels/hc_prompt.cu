// src/models/qwen4exp/kernels/hc_prompt.cu - the hyper-connection read of a prompt chunk (hc_prompt.hpp): the encode, a
// block two streams of a row, then the down product, lo's E4M3 rounding and the up product with the gates and the streams'
// mean in its epilogue.
//
// The products are GEMMs on m16n8k16 f16 tensor cores. A thread holds four E4M3 bytes of a row: the even ones become the f16
// pair of logical k {2q, 2q + 1} and the odd ones the pair of {2q + 8, 2q + 9}, the same way for both operands, so every
// product pairs the right two codes.
#include "granite/models/qwen4exp/kernels/hc_prompt.hpp"

#include "hc_read.cuh"
#include "granite/kernels/half_bits.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp {
namespace {

using namespace hc;

// ---- the scratch: encode outputs, then lo ----------------------------------------------------------------------------

// The encode's outputs and lo.
struct Scratch {
    float* seg_scale;
    float* inj;
    float* lo;
    uint8_t* codes;
    uint16_t* xn;
};

constexpr size_t round256(size_t n) { return (n + 255) & ~(size_t) 255; }

struct PromptScratch {
    Scratch sc;           // the encode stage's view (segment scales, injection partials, codes, xn)
    float* ls = nullptr;  // [T] lo's E4M3 scale times kProdScale
    uint8_t* lo_codes = nullptr;   // [T][256]
};

PromptScratch prompt_scratch(void* p, int T) {
    char* b = static_cast<char*>(p);
    PromptScratch s;
    size_t o = 0;
    s.sc.seg_scale = reinterpret_cast<float*>(b + o);
    o += round256(sizeof(float) * (size_t) T * kSegs);
    s.sc.inj = reinterpret_cast<float*>(b + o);
    o += round256(sizeof(float) * (size_t) T * kSegs * 4);
    s.sc.lo = reinterpret_cast<float*>(b + o);
    o += round256(sizeof(float) * (size_t) T * kLr);
    s.ls = reinterpret_cast<float*>(b + o);
    o += round256(sizeof(float) * (size_t) T);
    s.lo_codes = reinterpret_cast<uint8_t*>(b + o);
    o += round256((size_t) T * kLr);
    s.sc.codes = reinterpret_cast<uint8_t*>(b + o);
    o += round256((size_t) T * kD);
    s.sc.xn = reinterpret_cast<uint16_t*>(b + o);
    return s;
}

size_t prompt_scratch_bytes(int T) {
    return round256(sizeof(float) * (size_t) T * kSegs) + round256(sizeof(float) * (size_t) T * kSegs * 4) +
           round256(sizeof(float) * (size_t) T * kLr) + round256(sizeof(float) * (size_t) T) + round256((size_t) T * kLr) +
           round256((size_t) T * kD) + round256(sizeof(uint16_t) * (size_t) T * kD);
}

// ---- tensor-core helpers ----------------------------------------------------------------------------------------------

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

// ---- encode -------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void load8_half(const uint16_t* p, float (&v)[8]) {
    const uint4 w = *reinterpret_cast<const uint4*>(p);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = granite::kernels::half_value(word(w, i) & 0xffffu);
        v[2 * i + 1] = granite::kernels::half_value(word(w, i) >> 16);
    }
}

// Item e: row e / 2, streams 2 (e % 2) and 2 (e % 2) + 1, one per half block, 8 features a thread.
__global__ void __launch_bounds__(kThreads, 1) hc_prompt_encode_kernel(const HcPromptArgs a, const Scratch sc) {
    const int item = blockIdx.x;
    __shared__ float s_sums[2][8], s_max[16], s_dots[4][16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, half = tid >> 8, hw = warp & 7, i = tid & 255;
    const int t = item >> 1, s = 2 * (item & 1) + half, row = t * kS + s, d = i * 8;
    float v[8];
    load8(a.R + (size_t) row * kH + d, v);
    // what does not depend on the write, in flight before any wait on it
    float wn[8];
    load8(a.w_norm + (size_t) s * kH + d, wn);
    uint4 wi[4];
    if (a.w_inject != nullptr)
#pragma unroll
        for (int j = 0; j < 4; ++j) wi[j] = *reinterpret_cast<const uint4*>(a.w_inject + (size_t) (j * kS + s) * kH + d);
    const float inj_prev = a.apply ? a.inj_prev[row] : 0.f;
    if (a.apply) {
        float b[8], p[8];
        load8_half(a.bo + (size_t) t * kH + d, b);
        if (a.bo_peer != nullptr) {
            load8_half(a.bo_peer + (size_t) t * kH + d, p);
#pragma unroll
            for (int k = 0; k < 8; ++k) b[k] += p[k];
        }
        if (a.edit != nullptr) edit_write(b, a.edit, a.edit_scale, d, half, hw, lane, true);
        const float gate = hc_gate(inj_prev);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = fmaf(b[k], gate, v[k]);
        store8(a.R + (size_t) row * kH + d, v);
    }
    // the stream's RMS: thread sums, warps (shfl down), the half's 8 warps
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum += v[k] * v[k];
    sum = sum_down(sum);
    if (lane == 0) s_sums[half][hw] = sum;
    __syncthreads();
    const float partial = lane < 8 ? s_sums[half][lane] : 0.f;
    const float rms = sum_down<8>(partial);
    const float inverse = rsqrtf(__shfl_sync(0xffffffffu, rms, 0) * (1.f / kH) + a.eps);
    float x[8];
    uint32_t xb[4];
    const float maximum = norm_values(v, wn, inverse, x, xb);
    *reinterpret_cast<uint4*>(sc.xn + (size_t) t * kD + (size_t) s * kH + d) = make_uint4(xb[0], xb[1], xb[2], xb[3]);
    if (a.w_inject != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float acc = sum_down(inject_dot(wi[j], x));
            if (lane == 0) s_dots[j][warp] = acc;
        }
    }
    if (lane == 0) s_max[warp] = maximum;
    __syncthreads();
    // a segment is two warps
    const int seg = s * 4 + (hw >> 1);
    const float scale = fmaxf(maximum, s_max[warp ^ 1]) / 448.f;
    if ((hw & 1) == 0) {
        if (lane == 0) sc.seg_scale[t * kSegs + seg] = scale;
        if (a.w_inject != nullptr && lane < 4)
            sc.inj[(t * kSegs + seg) * 4 + lane] = s_dots[lane][warp] + s_dots[lane][warp + 1];
    }
    const float inv = scale > 0.f ? 1.f / scale : 0.f;
    uint32_t c[2] = {0u, 0u};
#pragma unroll
    for (int k = 0; k < 8; ++k) c[k >> 2] |= e4m3_code(x[k] * inv) << (8 * (k & 3));
    *reinterpret_cast<uint2*>(sc.codes + (size_t) t * kD + (size_t) s * kH + d) = make_uint2(c[0], c[1]);
}

// ---- down: lo[t][r] = silu(sd[r] / 4 * sum_p scale[t][p] * (codes[t] . down[r]) over segment p) ------------------------

constexpr int kDnBT = 64;                 // rows a block
constexpr int kDnBR = 64;                 // rank rows a block
constexpr int kDnMI = 2;                  // a warp's tile: 16 kDnMI rows by 8 kDnNJ rank rows
constexpr int kDnNJ = 4;
constexpr int kDnKC = 128;                // bytes of K a stage
constexpr int kDnStages = 2;              // one under the products, one on its way
constexpr int kDnStride = kDnKC + 16;     // shared row stride: ldmatrix's eight rows in distinct banks
constexpr int kDnChunks = kD / kDnKC;     // stages over K
constexpr int kDnPerSeg = kSeg / kDnKC;   // stages a segment
constexpr int kDnWarpsR = kDnBR / (8 * kDnNJ);
constexpr int kDnThreads = 32 * (kDnBT / (16 * kDnMI)) * kDnWarpsR;
static_assert(kD % kDnKC == 0 && kSeg % kDnKC == 0 && kDnKC % 32 == 0, "the down product's K tiling");
static_assert(kLr % kDnBR == 0 && kDnBT % (16 * kDnMI) == 0 && kDnBR % (8 * kDnNJ) == 0 && kDnNJ % 2 == 0, "the down product's tiles");

__global__ void __launch_bounds__(kDnThreads) hc_prompt_down_kernel(const uint8_t* __restrict__ codes,
                                                                    const float* __restrict__ seg_scale,
                                                                    const uint8_t* __restrict__ w,
                                                                    const uint16_t* __restrict__ w_scales,
                                                                    float* __restrict__ lo, int T) {
    __shared__ __align__(16) uint8_t sA[kDnStages][kDnBT * kDnStride];
    __shared__ __align__(16) uint8_t sB[kDnStages][kDnBR * kDnStride];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.y * kDnBT, r0 = blockIdx.x * kDnBR;
    const int tw = t0 + 16 * kDnMI * (warp / kDnWarpsR), rw = 8 * kDnNJ * (warp % kDnWarpsR);   // the warp's first row, rank row
    const auto load = [&](int stage, int kc) {
        constexpr int per_row = kDnKC / 16;
        for (int i = tid; i < kDnBT * per_row; i += kDnThreads) {
            const int row = i / per_row, c = i % per_row, t = t0 + row;
            uint8_t* dst = &sA[stage][row * kDnStride + 16 * c];
            if (t < T) cp_async16(dst, codes + (size_t) t * kD + (size_t) kc * kDnKC + 16 * c);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int i = tid; i < kDnBR * per_row; i += kDnThreads) {
            const int row = i / per_row, c = i % per_row;
            cp_async16(&sB[stage][row * kDnStride + 16 * c], w + (size_t) (r0 + row) * kD + (size_t) kc * kDnKC + 16 * c);
        }
    };
    float acc[kDnMI][kDnNJ][4], tot[kDnMI][kDnNJ][4];
#pragma unroll
    for (int i = 0; i < kDnMI; ++i)
#pragma unroll
        for (int j = 0; j < kDnNJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = tot[i][j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < kDnStages - 1; ++s) {
        load(s, s);
        cp_async_commit();
    }
    for (int kc = 0; kc < kDnChunks; ++kc) {
        cp_async_wait<kDnStages - 2>();
        __syncthreads();
        if (kc + kDnStages - 1 < kDnChunks) load((kc + kDnStages - 1) % kDnStages, kc + kDnStages - 1);
        cp_async_commit();
        const uint8_t* A = sA[kc % kDnStages] + (tw - t0) * kDnStride;
        const uint8_t* B = sB[kc % kDnStages] + rw * kDnStride;
#pragma unroll
        for (int kk = 0; kk < kDnKC; kk += 32) {
            // a tile's rank rows are converted once for all its rows
            uint32_t even[kDnNJ][2], odd[kDnNJ][2];
#pragma unroll
            for (int h = 0; h < kDnNJ / 2; ++h) {
                uint32_t b[4];
                ldmatrix_x4(b, B + (16 * h + (lane & 7) + 8 * (lane >> 4)) * kDnStride + kk + 16 * ((lane >> 3) & 1));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    even[2 * h + (i >> 1)][i & 1] = e4m3_even(b[i]);
                    odd[2 * h + (i >> 1)][i & 1] = e4m3_odd(b[i]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < kDnMI; ++mi) {
                uint32_t a[4];
                ldmatrix_x4(a, A + (16 * mi + (lane & 15)) * kDnStride + kk + 16 * (lane >> 4));
#pragma unroll
                for (int st = 0; st < 2; ++st) {
                    const uint32_t x0 = a[2 * st], x8 = a[2 * st + 1];
#pragma unroll
                    for (int nj = 0; nj < kDnNJ; ++nj)
                        mma16816(acc[mi][nj], e4m3_even(x0), e4m3_even(x8), e4m3_odd(x0), e4m3_odd(x8), even[nj][st], odd[nj][st]);
                }
            }
        }
        if ((kc + 1) % kDnPerSeg == 0) {   // a segment is complete: its partials times their row's scale
            const int p = kc / kDnPerSeg;
#pragma unroll
            for (int mi = 0; mi < kDnMI; ++mi) {
                const int ta = tw + 16 * mi + g, tb = ta + 8;
                const float sa = ta < T ? seg_scale[(size_t) ta * kSegs + p] * kProdScale : 0.f;
                const float sb = tb < T ? seg_scale[(size_t) tb * kSegs + p] * kProdScale : 0.f;
#pragma unroll
                for (int nj = 0; nj < kDnNJ; ++nj)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        tot[mi][nj][e] = fmaf(acc[mi][nj][e], e < 2 ? sa : sb, tot[mi][nj][e]);
                        acc[mi][nj][e] = 0.f;
                    }
            }
        }
    }
#pragma unroll
    for (int nj = 0; nj < kDnNJ; ++nj) {
        const int r = r0 + rw + 8 * nj + 2 * q;
        const float s0 = granite::kernels::f32_from_bf16(w_scales[r]), s1 = granite::kernels::f32_from_bf16(w_scales[r + 1]);
#pragma unroll
        for (int mi = 0; mi < kDnMI; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = tw + 16 * mi + g + 8 * h;
                if (t < T)
                    *reinterpret_cast<float2*>(lo + (size_t) t * kLr + r) = make_float2(hc_silu(tot[mi][nj][2 * h] * s0 * .25f),
                                                                                       hc_silu(tot[mi][nj][2 * h + 1] * s1 * .25f));
            }
    }
}

// ---- lo to E4M3 (one scale a row) and the injections (the 16 segment partials in order) --------------------------------

__global__ void __launch_bounds__(256) hc_prompt_lo_kernel(const float* __restrict__ lo, const float* __restrict__ inj,
                                                           uint8_t* __restrict__ lo_codes, float* __restrict__ ls,
                                                           float* __restrict__ inject_out, int T) {
    // 64 threads a row, four rows a block
    __shared__ float s_max[8];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r = tid >> 6, l = tid & 63;
    const int t = blockIdx.x * 4 + r;
    float v[4] = {0.f, 0.f, 0.f, 0.f}, mx = 0.f;
    if (t < T) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k] = lo[(size_t) t * kLr + l + 64 * k];
            mx = fmaxf(mx, fabsf(v[k]));
        }
    }
    mx = warp_amax(mx);
    if (lane == 0) s_max[w] = mx;
    __syncthreads();
    if (t >= T) return;
    const float scale = fmaxf(s_max[2 * r], s_max[2 * r + 1]) / 448.f;
    const float inv = scale > 0.f ? 1.f / scale : 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) lo_codes[(size_t) t * kLr + l + 64 * k] = (uint8_t) e4m3_code(v[k] * inv);
    if (l == 0) ls[t] = scale * kProdScale;
    if (inject_out != nullptr && l < 4) {
        float dot = 0.f;
        for (int p = 0; p < kSegs; ++p) dot += inj[((size_t) t * kSegs + p) * 4 + l];
        inject_out[(size_t) t * 4 + l] = dot;
    }
}

// ---- up: mixed[t][d] = f16(mean_s xn[t][s][d] * sigmoid(su[s][d] * ls[t] * (lo_codes[t] . up[s][d]))) ----------------

// The weights go from the L2 straight into registers; only lo's codes, as f16, sit in shared memory, which every warp reads.
constexpr int kUpBT = 64;                 // rows a block
constexpr int kUpBD = 64;                 // features a block, 16 a warp, a stream after the other
constexpr int kUpThreads = 2 * kUpBD;
constexpr int kUpMI = kUpBT / 16;         // a warp's tile: 16 kUpMI rows by 8 kUpNJ features
constexpr int kUpNJ = 2;
constexpr int kUpSteps = kLr / 64;        // 64 bytes of K a step
static_assert(kS == 4 && kH % kUpBD == 0 && kUpThreads % 32 == 0 && kUpBD / 16 == kUpThreads / 32, "the up product's tiling");

/// Byte offset of 16-byte piece p of a row's 512 bytes: the piece XOR the row's low three bits, so ldmatrix's eight rows of
/// one piece fall in distinct banks.
__device__ __forceinline__ int up_at(int row, int p) { return row * 2 * kLr + 16 * (p ^ (row & 7)); }
__device__ __forceinline__ uint4 ld_shared_weights(const void* p) {   // read by every row block: they may stay in L1
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
/// Four neighbouring threads hold a 16-byte piece each: every one gets its own word of the four, in piece order, which puts
/// the K values of one product together as ldmatrix would (the FP32 sums depend on which 16 share a product).
__device__ __forceinline__ void transpose4(uint4& v, int lane) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_sync(0xffffffffu, o1 ? v.x : v.y, lane ^ 1), r1 = __shfl_sync(0xffffffffu, o1 ? v.z : v.w, lane ^ 1);
    const uint32_t t0 = o1 ? r0 : v.x, t1 = o1 ? v.y : r0, t2 = o1 ? r1 : v.z, t3 = o1 ? v.w : r1;
    const uint32_t s0 = __shfl_sync(0xffffffffu, o2 ? t0 : t2, lane ^ 2), s1 = __shfl_sync(0xffffffffu, o2 ? t1 : t3, lane ^ 2);
    v = make_uint4(o2 ? s0 : t0, o2 ? s1 : t1, o2 ? t2 : s0, o2 ? t3 : s1);
}

__global__ void __launch_bounds__(kUpThreads, 3) hc_prompt_up_kernel(const uint8_t* __restrict__ lo_codes, const float* __restrict__ ls,
                                                                     const uint8_t* __restrict__ up, const uint16_t* __restrict__ up_scales,
                                                                     const uint16_t* __restrict__ xn, uint16_t* __restrict__ mixed, int T) {
    __shared__ __align__(16) uint8_t sA[kUpBT * 2 * kLr];   // lo as f16: a 16-byte chunk's even pairs, then its odd pairs
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.y * kUpBT, d0 = blockIdx.x * kUpBD + 16 * (tid >> 5);
    for (int i = tid; i < kUpBT * kLr / 16; i += kUpThreads) {
        const int row = i / (kLr / 16), c = i % (kLr / 16), t = t0 + row;
        const uint4 v = t < T ? *reinterpret_cast<const uint4*>(lo_codes + (size_t) t * kLr + 16 * c) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sA + up_at(row, 2 * c)) = make_uint4(e4m3_even(v.x), e4m3_even(v.y), e4m3_even(v.z), e4m3_even(v.w));
        *reinterpret_cast<uint4*>(sA + up_at(row, 2 * c + 1)) = make_uint4(e4m3_odd(v.x), e4m3_odd(v.y), e4m3_odd(v.z), e4m3_odd(v.w));
    }
    const auto row_of = [&](int mi, int h) { return t0 + 16 * mi + g + 8 * h; };   // e 0, 1 of a product's four sums: h 0; 2, 3: h 1
    float sum[kUpMI][kUpNJ][4], l[kUpMI][2];
#pragma unroll
    for (int mi = 0; mi < kUpMI; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            l[mi][h] = row_of(mi, h) < T ? ls[row_of(mi, h)] : 0.f;
#pragma unroll
            for (int nj = 0; nj < kUpNJ; ++nj) sum[mi][nj][2 * h] = sum[mi][nj][2 * h + 1] = 0.f;
        }
    __syncthreads();
#pragma unroll 1
    for (int s = 0; s < kS; ++s) {
        uint4 w[kUpNJ][kUpSteps];
        uint32_t su[kUpNJ], xb[kUpMI][kUpNJ][2];
#pragma unroll
        for (int nj = 0; nj < kUpNJ; ++nj) {
            const size_t n = (size_t) s * kH + d0 + 8 * nj;
            su[nj] = *reinterpret_cast<const uint32_t*>(up_scales + n + 2 * q);
#pragma unroll
            for (int m = 0; m < kUpSteps; ++m) w[nj][m] = ld_shared_weights(up + (n + g) * kLr + 64 * m + 16 * q);
        }
#pragma unroll
        for (int nj = 0; nj < kUpNJ; ++nj)
#pragma unroll
            for (int m = 0; m < kUpSteps; ++m) transpose4(w[nj][m], lane);
        float acc[kUpMI][kUpNJ][4];
#pragma unroll
        for (int mi = 0; mi < kUpMI; ++mi)
#pragma unroll
            for (int nj = 0; nj < kUpNJ; ++nj)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mi][nj][e] = 0.f;
#pragma unroll
        for (int m = 0; m < kUpSteps; ++m)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t even[kUpNJ], odd[kUpNJ];
#pragma unroll
                for (int nj = 0; nj < kUpNJ; ++nj) {
                    even[nj] = e4m3_even(word(w[nj][m], j));
                    odd[nj] = e4m3_odd(word(w[nj][m], j));
                }
#pragma unroll
                for (int mi = 0; mi < kUpMI; ++mi) {
                    uint32_t a[4];
                    ldmatrix_x4(a, sA + up_at(16 * mi + (lane & 15), 8 * m + 2 * j + (lane >> 4)));
#pragma unroll
                    for (int nj = 0; nj < kUpNJ; ++nj) mma16816(acc[mi][nj], a[0], a[1], a[2], a[3], even[nj], odd[nj]);
                }
            }
        // xn after the products: its loads would wait behind the weights'
#pragma unroll
        for (int nj = 0; nj < kUpNJ; ++nj)
#pragma unroll
            for (int mi = 0; mi < kUpMI; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int t = row_of(mi, h);
                    xb[mi][nj][h] = t < T ? *reinterpret_cast<const uint32_t*>(xn + (size_t) t * kD + (size_t) s * kH + d0 + 8 * nj + 2 * q) : 0u;
                }
#pragma unroll
        for (int nj = 0; nj < kUpNJ; ++nj)
#pragma unroll
            for (int mi = 0; mi < kUpMI; ++mi)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const auto half_of = [e](uint32_t v) { return granite::kernels::f32_from_bf16((uint16_t) (e & 1 ? v >> 16 : v)); };
                    const float gate = hc_sigmoid(acc[mi][nj][e] * l[mi][e >> 1] * half_of(su[nj]));
                    sum[mi][nj][e] = __fadd_rn(sum[mi][nj][e], __fmul_rn(gate, half_of(xb[mi][nj][e >> 1])));
                }
    }
#pragma unroll
    for (int mi = 0; mi < kUpMI; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = row_of(mi, h);
            if (t >= T) continue;
#pragma unroll
            for (int nj = 0; nj < kUpNJ; ++nj)
                *reinterpret_cast<uint32_t*>(mixed + (size_t) t * kH + d0 + 8 * nj + 2 * q) =
                    granite::kernels::half_bits(sum[mi][nj][2 * h] * .25f) | granite::kernels::half_bits(sum[mi][nj][2 * h + 1] * .25f) << 16;
        }
}

bool aligned(const void* p, size_t n) { return (reinterpret_cast<uintptr_t>(p) % n) == 0; }

void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("qwen4exp hc_prompt_read: ") + what);
}

}  // namespace

size_t hc_prompt_scratch_bytes(int max_rows) { return prompt_scratch_bytes(std::max(max_rows, 1)); }

void hc_prompt_read(const HcPromptArgs& a, void* stream) {
    need(a.T >= 1, "rows");
    need(a.R && aligned(a.R, 16) && a.mixed && aligned(a.mixed, 4) && a.w_norm && a.scratch && aligned(a.scratch, 256), "buffers");
    need(a.down_codes && aligned(a.down_codes, 16) && a.down_scales && a.up_codes && aligned(a.up_codes, 16) && a.up_scales,
         "the matrices");
    need(!a.w_inject || (aligned(a.w_inject, 16) && a.inject_out), "the injection");
    need(!a.apply || (a.inj_prev && a.bo && aligned(a.bo, 16)), "the fold's write and gate");
    need(!a.bo_peer || (a.apply && aligned(a.bo_peer, 16)), "the other card's part of the write");
    need(!a.edit || (a.apply && aligned(a.edit, 16)), "the write's edit");
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const PromptScratch ps = prompt_scratch(a.scratch, a.T);
    hc_prompt_encode_kernel<<<2 * a.T, kThreads, 0, s>>>(a, ps.sc);
    hc_prompt_down_kernel<<<dim3(kLr / kDnBR, (a.T + kDnBT - 1) / kDnBT), kDnThreads, 0, s>>>(
        ps.sc.codes, ps.sc.seg_scale, a.down_codes, a.down_scales, ps.sc.lo, a.T);
    hc_prompt_lo_kernel<<<(a.T + 3) / 4, 256, 0, s>>>(ps.sc.lo, ps.sc.inj, ps.lo_codes, ps.ls, a.w_inject ? a.inject_out : nullptr,
                                                      a.T);
    hc_prompt_up_kernel<<<dim3(kH / kUpBD, (a.T + kUpBT - 1) / kUpBT), kUpThreads, 0, s>>>(ps.lo_codes, ps.ls, a.up_codes,
                                                                                          a.up_scales, ps.sc.xn, a.mixed, a.T);
    if (cudaError_t err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(std::string("qwen4exp hc_prompt_read: ") + cudaGetErrorString(err));
}

}  // namespace granite::models::qwen4exp
