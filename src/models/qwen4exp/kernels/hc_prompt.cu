// src/models/qwen4exp/kernels/hc_prompt.cu - the hyper-connection read of a prompt chunk (hc_prompt.hpp): hc_read's
// encode stage a block per item, then the down product, lo's E4M3 rounding and the up product with the gates and the
// streams' mean in its epilogue.
//
// The products are GEMMs on m16n8k16 f16 tensor cores over E4M3 bytes staged in shared memory: ldmatrix hands a thread
// four bytes of a row, the even bytes become the f16 pair of logical k {2q, 2q + 1} and the odd bytes the pair of
// {2q + 8, 2q + 9}, the same way for both operands, so every product pairs the right two codes.
#include "granite/models/qwen4exp/kernels/hc_prompt.hpp"

#include "hc_read.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp {
namespace {

using namespace hc;

// ---- the scratch: encode outputs, then lo ----------------------------------------------------------------------------

constexpr size_t round256(size_t n) { return (n + 255) & ~(size_t) 255; }

struct PromptScratch {
    Scratch sc;           // the encode stage's view (its counters, segment scales, injection partials, codes, xn)
    float* ls = nullptr;  // [T] lo's E4M3 scale times kProdScale
    uint8_t* lo_codes = nullptr;   // [T][256]
};

PromptScratch prompt_scratch(void* p, int T) {
    char* b = static_cast<char*>(p);
    PromptScratch s;
    size_t o = 0;
    s.sc.ctr = reinterpret_cast<Ctr*>(b + o);
    o += 256;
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
    return 256 + round256(sizeof(float) * (size_t) T * kSegs) + round256(sizeof(float) * (size_t) T * kSegs * 4) +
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

__global__ void __launch_bounds__(kThreads, 1) hc_prompt_encode_kernel(const HcReadArgs a, const Scratch sc) {
    encode_stage(a, sc, (int) blockIdx.x, false);
}

// ---- down: lo[t][r] = silu(sd[r] / 4 * sum_p scale[t][p] * (codes[t] . down[r]) over segment p) ------------------------

constexpr int kDnBT = 64;                 // rows a block
constexpr int kDnBR = 32;                 // rank rows a block
constexpr int kDnKC = 128;                // bytes of K a stage
constexpr int kDnStages = 3;
constexpr int kDnStride = kDnKC + 16;     // shared row stride: ldmatrix's eight rows in distinct banks
constexpr int kDnChunks = kD / kDnKC;     // stages over K
constexpr int kDnPerSeg = kSeg / kDnKC;   // stages a segment
static_assert(kD % kDnKC == 0 && kSeg % kDnKC == 0 && kDnKC % 32 == 0, "the down product's K tiling");
static_assert(kLr % kDnBR == 0, "the down product's rank tiling");

__global__ void __launch_bounds__(128) hc_prompt_down_kernel(const uint8_t* __restrict__ codes,
                                                             const float* __restrict__ seg_scale,
                                                             const uint8_t* __restrict__ w,
                                                             const uint16_t* __restrict__ w_scales,
                                                             float* __restrict__ lo, int T) {
    __shared__ __align__(16) uint8_t sA[kDnStages][kDnBT * kDnStride];
    __shared__ __align__(16) uint8_t sB[kDnStages][kDnBR * kDnStride];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.y * kDnBT, r0 = blockIdx.x * kDnBR;
    const int wm = warp >> 1, wn = warp & 1;   // the warp's rows t0 + 32 wm .., rank rows r0 + 16 wn ..
    const auto load = [&](int stage, int kc) {
        constexpr int per_row = kDnKC / 16;
        for (int i = tid; i < kDnBT * per_row; i += 128) {
            const int row = i / per_row, c = i % per_row, t = t0 + row;
            uint8_t* dst = &sA[stage][row * kDnStride + 16 * c];
            if (t < T) cp_async16(dst, codes + (size_t) t * kD + (size_t) kc * kDnKC + 16 * c);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int i = tid; i < kDnBR * per_row; i += 128) {
            const int row = i / per_row, c = i % per_row;
            cp_async16(&sB[stage][row * kDnStride + 16 * c], w + (size_t) (r0 + row) * kD + (size_t) kc * kDnKC + 16 * c);
        }
    };
    float acc[2][2][4], tot[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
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
        const uint8_t* A = sA[kc % kDnStages];
        const uint8_t* B = sB[kc % kDnStages];
#pragma unroll
        for (int kk = 0; kk < kDnKC; kk += 32) {
            uint32_t a[2][4], b[4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                ldmatrix_x4(a[mi], A + (32 * wm + 16 * mi + (lane & 15)) * kDnStride + kk + 16 * (lane >> 4));
            ldmatrix_x4(b, B + (16 * wn + (lane & 7) + 8 * (lane >> 4)) * kDnStride + kk + 16 * ((lane >> 3) & 1));
#pragma unroll
            for (int st = 0; st < 2; ++st)
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int nj = 0; nj < 2; ++nj) {
                        const uint32_t x0 = a[mi][2 * st], x8 = a[mi][2 * st + 1], y = b[2 * nj + st];
                        mma16816(acc[mi][nj], e4m3_even(x0), e4m3_even(x8), e4m3_odd(x0), e4m3_odd(x8), e4m3_even(y),
                                 e4m3_odd(y));
                    }
        }
        if ((kc + 1) % kDnPerSeg == 0) {   // a segment is complete: its partials times their row's scale
            const int p = kc / kDnPerSeg;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ta = t0 + 32 * wm + 16 * mi + g, tb = ta + 8;
                const float sa = ta < T ? seg_scale[(size_t) ta * kSegs + p] * kProdScale : 0.f;
                const float sb = tb < T ? seg_scale[(size_t) tb * kSegs + p] * kProdScale : 0.f;
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    tot[mi][nj][0] = fmaf(acc[mi][nj][0], sa, tot[mi][nj][0]);
                    tot[mi][nj][1] = fmaf(acc[mi][nj][1], sa, tot[mi][nj][1]);
                    tot[mi][nj][2] = fmaf(acc[mi][nj][2], sb, tot[mi][nj][2]);
                    tot[mi][nj][3] = fmaf(acc[mi][nj][3], sb, tot[mi][nj][3]);
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[mi][nj][e] = 0.f;
                }
            }
        }
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            const int r = r0 + 16 * wn + 8 * nj + 2 * q;
            const float s0 = granite::kernels::f32_from_bf16(w_scales[r]);
            const float s1 = granite::kernels::f32_from_bf16(w_scales[r + 1]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = t0 + 32 * wm + 16 * mi + g + 8 * h;
                if (t < T) {
                    const float2 v = make_float2(hc_silu(tot[mi][nj][2 * h] * s0 * .25f),
                                                 hc_silu(tot[mi][nj][2 * h + 1] * s1 * .25f));
                    *reinterpret_cast<float2*>(lo + (size_t) t * kLr + r) = v;
                }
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

// ---- up: mixed[t][d] = mean_s xn[t][s][d] * sigmoid(su[s][d] * ls[t] * (lo_codes[t] . up[s][d])) ---------------------

constexpr int kUpBT = 64;                 // rows a block
constexpr int kUpBD = 16;                 // features a block, of every stream (warp w takes stream w)
constexpr int kUpSmem = (kUpBT + kS * kUpBD) * kLr;
static_assert(kS == 4 && kH % kUpBD == 0 && kLr == 256, "the up product's tiling");
static_assert(sizeof(float) * kUpBT * kS * (kUpBD + 1) <= kUpSmem, "the gated values fit in the codes' bytes");

/// Byte offset of 16-byte chunk c of row `row` in a tile of 256-byte rows: the chunk index XOR the row's low three bits,
/// so ldmatrix's eight rows of one chunk fall in distinct banks.
__device__ __forceinline__ int up_at(int row, int c) { return row * kLr + 16 * (c ^ (row & 7)); }

__global__ void __launch_bounds__(128, 3) hc_prompt_up_kernel(const uint8_t* __restrict__ lo_codes, const float* __restrict__ ls,
                                                           const uint8_t* __restrict__ up, const uint16_t* __restrict__ up_scales,
                                                           const uint16_t* __restrict__ xn, float* __restrict__ mixed, int T) {
    // the codes, then (once every warp's products are done) the gated values in the same bytes
    __shared__ __align__(16) uint8_t smem[kUpSmem];
    uint8_t* sA = smem;
    uint8_t* sB = smem + kUpBT * kLr;
    auto sG = reinterpret_cast<float (*)[kS][kUpBD + 1]>(smem);
    const int tid = threadIdx.x, lane = tid & 31, s = tid >> 5, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.y * kUpBT, d0 = blockIdx.x * kUpBD;
    // K in two halves, each its own group: the second half's bytes arrive under the first half's products
    constexpr int half_chunks = kLr / 32;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        for (int i = tid; i < kUpBT * half_chunks; i += 128) {
            const int row = i / half_chunks, c = k * half_chunks + i % half_chunks, t = t0 + row;
            uint8_t* dst = sA + up_at(row, c);
            if (t < T) cp_async16(dst, lo_codes + (size_t) t * kLr + 16 * c);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int i = tid; i < kS * kUpBD * half_chunks; i += 128) {
            const int row = i / half_chunks, c = k * half_chunks + i % half_chunks, ss = row / kUpBD, f = row % kUpBD;
            cp_async16(sB + up_at(row, c), up + ((size_t) ss * kH + d0 + f) * kLr + 16 * c);
        }
        cp_async_commit();
    }
    float acc[4][2][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
    const int brow = s * kUpBD + (lane & 7) + 8 * (lane >> 4);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (k == 0) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
#pragma unroll
        for (int kk = k * kLr / 2; kk < (k + 1) * kLr / 2; kk += 32) {
            uint32_t b[4];
            ldmatrix_x4(b, sB + up_at(brow, kk / 16 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a[4];
                ldmatrix_x4(a, sA + up_at(16 * mi + (lane & 15), kk / 16 + (lane >> 4)));
#pragma unroll
                for (int st = 0; st < 2; ++st)
#pragma unroll
                    for (int nj = 0; nj < 2; ++nj) {
                        const uint32_t x0 = a[2 * st], x8 = a[2 * st + 1], y = b[2 * nj + st];
                        mma16816(acc[mi][nj], e4m3_even(x0), e4m3_even(x8), e4m3_odd(x0), e4m3_odd(x8), e4m3_even(y),
                                 e4m3_odd(y));
                    }
            }
        }
    }
    __syncthreads();   // every warp is done with the codes
    // c0, c1: row 16 mi + g, features 8 nj + 2q, + 1; c2, c3: row + 8
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
        const int f = 8 * nj + 2 * q;
        const size_t n = (size_t) s * kH + d0 + f;
        const float su0 = granite::kernels::f32_from_bf16(up_scales[n]);
        const float su1 = granite::kernels::f32_from_bf16(up_scales[n + 1]);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tl = 16 * mi + g + 8 * h, t = t0 + tl;
                if (t < T) {
                    const float l = ls[t];
                    const uint32_t xb = *reinterpret_cast<const uint32_t*>(xn + (size_t) t * kD + n);
                    const float x0 = granite::kernels::f32_from_bf16((uint16_t) (xb & 0xFFFFu));
                    const float x1 = granite::kernels::f32_from_bf16((uint16_t) (xb >> 16));
                    sG[tl][s][f] = hc_sigmoid(acc[mi][nj][2 * h] * l * su0) * x0;
                    sG[tl][s][f + 1] = hc_sigmoid(acc[mi][nj][2 * h + 1] * l * su1) * x1;
                }
            }
    }
    __syncthreads();
    for (int i = tid; i < kUpBT * kUpBD; i += 128) {
        const int tl = i / kUpBD, f = i % kUpBD, t = t0 + tl;
        if (t >= T) continue;
        float a = 0.f;
#pragma unroll
        for (int ss = 0; ss < kS; ++ss) a += sG[tl][ss][f];
        mixed[(size_t) t * kH + d0 + f] = a * .25f;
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
    need(a.R && aligned(a.R, 16) && a.mixed && a.w_norm && a.scratch && aligned(a.scratch, 256), "buffers");
    need(a.down_codes && aligned(a.down_codes, 16) && a.down_scales && a.up_codes && aligned(a.up_codes, 16) && a.up_scales,
         "the matrices");
    need(!a.w_inject || (aligned(a.w_inject, 16) && a.inject_out), "the injection");
    need(!a.apply || (a.inj_prev && a.bo && aligned(a.bo, 16)), "the fold's write and gate");
    need(!a.bo_peer || (a.apply && aligned(a.bo_peer, 16)), "the other card's part of the write");
    need(!a.edit || (a.apply && aligned(a.edit, 16)), "the write's edit");
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const PromptScratch ps = prompt_scratch(a.scratch, a.T);
    HcReadArgs e;
    e.T = a.T;
    e.R = a.R;
    e.R_out = a.R;
    e.apply = a.apply;
    e.bo_prev = a.bo;
    e.bo_peer = a.bo_peer;
    e.edit = a.edit;
    e.edit_scale = a.edit_scale;
    e.inj_prev = a.inj_prev;
    e.w_norm = a.w_norm;
    e.w_inject = a.w_inject;
    e.eps = a.eps;
    hc_prompt_encode_kernel<<<2 * a.T, kThreads, 0, s>>>(e, ps.sc);
    hc_prompt_down_kernel<<<dim3(kLr / kDnBR, (a.T + kDnBT - 1) / kDnBT), 128, 0, s>>>(ps.sc.codes, ps.sc.seg_scale, a.down_codes,
                                                                                       a.down_scales, ps.sc.lo, a.T);
    hc_prompt_lo_kernel<<<(a.T + 3) / 4, 256, 0, s>>>(ps.sc.lo, ps.sc.inj, ps.lo_codes, ps.ls, a.w_inject ? a.inject_out : nullptr,
                                                      a.T);
    hc_prompt_up_kernel<<<dim3(kH / kUpBD, (a.T + kUpBT - 1) / kUpBT), 128, 0, s>>>(ps.lo_codes, ps.ls, a.up_codes, a.up_scales,
                                                                                   ps.sc.xn, a.mixed, a.T);
    if (cudaError_t err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(std::string("qwen4exp hc_prompt_read: ") + cudaGetErrorString(err));
}

}  // namespace granite::models::qwen4exp
