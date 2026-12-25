// src/models/mistral5/kernels/sdsa.cu - the sparse MQA (granite/models/mistral5/kernels.hpp): cache rows, the FP8
// indexer's inputs, and the attention over the chosen keys. A row's work is split by its own key count only, so its bits do
// not depend on the rows beside it.
#include "granite/models/mistral5/kernels.hpp"
#include "bf16_mma.cuh"

#include "granite/kernels/mx_mma.cuh"
#include "granite/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

namespace bk = granite::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The smallest power of two at least amax / 448 (0 for 0): the release's FP8 row scale.
__device__ __forceinline__ float pow2_scale(float amax) {
    const float s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    const uint32_t b = __float_as_uint(s);
    return __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float from_e4m3(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
}

// A warp's 128 values (4 a lane, lane + 32 i) as E4M3 under a power-of-two scale; returns the scale.
__device__ float fp8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = to_e4m3(x[i] * inv);
    return s;
}

__device__ float int8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = warp_max(a) / 127.0f;
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = (uint8_t) (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(x[i] * inv)));
    return s;
}

// A warp per (row, group of 128): groups 0, 1 the key's, 2, 3 the value's.
__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                const int32_t* __restrict__ pos, uint8_t* cache, int64_t cs, int fmt, uint8_t* far,
                                int64_t near) {
    bk::pdl_wait();
    const int r = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* src = (g < 2 ? k : v) + (size_t) r * ld + (g & 1) * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
    const KvFmt f = (KvFmt) fmt;
    const int64_t p = pos[r];
    uint8_t* row = far && p >= near ? far + (size_t) (p - near) * cs : cache + (size_t) p * cs;
    if (f == KvFmt::Bf16) {
        uint16_t* b = reinterpret_cast<uint16_t*>(row) + g * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // round to nearest even
            const uint32_t u = __float_as_uint(x[i]);
            b[lane + 32 * i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return;
    }
    const float s = f == KvFmt::Fp8 ? fp8_group(x, row + g * 128, lane) : int8_group(x, row + g * 128, lane);
    if (lane == 0) reinterpret_cast<float*>(row + 2 * kSdsaHeadDim)[g] = s;
}

// Block per row: warp 0 the key's layernorm and codes, warps 1.. a head's q codes and weight each.
__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                   const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                   const int32_t* __restrict__ pos, int heads, float head_scale, uint8_t* __restrict__ idx,
                                   int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    bk::pdl_wait();
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w == 0) {
        const float* x = kw + (size_t) r * ld_kw;
        float v[4], s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            s += v[i];
        }
        const float mean = warp_sum(s) / (float) kIdxDim;
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) var += (v[i] - mean) * (v[i] - mean);
        const float inv = 1.0f / sqrtf(warp_sum(var) / (float) kIdxDim + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (v[i] - mean) * inv * kn[lane + 32 * i] + kb[lane + 32 * i];
        uint8_t* row = idx + (size_t) pos[r] * cs;
        const float sc = fp8_group(v, row, lane);
        if (lane == 0) *reinterpret_cast<float*>(row + kIdxDim) = sc;
        return;
    }
    const int h = w - 1;
    if (h >= heads) return;
    const float* x = q + ((size_t) r * heads + h) * kIdxDim;
    float v[4], a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = x[lane + 32 * i];
        a = fmaxf(a, fabsf(v[i]));
    }
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    float* o = qf + ((size_t) r * heads + h) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[lane + 32 * i] = from_e4m3(to_e4m3(v[i] * inv));
    if (lane == 0) qw[(size_t) r * heads + h] = kw[(size_t) r * ld_kw + kIdxDim + h] * s * head_scale;
}

// grid (chunk, row): the chunk's kAttnChunk keys of the row in tiles of kAttnKeys on the BF16 tensor cores, online
// softmax per head; the chunk's max, sum and unnormalised output per head into the scratch. A row's chunks depend on
// its own query and keys alone, so a row computes the same bits in any window.
constexpr int kAttnThreads = 256;
constexpr int kAttnKeys = 32;
constexpr int kAttnChunk = 64;
constexpr int kAttnSlice = 128;           // rows a scratch holds
constexpr int kKvLd = kSdsaHeadDim + 8;   // bf16 a staged row: 528 B, so ldmatrix's 8 rows hit 32 banks
constexpr int kPLd = kAttnKeys + 8;

struct Part {
    float m, l;
};

// Four codes as BF16, which holds each exactly: its high half of an FP32. An E4M3 code's fields a place down from the top
// (the sign's copies cleared) are an FP32 of 2^-120 of its value, the subnormal codes' too.
__device__ __forceinline__ uint2 codes_bf16(uint32_t w, KvFmt f) {
    uint32_t x[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int32_t top = (int32_t) (w << (24 - 8 * b));
        x[b] = __float_as_uint(f == KvFmt::Fp8 ? __uint_as_float((uint32_t) (top >> 4) & 0x87f00000u) * 0x1p120f : (float) (top >> 24));
    }
    return make_uint2(__byte_perm(x[0], x[1], 0x7632), __byte_perm(x[2], x[3], 0x7632));
}
// Four elements of a cache row from element i (a multiple of 4) as BF16, exact: codes widen, BF16 rows copy.
__device__ __forceinline__ uint2 kv_bf16x4(const uint8_t* row, int part, int i, KvFmt f) {
    if (f == KvFmt::Bf16) return *reinterpret_cast<const uint2*>(row + 2 * ((size_t) part * kSdsaHeadDim + i));
    return codes_bf16(*reinterpret_cast<const uint32_t*>(row + part * kSdsaHeadDim + i), f);
}

struct AttnSmem {
    __nv_bfloat16 k[kAttnKeys][kKvLd];   // the tile's key codes, BF16
    __nv_bfloat16 v[kAttnKeys][kKvLd];   // its value codes
    __nv_bfloat16 p[2][kSdsaMaxHeads][kPLd];   // per value group: probability x value scale
    float s[2][kSdsaMaxHeads][kAttnKeys];      // per key group: the scaled partial dots
    float ks[2][kAttnKeys], vs[2][kAttnKeys];   // per group: key, value scales
    float m[kSdsaMaxHeads], l[kSdsaMaxHeads], alpha[kSdsaMaxHeads];
};

// Warps 0-3 take dims 0-127 (scale group 0), 4-7 dims 128-255: in the dots a warp the keys 8 (w % 4) .. +8 over its
// group's dims; in the output a warp its group's dims 32 (w % 4) .. +32.
__global__ void __launch_bounds__(kAttnThreads) attend_kernel(const float* __restrict__ q, int64_t ld_q,
                                                              const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
                                                              int heads, int top_k, float scale,
                                                              const uint8_t* __restrict__ cache0,
                                                              const uint8_t* const* __restrict__ row_cache, int64_t cs, int fmt,
                                                              int chunks, Part* __restrict__ parts, float* __restrict__ outs, int r0) {
    bk::pdl_wait();
    const int r = r0 + blockIdx.y, c = blockIdx.x, rs = blockIdx.y;
    const uint8_t* __restrict__ cache = row_cache ? row_cache[r] : cache0;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int64_t k0 = (int64_t) c * kAttnChunk;
    if (k0 >= nk) return;
    const int64_t k1 = min(nk, k0 + kAttnChunk);
    const KvFmt f = (KvFmt) fmt;
    const size_t rb = (size_t) cs;
    __shared__ __align__(16) AttnSmem sm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;
    // the warp's query fragments over its group's dims, BF16, in registers for the chunk
    uint32_t qa[8][4];
    {
        const float* qr = q + (size_t) r * ld_q;
        auto at = [&](int h, int d) { return h < heads ? qr[(size_t) h * kSdsaHeadDim + d] : 0.f; };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = grp * 128 + ks * 16 + 2 * t;
            qa[ks][0] = pack_bf16(at(g, d), at(g, d + 1));
            qa[ks][1] = pack_bf16(at(g + 8, d), at(g + 8, d + 1));
            qa[ks][2] = pack_bf16(at(g, d + 8), at(g, d + 9));
            qa[ks][3] = pack_bf16(at(g + 8, d + 8), at(g + 8, d + 9));
        }
    }
    if (threadIdx.x < kSdsaMaxHeads) {
        sm.m[threadIdx.x] = -INFINITY;
        sm.l[threadIdx.x] = 0.f;
    }
    float o[4][4] = {};
    for (int64_t t0 = k0; t0 < k1; t0 += kAttnKeys) {
        const int nt = (int) min((int64_t) kAttnKeys, k1 - t0);
        // stage: a thread 4 elements of a key or value row at a time, the lanes along a row
        for (int i = threadIdx.x; i < kAttnKeys * 2 * (kSdsaHeadDim / 4); i += kAttnThreads) {
            const int kk = i / (2 * (kSdsaHeadDim / 4)), part = (i / (kSdsaHeadDim / 4)) & 1, e = 4 * (i % (kSdsaHeadDim / 4));
            uint2 w = make_uint2(0u, 0u);
            if (kk < nt) {
                const int64_t key = n > top_k ? (int64_t) sel[(size_t) r * top_k + t0 + kk] : t0 + kk;
                w = kv_bf16x4(cache + (size_t) key * rb, part, e, f);
            }
            *reinterpret_cast<uint2*>(part ? &sm.v[kk][e] : &sm.k[kk][e]) = w;
        }
        if (threadIdx.x < kAttnKeys * 4) {
            const int kk = threadIdx.x >> 2, j = threadIdx.x & 3;   // j: key group 0, 1, value group 0, 1
            float sc = 0.f;
            if (kk < nt) {
                const int64_t key = n > top_k ? (int64_t) sel[(size_t) r * top_k + t0 + kk] : t0 + kk;
                sc = f == KvFmt::Bf16 ? 1.f : reinterpret_cast<const float*>(cache + (size_t) key * rb + 2 * kSdsaHeadDim)[j];
            }
            (j < 2 ? sm.ks[j] : sm.vs[j - 2])[kk] = sc;
        }
        __syncthreads();
        // the dots: (16 heads) x (8 keys) over the group's 128 dims, scaled by the keys' group scales
        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sm.k[wq * 8 + (lane & 7)][grp * 128 + ks * 16 + ((lane >> 3) & 1) * 8]);
                mma_bf16(acc, qa[ks], b0, b1);
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * sm.ks[grp][kk];
            sm.s[grp][g][kk + 1] = acc[1] * sm.ks[grp][kk + 1];
            sm.s[grp][g + 8][kk] = acc[2] * sm.ks[grp][kk];
            sm.s[grp][g + 8][kk + 1] = acc[3] * sm.ks[grp][kk + 1];
        }
        __syncthreads();
        // softmax: a head per 16 lanes, 2 keys a lane
        {
            const int h = threadIdx.x >> 4, kp = (threadIdx.x & 15) * 2;
            float sv[2], mx = -INFINITY;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sv[e] = h < heads && kp + e < nt ? (sm.s[0][h][kp + e] + sm.s[1][h][kp + e]) * scale : -INFINITY;
                mx = fmaxf(mx, sv[e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
            const float mo = sm.m[h], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float pv = sv[e] == -INFINITY ? 0.f : expf(sv[e] - mn);
                ps += pv;
                sm.p[0][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[0][kp + e]);
                sm.p[1][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[1][kp + e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            __syncwarp();
            if ((threadIdx.x & 15) == 0) {
                const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                sm.alpha[h] = a;
                sm.l[h] = sm.l[h] * a + ps;
                sm.m[h] = mn;
            }
        }
        __syncthreads();
        // the outputs: (16 heads) x (the warp's 32 dims) += P' x V over the tile's keys
        {
            const float a0 = sm.alpha[g], a1 = sm.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0, o[j][1] *= a0, o[j][2] *= a1, o[j][3] *= a1;
            }
#pragma unroll
            for (int ks = 0; ks < kAttnKeys / 16; ++ks) {
                uint32_t pa[4];
                ldsm_x4(pa, &sm.p[grp][lane & 15][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldsm_x2_t(b0, b1, &sm.v[ks * 16 + (lane & 15)][grp * 128 + wq * 32 + j * 8]);
                    mma_bf16(o[j], pa, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
        if (g < heads) *reinterpret_cast<float2*>(outs + (pi + g) * kSdsaHeadDim + d) = make_float2(o[j][0], o[j][1]);
        if (g + 8 < heads) *reinterpret_cast<float2*>(outs + (pi + g + 8) * kSdsaHeadDim + d) = make_float2(o[j][2], o[j][3]);
    }
    if (threadIdx.x < heads) parts[pi + threadIdx.x] = {sm.m[threadIdx.x], sm.l[threadIdx.x]};
}

// Grid (head, row), a thread a dim: the head's chunks merged in order.
__global__ void __launch_bounds__(kSdsaHeadDim) merge_kernel(const int32_t* __restrict__ pos, int top_k, int chunks,
                                                             const Part* __restrict__ parts, const float* __restrict__ outs,
                                                             float* __restrict__ out, int r0) {
    bk::pdl_wait();
    const int h = blockIdx.x, heads = gridDim.x, rs = blockIdx.y, r = r0 + rs, d = threadIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int nc = (int) ((nk + kAttnChunk - 1) / kAttnChunk);
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, parts[((size_t) rs * chunks + c) * kSdsaMaxHeads + h].m);
    float L = 0.f, O = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
        const float a = expf(parts[pi].m - M);
        L += parts[pi].l * a;
        O += outs[pi * kSdsaHeadDim + d] * a;
    }
    out[((size_t) r * heads + h) * kSdsaHeadDim + d] = O / L;
}

int attn_chunks(int top_k, int64_t max_keys) {
    const int64_t nk = std::min<int64_t>(top_k, max_keys);
    return (int) ((nk + kAttnChunk - 1) / kAttnChunk);
}

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(kv_store_kernel, dim3(rows), dim3(128), 0, (cudaStream_t) stream, k, v, ld, pos, c.kv, kv_stride(c), (int) c.fmt,
                   c.far, c.near);
    check("kv_store");
}

void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    bk::launch_pdl(idx_prepare_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw,
        k_norm, k_bias, eps, pos, heads, head_scale, c.idx, idx_stride(c), qf, qw);
    check("idx_prepare");
}

size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys) {
    (void) heads;
    const size_t slice = (size_t) std::min(rows, kAttnSlice);
    const size_t chunks = (size_t) attn_chunks(top_k, max_keys);
    return slice * chunks * kSdsaMaxHeads * (sizeof(Part) + kSdsaHeadDim * sizeof(float)) + 256;
}

void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend: too many heads");
    const int chunks = attn_chunks(top_k, max_keys);
    const int slice = std::min(rows, kAttnSlice);
    Part* parts = static_cast<Part*>(scratch);
    float* outs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) +
                                           (((size_t) slice * chunks * kSdsaMaxHeads * sizeof(Part) + 255) & ~(size_t) 255));
    const cudaStream_t st = (cudaStream_t) stream;
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int n = std::min(slice, rows - r0);
        bk::launch_pdl(attend_kernel, dim3((unsigned) chunks, (unsigned) n), dim3(kAttnThreads), 0, st, q, ld_q, pos,
            sel, heads, top_k, scale, c.kv, row_kv, kv_stride(c), (int) c.fmt, chunks, parts, outs, r0);
        bk::launch_pdl(merge_kernel, dim3((unsigned) heads, (unsigned) n), dim3(kSdsaHeadDim), 0, st, pos, top_k, chunks,
            parts, outs, out, r0);
    }
    check("sdsa_attend");
}

}  // namespace granite::models::mistral5
