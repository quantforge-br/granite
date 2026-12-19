// src/models/muse_glimmer/kernels/attn.cu - the attention between its two products
// (granite/models/muse_glimmer/kernels.hpp): the heads' norms and rotation with the cache writes, and the causal
// attention over a window ring or over a 4-bit cache of every position.
//
// attn_prepare runs a block a (row, head) with a thread a value: the row's query heads, then one block for its key
// and value. A global layer's key and value are stored as the model was trained to read them: per 32 values, with
// low and high the group's least and largest,
//     scale = fp16(max((high - low > 0 ? high - low : |high|) / 15, 2^-24)), offset = fp16(low / scale),
//     code = clamp(rint(x / scale - offset), 0, 15),  value read back = (code + offset) * scale.
//
// The attention runs a block a (row, head): each of its 8 warps takes every eighth key of the row's range with an
// online softmax, a lane 4 of the head's 128 values, and the warps' sums merge in warp order.
#include "granite/models/muse_glimmer/kernels.hpp"

#include "granite/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::muse_glimmer {
namespace {

namespace bk = granite::kernels;

constexpr int kWarps = 8;
constexpr float kScoreScale = 0.08838834764831845f;   // 128^-1/2

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float h2f(unsigned bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }
__device__ __forceinline__ unsigned f2h(float v) { return __half_as_ushort(__float2half_rn(v)); }

// The warp's 32 values (one a lane) as a group of a cache cell: its codes into codes[16] and its word into *word.
__device__ __forceinline__ void kv_group(float v, uint8_t* codes, uint32_t* word) {
    const int lane = threadIdx.x & 31;
    float lo = v, hi = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    const float span = hi - lo > 0.0f ? hi - lo : fabsf(hi);
    const unsigned sb = f2h(fmaxf(span / 15.0f, 0x1p-24f));
    const float sc = h2f(sb);
    const unsigned ob = f2h(lo / sc);
    const int code = (int) fminf(fmaxf(rintf(v / sc - h2f(ob)), 0.0f), 15.0f);
    const int next = __shfl_xor_sync(0xffffffffu, code, 1);
    if (!(lane & 1)) codes[lane >> 1] = (uint8_t) (code | next << 4);
    if (lane == 0) *word = sb | ob << 16;
}

// Block (t, s): s < n_head a query head of row t; s == n_head the row's key and value.
__global__ void __launch_bounds__(kHeadDim) attn_prepare_kernel(const float* __restrict__ proj, int64_t ld, int n_head,
                                                                 int64_t pos0, float eps, float qk_scale,
                                                                 const float* __restrict__ inv_freq, float* __restrict__ q,
                                                                 uint16_t* __restrict__ rk, uint16_t* __restrict__ rv,
                                                                 int64_t cap, uint8_t* __restrict__ cells, int64_t stride) {
    __shared__ float x[kHeadDim];
    __shared__ float part[kHeadDim / 32];
    const int64_t t = blockIdx.x, pos = pos0 + t;
    const int s = blockIdx.y, d = threadIdx.x;
    const bool key = s == n_head;
    const float* row = proj + (size_t) t * ld;
    const float v = row[(key ? 2 * n_head : s) * kHeadDim + d];
    const float ws = warp_sum(v * v);
    if ((d & 31) == 0) part[d >> 5] = ws;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    float xv = v * (1.0f / sqrtf(ss / (float) kHeadDim + eps));
    if (!key) xv *= qk_scale;
    if (inv_freq) {
        x[d] = xv;
        __syncthreads();
        const int i = d & 63;
        float sn, cs;
        sincosf((float) pos * inv_freq[i], &sn, &cs);
        cs = bk::f32_from_bf16(bk::bf16_from_f32(cs));
        sn = bk::f32_from_bf16(bk::bf16_from_f32(sn));
        const float a = x[i], b = x[i + 64];
        xv = d < 64 ? a * cs - b * sn : b * cs + a * sn;
    }
    if (!key) {
        q[((size_t) t * n_head + s) * kHeadDim + d] = xv;
        return;
    }
    const float vv = row[(2 * n_head + 1) * kHeadDim + d];
    if (rk) {
        const size_t cell = (size_t) (pos % cap) * kHeadDim + d;
        rk[cell] = (uint16_t) f2h(xv);
        rv[cell] = (uint16_t) f2h(vv);
        return;
    }
    uint8_t* c = cells + (size_t) pos * stride;
    const int g = d >> 5;
    kv_group(xv, c + 16 * g, reinterpret_cast<uint32_t*>(c + kKvCodes) + g);
    kv_group(vv, c + kKvCodes + kKvWords + 16 * g, reinterpret_cast<uint32_t*>(c + 2 * kKvCodes + kKvWords) + g);
}

// A lane's 4 values of a ring row, and of a cell's key or value.
__device__ __forceinline__ float4 ring4(const uint16_t* row, int lane) {
    const uint2 r = reinterpret_cast<const uint2*>(row)[lane];
    return make_float4(h2f(r.x & 0xffffu), h2f(r.x >> 16), h2f(r.y & 0xffffu), h2f(r.y >> 16));
}
__device__ __forceinline__ float4 cell4(const uint8_t* codes, int lane) {
    const unsigned cb = reinterpret_cast<const uint16_t*>(codes)[lane];
    const uint32_t word = reinterpret_cast<const uint32_t*>(codes + kKvCodes)[lane >> 3];
    const float sc = h2f(word & 0xffffu), of = h2f(word >> 16);
    return make_float4(((float) (cb & 15u) + of) * sc, ((float) ((cb >> 4) & 15u) + of) * sc,
                       ((float) ((cb >> 8) & 15u) + of) * sc, ((float) (cb >> 12) + of) * sc);
}

template <bool CELLS>
__global__ void __launch_bounds__(kWarps * 32) attend_kernel(const float* __restrict__ q, const uint16_t* __restrict__ rk,
                                                              const uint16_t* __restrict__ rv, int64_t cap,
                                                              const uint8_t* __restrict__ cells, int64_t stride, int n_head,
                                                              int64_t pos0, int64_t window, float* __restrict__ out) {
    __shared__ float sm[kWarps], sl[kWarps];
    __shared__ float4 sacc[kWarps][32];
    const int64_t t = blockIdx.x, p = pos0 + t;
    const int h = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t lo = CELLS ? 0 : (p - window + 1 > 0 ? p - window + 1 : 0);
    const size_t at = ((size_t) t * n_head + h) * (kHeadDim / 4) + lane;
    const float4 qv = reinterpret_cast<const float4*>(q)[at];
    float m = -INFINITY, l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int64_t j = lo + warp; j <= p; j += kWarps) {
        float4 kv, vv;
        if constexpr (CELLS) {
            const uint8_t* c = cells + (size_t) j * stride;
            kv = cell4(c, lane);
            vv = cell4(c + kKvCodes + kKvWords, lane);
        } else {
            const size_t cell = (size_t) (j % cap) * kHeadDim;
            kv = ring4(rk + cell, lane);
            vv = ring4(rv + cell, lane);
        }
        const float s = warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * kScoreScale;
        if (s > m) {
            const float f = expf(m - s);
            l = l * f + 1.0f;
            acc = make_float4(acc.x * f + vv.x, acc.y * f + vv.y, acc.z * f + vv.z, acc.w * f + vv.w);
            m = s;
        } else {
            const float pr = expf(s - m);
            l += pr;
            acc = make_float4(acc.x + pr * vv.x, acc.y + pr * vv.y, acc.z + pr * vv.z, acc.w + pr * vv.w);
        }
    }
    sacc[warp][lane] = acc;
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    __syncthreads();
    if (warp != 0) return;
    float top = sm[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) top = fmaxf(top, sm[w]);
    float total = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        if (!(sl[w] > 0.0f)) continue;
        const float f = expf(sm[w] - top);
        const float4 a = sacc[w][lane];
        total += sl[w] * f;
        o = make_float4(o.x + a.x * f, o.y + a.y * f, o.z + a.z * f, o.w + a.w * f);
    }
    const float inv = 1.0f / total;
    reinterpret_cast<float4*>(out)[at] = make_float4(o.x * inv, o.y * inv, o.z * inv, o.w * inv);
}

void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("muse_glimmer ") + what + ": invalid arguments");
}

}  // namespace

void attn_prepare(const float* proj, int64_t ld, int64_t T, int n_head, int64_t pos0, float eps, float qk_scale,
                  const float* inv_freq, float* q, const WindowCache* ring, const CellCache* cells, void* stream) {
    if (T <= 0) return;
    need(n_head > 0 && ld >= (int64_t) (2 * n_head + 2) * kHeadDim && pos0 >= 0 && (ring != nullptr) != (cells != nullptr) &&
             (!ring || (ring->cap > 0 && ring->k && ring->v)) && (!cells || (cells->cells && cells->stride >= kKvCell)),
         "attn_prepare");
    const dim3 grid((unsigned) T, (unsigned) (n_head + 1));
    attn_prepare_kernel<<<grid, kHeadDim, 0, (cudaStream_t) stream>>>(
        proj, ld, n_head, pos0, eps, qk_scale, inv_freq, q, ring ? ring->k : nullptr, ring ? ring->v : nullptr,
        ring ? ring->cap : 1, cells ? cells->cells : nullptr, cells ? cells->stride : 0);
    check("attn_prepare");
}

void window_attn(const float* q, const WindowCache& c, int n_head, int64_t pos0, int64_t T, int64_t window, float* out,
                 void* stream) {
    if (T <= 0) return;
    need(n_head > 0 && pos0 >= 0 && window > 0 && c.cap >= window + T - 1 && c.k && c.v, "window_attn");
    const dim3 grid((unsigned) T, (unsigned) n_head);
    attend_kernel<false><<<grid, kWarps * 32, 0, (cudaStream_t) stream>>>(q, c.k, c.v, c.cap, nullptr, 0, n_head, pos0, window, out);
    check("window_attn");
}

void cell_attn(const float* q, const CellCache& c, int n_head, int64_t pos0, int64_t T, float* out, void* stream) {
    if (T <= 0) return;
    need(n_head > 0 && pos0 >= 0 && c.cells && c.stride >= kKvCell, "cell_attn");
    const dim3 grid((unsigned) T, (unsigned) n_head);
    attend_kernel<true><<<grid, kWarps * 32, 0, (cudaStream_t) stream>>>(q, nullptr, nullptr, 1, c.cells, c.stride, n_head, pos0, 0, out);
    check("cell_attn");
}

}  // namespace granite::models::muse_glimmer
