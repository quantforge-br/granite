// src/models/muse_glimmer/kernels/ops.cu - the steps between the products (granite/models/muse_glimmer/kernels.hpp): the
// embedding rows, the norms with the residual add and the int8 rounding that feeds the next product, the attention's
// gate and the SwiGLU with each token's largest magnitude. A block a token, its sums in a fixed order.
#include "granite/models/muse_glimmer/kernels.hpp"

#include "granite/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::muse_glimmer {
namespace {

namespace bk = granite::kernels;

constexpr int kThreads = 256;
constexpr int kWide = 1024;   // threads of a block that holds a window's whole row
constexpr int kOwn = 26;      // a thread's elements of a row of the model's width: kOwn x kThreads = 6,656
constexpr int kMaxGroups = 128;   // groups of a product's input at most (K <= 32768)

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// The block's sum of v (every thread gets it), in a fixed order.
__device__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}
// The block's largest v (every thread gets it), a block of kWide threads at most.
__device__ float block_max(float v) {
    __shared__ float part[kWide / 32];
    __shared__ float total;
    v = warp_max(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = part[0];
        for (int i = 1; i < (int) blockDim.x / 32; ++i) s = fmaxf(s, part[i]);
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

// A token's int8 scale: its largest magnitude over 127 as FP16, 2^-24 at least.
__device__ __forceinline__ float act_scale(float amax) {
    return __half2float(__float2half_rn(fmaxf(amax / 127.0f, 0x1p-24f)));
}

// Token t's values x(i), i < K, rounded to int8 (WIDE: to 16 bits, the low byte into `low`) by `scale` into its lanes
// of its tile's fragments, with the groups' sums. gsum: kMaxGroups shared ints.
template <bool WIDE, class X>
__device__ __forceinline__ void quant_token(const X& x, int K, float scale, int64_t t, uint32_t* frag, uint32_t* low,
                                            float* sum, float* scales, int* gsum) {
    const int KS = K / 64, G = K / kWGroup, items = KS * 4;
    const int64_t tile = t >> 3;
    const int j = (int) (t & 7);
    for (int g = threadIdx.x; g < G; g += (int) blockDim.x) gsum[g] = 0;
    __syncthreads();
    for (int m = threadIdx.x; m < items; m += (int) blockDim.x) {
        const int ks = m >> 2, tg = m & 3, c0 = ks * 64 + 8 * tg;
        const float lim = WIDE ? 32767.0f : 127.0f;
        uint32_t wd[4] = {0u, 0u, 0u, 0u}, wl[4] = {0u, 0u, 0u, 0u};
        int s = 0;
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q = (int) fminf(fmaxf(rintf(x(c0 + 32 * half + i) / scale), -lim), lim);
                s += q;
                const int b = WIDE ? q >> 8 : q;
                wd[half] |= (uint32_t) ((b >> 4) & 15) << (4 * i);
                wd[2 + half] |= (uint32_t) (b & 15) << (4 * i);
                wl[half] |= (uint32_t) ((q >> 4) & 15) << (4 * i);
                wl[2 + half] |= (uint32_t) (q & 15) << (4 * i);
            }
        const size_t at = ((size_t) tile * KS + ks) * 32 + j * 4 + tg;
        reinterpret_cast<uint4*>(frag)[at] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
        if (WIDE) reinterpret_cast<uint4*>(low)[at] = make_uint4(wl[0], wl[1], wl[2], wl[3]);
        atomicAdd(&gsum[ks >> 2], s);
    }
    __syncthreads();
    for (int g = threadIdx.x; g < G; g += (int) blockDim.x) sum[((size_t) tile * G + g) * 8 + j] = (float) gsum[g];
    if (threadIdx.x == 0) scales[t] = scale;
}

// A token past the call's own: zeros, so the products' tiles are whole.
__device__ __forceinline__ void pad_token(int K, int64_t t, uint32_t* frag, float* sum, float* scales, uint32_t* low = nullptr) {
    const int KS = K / 64, G = K / kWGroup, items = KS * 4;
    const int64_t tile = t >> 3;
    const int j = (int) (t & 7);
    for (int m = threadIdx.x; m < items; m += (int) blockDim.x) {
        const size_t at = ((size_t) tile * KS + (m >> 2)) * 32 + j * 4 + (m & 3);
        reinterpret_cast<uint4*>(frag)[at] = make_uint4(0u, 0u, 0u, 0u);
        if (low) reinterpret_cast<uint4*>(low)[at] = make_uint4(0u, 0u, 0u, 0u);
    }
    for (int g = threadIdx.x; g < G; g += (int) blockDim.x) sum[((size_t) tile * G + g) * 8 + j] = 0.0f;
    if (threadIdx.x == 0) scales[t] = 0.0f;
}

__global__ void __launch_bounds__(kThreads) embed_rows_kernel(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scale,
                                                               const uint16_t* __restrict__ offset,
                                                               const int32_t* __restrict__ tokens, int E, float eps,
                                                               bool norm, float* __restrict__ h) {
    const int64_t t = blockIdx.x;
    const size_t id = (size_t) tokens[t];
    const uint8_t* c = codes + id * (size_t) (E / 2);
    const uint16_t* sc = scale + id * (size_t) (E / kWGroup);
    const uint16_t* of = offset + id * (size_t) (E / kWGroup);
    float* out = h + (size_t) t * E;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < E; i += kThreads) {
        const int g = i / kWGroup;
        const float code = (float) ((c[i >> 1] >> (4 * (i & 1))) & 15);
        const float w = __fmul_rn(__fadd_rn(code, __half2float(__ushort_as_half(of[g]))), __half2float(__ushort_as_half(sc[g])));
        const float v = bk::f32_from_bf16(bk::bf16_from_f32(w));
        out[i] = v;
        ss += v * v;
    }
    if (!norm) return;
    const float r = 1.0f / sqrtf(block_sum(ss) / (float) E + eps);
    for (int i = threadIdx.x; i < E; i += kThreads) out[i] *= r;
}

__global__ void __launch_bounds__(kThreads) residual_norm_quant_kernel(float* __restrict__ h, const float* __restrict__ upd,
                                                                        const float* __restrict__ post_gain, float post_eps,
                                                                        const float* __restrict__ gain, float eps, int64_t T,
                                                                        int E, uint32_t* __restrict__ frag,
                                                                        float* __restrict__ sum, float* __restrict__ scales,
                                                                        const float* __restrict__ edit, float edit_s) {
    __shared__ int gsum[kMaxGroups];
    const int64_t t = blockIdx.x;
    if (t >= T) {
        pad_token(E, t, frag, sum, scales);
        return;
    }
    float* hr = h + (size_t) t * E;
    float ss = 0.0f;
    if (upd) {
        const float* u = upd + (size_t) t * E;
        float dot = 0.0f;
        if (edit) for (int i = threadIdx.x; i < E; i += kThreads) dot += u[i] * edit[i];
        if (edit) dot = block_sum(dot);
        float su = 0.0f;
        for (int i = threadIdx.x; i < E; i += kThreads) {
            const float z = edit ? u[i] - edit_s * edit[i] * dot : u[i];
            su += z * z;
        }
        const float ru = 1.0f / sqrtf(block_sum(su) / (float) E + post_eps);
        for (int i = threadIdx.x; i < E; i += kThreads) {
            const float z = edit ? u[i] - edit_s * edit[i] * dot : u[i];
            const float v = hr[i] + z * ru * post_gain[i];
            hr[i] = v;
            ss += v * v;
        }
    } else {
        for (int i = threadIdx.x; i < E; i += kThreads) ss += hr[i] * hr[i];
    }
    const float r = 1.0f / sqrtf(block_sum(ss) / (float) E + eps);
    float am = 0.0f;
    for (int i = threadIdx.x; i < E; i += kThreads) am = fmaxf(am, fabsf(hr[i] * r * gain[i]));
    const float scale = act_scale(block_max(am));
    quant_token<false>([&](int i) { return hr[i] * r * gain[i]; }, E, scale, t, frag, nullptr, sum, scales, gsum);
}

// The same step for a window's row of the model's width (kOwn x kThreads values): a thread reads its own elements of
// every array at the start, all at once, and the sums above go on over registers in the same order. The values to
// round wait in shared memory.
__global__ void __launch_bounds__(kThreads) residual_norm_quant_own_kernel(float* __restrict__ h, const float* __restrict__ upd,
                                                                            const float* __restrict__ post_gain, float post_eps,
                                                                            const float* __restrict__ gain, float eps, int64_t T,
                                                                            uint32_t* __restrict__ frag, float* __restrict__ sum,
                                                                            float* __restrict__ scales, const float* __restrict__ edit,
                                                                            float edit_s) {
    constexpr int E = kOwn * kThreads;
    __shared__ int gsum[kMaxGroups];
    __shared__ __align__(16) float xs[E];
    const int64_t t = blockIdx.x;
    if (t >= T) {
        pad_token(E, t, frag, sum, scales);
        return;
    }
    const int tid = (int) threadIdx.x;
    float* hr = h + (size_t) t * E;
    float a[kOwn], g[kOwn];
#pragma unroll
    for (int k = 0; k < kOwn; ++k) a[k] = hr[tid + k * kThreads];
#pragma unroll
    for (int k = 0; k < kOwn; ++k) g[k] = gain[tid + k * kThreads];
    float ss = 0.0f;
    if (upd) {
        const float* ur = upd + (size_t) t * E;
        float u[kOwn], pg[kOwn];
#pragma unroll
        for (int k = 0; k < kOwn; ++k) u[k] = ur[tid + k * kThreads];
#pragma unroll
        for (int k = 0; k < kOwn; ++k) pg[k] = post_gain[tid + k * kThreads];
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < kOwn; ++k) if (edit) dot += u[k] * edit[tid + k * kThreads];
        if (edit) dot = block_sum(dot);
        float su = 0.0f;
#pragma unroll
        for (int k = 0; k < kOwn; ++k) {
            if (edit) u[k] -= edit_s * edit[tid + k * kThreads] * dot;
            su += u[k] * u[k];
        }
        const float ru = 1.0f / sqrtf(block_sum(su) / (float) E + post_eps);
#pragma unroll
        for (int k = 0; k < kOwn; ++k) {
            const float v = a[k] + u[k] * ru * pg[k];
            hr[tid + k * kThreads] = v;
            a[k] = v;
            ss += v * v;
        }
    } else {
#pragma unroll
        for (int k = 0; k < kOwn; ++k) ss += a[k] * a[k];
    }
    const float r = 1.0f / sqrtf(block_sum(ss) / (float) E + eps);
    float am = 0.0f;
#pragma unroll
    for (int k = 0; k < kOwn; ++k) {
        const float x = a[k] * r * g[k];
        xs[tid + k * kThreads] = x;
        am = fmaxf(am, fabsf(x));
    }
    const float scale = act_scale(block_max(am));
    quant_token<false>([&](int i) { return xs[i]; }, E, scale, t, frag, nullptr, sum, scales, gsum);
}

// A 16-bit token's scale: its largest magnitude over 32767.
__device__ __forceinline__ float wide_scale(float amax) { return fmaxf(amax / 32767.0f, 0x1p-60f); }

__global__ void __launch_bounds__(kWide) wide_rows_kernel(const float* __restrict__ x, int64_t ld, int64_t T, int K,
                                                              uint32_t* __restrict__ frag, uint32_t* __restrict__ low,
                                                              float* __restrict__ sum, float* __restrict__ scales) {
    __shared__ int gsum[kMaxGroups];
    const int64_t t = blockIdx.x;
    if (t >= T) {
        pad_token(K, t, frag, sum, scales, low);
        return;
    }
    const float* xr = x + (size_t) t * ld;
    float am = 0.0f;
    for (int i = threadIdx.x; i < K; i += (int) blockDim.x) am = fmaxf(am, fabsf(xr[i]));
    const float scale = wide_scale(block_max(am));
    quant_token<true>([&](int i) { return xr[i]; }, K, scale, t, frag, low, sum, scales, gsum);
}

__global__ void __launch_bounds__(kWide) swiglu_wide_kernel(const float* __restrict__ gu, int64_t ld, int64_t T, int n,
                                                                uint32_t* __restrict__ frag, uint32_t* __restrict__ low,
                                                                float* __restrict__ sum, float* __restrict__ scales) {
    __shared__ int gsum[kMaxGroups];
    const int64_t t = blockIdx.x;
    if (t >= T) {
        pad_token(n, t, frag, sum, scales, low);
        return;
    }
    const float* g = gu + (size_t) t * ld;
    const auto value = [&](int i) {
        const float x = g[i];
        return x * (1.0f / (1.0f + expf(-x))) * g[n + i];
    };
    float am = 0.0f;
    for (int i = threadIdx.x; i < n; i += (int) blockDim.x) am = fmaxf(am, fabsf(value(i)));
    const float scale = wide_scale(block_max(am));
    quant_token<true>(value, n, scale, t, frag, low, sum, scales, gsum);
}

// A card's heads of the attention's output, a block a token: att * sigmoid(gate) into og, and those values rounded to
// int8 by their largest magnitude.
__global__ void __launch_bounds__(kWide) gate_quant_kernel(const float* __restrict__ att, const float* __restrict__ gate,
                                                               int64_t ld, int64_t T, int n, float* og,
                                                               uint32_t* __restrict__ frag, float* __restrict__ sum,
                                                               float* __restrict__ scales) {
    __shared__ int gsum[kMaxGroups];
    const int64_t t = blockIdx.x;
    if (t >= T) {
        pad_token(n, t, frag, sum, scales);
        return;
    }
    const float* a = att + (size_t) t * n;
    const float* g = gate + (size_t) t * ld;
    float* o = og + (size_t) t * n;
    float am = 0.0f;
    for (int i = threadIdx.x; i < n; i += (int) blockDim.x) {
        const float v = a[i] * (1.0f / (1.0f + expf(-g[i])));
        o[i] = v;
        am = fmaxf(am, fabsf(v));
    }
    const float scale = act_scale(block_max(am));
    quant_token<false>([&](int i) { return o[i]; }, n, scale, t, frag, nullptr, sum, scales, gsum);
}

// A card's hidden rows of the MLP, a block a token: silu(gate) * up into hh, and those values rounded as gate_quant's.
__global__ void __launch_bounds__(kWide) swiglu_quant_kernel(const float* __restrict__ gu, int64_t ld, int64_t T, int n,
                                                                 float* hh, uint32_t* __restrict__ frag,
                                                                 float* __restrict__ sum, float* __restrict__ scales) {
    __shared__ int gsum[kMaxGroups];
    const int64_t t = blockIdx.x;
    if (t >= T) {
        pad_token(n, t, frag, sum, scales);
        return;
    }
    const float* g = gu + (size_t) t * ld;
    float* o = hh + (size_t) t * n;
    float am = 0.0f;
    for (int i = threadIdx.x; i < n; i += (int) blockDim.x) {
        const float x = g[i];
        const float v = x * (1.0f / (1.0f + expf(-x))) * g[n + i];
        o[i] = v;
        am = fmaxf(am, fabsf(v));
    }
    const float scale = act_scale(block_max(am));
    quant_token<false>([&](int i) { return o[i]; }, n, scale, t, frag, nullptr, sum, scales, gsum);
}

// A block's threads for a call of T rows: a window's rows are few blocks, each row's time its block's own.
unsigned row_threads(int64_t T) { return T <= kRows ? kWide : kThreads; }

void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("muse_glimmer ") + what + ": invalid arguments");
}

}  // namespace

void embed_rows(const uint8_t* codes, const uint16_t* scale, const uint16_t* offset, const int32_t* tokens, int64_t T,
                int64_t E, float eps, float* h, void* stream, bool norm) {
    if (T <= 0) return;
    need(E > 0 && E % kWGroup == 0, "embed_rows");
    embed_rows_kernel<<<(unsigned) T, kThreads, 0, (cudaStream_t) stream>>>(codes, scale, offset, tokens, (int) E, eps, norm, h);
    check("embed_rows");
}

void residual_norm_quant(float* h, const float* upd, const float* post_gain, float post_eps, const float* gain, float eps,
                         int64_t T, int64_t E, const Act& act, void* stream, const float* edit, float edit_s) {
    if (T <= 0) return;
    need(E > 0 && E % kWGroup == 0 && E / kWGroup <= kMaxGroups && (!upd || post_gain), "residual_norm_quant");
    if (T <= kRows && E == kOwn * kThreads)
        residual_norm_quant_own_kernel<<<(unsigned) act_tokens(T), kThreads, 0, (cudaStream_t) stream>>>(
            h, upd, post_gain, post_eps, gain, eps, T, act.frag, act.sum, act.scale, edit, edit_s);
    else
        residual_norm_quant_kernel<<<(unsigned) act_tokens(T), kThreads, 0, (cudaStream_t) stream>>>(
            h, upd, post_gain, post_eps, gain, eps, T, (int) E, act.frag, act.sum, act.scale, edit, edit_s);
    check("residual_norm_quant");
}

void wide_rows(const float* x, int64_t ld, int64_t T, int64_t K, const Act& act, void* stream) {
    if (T <= 0) return;
    need(K > 0 && K % kWGroup == 0 && K / kWGroup <= kMaxGroups && ld >= K && act.low, "wide_rows");
    wide_rows_kernel<<<(unsigned) act_tokens(T), row_threads(T), 0, (cudaStream_t) stream>>>(x, ld, T, (int) K, act.frag, act.low,
                                                                                        act.sum, act.scale);
    check("wide_rows");
}

void swiglu_wide(const float* gu, int64_t ld, int64_t T, int64_t n, const Act& act, void* stream) {
    if (T <= 0) return;
    need(n > 0 && n % kWGroup == 0 && n / kWGroup <= kMaxGroups && ld >= 2 * n && act.low, "swiglu_wide");
    swiglu_wide_kernel<<<(unsigned) act_tokens(T), row_threads(T), 0, (cudaStream_t) stream>>>(gu, ld, T, (int) n, act.frag, act.low,
                                                                                          act.sum, act.scale);
    check("swiglu_wide");
}

void gate_quant(const float* att, const float* gate, int64_t ld, int64_t T, int64_t n, float* og, const Act& act,
                void* stream) {
    if (T <= 0) return;
    need(n > 0 && ld >= n && n % kWGroup == 0 && n / kWGroup <= kMaxGroups, "gate_quant");
    gate_quant_kernel<<<(unsigned) act_tokens(T), row_threads(T), 0, (cudaStream_t) stream>>>(att, gate, ld, T, (int) n, og, act.frag,
                                                                                         act.sum, act.scale);
    check("gate_quant");
}

void swiglu_quant(const float* gu, int64_t ld, int64_t T, int64_t n, float* hh, const Act& act, void* stream) {
    if (T <= 0) return;
    need(n > 0 && ld >= 2 * n && n % kWGroup == 0 && n / kWGroup <= kMaxGroups, "swiglu_quant");
    swiglu_quant_kernel<<<(unsigned) act_tokens(T), row_threads(T), 0, (cudaStream_t) stream>>>(gu, ld, T, (int) n, hh, act.frag,
                                                                                           act.sum, act.scale);
    check("swiglu_quant");
}

}  // namespace granite::models::muse_glimmer
