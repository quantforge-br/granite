// src/models/muse_glimmer/kernels/ops.cu - the steps between the products (granite/models/muse_glimmer/kernels.hpp): the
// embedding rows, the norms with the residual add and the int8 rounding that feeds the next product, the attention's
// gate and the SwiGLU with each token's largest magnitude. A block a token, its sums in a fixed order; a window's tokens
// are dealt to several blocks each (Meet).
#include "granite/models/muse_glimmer/kernels.hpp"

#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/peer_exchange.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace granite::models::muse_glimmer {
namespace {

namespace bk = granite::kernels;

constexpr int kThreads = 256;
constexpr int kWide = 1024;   // threads of a block that holds a window's whole row
constexpr int kOwn = 26;      // a thread's elements of a row of the model's width: kOwn x kThreads = 6,656
constexpr int kMaxGroups = 128;   // groups of a product's input at most (K <= 32768)
constexpr int kItem = 16;         // columns of a row one thread rounds together: a lane's operand of a product's step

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

// A card's part of a sum as the other card has it: FP16, the finite range's ends for what lies past them.
__device__ __forceinline__ float half_part(float x) {
    return __half2float(__float2half(x != x ? x : fminf(fmaxf(x, -65504.0f), 65504.0f)));
}

// A token's int8 scale: its largest magnitude over 127 as FP16, 2^-24 at least.
__device__ __forceinline__ float act_scale(float amax) {
    return __half2float(__float2half_rn(fmaxf(amax / 127.0f, 0x1p-24f)));
}

// Item m of a row: columns column(m, c), c < kItem, which lane (m & 3) of the row's token reads in step m >> 2.
__device__ __forceinline__ int column(int m, int c) { return (m >> 2) * 64 + 8 * (m & 3) + (c & 7) + 32 * (c >> 3); }

// Item m of token t, its values x(c), rounded to int8 (WIDE: to 16 bits, the low byte into `low`) by `scale` into its
// lane of the token's tile of fragments, their sum added to its group's.
template <bool WIDE, class X>
__device__ __forceinline__ void quant_item(const X& x, int m, int KS, float scale, int64_t t, uint32_t* frag, uint32_t* low, int* gsum) {
    const float lim = WIDE ? 32767.0f : 127.0f;
    uint32_t wd[4] = {0u, 0u, 0u, 0u}, wl[4] = {0u, 0u, 0u, 0u};
    int s = 0;
#pragma unroll
    for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = (int) fminf(fmaxf(rintf(x(8 * half + i) / scale), -lim), lim);
            s += q;
            const int b = WIDE ? q >> 8 : q;
            wd[half] |= (uint32_t) ((b >> 4) & 15) << (4 * i);
            wd[2 + half] |= (uint32_t) (b & 15) << (4 * i);
            wl[half] |= (uint32_t) ((q >> 4) & 15) << (4 * i);
            wl[2 + half] |= (uint32_t) (q & 15) << (4 * i);
        }
    const size_t at = ((size_t) (t >> 3) * KS + (m >> 2)) * 32 + (size_t) (t & 7) * 4 + (m & 3);
    reinterpret_cast<uint4*>(frag)[at] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
    if (WIDE) reinterpret_cast<uint4*>(low)[at] = make_uint4(wl[0], wl[1], wl[2], wl[3]);
    atomicAdd(&gsum[m >> 4], s);
}
// Around a token's items: its groups' sums cleared, then written with its scale. gsum: kMaxGroups shared ints.
__device__ __forceinline__ void clear_sums(int G, int* gsum) {
    for (int g = threadIdx.x; g < G; g += (int) blockDim.x) gsum[g] = 0;
    __syncthreads();
}
__device__ __forceinline__ void write_sums(int G, float scale, int64_t t, float* sum, float* scales, const int* gsum) {
    __syncthreads();
    for (int g = threadIdx.x; g < G; g += (int) blockDim.x) sum[((size_t) (t >> 3) * G + g) * 8 + (t & 7)] = (float) gsum[g];
    if (threadIdx.x == 0) scales[t] = scale;
}

// Token t's values x(i), i < K, rounded by `scale`.
template <bool WIDE, class X>
__device__ __forceinline__ void quant_token(const X& x, int K, float scale, int64_t t, uint32_t* frag, uint32_t* low,
                                            float* sum, float* scales, int* gsum) {
    clear_sums(K / kWGroup, gsum);
    for (int m = threadIdx.x; m < K / kItem; m += (int) blockDim.x)
        quant_item<WIDE>([&](int c) { return x(column(m, c)); }, m, K / 64, scale, t, frag, low, gsum);
    write_sums(K / kWGroup, scale, t, sum, scales, gsum);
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

// The same step for a row of the model's width (kOwn x kThreads values): a thread reads its own elements of every array
// at the start, all at once, and the sums above go on over registers in the same order. The values to round wait in
// shared memory. With `other` the update is the two cards' parts of it, each rounded to FP16 (HALVES: `upd` and `other` hold
// FP16 already). LINK: the other card's part
// comes over the link (PeerPart), and the block's reads of its own card run while it waits for it. This card's part left
// with its product, so the first block tells the other card before any block waits.
template <bool LINK, bool HALVES = false>
__global__ void __launch_bounds__(kThreads) residual_norm_quant_own_kernel(float* __restrict__ h, const float* __restrict__ upd,
                                                                            const float* __restrict__ other,
                                                                            const float* __restrict__ post_gain, float post_eps,
                                                                            const float* __restrict__ gain, float eps, int64_t T,
                                                                            uint32_t* __restrict__ frag, float* __restrict__ sum,
                                                                            float* __restrict__ scales, const float* __restrict__ edit,
                                                                            float edit_s, PeerPart link) {
    constexpr int E = kOwn * kThreads;
    __shared__ int gsum[kMaxGroups];
    __shared__ __align__(16) float xs[E];
    const int64_t t = blockIdx.x;
    if (t >= T) {
        pad_token(E, t, frag, sum, scales);
        return;
    }
    const int tid = (int) threadIdx.x;
    if constexpr (LINK) {
        if (tid == 0 && link.base) link.count += *link.base;
        if (t == 0 && tid == 0) {
            *link.sent = link.count;
            bk::st_release_sys(link.x.peer_box, link.count);
        }
    }
    float* hr = h + (size_t) t * E;
    float a[kOwn], g[kOwn];
#pragma unroll
    for (int k = 0; k < kOwn; ++k) a[k] = hr[tid + k * kThreads];
#pragma unroll
    for (int k = 0; k < kOwn; ++k) g[k] = gain[tid + k * kThreads];
    float ss = 0.0f;
    if (upd) {
        const float* ur = upd + (size_t) t * E;
        const uint16_t* const part = reinterpret_cast<const uint16_t*>(upd) + (size_t) t * E;
        float u[kOwn], pg[kOwn];
        unsigned short mine[kOwn];
#pragma unroll
        for (int k = 0; k < kOwn; ++k) {
            if constexpr (HALVES) mine[k] = part[tid + k * kThreads];
            else u[k] = ur[tid + k * kThreads];
        }
#pragma unroll
        for (int k = 0; k < kOwn; ++k) pg[k] = post_gain[tid + k * kThreads];
        if constexpr (LINK) {
            if (tid == 0) bk::exchange_wait(link.x, link.count);
            __syncthreads();
            // the token's words in the order fq4_rows sent them: (row tile, token tile, tokens' pair, row), a uint2 each
            const uint32_t* const words = static_cast<const uint32_t*>(link.recv);
            const int step = 64 * (int) (gridDim.x >> 3), first = 64 * (int) (t >> 3) + 16 * (((int) t & 7) >> 1);
            uint32_t w[kOwn];
#pragma unroll
            for (int k = 0; k < kOwn; ++k) {
                const int row = tid + k * kThreads;
                w[k] = __ldcg(words + first + step * (row >> 4) + 2 * (row & 7) + ((row >> 3) & 1));   // past L1
            }
#pragma unroll
            for (int k = 0; k < kOwn; ++k)
                u[k] = half_part(u[k]) + __half2float(__ushort_as_half((unsigned short) (w[k] >> (16 * ((int) t & 1)))));
        } else if constexpr (HALVES) {
            const uint16_t* const o = reinterpret_cast<const uint16_t*>(other) + (size_t) t * E;
            unsigned short its[kOwn];
#pragma unroll
            for (int k = 0; k < kOwn; ++k) its[k] = o[tid + k * kThreads];
#pragma unroll
            for (int k = 0; k < kOwn; ++k) u[k] = __half2float(__ushort_as_half(mine[k])) + __half2float(__ushort_as_half(its[k]));
        } else if (other) {
            const float* o = other + (size_t) t * E;
            float v[kOwn];
#pragma unroll
            for (int k = 0; k < kOwn; ++k) v[k] = o[tid + k * kThreads];
#pragma unroll
            for (int k = 0; k < kOwn; ++k) u[k] = half_part(u[k]) + half_part(v[k]);
        }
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

// Token t's values x(i), i < n, rounded to int8 by their largest magnitude. A thread keeps the values of its items, ITEMS
// at most, from the maximum to the rounding: each is computed once and nothing but the rounded row is written.
template <int ITEMS, class X>
__device__ __forceinline__ void round_token(const X& x, int n, int64_t t, uint32_t* frag, float* sum, float* scales, int* gsum) {
    const int items = n / kItem, m0 = (int) threadIdx.x, step = (int) blockDim.x;
    float v[ITEMS][kItem];
    float am = 0.0f;
#pragma unroll
    for (int k = 0; k < ITEMS; ++k)
        if (m0 + k * step < items) {
#pragma unroll
            for (int c = 0; c < kItem; ++c) {
                v[k][c] = x(column(m0 + k * step, c));
                am = fmaxf(am, fabsf(v[k][c]));
            }
        }
    const float scale = act_scale(block_max(am));
    clear_sums(n / kWGroup, gsum);
#pragma unroll
    for (int k = 0; k < ITEMS; ++k)
        if (m0 + k * step < items)
            quant_item<false>([&](int c) { return v[k][c]; }, m0 + k * step, n / 64, scale, t, frag, nullptr, gsum);
    write_sums(n / kWGroup, scale, t, sum, scales, gsum);
}

// A card's heads of the attention's output, a block a token: att * sigmoid(gate), rounded.
template <int ITEMS>
__global__ void __launch_bounds__(ITEMS == 1 ? kWide : kThreads) gate_quant_kernel(const float* __restrict__ att, const float* __restrict__ gate,
                                                               int64_t ld, int64_t T, int n, uint32_t* __restrict__ frag,
                                                               float* __restrict__ sum, float* __restrict__ scales) {
    __shared__ int gsum[kMaxGroups];
    const int64_t t = blockIdx.x;
    if (t >= T) {
        pad_token(n, t, frag, sum, scales);
        return;
    }
    const float* a = att + (size_t) t * n;
    const float* g = gate + (size_t) t * ld;
    round_token<ITEMS>([&](int i) { return a[i] * (1.0f / (1.0f + expf(-g[i]))); }, n, t, frag, sum, scales, gsum);
}

// A card's hidden rows of the MLP, a block a token: silu(gate) * up, rounded.
template <int ITEMS>
__global__ void __launch_bounds__(ITEMS == 1 ? kWide : kThreads) swiglu_quant_kernel(const float* __restrict__ gu, int64_t ld, int64_t T, int n,
                                                                 uint32_t* __restrict__ frag, float* __restrict__ sum,
                                                                 float* __restrict__ scales) {
    __shared__ int gsum[kMaxGroups];
    const int64_t t = blockIdx.x;
    if (t >= T) {
        pad_token(n, t, frag, sum, scales);
        return;
    }
    const float* g = gu + (size_t) t * ld;
    round_token<ITEMS>([&](int i) {
        const float x = g[i];
        return x * (1.0f / (1.0f + expf(-x))) * g[n + i];
    }, n, t, frag, sum, scales, gsum);
}

// ---- a window's row dealt to several blocks -----------------------------------------------------------------------------
// A window has few rows and a processor takes one of these blocks at a time, so with a block a row most of the card stands
// by while each row waits for its own reads and barriers. Here a row's `parts` blocks take a share of its columns each and
// meet where the row needs one value of them all.
//
// A meeting goes over the card's memory: a slot of 16 bytes a block, {round, two values}, stored and loaded as one value
// (a vector's elements would be four accesses, in any order), so a block that reads this round's number has its values,
// and sees what the thread that stored them wrote before a fence. A block has two slots and takes them by turns: one that
// has met may be at the next meeting before a slower one has read its slot of this one, and never at the meeting after,
// which waits for the slower one too. A row's first word holds the rounds it has met so far, which the first block moves
// on as it ends. The blocks spin for each other, so they have to be on the card together: a launch is kMeetBlocks at
// most, on a card that holds as many (together()), and one stream alone makes such launches (kernels.hpp meet_bytes).
// What other streams run beside them ends by itself. A launch that asks the driver for the same promise
// (cudaLaunchAttributeCooperative) starts later by more than half of what the blocks save.
constexpr int kMeetParts = 8;     // the most blocks of a row
constexpr int kMeetSlots = 32;    // uint4 of a row: its count, then from kMeetParts on a slot a block, twice
constexpr int kMeetBlocks = 80;
constexpr unsigned kMeetPolls = 1u << 26;   // a block that has waited this long is alone: it stops the program, not the card
static_assert(kRows * kMeetSlots * 16 == meet_bytes());

struct Meet {
    uint4* row;
    uint32_t round;
    int part, parts;
};
__device__ __forceinline__ Meet meet_row(uint4* box, int64_t t, int part, int parts) {
    uint4* const row = box + (size_t) t * kMeetSlots;
    return {row, *reinterpret_cast<volatile uint32_t*>(row), part, parts};
}
// Thread 0 brings its block's two values; threads 0 .. parts - 1 return those of block tid.
__device__ __forceinline__ float2 meet(Meet& m, float a, float b) {
    const int tid = (int) threadIdx.x;
    ++m.round;
    const uint4* const slots = m.row + kMeetParts * (1 + (m.round & 1u));
    if (tid == 0)
        asm volatile("{ .reg .b64 lo, hi; .reg .b128 v; mov.b64 lo, {%1,%2}; mov.b64 hi, {%3,%4}; mov.b128 v, {lo,hi};"
                     " st.relaxed.gpu.global.b128 [%0], v; }" ::"l"(slots + m.part), "r"(m.round), "r"(__float_as_uint(a)),
                     "r"(__float_as_uint(b)), "r"(0u) : "memory");
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (tid < m.parts)
        for (unsigned polls = 0;; ++polls) {
            asm volatile("{ .reg .b64 lo, hi; .reg .b128 v; ld.acquire.gpu.global.b128 v, [%4]; mov.b128 {lo,hi}, v;"
                         " mov.b64 {%0,%1}, lo; mov.b64 {%2,%3}, hi; }" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(slots + tid) : "memory");
            if (v.x == m.round) break;
            if (polls == kMeetPolls) __trap();
        }
    return make_float2(__uint_as_float(v.y), __uint_as_float(v.z));
}
// The largest `am` of the row's threads, to every thread. peak: a shared float a warp.
__device__ __forceinline__ float meet_max(Meet& m, float am, float* peak) {
    const int tid = (int) threadIdx.x;
    am = warp_max(am);
    if ((tid & 31) == 0) peak[tid >> 5] = am;
    __syncthreads();
    if (tid < 32) {
        am = warp_max(tid < (int) blockDim.x / 32 ? peak[tid] : 0.0f);
        am = warp_max(meet(m, am, 0.0f).x);
        if (tid == 0) peak[0] = am;
    } else {
        ++m.round;
    }
    __syncthreads();
    return peak[0];
}
// The row is done: its scale, and its rounds for the next launch.
__device__ __forceinline__ void meet_end(const Meet& m, int64_t t, float scale, float* scales) {
    if (m.part || threadIdx.x) return;
    scales[t] = scale;
    *reinterpret_cast<volatile uint32_t*>(m.row) = m.round;
}

// A thread of these blocks has eight columns of a row, read at once, and writes the words of a product's operand that hold
// them: the columns c .. c + 7, c = 64 step + 32 half + 8 j, of token t.
__device__ __forceinline__ void load8(const float* p, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}
__device__ __forceinline__ void store8(float* p, const float (&v)[8]) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}
__device__ __forceinline__ uint32_t* words_of(uint32_t* frag, int64_t t, int KS, int c) {
    return frag + (((size_t) (t >> 3) * KS + (c >> 6)) * 32 + (size_t) (t & 7) * 4 + ((c >> 3) & 3)) * 4 + ((c >> 5) & 1);
}
__device__ __forceinline__ uint32_t low_nibbles(uint32_t b) {   // of four bytes, side by side in 16 bits
    b &= 0x0f0f0f0fu;
    b |= b >> 4;
    return (b & 0xffu) | ((b >> 8) & 0xff00u);
}
// quant_item's rounding of eight values, whose words go to `to`; their sum. The quotient is the division's: a product by
// the reciprocal, corrected by its remainder.
__device__ __forceinline__ int round8(const float (&x)[8], float scale, uint32_t* to) {
    const float inv = 1.0f / scale;
    uint32_t b[2] = {0u, 0u};
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q = x[i] * inv;
        q = __fmaf_rn(__fmaf_rn(-q, scale, x[i]), inv, q);
        const int k = (int) fminf(fmaxf(rintf(q), -127.0f), 127.0f);
        s += k;
        b[i >> 2] |= ((uint32_t) k & 255u) << (8 * (i & 3));
    }
    to[0] = low_nibbles(b[0] >> 4) | low_nibbles(b[1] >> 4) << 16;
    to[2] = low_nibbles(b[0]) | low_nibbles(b[1]) << 16;
    return s;
}

// gate_quant (SWIGLU: swiglu_quant) of a window. A block takes whole groups of the row, a warp a group.
template <bool SWIGLU>
__global__ void __launch_bounds__(kWide) value_quant_split_kernel(const float* __restrict__ att, const float* __restrict__ gu,
                                                                   int64_t ld, int64_t T, int n, int parts,
                                                                   uint32_t* __restrict__ frag, float* __restrict__ sum,
                                                                   float* __restrict__ scales, uint4* __restrict__ box) {
    __shared__ float peak[kWide / 32];
    __shared__ int gsum[kWide / 32];
    const int tid = (int) threadIdx.x, G = n / kWGroup, part = (int) blockIdx.x % parts;
    const int64_t t = blockIdx.x / parts;
    const int g0 = G * part / parts, groups = G * (part + 1) / parts - g0, c = g0 * kWGroup + tid * 8;
    const bool own = tid < 32 * groups;
    uint32_t* const to = words_of(frag, t, n / 64, c);
    float* const sums = sum + ((size_t) (t >> 3) * G + g0 + tid) * 8 + (t & 7);   // tid < groups
    if (t >= T) {
        if (own) to[0] = to[2] = 0u;
        if (tid < groups) *sums = 0.0f;
        if (part == 0 && tid == 0) scales[t] = 0.0f;
        return;
    }
    Meet m = meet_row(box, t, part, parts);
    if (tid < groups) gsum[tid] = 0;
    float v[8], am = 0.0f;
    if (own) {
        const float* const gate = gu + (size_t) t * ld;
        float x[8], y[8];
        load8(gate + c, x);
        load8(SWIGLU ? gate + n + c : att + (size_t) t * n + c, y);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s = 1.0f / (1.0f + expf(-x[i]));
            v[i] = SWIGLU ? x[i] * s * y[i] : y[i] * s;
            am = fmaxf(am, fabsf(v[i]));
        }
    }
    const float scale = act_scale(meet_max(m, am, peak));
    if (own) atomicAdd(&gsum[tid >> 5], round8(v, scale, to));
    __syncthreads();
    if (tid < groups) *sums = (float) gsum[tid];
    meet_end(m, t, scale, scales);
}

// Token t's values x[t] rounded by their largest magnitude, which peak[t] holds and is given back as zero: a block a token,
// a warp a group of columns at a time.
constexpr int kPeakThreads = 512;
__global__ void __launch_bounds__(kPeakThreads) peak_quant_kernel(const float* __restrict__ x, int64_t T, int n,
                                                                   uint32_t* __restrict__ peak, uint32_t* __restrict__ frag,
                                                                   float* __restrict__ sum, float* __restrict__ scales) {
    const int64_t t = blockIdx.x;
    if (t >= T) {
        pad_token(n, t, frag, sum, scales);
        return;
    }
    const int lane = threadIdx.x & 31, G = n / kWGroup;
    const float scale = act_scale(__uint_as_float(peak[t]));
    for (int g = threadIdx.x >> 5; g < G; g += kPeakThreads / 32) {
        const int c = g * kWGroup + 8 * lane;
        float v[8];
        load8(x + (size_t) t * n + c, v);
        int s = round8(v, scale, words_of(frag, t, n / 64, c));
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sum[((size_t) (t >> 3) * G + g) * 8 + (t & 7)] = (float) s;
    }
    __syncthreads();   // every thread has the peak
    if (threadIdx.x == 0) {
        scales[t] = scale;
        peak[t] = 0u;
    }
}

// residual_norm_quant_own_kernel<true> of a window. The sums keep that kernel's order: its 8 warps' columns are 32 of
// every 256 each, and a block here has those of 8 / PARTS of them, eight columns a thread. A group's int8 sum is then of
// all the blocks, whole numbers added over the zeros that the first block left there before its first meeting.
template <int PARTS>
__global__ void __launch_bounds__(1024 / PARTS) norm_quant_split_kernel(float* __restrict__ h, const float* __restrict__ upd,
                                                                         const float* __restrict__ post_gain, float post_eps,
                                                                         const float* __restrict__ gain, float eps, int64_t T,
                                                                         uint32_t* __restrict__ frag, float* __restrict__ sum,
                                                                         float* __restrict__ scales, PeerPart link,
                                                                         uint4* __restrict__ box) {
    constexpr int E = kOwn * kThreads, G = kOwn, R = 8 / PARTS;
    __shared__ __align__(16) float sq[G][32 * R];
    __shared__ float part_of[16];
    __shared__ int gsum[G];
    const int tid = (int) threadIdx.x, part = (int) blockIdx.x % PARTS;
    const int64_t t = blockIdx.x / PARTS;
    const int k = tid / (4 * R), j = tid % (4 * R), c = kWGroup * k + 32 * R * part + 8 * j;
    const bool own = k < G;
    uint32_t* const to = words_of(frag, t, E / 64, c);
    float* const sums = sum + ((size_t) (t >> 3) * G + tid) * 8 + (t & 7);   // tid < G
    if (t >= T) {
        if (part == 0 && tid < G) *sums = 0.0f;
        if (own) to[0] = to[2] = 0u;
        if (part == 0 && tid == 0) scales[t] = 0.0f;
        return;
    }
    if (tid == 0 && link.base) link.count += *link.base;
    if (blockIdx.x == 0 && tid == 0) {
        *link.sent = link.count;
        bk::st_release_sys(link.x.peer_box, link.count);
    }
    if (part == 0 && tid == 0) {   // the zeros, before the blocks that add to them have met this thread
        for (int i = 0; i < G; ++i) sums[8 * i] = 0.0f;
        __threadfence();
    }
    Meet m = meet_row(box, t, part, PARTS);
    if (tid < G) gsum[tid] = 0;
    float a[8], u[8], pg[8], g[8];
    const size_t at = (size_t) t * E + c;
    if (own) {
        load8(h + at, a);
        load8(upd + at, u);
        load8(post_gain + c, pg);
        load8(gain + c, g);
    }
    if (tid == 0) bk::exchange_wait(link.x, link.count);
    __syncthreads();
    if (own) {   // the other card's part, in the order fq4_rows sent it (residual_norm_quant_own_kernel)
        const uint32_t* const words = static_cast<const uint32_t*>(link.recv);
        const int first = 64 * ((T > 8 ? 2 : 1) * (c >> 4) + (int) (t >> 3)) + 16 * (((int) t & 7) >> 1) + ((c >> 3) & 1);
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = __ldcg(words + first + 2 * i);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            u[i] = half_part(u[i]) + __half2float(__ushort_as_half((unsigned short) (w[i] >> (16 * ((int) t & 1)))));
    }
    // the sum of the row's squares: a column's of its 256 over the groups, a warp's, the row's eight warps'
    const auto squares = [&](const float (&v)[8]) -> float {
        if (own) store8(&sq[k][8 * j], v);
        __syncthreads();
        if (tid < 32 * R) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < G; ++i) s = __fmaf_rn(sq[i][tid], sq[i][tid], s);
            s = warp_sum(s);
            if ((tid & 31) == 0) part_of[tid >> 5] = s;
        }
        __syncthreads();
        const float2 v2 = meet(m, part_of[0], R > 1 ? part_of[1] : 0.0f);
        __syncthreads();
        if (tid < PARTS) {
            part_of[tid * R] = v2.x;
            if (R > 1) part_of[tid * R + 1] = v2.y;
        }
        __syncthreads();
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += part_of[i];
        return s;
    };
    const float ru = 1.0f / sqrtf(squares(u) / (float) E + post_eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = a[i] + u[i] * ru * pg[i];
    if (own) store8(h + at, a);
    __syncthreads();
    const float r = 1.0f / sqrtf(squares(a) / (float) E + eps);
    float am = 0.0f;
    if (own)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = a[i] * r * g[i];
            am = fmaxf(am, fabsf(a[i]));
        }
    __syncthreads();
    const float scale = act_scale(meet_max(m, am, part_of));
    if (own) atomicAdd(&gsum[k], round8(a, scale, to));
    __syncthreads();
    if (tid < G) atomicAdd(sums, (float) gsum[tid]);
    meet_end(m, t, scale, scales);
}

// A block's threads for a call of T rows: a window's rows are few blocks, each row's time its block's own.
unsigned row_threads(int64_t T) { return T <= kRows ? kWide : kThreads; }
// The same for a row of n values rounded item by item: of a window's threads only the last warp's may have no item.
unsigned item_threads(int64_t T, int64_t n) { return T <= kRows ? std::min(kWide, (int) (n / kItem + 31) & ~31) : kThreads; }

// Whether the current card holds kMeetBlocks blocks of each kernel at once, for kernels whose blocks wait for each other:
// a kernel and its threads in turn. `known` keeps each card's answer.
constexpr int kCards = 64;
template <class Kernel>
bool together(int processors, Kernel kernel, int threads) {
    int each = 0;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&each, kernel, threads, 0) == cudaSuccess && processors * each >= kMeetBlocks;
}
template <class First, class Second>
bool together(std::atomic<signed char> (&known)[kCards], First first, int first_threads, Second second, int second_threads) {
    int device = 0, processors = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device >= kCards) return false;
    if (known[device] == 0)
        known[device] = cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
                                together(processors, first, first_threads) && together(processors, second, second_threads)
                            ? 1
                            : -1;
    return known[device] > 0;
}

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

void residual_sum_quant(float* h, const uint16_t* part, const uint16_t* other, const float* post_gain, float post_eps,
                        const float* gain, float eps, int64_t T, int64_t E, const Act& act, void* stream, const float* edit, float edit_s) {
    if (T <= 0) return;
    need(E == kOwn * kThreads && part && other && post_gain, "residual_sum_quant");
    residual_norm_quant_own_kernel<false, true><<<(unsigned) act_tokens(T), kThreads, 0, (cudaStream_t) stream>>>(
        h, reinterpret_cast<const float*>(part), reinterpret_cast<const float*>(other), post_gain, post_eps, gain, eps, T, act.frag, act.sum,
        act.scale, edit, edit_s, PeerPart{});
    check("residual_sum_quant");
}

void residual_norm_quant(float* h, const float* upd, const float* post_gain, float post_eps, const float* gain, float eps,
                         int64_t T, int64_t E, const Act& act, void* stream, const float* edit, float edit_s, const float* other,
                         const PeerPart& link, void* meet) {
    if (T <= 0) return;
    need(E > 0 && E % kWGroup == 0 && E / kWGroup <= kMaxGroups && (!upd || post_gain), "residual_norm_quant");
    need((!other && !link.recv) || (upd && E == kOwn * kThreads), "residual_norm_quant's other part");
    need(!link.recv || (T <= kRows && !other), "residual_norm_quant's part from the other card");
    const auto own = [&](auto kernel) {
        kernel<<<(unsigned) act_tokens(T), kThreads, 0, (cudaStream_t) stream>>>(h, upd, other, post_gain, post_eps, gain, eps, T, act.frag,
                                                                               act.sum, act.scale, edit, edit_s, link);
    };
    const auto split = [&](auto kernel, int parts, int threads) {
        kernel<<<(unsigned) (act_tokens(T) * parts), threads, 0, (cudaStream_t) stream>>>(
            h, upd, post_gain, post_eps, gain, eps, T, act.frag, act.sum, act.scale, link, static_cast<uint4*>(meet));
    };
    static_assert(8 * 8 <= kMeetBlocks && kRows * 4 <= kMeetBlocks);
    static std::atomic<signed char> known[kCards];
    if (link.recv && meet && !edit && together(known, norm_quant_split_kernel<8>, 128, norm_quant_split_kernel<4>, 224)) T <= 8 ? split(norm_quant_split_kernel<8>, 8, 128) : split(norm_quant_split_kernel<4>, 4, 224);
    else if (link.recv) own(residual_norm_quant_own_kernel<true>);
    else if (E == kOwn * kThreads) own(residual_norm_quant_own_kernel<false>);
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

// The same of a window of T rows of n values, each dealt to as many blocks as the card holds at once. False: it does not.
bool value_quant_split(bool swiglu, const float* att, const float* gu, int64_t ld, int64_t T, int64_t n, const Act& act, void* stream,
                       void* meet) {
    static std::atomic<signed char> known[kCards];
    const int groups = (int) (n / kWGroup), parts = std::min({kMeetBlocks / (int) act_tokens(T), kMeetParts, groups});
    const int threads = (groups + parts - 1) / parts * 32;
    if (!meet || T > kRows || threads > kWide ||
        !together(known, value_quant_split_kernel<true>, kWide, value_quant_split_kernel<false>, kWide))
        return false;
    const auto run = [&](auto kernel) {
        kernel<<<(unsigned) (act_tokens(T) * parts), threads, 0, (cudaStream_t) stream>>>(att, gu, ld, T, (int) n, parts, act.frag, act.sum,
                                                                                          act.scale, static_cast<uint4*>(meet));
    };
    swiglu ? run(value_quant_split_kernel<true>) : run(value_quant_split_kernel<false>);
    return true;
}

// A row of n values in blocks of `threads`: run(the most items a thread has).
template <class F>
void by_items(int64_t n, unsigned threads, const F& run) {
    switch ((n / kItem + threads - 1) / threads) {
        case 1: return run(std::integral_constant<int, 1>{});
        case 2: return run(std::integral_constant<int, 2>{});
        default: return run(std::integral_constant<int, 3>{});
    }
}

void gate_quant(const float* att, const float* gate, int64_t ld, int64_t T, int64_t n, const Act& act, void* stream, void* meet) {
    if (T <= 0) return;
    need(n > 0 && ld >= n && n % kWGroup == 0 && n <= 3 * kItem * kThreads, "gate_quant");
    if (!value_quant_split(false, att, gate, ld, T, n, act, stream, meet)) by_items(n, item_threads(T, n), [&](auto items) {
        gate_quant_kernel<decltype(items)::value><<<(unsigned) act_tokens(T), item_threads(T, n), 0, (cudaStream_t) stream>>>(
            att, gate, ld, T, (int) n, act.frag, act.sum, act.scale);
    });
    check("gate_quant");
}

void peak_quant(const float* x, int64_t T, int64_t n, uint32_t* peak, const Act& act, void* stream) {
    if (T <= 0) return;
    need(n > 0 && n % kWGroup == 0 && peak && !act.low, "peak_quant");
    peak_quant_kernel<<<(unsigned) act_tokens(T), kPeakThreads, 0, (cudaStream_t) stream>>>(x, T, (int) n, peak, act.frag, act.sum,
                                                                                           act.scale);
    check("peak_quant");
}

void swiglu_quant(const float* gu, int64_t ld, int64_t T, int64_t n, const Act& act, void* stream, void* meet) {
    if (T <= 0) return;
    need(n > 0 && ld >= 2 * n && n % kWGroup == 0 && n <= 3 * kItem * kThreads, "swiglu_quant");
    if (!value_quant_split(true, nullptr, gu, ld, T, n, act, stream, meet)) by_items(n, item_threads(T, n), [&](auto items) {
        swiglu_quant_kernel<decltype(items)::value><<<(unsigned) act_tokens(T), item_threads(T, n), 0, (cudaStream_t) stream>>>(
            gu, ld, T, (int) n, act.frag, act.sum, act.scale);
    });
    check("swiglu_quant");
}

}  // namespace granite::models::muse_glimmer
