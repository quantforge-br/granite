// src/kernels/cuda/pair_sum.cu - the sum of two cards' shares (pair_sum.hpp).
#include "granite/kernels/pair_sum.hpp"
#include "granite/kernels/peer_exchange.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace granite::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 32;

// Block b's float4 range of n floats over `blocks` blocks.
__device__ __forceinline__ void range_of(int64_t n, int b, int blocks, int64_t& lo, int64_t& hi) {
    const int64_t n4 = n / 4, per = (n4 + blocks - 1) / blocks;
    lo = (int64_t) b * per;
    hi = lo + per < n4 ? lo + per : n4;
}

// x as FP16 bits: the nearest, the finite range's ends for what lies past them.
__device__ __forceinline__ uint32_t half_bits(float x) {
    return __half_as_ushort(__float2half(x != x ? x : fminf(fmaxf(x, -65504.0f), 65504.0f)));
}
__device__ __forceinline__ float half_value(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }

// Block b's float4 range of the share out to the other card: as it is, or (HALF) each value as FP16.
template <bool HALF>
__device__ __forceinline__ void send_range(const PairSum& a, int64_t lo, int64_t hi) {
    const float4* const y = reinterpret_cast<const float4*>(a.y);
    if constexpr (HALF) {
        uint2* const to = reinterpret_cast<uint2*>(a.peer_recv);
        for (int64_t i = lo + threadIdx.x; i < hi; i += kThreads) {
            const float4 v = y[i];
            to[i] = make_uint2(half_bits(v.x) | half_bits(v.y) << 16, half_bits(v.z) | half_bits(v.w) << 16);
        }
    } else {
        float4* const to = reinterpret_cast<float4*>(a.peer_recv);
        for (int64_t i = lo + threadIdx.x; i < hi; i += kThreads) to[i] = y[i];
    }
}

// Block b: its float4 range of the share out to the other card, then, once the other card's share is in, the sum.
template <bool HALF>
__device__ void pair_sum_stage(const PairSum& a, int b, int blocks) {
    __shared__ uint32_t want;
    int64_t lo, hi;
    range_of(a.n, b, blocks, lo, hi);
    // read before this block arrives: the last block raises the count only once every block has
    if (threadIdx.x == 0) want = *(volatile const uint32_t*) a.sent + 1;
    float4* const y = reinterpret_cast<float4*>(a.y);
    send_range<HALF>(a, lo, hi);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();   // the block's part is out before it counts
        if (atomicAdd(a.arrivals, 1u) == (uint32_t) blocks - 1) {
            __threadfence_system();
            *a.arrivals = 0;
            *a.sent = want;
            st_release_sys(a.x.peer_box, want);
        }
        exchange_wait(a.x, want);
    }
    __syncthreads();
    if constexpr (HALF) {
        const uint2* const r = reinterpret_cast<const uint2*>(a.recv);
        for (int64_t i = lo + threadIdx.x; i < hi; i += kThreads) {
            float4 v = y[i];
            const uint2 w = __ldcg(r + i);   // written over the link: read past L1
            v.x = half_value(half_bits(v.x)) + half_value(w.x & 0xffffu);
            v.y = half_value(half_bits(v.y)) + half_value(w.x >> 16);
            v.z = half_value(half_bits(v.z)) + half_value(w.y & 0xffffu);
            v.w = half_value(half_bits(v.w)) + half_value(w.y >> 16);
            y[i] = v;
        }
    } else {
        const float4* const r = reinterpret_cast<const float4*>(a.recv);
        for (int64_t i = lo + threadIdx.x; i < hi; i += kThreads) {
            float4 v = y[i];
            const float4 w = __ldcg(r + i);   // written over the link: read past L1
            v.x += w.x;
            v.y += w.y;
            v.z += w.z;
            v.w += w.w;
            y[i] = v;
        }
    }
}

template <bool HALF>
__global__ void __launch_bounds__(kThreads) pair_sum_kernel(PairSum a) {
    pair_sum_stage<HALF>(a, (int) blockIdx.x, (int) gridDim.x);
}

// The share in the LL buffer of the next count; the receiving kernel counts the exchange.
__global__ void __launch_bounds__(kThreads) pair_send_kernel(PairSum a) {
    const uint32_t flag = *(volatile const uint32_t*) a.sent + 1;
    uint2* const to = a.peer_ll[flag & 1];
    const float4* const y = reinterpret_cast<const float4*>(a.y);
    int64_t lo, hi;
    range_of(a.n, (int) blockIdx.x, (int) gridDim.x, lo, hi);
    for (int64_t i = lo + threadIdx.x; i < hi; i += kThreads) {
        const float4 v = y[i];
        ll_store4(ll_slot(to, 4 * i, a.n), v);
    }
}

int blocks_of(int64_t n) {
    return (int) std::max<int64_t>(1, std::min<int64_t>(kMaxBlocks, (n / 4 + kThreads - 1) / kThreads));
}

}  // namespace

void pair_sum(const PairSum& a, void* stream) {
    pair_sum_kernel<false><<<blocks_of(a.n), kThreads, 0, (cudaStream_t) stream>>>(a);
}

void pair_sum_half(const PairSum& a, void* stream) {
    pair_sum_kernel<true><<<blocks_of(a.n), kThreads, 0, (cudaStream_t) stream>>>(a);
}

void pair_send(const PairSum& a, void* stream) {
    pair_send_kernel<<<blocks_of(a.n), kThreads, 0, (cudaStream_t) stream>>>(a);
}

}  // namespace granite::kernels
