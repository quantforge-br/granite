// src/kernels/cuda/pair_sum.cu - the sum of two cards' shares (pair_sum.hpp).
#include "granite/kernels/pair_sum.hpp"
#include "granite/kernels/peer_exchange.cuh"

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

// Block b's float4 range of the share out to the other card.
__device__ __forceinline__ void send_range(const PairSum& a, int64_t lo, int64_t hi) {
    const float4* const y = reinterpret_cast<const float4*>(a.y);
    float4* const to = reinterpret_cast<float4*>(a.peer_recv);
    for (int64_t i = lo + threadIdx.x; i < hi; i += kThreads) to[i] = y[i];
}

// Block b: its float4 range of the share out to the other card, then, once the other card's share is in, the sum.
__device__ void pair_sum_stage(const PairSum& a, int b, int blocks) {
    __shared__ uint32_t want;
    int64_t lo, hi;
    range_of(a.n, b, blocks, lo, hi);
    // read before this block arrives: the last block raises the count only once every block has
    if (threadIdx.x == 0) want = *(volatile const uint32_t*) a.sent + 1;
    float4* const y = reinterpret_cast<float4*>(a.y);
    send_range(a, lo, hi);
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

__global__ void __launch_bounds__(kThreads) pair_sum_kernel(PairSum a) { pair_sum_stage(a, (int) blockIdx.x, (int) gridDim.x); }

// The share as LL words flagged with the count plus one; the receiving kernel counts the exchange.
__global__ void __launch_bounds__(kThreads) pair_send_kernel(PairSum a) {
    const uint32_t flag = *(volatile const uint32_t*) a.sent + 1;
    uint2* const to = a.peer_ll[flag & 1];
    const float4* const y = reinterpret_cast<const float4*>(a.y);
    int64_t lo, hi;
    range_of(a.n, (int) blockIdx.x, (int) gridDim.x, lo, hi);
    for (int64_t i = lo + threadIdx.x; i < hi; i += kThreads) {
        const float4 v = y[i];
        ll_store2(to + 4 * i, v.x, v.y, flag);
        ll_store2(to + 4 * i + 2, v.z, v.w, flag);
    }
}

int blocks_of(int64_t n) {
    return (int) std::max<int64_t>(1, std::min<int64_t>(kMaxBlocks, (n / 4 + kThreads - 1) / kThreads));
}

}  // namespace

void pair_sum(const PairSum& a, void* stream) {
    pair_sum_kernel<<<blocks_of(a.n), kThreads, 0, (cudaStream_t) stream>>>(a);
}

void pair_send(const PairSum& a, void* stream) {
    pair_send_kernel<<<blocks_of(a.n), kThreads, 0, (cudaStream_t) stream>>>(a);
}

}  // namespace granite::kernels
