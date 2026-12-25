// src/models/mistral5/kernels/expert_plan.cu - moe_plan (granite/models/mistral5/kernels.hpp).
#include "granite/models/mistral5/kernels.hpp"

#include "granite/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace bk = granite::kernels;
namespace {

constexpr int kPlanPairs = 40960;   // a call's at most: they are staged in shared memory
constexpr uint16_t kAway = 0xFFFF;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// One block of kPlanThreads threads (256, or 512 for more experts), a thread an expert: the (row, slot) pairs counted by expert
// (the experts on the card); every warp scans its experts' counts at once and adds the warps' before it, giving each used
// expert its group and first entry; each pair then takes the next place of its group. The blob table (constant) is staged in
// shared memory before pdl_wait, the choices after it.
template <int kPlanThreads>
__global__ void __launch_bounds__(kPlanThreads) moe_plan_kernel(const int32_t* __restrict__ ids, int n, int n_expert,
                                                                 const unsigned long long* __restrict__ blobs, unsigned long long* __restrict__ ptr,
                                                                 int32_t* __restrict__ start, int32_t* __restrict__ n_groups,
                                                                 int32_t* __restrict__ dst, int32_t* __restrict__ tok, int k,
                                                                 uint32_t* __restrict__ tally, unsigned long long* __restrict__ rec_blobs,
                                                                 int32_t* __restrict__ rec_n) {
    extern __shared__ unsigned long long smb[];
    unsigned long long* blob = smb;                                // [n_expert]
    unsigned long long* gblob = smb + n_expert;                    // [n_expert]: group g's blob
    int32_t* count = reinterpret_cast<int32_t*>(smb + 2 * n_expert);   // [n_expert]
    int32_t* first = count + n_expert;                             // [n_expert]: the expert's first entry
    uint16_t* sid = reinterpret_cast<uint16_t*>(first + n_expert); // [n]: the pairs' experts, kAway one that is not on the card
    __shared__ int wsum[kPlanThreads / 32][2];                     // each warp's entries and groups
    __shared__ int groups;
    const int e = threadIdx.x, w = e >> 5, lane = e & 31;
    if (e < n_expert) {
        blob[e] = blobs[e];
        count[e] = 0;
    }
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __syncthreads();
    constexpr int kAhead = 4;   // loads on their way at once
    for (int i0 = e; i0 < n; i0 += kAhead * kPlanThreads) {
        int x[kAhead];
#pragma unroll
        for (int j = 0; j < kAhead; ++j) x[j] = i0 + j * kPlanThreads < n ? ids[i0 + j * kPlanThreads] : -1;
#pragma unroll
        for (int j = 0; j < kAhead; ++j) {
            if (x[j] < 0) continue;
            const bool here = blob[x[j]] != 0;
            sid[i0 + j * kPlanThreads] = here ? (uint16_t) x[j] : kAway;
            if (here) atomicAdd(&count[x[j]], 1);
        }
    }
    __syncthreads();
    const int c = e < n_expert ? count[e] : 0;
    int s = c, used = c > 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, s, o), u = __shfl_up_sync(0xffffffffu, used, o);
        if (lane >= o) {
            s += t;
            used += u;
        }
    }
    if (lane == 31) {
        wsum[w][0] = s;
        wsum[w][1] = used;
    }
    __syncthreads();
    int at = 0, g = 0;
    for (int j = 0; j < w; ++j) {
        at += wsum[j][0];
        g += wsum[j][1];
    }
    if (e < n_expert) first[e] = at + s - c;
    if (c > 0) {
        gblob[g + used - 1] = blob[e];
        ptr[g + used - 1] = blob[e];
        start[g + used - 1] = at + s - c;
    }
    if (e == kPlanThreads - 1) {   // the totals
        start[g + used] = at + s;
        start[g + used + 1] = at + s;
        *n_groups = g + used;
        groups = g + used;
    }
    __syncthreads();
    if (rec_blobs && e < kPlanAhead) {   // the window's first groups, for the next window's read-ahead
        const int ng = groups;
        rec_blobs[e] = e < ng ? gblob[e] : 0ull;
        if (e == 0) *rec_n = ng < kPlanAhead ? ng : kPlanAhead;
    }
    if (tally && c)   // a reduction (its result unused), so no thread waits on the load a plain add would make
        atomicAdd(&tally[e], (uint32_t) c);
    for (int i = e; i < n; i += kPlanThreads)
        if (sid[i] != kAway) {
            const int at = atomicAdd(&first[sid[i]], 1);
            dst[at] = i, tok[at] = i / k;
        }
}

}  // namespace

void moe_plan(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* blobs, unsigned long long* ptr,
              int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, void* stream, uint32_t* tally,
              unsigned long long* rec_blobs, int32_t* rec_n) {
    const int n = rows * k;
    if (n <= 0) return;
    if (n_expert > 512 || n > kPlanPairs) throw std::runtime_error("moe_plan: more than 512 experts or too many pairs");
    const auto smem = [&](int pairs) {
        return (size_t) n_expert * 2 * (sizeof(unsigned long long) + sizeof(int32_t)) + (size_t) pairs * sizeof(uint16_t);
    };
    const auto launch = [&](auto kernel, int threads) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem(kPlanPairs)) != cudaSuccess)
            throw std::runtime_error("moe_plan: the plan's shared memory");
        bk::launch_pdl(kernel, dim3(1), dim3((unsigned) threads), smem(n), (cudaStream_t) stream, ids, n, n_expert, blobs, ptr, start, n_groups, dst,
                       tok, k, tally, rec_blobs, rec_n);
    };
    if (n_expert <= 256) launch(moe_plan_kernel<256>, 256);
    else launch(moe_plan_kernel<512>, 512);
    check("moe_plan");
}

}  // namespace granite::models::mistral5
