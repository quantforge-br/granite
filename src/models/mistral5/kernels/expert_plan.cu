// src/models/mistral5/kernels/expert_plan.cu - moe_plan (granite/models/mistral5/kernels.hpp).
#include "granite/models/mistral5/kernels.hpp"

#include "granite/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace bk = granite::kernels;
namespace {

constexpr int kPlanStaged = 12288;   // the pairs a plan stages in shared memory; a longer call's are read in place

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

/// The entries of the pairs sid[0..n) whose expert has a blob: pair i takes first[x] plus the pairs before it on the same
/// expert x (dst = i, tok = i / k). NT pairs at a time (NT the block's threads): a warp finds its pairs on one expert with
/// __match_any_sync and adds the counts of the warps before it (wcnt [NT / 32][n_expert], zero on entry and on return);
/// first[] advances past each chunk.
template <int NT>
__device__ __forceinline__ void plan_entries(const int32_t* sid, int n, int k, int n_expert, const unsigned long long* blob,
                                             int32_t* first, int32_t* wcnt, int32_t* __restrict__ dst, int32_t* __restrict__ tok) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    for (int base = 0; base < n; base += NT) {
        const int i = base + tid;
        int x = i < n ? sid[i] : -1;
        if (x >= 0 && !blob[x]) x = -1;
        const unsigned m = __match_any_sync(0xffffffffu, x);
        const int lower = __popc(m & ((1u << lane) - 1u));
        if (x >= 0 && lower == 0) wcnt[w * n_expert + x] = __popc(m);
        __syncthreads();
        if (x >= 0) {
            int p = first[x] + lower;
            for (int v = 0; v < w; ++v) p += wcnt[v * n_expert + x];
            dst[p] = i;
            tok[p] = i / k;
        }
        __syncthreads();
        for (int e = tid; e < n_expert; e += NT) {
            int t = 0;
            for (int v = 0; v < NT / 32; ++v) {
                t += wcnt[v * n_expert + e];
                wcnt[v * n_expert + e] = 0;
            }
            first[e] += t;
        }
        __syncthreads();
    }
}

// One block of NT threads (256, or 512 for more experts), a thread an expert: the (row, slot) pairs counted by expert (the
// experts on the card); every
// warp scans its experts' counts at once and adds the warps' before it, giving each used expert its group and first entry;
// each pair then takes its place in its group after the pairs before it that chose the same expert (plan_entries). The
// blob table (constant) is staged in shared memory before pdl_wait, the choices of up to kPlanStaged pairs after it.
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
    int32_t* wcnt = first + n_expert;                              // [kPlanThreads / 32][n_expert]: plan_entries' counts
    int32_t* sid = wcnt + kPlanThreads / 32 * n_expert;            // [n]: the pairs' experts, if staged
    const bool staged = n <= kPlanStaged;
    __shared__ int wsum[kPlanThreads / 32][2];                     // each warp's entries and groups
    __shared__ int groups;
    const int e = threadIdx.x, w = e >> 5, lane = e & 31;
    if (e < n_expert) {
        blob[e] = blobs[e];
        count[e] = 0;
    }
    for (int j = e; j < kPlanThreads / 32 * n_expert; j += kPlanThreads) wcnt[j] = 0;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int x = ids[i];
        if (staged) sid[i] = x;
        if (blob[x]) atomicAdd(&count[x], 1);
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
    plan_entries<kPlanThreads>(staged ? sid : ids, n, k, n_expert, blob, first, wcnt, dst, tok);
}

}  // namespace

void moe_plan(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* blobs, unsigned long long* ptr,
              int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, void* stream, uint32_t* tally,
              unsigned long long* rec_blobs, int32_t* rec_n) {
    const int n = rows * k;
    if (n <= 0) return;
    if (n_expert > 512) throw std::runtime_error("moe_plan: more than 512 experts");
    const int staged = n <= kPlanStaged ? n : 0;
    const auto smem = [&](int nt, int pairs) {
        return (size_t) n_expert * (2 * sizeof(unsigned long long) + (2 + nt / 32) * sizeof(int32_t)) + (size_t) pairs * sizeof(int32_t);
    };
    if (n_expert <= 256)
        bk::launch_pdl(moe_plan_kernel<256>, dim3(1), dim3(256), smem(256, staged), (cudaStream_t) stream, ids, n,
                       n_expert, blobs, ptr, start, n_groups, dst, tok, k, tally, rec_blobs, rec_n);
    else {
        const bool wide = cudaFuncSetAttribute(moe_plan_kernel<512>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                      (int) smem(512, kPlanStaged)) == cudaSuccess;
        if (!wide) throw std::runtime_error("moe_plan: the 512-expert plan's shared memory");
        bk::launch_pdl(moe_plan_kernel<512>, dim3(1), dim3(512), smem(512, staged), (cudaStream_t) stream, ids, n,
                       n_expert, blobs, ptr, start, n_groups, dst, tok, k, tally, rec_blobs, rec_n);
    }
    check("moe_plan");
}

}  // namespace granite::models::mistral5
