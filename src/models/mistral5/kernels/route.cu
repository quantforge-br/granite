// src/models/mistral5/kernels/route.cu - what stands between a window's router and its experts, in one launch (route_window in
// include/granite/models/mistral5/kernels.hpp): the rows' choice of experts, their latents as int8, and the experts' plan. The
// kernels that do this for a prompt are router_select, i8_rows and moe_plan, and the bits are theirs.
#include "granite/models/mistral5/kernels.hpp"
#include "i8_group.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

constexpr int kExperts = 512, kWarps = kExperts / 32;
constexpr int kMostPicks = 16;                     // of a row
constexpr int kPairs = kRows * kMostPicks;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float lanes_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ int lanes_sum(int v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
/// How many lanes hold a larger value, or the same one before this lane.
__device__ __forceinline__ int lane_rank(float v) {
    const int lane = threadIdx.x & 31;
    int rank = 0;
#pragma unroll
    for (int o = 1; o < 32; ++o) {
        const float u = __shfl_sync(0xffffffffu, v, lane + o);   // of the lane modulo 32
        rank += (u > v) | ((u == v) & (lane + o >= 32));
    }
    return rank;
}

/// The row's k experts of the largest biased scores, best first, the lower expert of two equal ones, and their weights: a thread
/// an expert. A warp ranks its own experts, the k-th largest of the warps' best bounds the scores that can be chosen from below,
/// and those that reach it are ranked among themselves.
__device__ __forceinline__ void pick(const RouteArgs& a, int row, float logit, float bias) {
    __shared__ float s_best[kWarps], s_score[kExperts], s_picked[kMostPicks];
    __shared__ int s_count[kWarps], s_expert[kExperts];
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    const float s = 1.f / (1.f + expf(-logit));
    const float b = fmaxf(s + bias, -FLT_MAX);   // a NaN ranks last: k experts are picked whatever the logits
    const int own = lane_rank(b);
    if (own == 0) s_best[warp] = b;
    __syncthreads();
    const float best = lane < kWarps ? s_best[lane] : -INFINITY;
    const float least = lanes_max(lane_rank(best) == a.k - 1 ? best : -INFINITY);
    const bool among = b >= least;
    const int count = __popc(__ballot_sync(0xffffffffu, among));
    if (lane == 0) s_count[warp] = count;
    __syncthreads();
    const int there = lane < kWarps ? s_count[lane] : 0;
    const int all = lanes_sum(there), before = lanes_sum(lane < warp ? there : 0);
    if (among) s_score[before + own] = b, s_expert[before + own] = e;   // a warp's candidates are its best ones
    __syncthreads();
    if (among) {
        int rank = 0;
        for (int j = 0; j < all; ++j) rank += (s_score[j] > b) | ((s_score[j] == b) & (s_expert[j] < e));
        if (rank < a.k) {
            s_picked[rank] = s;
            a.ids[row * a.k + rank] = e;
        }
    }
    __syncthreads();
    if (e < a.k) {
        float sum = 0.f;
        for (int r = 0; r < a.k; ++r) sum += s_picked[r];
        const float denom = sum + 1e-20f;
        a.weights[row * a.k + e] = s_picked[e] / denom * a.scale;
    }
}

/// The groups of every row's pairs, by expert: a thread a pair, which counts those before it.
__device__ __forceinline__ void plan(const RouteArgs& a, int rows) {
    __shared__ int s_of[kPairs];     // a pair's expert, -1 for one that is not on the card
    __shared__ bool s_first[kPairs];   // the first pair of its expert
    const int p = threadIdx.x, n = rows * a.k;
    int e = -1;
    unsigned long long blob = 0;
    if (p < n) {
        asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(e) : "l"(a.ids + p) : "memory");   // from L2: other blocks wrote it
        blob = a.blobs[e];
        if (!blob) e = -1;
        s_of[p] = e;
    }
    __syncthreads();
    int at = 0;
    bool first = e >= 0;
    if (p < n) {
        for (int q = 0; q < n; ++q) {
            const int o = s_of[q];
            at += (o >= 0) & ((o < e) | ((o == e) & (q < p)));
            first = first & !((o == e) & (q < p));
        }
        s_first[p] = first;
    }
    __syncthreads();
    if (p >= n) return;
    int group = 0, groups = 0, pairs = 0;
    for (int q = 0; q < n; ++q) {
        const int o = s_of[q], one = s_first[q];
        group += one & (o < e);
        groups += one;
        pairs += o >= 0;
    }
    if (e >= 0) a.dst[at] = p, a.tok[at] = p / a.k;
    if (first) a.ptr[group] = blob, a.start[group] = at;
    if (p == 0) {
        a.start[groups] = a.start[groups + 1] = pairs;
        *a.n_groups = groups;
    }
}

// A block a row; the one that is done last plans.
__global__ void __launch_bounds__(kExperts) route_kernel(const RouteArgs a, int rows) {
    __shared__ bool s_last;
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, group = tid >> 5;
    const float logit = a.logits[row * kExperts + tid], bias = a.bias[tid];
    if (group < a.width / 128) {
        float v[4];
        load4(v, a.latent + row * a.width + 4 * tid);
        i8_group(v, lane, a.x.q + (row * (a.width / 128) + group) * 32, a.x.s + row * (a.width / 128) + group);
    }
    pick(a, row, logit, bias);
    __syncthreads();   // the row's experts are written before it counts as done
    if (tid == 0) {
        uint32_t before;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(a.done) : "memory");
        s_last = before + 1 == (uint32_t) rows;
        if (s_last) *a.done = 0u;
    }
    __syncthreads();
    if (s_last) plan(a, rows);
}

}  // namespace

void route_window(const RouteArgs& a, int rows, void* stream) {
    if (rows < 1 || rows > kRows || a.k < 1 || a.k > kMostPicks || a.width < 128 || a.width % 128 || a.width > 4 * kExperts)
        throw std::invalid_argument("mistral5 route_window: the rows' shape");
    route_kernel<<<rows, kExperts, 0, (cudaStream_t) stream>>>(a, rows);
    check("route_window");
}

}  // namespace granite::models::mistral5
