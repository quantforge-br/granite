// src/models/qwen4exp/kernels/native_router.cu - the routed experts' top-k selection (native_router.hpp).
//
// Adapted from topk-moe.cu/common.cuh in llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32. The
// translation unit must use --use_fast_math, as the pinned CUDA oracle does.
//
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "granite/models/qwen4exp/kernels/native_router.hpp"
#include "granite/kernels/pdl.hpp"
#include "granite/models/qwen4exp/shape.hpp"
#include "resident_plan.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp::kernels {
namespace {

using granite::kernels::launch_pdl;
using granite::kernels::pdl_launch_dependents;
using granite::kernels::pdl_wait;

constexpr int REG = kExperts / 32;   // a lane's experts: lane + 32 i
constexpr int KT = kTopK;
static_assert(kExperts % 32 == 0 && KT <= 32, "a warp holds a token's experts and picks");

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
// a float's order as an unsigned key: a < b exactly when order_key(a) < order_key(b), for every value but NaN
__device__ __forceinline__ unsigned order_key(float v) {
    const unsigned b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : b | 0x80000000u;
}
__device__ __forceinline__ float order_value(unsigned k) { return __uint_as_float((k & 0x80000000u) ? k & 0x7FFFFFFFu : ~k); }
// one token's selection by one warp (`lane` its lane); returns the expert of rank `lane` (lane < KT)
__device__ __forceinline__ int route_row(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                         float* __restrict__ weights, int lane) {
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = 0;
    for (int rank = 0; rank < KT; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
        // the warp's largest value, and the smallest expert holding it (no -0 here: the values are probabilities)
        const unsigned key = order_key(best), top = __reduce_max_sync(0xffffffffu, key);
        expert = (int) __reduce_min_sync(0xffffffffu, key == top ? (unsigned) expert : 0xffffffffu);
        best = order_value(top);
        // the pick leaves its lane's values through a mask, not an index: the values stay in registers
        const unsigned taken = (expert & 31) == lane ? 1u << (expert >> 5) : 0u;
#pragma unroll
        for (int i = 0; i < REG; ++i) values[i] = (taken >> i) & 1u ? -INFINITY : values[i];
        if ((expert & 31) == lane) {
            ids[rank] = expert;
            // accumulated by the winning expert's lane, not by output rank: several picks of one lane add in
            // selection order
            selected_sum += best;
        }
        if (rank == lane) { selected = best; mine = expert; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < KT) weights[lane] = selected * inverse_selected_sum;
    return mine;
}
// blockIdx.x = the token; the pinned 32 x 8 block geometry, row zero active
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights) {
    pdl_wait();
    if (threadIdx.y != 0) return;
    route_row(logits + (size_t) blockIdx.x * kExperts, ids + (size_t) blockIdx.x * KT, weights + (size_t) blockIdx.x * KT,
              threadIdx.x);
}
// The window's rows routed by the warps of one block (warp w takes rows w, w + 32, ...), then the block plans them
// (resident_plan's kernel, the same plan): one launch where there were two
__launch_bounds__(kResidentPlanMax, 1)
__global__ void route_plan(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok, ResidentPlanArgs p) {
    pdl_wait();
    for (int t = (int) threadIdx.y; t < n_tok; t += (int) blockDim.y)
        route_row(logits + (size_t) t * kExperts, ids + (size_t) t * KT, weights + (size_t) t * KT, threadIdx.x);
    __syncthreads();   // the ids the block wrote, read back by other threads of the block
    resident_plan_block((int) (threadIdx.y * blockDim.x + threadIdx.x), ids, n_tok * KT, KT, p.res, p.n_expert,
                        p.cache_base, p.slot_off, p.blob, p.plan, p.capx, nullptr, 0, p.plan_err);
}
// One token: route_plan's output for n_tok == 1 from one warp. The picks are distinct experts, so every expert has one
// entry and one group: entry j is group j (pointer of its slot, start j), dst j, token 0; the same plan as
// resident_plan_block's, with no block barrier and no shared memory
__launch_bounds__(32, 1)
__global__ void route_plan1(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                            ResidentPlanArgs p) {
    pdl_wait();
    // the dependents are let in here: the experts' blocks wait for this plan in their own pdl_wait
    pdl_launch_dependents();
    const int lane = (int) threadIdx.x;
    int32_t res[REG];   // the residency of the lane's experts, read beside the logits
#pragma unroll
    for (int i = 0; i < REG; ++i) res[i] = lane + 32 * i < p.n_expert ? p.res[lane + 32 * i] : -1;
    const int expert = route_row(logits, ids, weights, lane);
    int32_t slot = -1;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        const int32_t r = __shfl_sync(0xffffffffu, res[i], expert & 31);
        if (lane < KT && (expert >> 5) == i) slot = r;
    }
    if (__ballot_sync(0xffffffffu, lane < KT && slot < 0) != 0u) {   // an expert not in VRAM: the empty plan, and the host is told
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (lane < KT) {
        ptr[lane] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[KT] = KT;
        start2[0] = KT;
        counts[0] = KT;
        counts[1] = KT;
        counts[2] = 0;
    }
}
// Each row picks an expert at most once. A mask of its rows gives both
// the expert's count and each entry's rank, in the original order. Warp
// zero scans two picks per lane to place the groups by first occurrence.
constexpr int kWindow = 8;
static_assert(KT * kWindow == 64 && kWindow <= kGroupMaxEntries);

__device__ __forceinline__ void window_plan(int lane, int row, int expert, int n, ResidentPlanArgs p) {
    __shared__ unsigned rows[kExperts];
    __shared__ int picked[KT * kWindow], base[kExperts];
    const int tid = row * 32 + lane;
    for (int i = tid; i < kExperts; i += blockDim.y * 32) rows[i] = 0;
    const bool active = lane < KT;
    const int slot = active && expert < p.n_expert ? p.res[expert] : -1;
    __syncthreads();
    if (active) {
        picked[row * KT + lane] = expert;
        atomicOr(&rows[expert], 1u << row);
    }
    if (__syncthreads_or(active && slot < 0)) {
        if (tid == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* start = p.plan + 4;
    int32_t* dst = start + p.capx + 1;
    int32_t* tok = dst + p.capx;
    const long long ptr_off = (6 + 3 * p.capx) & ~1ll;
    auto* ptr = reinterpret_cast<unsigned long long*>(p.plan + ptr_off);
    if (row == 0) {
        // Pack the counts of groups and entries in separate bytes.
        int x[2], add[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = lane * 2 + i;
            x[i] = j < n ? picked[j] : 0;
            const unsigned mask = rows[x[i]];
            add[i] = j < n && __ffs(mask) - 1 == j / KT ? 256 + __popc(mask) : 0;
        }
        int sum = add[0] + add[1];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, sum, d);
            if (lane >= d) sum += v;
        }
        if (add[0]) base[x[0]] = sum - add[0] - add[1];
        if (add[1]) base[x[1]] = sum - add[1];
        if (lane == 31) {
            start[sum >> 8] = n;
            p.plan[ptr_off + 4 * p.capx] = n;
            p.plan[0] = sum >> 8; p.plan[1] = n; p.plan[2] = 0;
        }
    }
    __syncthreads();
    if (active) {
        const int rank = __popc(rows[expert] & ((1u << row) - 1));
        const int pos = base[expert], at = (pos & 255) + rank;
        if (rank == 0) {
            start[pos >> 8] = at;
            ptr[pos >> 8] = (unsigned long long) (p.cache_base + (p.slot_off ? p.slot_off[slot] : slot * p.blob));
        }
        dst[at] = row * KT + lane;
        tok[at] = row;
    }
}

__launch_bounds__(32 * kWindow, 1)
__global__ void route_plan_few(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                               int n_tok, ResidentPlanArgs p) {
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x, row = threadIdx.y;
    const int expert = route_row(logits + row * kExperts, ids + row * KT, weights + row * KT, lane);
    window_plan(lane, row, expert, n_tok * KT, p);
}

bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

bool native_router_supported(int64_t n_expert, int64_t k) { return n_expert == kExperts && k == KT; }

void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream,
                         bool norm) {
    if (!native_router_supported(n_expert, k) || !norm)
        throw std::invalid_argument("native router (multi): built for the model's experts and picks, normalised");
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,experts]/[n,k] buffers");
    launch_pdl(route, dim3((unsigned) n_tok), dim3(32, 8), 0, static_cast<cudaStream_t>(stream), logits, ids, weights);
    check("native router (multi)");
}

void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm,
                        const ResidentPlanArgs& plan, void* stream) {
    static_assert(kRoutePlanMax == kResidentPlanMax, "the router's plan is resident_plan's block");
    if (!native_router_supported(n_expert, k) || !norm)
        throw std::invalid_argument("native router (plan): built for the model's experts and picks, normalised");
    if (!stream || n_tok < 1 || n_tok * k > kRoutePlanMax || !valid(logits, (size_t) n_tok * n_expert * 4) ||
        !valid(ids, (size_t) n_tok * k * 4) || !valid(weights, (size_t) n_tok * k * 4) || plan.plan == nullptr ||
        plan.res == nullptr || plan.capx < (long long) n_tok * k)
        throw std::invalid_argument("native router (plan) requires a stream, aligned buffers, a plan and at most 1024 entries");
    const auto s = static_cast<cudaStream_t>(stream);
    if (n_tok == 1) {   // one warp, no block barrier: the same plan
        launch_pdl(route_plan1, dim3(1), dim3(32), 0, s, logits, ids, weights, plan);
    } else if (n_tok <= kWindow) {
        launch_pdl(route_plan_few, dim3(1), dim3(32, (unsigned) n_tok), 0, s, logits, ids, weights, n_tok, plan);
    } else {
        launch_pdl(route_plan, dim3(1), dim3(32, kRoutePlanMax / 32), 0, s, logits, ids, weights, n_tok, plan);
    }
    check("native router (plan)");
}

}  // namespace granite::models::qwen4exp::kernels
