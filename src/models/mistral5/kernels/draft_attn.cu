// src/models/mistral5/kernels/draft_attn.cu - the DFlash 2 drafter's attention over its context (draft_attn in
// include/granite/models/mistral5/kernels.hpp).
//
// The rings are split by cell, not by position, so that a launch is the same wherever the block stands: a block of the first
// kernel takes 64 cells of a key head and 64 of its queries, reads the cells once for all of them, and leaves each query's
// maximum, weight and output there. The second kernel weighs a query's parts, a warp a query, and rounds the row.
#include "granite/models/mistral5/kernels.hpp"

#include "i8_group.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

constexpr int kDim = 128, kCells = 64, kQueries = 64, kThreads = 256;
constexpr int kMergeWarps = 4, kRound = 18, kMostParts = kDraftCells / kCells;   // kRound: the parts a lane has on their way at once

__device__ __forceinline__ unsigned at_smem(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void rows_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at_smem(p)));
}
__device__ __forceinline__ void rows_x2(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(at_smem(p)));
}
__device__ __forceinline__ void columns_x2(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(at_smem(p)));
}
/// c += a b: 16 rows of 16 FP16 values against 8 columns.
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
/// 2^x; of minus infinity 0.
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

struct PartSmem {
    alignas(16) __half q[kQueries][kDim + 8], k[kCells][kDim + 8], v[kCells][kDim + 8], p[kQueries][kCells + 8];   // rows apart by an odd count of 16 bytes
    float most[kQueries][2], sum[kQueries][2];   // of a query's scores and weights over each half of the cells
};

/// Grid (cells / 64, 64 queries of a key head): `stat` [y][x][64] (the scores' maximum, the weights' sum), `part` [y][x][64][128].
__global__ void __launch_bounds__(kThreads) part_kernel(const DraftAttn a, float scale, float2* __restrict__ stat, float* __restrict__ part) {
    extern __shared__ __align__(16) char smem[];
    PartSmem& S = *reinterpret_cast<PartSmem*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int per = a.heads / a.kv_heads, groups = gridDim.y / a.kv_heads, kv = blockIdx.y / groups, q0 = (blockIdx.y % groups) * kQueries;
    const int c0 = blockIdx.x * kCells, tile = 16 * (warp & 3), half = warp >> 2;
    const size_t place = ((size_t) blockIdx.y * gridDim.x + blockIdx.x) * kQueries;
#pragma unroll
    for (int i = 0; i < kCells * kDim / 8 / kThreads; ++i) {
        const int at = tid + i * kThreads, cell = at / (kDim / 8), d = at % (kDim / 8) * 8;
        const size_t from = ((size_t) (c0 + cell) * a.kv_heads + kv) * kDim + d;
        *reinterpret_cast<uint4*>(&S.k[cell][d]) = __ldg(reinterpret_cast<const uint4*>(a.k + from));
        *reinterpret_cast<uint4*>(&S.v[cell][d]) = __ldg(reinterpret_cast<const uint4*>(a.v + from));
    }
#pragma unroll
    for (int i = 0; i < kQueries * kDim / 4 / kThreads; ++i) {
        const int at = tid + i * kThreads, m = q0 + at / (kDim / 4), d = at % (kDim / 4) * 4;
        float x[4] = {};
        if (m < a.rows * per) load4(x, a.q + ((size_t) (m / per) * a.heads + kv * per + m % per) * kDim + d);
        *reinterpret_cast<__half2*>(&S.q[at / (kDim / 4)][d]) = __floats2half2_rn(x[0] * scale, x[1] * scale);
        *reinterpret_cast<__half2*>(&S.q[at / (kDim / 4)][d + 2]) = __floats2half2_rn(x[2] * scale, x[3] * scale);
    }
    const int pos = *a.pos, floor = max(*a.floor, 0), last = pos + a.rows - 1;
    __syncthreads();
    // the scores: a warp 16 queries by 32 of the cells
    float s[4][4] = {};
#pragma unroll
    for (int i = 0; i < kDim; i += 16) {
        uint32_t x[4], y[2];
        rows_x4(x, &S.q[tile + (lane & 15)][i + (lane >> 4) * 8]);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            rows_x2(y, &S.k[32 * half + 8 * n + (lane & 7)][i + (lane >> 3 & 1) * 8]);
            mma_f16(s[n], x, y);
        }
    }
    float most[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int r = 0; r < 2; ++r) {   // query tile + g + 8 r, of the block's row `row`
        const int row = (q0 + tile + g + 8 * r) / per, to = a.causal ? pos + row : last, from = max(floor, pos + row - a.window + 1);
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int back = (last - (c0 + 32 * half + 8 * n + 2 * t + j)) % a.cells;   // the cell's position: the last one that it can hold
                if (back < 0) back += a.cells;
                const int p = last - back;
                if (p < from || p > to) s[n][2 * r + j] = -INFINITY;
                most[r] = fmaxf(most[r], s[n][2 * r + j]);
            }
        most[r] = quad_max(most[r]);
        if (t == 0) S.most[tile + g + 8 * r][half] = most[r];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int m = tile + g + 8 * r;
        most[r] = fmaxf(S.most[m][0], S.most[m][1]);
        const float less = most[r] > -INFINITY ? most[r] : 0.f;
        float sum = 0.f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float p[2] = {ex2(s[n][2 * r] - less), ex2(s[n][2 * r + 1] - less)};
            sum += p[0] + p[1];
            *reinterpret_cast<__half2*>(&S.p[m][32 * half + 8 * n + 2 * t]) = __floats2half2_rn(p[0], p[1]);
        }
        sum = quad_sum(sum);
        if (t == 0) S.sum[m][half] = sum;
    }
    __syncthreads();
    // the outputs: a warp 16 queries by 64 of the values
    float o[8][4] = {};
#pragma unroll
    for (int i = 0; i < kCells; i += 16) {
        uint32_t x[4], y[2];
        rows_x4(x, &S.p[tile + (lane & 15)][i + (lane >> 4) * 8]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            columns_x2(y, &S.v[i + (lane >> 3 & 1) * 8 + (lane & 7)][64 * half + 8 * n]);
            mma_f16(o[n], x, y);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int m = tile + g + 8 * r;
        if (half == 0 && t == 0) stat[place + m] = make_float2(most[r], S.sum[m][0] + S.sum[m][1]);
#pragma unroll
        for (int n = 0; n < 8; ++n)
            *reinterpret_cast<float2*>(part + (place + m) * kDim + 64 * half + 8 * n + 2 * t) = make_float2(o[n][2 * r], o[n][2 * r + 1]);
    }
}

/// Grid (4 queries): a query's rows of the parts by their weights, over their sum.
__global__ void __launch_bounds__(32 * kMergeWarps) merge_kernel(const DraftAttn a, int parts, int groups, const float2* __restrict__ stat,
                                                                 const float* __restrict__ part) {
    __shared__ float weight[kMergeWarps][kMostParts];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, query = blockIdx.x * kMergeWarps + warp;
    const int row = query / a.heads, h = query % a.heads, per = a.heads / a.kv_heads, m = row * per + h % per;
    if (query >= a.rows * a.heads) return;
    const size_t y = (size_t) (h / per * groups + m / kQueries) * parts;
    const auto place = [&](int x) { return (y + x) * kQueries + m % kQueries; };
    float2 own[kMostParts / 32];
    float most = -INFINITY, sum = 0.f, v[4] = {};
#pragma unroll
    for (int i = 0; i < kMostParts / 32; ++i) {
        own[i] = make_float2(-INFINITY, 0.f);
        if (lane + 32 * i < parts) own[i] = stat[place(lane + 32 * i)];
        most = fmaxf(most, own[i].x);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
#pragma unroll
    for (int i = 0; i < kMostParts / 32; ++i) {
        const float w = ex2(own[i].x - most);
        weight[warp][lane + 32 * i] = w;
        sum += w * own[i].y;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __syncwarp();
#pragma unroll 1
    for (int x = 0; x < parts; x += kRound) {
        float e[kRound][4];
#pragma unroll
        for (int i = 0; i < kRound; ++i) {
            e[i][0] = e[i][1] = e[i][2] = e[i][3] = 0.f;
            if (x + i < parts) load4(e[i], part + place(x + i) * kDim + 4 * lane);
        }
#pragma unroll
        for (int i = 0; i < kRound; ++i) {
            const float w = x + i < parts ? weight[warp][x + i] : 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] += w * e[i][k];
        }
    }
    const float over = 1.f / sum;
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= over;
    const size_t group = (size_t) row * a.heads + h;
    if (a.half)
#pragma unroll
        for (int k = 0; k < 4; ++k) a.half[group * kDim + 4 * lane + k] = __bfloat16_as_ushort(__float2bfloat16_rn(v[k]));
    if (a.ints.q) i8_group(v, lane, a.ints.q + group * 32, a.ints.s + group);
}

int groups_of(int rows, int heads, int kv_heads) { return (rows * (heads / kv_heads) + kQueries - 1) / kQueries; }

}  // namespace

size_t draft_attn_scratch_bytes(int rows, int heads, int kv_heads, int cells) {
    return (size_t) (cells / kCells) * kv_heads * groups_of(rows, heads, kv_heads) * kQueries * (sizeof(float2) + kDim * sizeof(float));
}

void draft_attn(const DraftAttn& a, void* scratch, void* stream) {
    if (a.rows <= 0) return;
    if (a.kv_heads < 1 || a.heads % a.kv_heads || a.cells % kCells || a.cells > kDraftCells || a.window < 1 || a.window + a.rows > a.cells)
        throw std::invalid_argument("mistral5 draft_attn: the heads, the cells or the window");
    const cudaStream_t st = (cudaStream_t) stream;
    const int parts = a.cells / kCells, groups = groups_of(a.rows, a.heads, a.kv_heads);
    float2* const stat = static_cast<float2*>(scratch);
    float* const part = reinterpret_cast<float*>(stat + (size_t) parts * a.kv_heads * groups * kQueries);
    cudaFuncSetAttribute(part_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PartSmem));
    // the queries carry the softmax's scale, in powers of two
    part_kernel<<<dim3(parts, a.kv_heads * groups), kThreads, sizeof(PartSmem), st>>>(a, (float) (std::numbers::log2e / std::sqrt((double) kDim)), stat, part);
    merge_kernel<<<(a.rows * a.heads + kMergeWarps - 1) / kMergeWarps, 32 * kMergeWarps, 0, st>>>(a, parts, groups, stat, part);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 draft_attn: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::mistral5
