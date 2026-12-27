// src/models/qwen4exp/kernels/draft_attn.cu - the drafter's attention (see the header).
//
// The rings are split by cell, not by position. A block of the first kernel takes kCells cells of a key head and all of the
// head's queries, so the cells are read once, and leaves each query's maximum, weight and output there. The second kernel
// weighs a query's parts, a warp a query, and rounds the row.
#include "granite/models/qwen4exp/kernels/draft_block.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp::kernels {
namespace {

constexpr int kDim = kDraftDim, kPer = kDraftHeads / kDraftKvHeads, kQueries = kDraftRows * kPer;
constexpr int kCells = 64, kParts = kDraftCells / kCells, kThreads = 256;
constexpr int kMergeWarps = 4, kRound = 17;   // kRound: the parts a lane has on their way at once
static_assert(kDraftCells % kCells == 0 && kQueries == 64);

__device__ __forceinline__ unsigned at_smem(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void rows_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at_smem(p)));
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

struct Smem {   // rows apart by an odd count of 16 bytes
    alignas(16) __half q[kQueries][kDim + 8], k[kCells][kDim + 8], v[kCells][kDim + 8], p[kQueries][kCells + 8];
    float most[kQueries][2], sum[kQueries][2];   // of a query's scores and weights over each half of the cells
};
/// A part's queries: the scores' maximum and the weights' sum (0: no cell of the part is in the query's window).
struct Stat {
    float most, sum;
};

/// Grid (parts, key heads): stat [y][x][kQueries], part [y][x][kQueries][kDim]. Query m is row m / kPer's head m % kPer.
__global__ void __launch_bounds__(kThreads) part_kernel(const DraftAttn a, float scale, Stat* __restrict__ stat, float* __restrict__ part) {
    extern __shared__ __align__(16) char smem[];
    Smem& S = *reinterpret_cast<Smem*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int kv = blockIdx.y, c0 = blockIdx.x * kCells, tile = 16 * (warp & 3), half = warp >> 2;
    const size_t place = ((size_t) kv * kParts + blockIdx.x) * kQueries;
    // a cell holds the last position it can: cell c0 + j is at p0 + j, or a ring earlier past the last row
    const int pos = *a.pos, floor = max(*a.floor, pos - kDraftWindow + 1), last = pos + kDraftRows - 1;
    int back = (last - c0) % kDraftCells;
    if (back < 0) back += kDraftCells;
    const int p0 = last - back;
    if (p0 < floor && p0 + kCells - 1 < floor) {   // (a part that wraps holds the last rows)
        if (tid < kQueries) stat[place + tid] = {-INFINITY, 0.f};
        return;
    }
#pragma unroll
    for (int i = 0; i < kCells * kDim / 8 / kThreads; ++i) {
        const int at = tid + i * kThreads, cell = at / (kDim / 8), d = at % (kDim / 8) * 8;
        const size_t from = ((size_t) (c0 + cell) * kDraftKvHeads + kv) * kDim + d;
        *reinterpret_cast<uint4*>(&S.k[cell][d]) = *reinterpret_cast<const uint4*>(a.k + from);
        *reinterpret_cast<uint4*>(&S.v[cell][d]) = *reinterpret_cast<const uint4*>(a.v + from);
    }
#pragma unroll
    for (int i = 0; i < kQueries * kDim / 4 / kThreads; ++i) {
        const int at = tid + i * kThreads, m = at / (kDim / 4), d = at % (kDim / 4) * 4;
        const float4 x = *reinterpret_cast<const float4*>(a.q + ((size_t) (m / kPer) * kDraftHeads + kv * kPer + m % kPer) * kDim + d);
        *reinterpret_cast<__half2*>(&S.q[m][d]) = __floats2half2_rn(x.x * scale, x.y * scale);
        *reinterpret_cast<__half2*>(&S.q[m][d + 2]) = __floats2half2_rn(x.z * scale, x.w * scale);
    }
    __syncthreads();
    // the scores: a warp 16 queries by half of the cells
    constexpr int kScore = kCells / 16;
    float s[kScore][4] = {};
#pragma unroll
    for (int i = 0; i < kDim; i += 16) {
        uint32_t x[4], y[2];
        rows_x4(x, &S.q[tile + (lane & 15)][i + (lane >> 4) * 8]);
#pragma unroll
        for (int n = 0; n < kScore; ++n) {
            rows_x2(y, &S.k[kCells / 2 * half + 8 * n + (lane & 7)][i + (lane >> 3 & 1) * 8]);
            mma_f16(s[n], x, y);
        }
    }
    float most[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int r = 0; r < 2; ++r) {   // query tile + g + 8 r
        const int to = pos + (tile + g + 8 * r) / kPer, from = max(floor, to - kDraftWindow + 1);
#pragma unroll
        for (int n = 0; n < kScore; ++n)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int p = p0 + kCells / 2 * half + 8 * n + 2 * t + j;
                if (p > last) p -= kDraftCells;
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
        for (int n = 0; n < kScore; ++n) {
            const float p[2] = {ex2(s[n][2 * r] - less), ex2(s[n][2 * r + 1] - less)};
            sum += p[0] + p[1];
            *reinterpret_cast<__half2*>(&S.p[m][kCells / 2 * half + 8 * n + 2 * t]) = __floats2half2_rn(p[0], p[1]);
        }
        sum = quad_sum(sum);
        if (t == 0) S.sum[m][half] = sum;
    }
    __syncthreads();
    // the outputs: a warp 16 queries by half of the values
    constexpr int kOut = kDim / 16;
    float o[kOut][4] = {};
#pragma unroll
    for (int i = 0; i < kCells; i += 16) {
        uint32_t x[4], y[2];
        rows_x4(x, &S.p[tile + (lane & 15)][i + (lane >> 4) * 8]);
#pragma unroll
        for (int n = 0; n < kOut; ++n) {
            columns_x2(y, &S.v[i + (lane >> 3 & 1) * 8 + (lane & 7)][kDim / 2 * half + 8 * n]);
            mma_f16(o[n], x, y);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int m = tile + g + 8 * r;
        if (half == 0 && t == 0) stat[place + m] = {most[r], S.sum[m][0] + S.sum[m][1]};
#pragma unroll
        for (int n = 0; n < kOut; ++n)
            *reinterpret_cast<float2*>(part + (place + m) * kDim + kDim / 2 * half + 8 * n + 2 * t) = make_float2(o[n][2 * r], o[n][2 * r + 1]);
    }
}

/// Grid (rows * heads / kMergeWarps): a query's parts by their weights, over their sum.
__global__ void __launch_bounds__(32 * kMergeWarps) merge_kernel(const Stat* __restrict__ stat, const float* __restrict__ part, uint16_t* __restrict__ out) {
    __shared__ float weight[kMergeWarps][64];
    static_assert(kParts <= 64);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, query = blockIdx.x * kMergeWarps + warp;
    const int row = query / kDraftHeads, h = query % kDraftHeads, m = row * kPer + h % kPer;
    const auto place = [&](int x) { return ((size_t) (h / kPer) * kParts + x) * kQueries + m; };
    Stat own[2];
    float most = -INFINITY, sum = 0.f, v[4] = {};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        own[i] = {-INFINITY, 0.f};
        if (lane + 32 * i < kParts) own[i] = stat[place(lane + 32 * i)];
        most = fmaxf(most, own[i].most);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float w = ex2(own[i].most - most);
        weight[warp][lane + 32 * i] = w;
        sum += w * own[i].sum;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __syncwarp();
#pragma unroll 1
    for (int x = 0; x < kParts; x += kRound) {
        float4 e[kRound];
#pragma unroll
        for (int i = 0; i < kRound; ++i) {
            e[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (x + i < kParts && weight[warp][x + i] > 0.f) e[i] = *reinterpret_cast<const float4*>(part + place(x + i) * kDim + 4 * lane);
        }
#pragma unroll
        for (int i = 0; i < kRound; ++i) {
            const float w = x + i < kParts ? weight[warp][x + i] : 0.f;
            v[0] += w * e[i].x;
            v[1] += w * e[i].y;
            v[2] += w * e[i].z;
            v[3] += w * e[i].w;
        }
    }
    const float over = 1.f / sum;
    uint16_t* const to = out + (size_t) query * kDim + 4 * lane;
#pragma unroll
    for (int k = 0; k < 4; ++k) to[k] = __bfloat16_as_ushort(__float2bfloat16_rn(v[k] * over));
}

}  // namespace

std::size_t draft_attn_scratch_bytes() {
    return (std::size_t) kDraftKvHeads * kParts * kQueries * (sizeof(Stat) + kDim * sizeof(float));
}

void draft_attn(const DraftAttn& a, void* scratch, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    Stat* const stat = static_cast<Stat*>(scratch);
    float* const part = reinterpret_cast<float*>(stat + (std::size_t) kDraftKvHeads * kParts * kQueries);
    cudaFuncSetAttribute(part_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem));
    // the queries carry the softmax's scale, in powers of two
    const float scale = (float) (std::numbers::log2e / std::sqrt((double) kDim));
    part_kernel<<<dim3(kParts, kDraftKvHeads), kThreads, sizeof(Smem), st>>>(a, scale, stat, part);
    merge_kernel<<<kDraftRows * kDraftHeads / kMergeWarps, 32 * kMergeWarps, 0, st>>>(stat, part, a.out);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("qwen4exp draft_attn: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::qwen4exp::kernels
