// src/models/nemotron_h/kernels/router.cu - a prompt's router logits (granite/models/nemotron_h/kernels.hpp), the bits of
// granite/kernels/router.hpp's for a window.
//
// Those are sums in a fixed order: a chain over every 256th of a row's groups of four values, a tree over 32 chains, then the
// eight trees one after another. A block here has one tree's columns of a range of rows, and every expert: a warp keeps the
// weights of 16 experts in registers, and a row's values are read once for all eight. The trees of 32 sums, two rows of 16
// experts, cross the warp together. A second kernel adds the eight parts.
#include "units.cuh"

namespace granite::models::nemotron_h {
namespace {

constexpr int kChains = 256, kSlices = kRouterParts, kGates = 16, kWarps = kExperts / kGates;
constexpr int kStage = 16;    // rows a block has at a time, while the next ones are on their way
constexpr int kRanges = 10;   // of a chunk's rows: with the slices a block a processor
constexpr int kGroups = kEmbd / 4, kLong = (kGroups - 2 * kChains) / 32;   // the slices with a third group in every chain
static_assert(kSlices * 32 == kChains && kGroups > 2 * kChains && (kGroups - 2 * kChains) % 32 == 0 && kWarps == 8);

__global__ void __launch_bounds__(32 * kWarps, 1) logits_kernel(const float* __restrict__ x, const float* __restrict__ gate, int T, int range,
                                                                float* __restrict__ parts) {
    __shared__ __align__(16) float4 rows[2][kStage][3][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, slice = blockIdx.x;
    const int first = blockIdx.y * range, n = min(range, T - first), groups = slice < kLong ? 3 : 2;
    const auto fetch = [&](int from) {   // rows from .. of the block's into their stage's place
#pragma unroll 1
        for (int i = tid; i < min(kStage, n - from) * groups * 32; i += blockDim.x) {
            const int r = i / (groups * 32), c = i / 32 % groups;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"((uint32_t) __cvta_generic_to_shared(&rows[from / kStage & 1][r][c][i & 31])),
                            "l"(reinterpret_cast<const float4*>(x + (size_t) (first + from + r) * kEmbd) + slice * 32 + c * kChains + (i & 31)) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    fetch(0);
    float4 w[kGates][3];
#pragma unroll
    for (int g = 0; g < kGates; ++g)
#pragma unroll
        for (int c = 0; c < 3; ++c)
            if (c < groups) w[g][c] = reinterpret_cast<const float4*>(gate + (size_t) (warp * kGates + g) * kEmbd)[slice * 32 + c * kChains + lane];
    float* const out = parts + ((size_t) slice * T + first) * kExperts + warp * kGates + (lane & (kGates - 1));
#pragma unroll 1
    for (int from = 0; from < n; from += kStage) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // the stage is there, and nobody reads the one before it any more
        if (from + kStage < n) fetch(from + kStage);
#pragma unroll 1
        for (int r = 0; r < kStage && from + r < n; r += 2) {
            float sum[2 * kGates];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                float* const s = sum + u * kGates;
#pragma unroll
                for (int g = 0; g < kGates; ++g) s[g] = 0.0f;
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    if (c >= groups) break;
                    const float4 v = rows[from / kStage & 1][r + u][c][lane];
#pragma unroll
                    for (int g = 0; g < kGates; ++g) s[g] = __fmaf_rn(w[g][c].x, v.x, s[g]);
#pragma unroll
                    for (int g = 0; g < kGates; ++g) s[g] = __fmaf_rn(w[g][c].y, v.y, s[g]);
#pragma unroll
                    for (int g = 0; g < kGates; ++g) s[g] = __fmaf_rn(w[g][c].z, v.z, s[g]);
#pragma unroll
                    for (int g = 0; g < kGates; ++g) s[g] = __fmaf_rn(w[g][c].w, v.w, s[g]);
                }
            }
            cross<kGates>(sum, lane);
            const int row = from + r + lane / kGates;
            if (row < n) out[(size_t) row * kExperts] = sum[0];
        }
    }
}

__global__ void sum_kernel(const float* __restrict__ parts, int T, float* __restrict__ logits) {
#pragma unroll 1
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < (size_t) T * kExperts / 4; i += (size_t) gridDim.x * blockDim.x) {
        float4 p[kSlices];
#pragma unroll
        for (int s = 0; s < kSlices; ++s) p[s] = reinterpret_cast<const float4*>(parts + (size_t) s * T * kExperts)[i];
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < kSlices; ++s) v = make_float4(__fadd_rn(v.x, p[s].x), __fadd_rn(v.y, p[s].y), __fadd_rn(v.z, p[s].z), __fadd_rn(v.w, p[s].w));
        reinterpret_cast<float4*>(logits)[i] = v;
    }
}

}  // namespace

void router_logits_prompt(const float* x, const float* gate, int T, float* parts, float* logits, void* stream) {
    if (T < 1 || T > kChunk) throw std::runtime_error("nemotron_h router_logits_prompt: rows");
    const int range = ((T + kRanges - 1) / kRanges + kStage - 1) / kStage * kStage;
    logits_kernel<<<dim3(kSlices, (T + range - 1) / range), 32 * kWarps, 0, (cudaStream_t) stream>>>(x, gate, T, range, parts);
    check_launch("router logits of a prompt");
    sum_kernel<<<164, 256, 0, (cudaStream_t) stream>>>(parts, T, logits);
    check_launch("router logits' sum");
}

}  // namespace granite::models::nemotron_h
