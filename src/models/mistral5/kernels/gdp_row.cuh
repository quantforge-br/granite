#pragma once
// src/models/mistral5/kernels/gdp_row.cuh - a DeltaProduct row's arithmetic: the same bits from a prompt chunk's kernels
// (ops.cu) and a window's (gdp_window.cu).
#include "granite/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

namespace granite::models::mistral5 {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float gdp_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float gdp_decay(float x, float a_log, float dt_bias) {
    return expf(-expf(a_log) * softplusf(x + dt_bias));
}
__device__ __forceinline__ float gdp_beta(float x) { return 1.0f / (1.0f + expf(-x)); }
/// What scales a q or k vector to norm 1, from its sum of squares.
__device__ __forceinline__ float gdp_unit(float ss) { return 1.0f / sqrtf(ss + 1e-6f); }

/// The scan's threads: eight to a value row of the state, sixteen of its values each, so that a sum over a row crosses few
/// lanes: every eighth group of four, so that a warp's loads cover all of shared memory's banks once and its four value rows
/// share them. A block of threads holds eight value rows of a head.
constexpr int kScanRows = 8, kScanPart = 16, kScanThreads = kScanRows * kGdpK / kScanPart;
static_assert(kScanThreads == 64);
__device__ __forceinline__ constexpr int gdp_at(int part, int i) { return 8 * i + 4 * part; }   // of a part's values from i, a multiple of 4

/// A row's inputs to the scan of a block's V value rows: q, then each step's k, and their inner products, each step's v by value
/// row, the steps' betas, the decay.
template <int N, int V = kScanRows>
struct GdpRec {
    static constexpr int kPairs = N * (N + 1) / 2;
    alignas(16) float qk[1 + N][kGdpK];
    float4 v[V];
    float4 beta;
    alignas(16) float pair[(kPairs + 3) & ~3];   // of vectors a < b, q the first: at gdp_pair(a, b)
    float4 decay;                                // x
};
__device__ __forceinline__ constexpr int gdp_pair(int a, int b) { return b * (b - 1) / 2 + a; }

/// A row's vectors as thread `part` of a value row's eight takes them.
template <int N, int V>
__device__ __forceinline__ void gdp_parts(const GdpRec<N, V>& rec, int part, float (&x)[1 + N][kScanPart]) {
#pragma unroll
    for (int j = 0; j <= N; ++j)
#pragma unroll
        for (int i = 0; i < kScanPart; i += 4) {
            const float4 u = *reinterpret_cast<const float4*>(rec.qk[j] + gdp_at(part, i));
            x[j][i] = u.x, x[j][i + 1] = u.y, x[j][i + 2] = u.z, x[j][i + 3] = u.w;
        }
}
__device__ __forceinline__ float gdp_part_dot(const float (&a)[kScanPart], const float (&b)[kScanPart]) {
    float p[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) p[m] = __fmaf_rn(a[m + 12], b[m + 12], __fmaf_rn(a[m + 8], b[m + 8], __fmaf_rn(a[m + 4], b[m + 4], __fmul_rn(a[m], b[m]))));
    return (p[0] + p[1]) + (p[2] + p[3]);
}
/// M sums over a value row's eight threads at once, for the wait of one.
template <int M>
__device__ __forceinline__ void gdp_part_sums(float (&v)[M]) {
#pragma unroll
    for (int o = 4; o; o >>= 1)
#pragma unroll
        for (int m = 0; m < M; ++m) v[m] += __shfl_xor_sync(0xffffffffu, v[m], o);
}
/// A row's inner products, by eight threads: every lane of a warp calls it, those with `keep` write.
template <int N, int V>
__device__ __forceinline__ void gdp_pairs(GdpRec<N, V>& rec, int part, bool keep = true) {
    float x[1 + N][kScanPart], p[GdpRec<N>::kPairs];
    gdp_parts(rec, part, x);
#pragma unroll
    for (int b = 1; b <= N; ++b)
#pragma unroll
        for (int a = 0; a < b; ++a) p[gdp_pair(a, b)] = gdp_part_dot(x[a], x[b]);
    gdp_part_sums(p);
#pragma unroll
    for (int i = 0; i < GdpRec<N>::kPairs; ++i)
        if (keep && i % 8 == part) rec.pair[i] = p[i];
}

/// The row over value row v of the state, of which the thread holds s; its output. The steps are taken together: the decayed
/// state's products with q and every k first, then each step's change to the ones after it by the k's own products.
template <int N, int V>
__device__ __forceinline__ float gdp_step(const GdpRec<N, V>& rec, int part, int v, float (&s)[kScanPart]) {
    const float4 v4 = rec.v[v], b4 = rec.beta;
    const float decay = rec.decay.x, vj[4] = {v4.x, v4.y, v4.z, v4.w}, beta[4] = {b4.x, b4.y, b4.z, b4.w};
    float x[1 + N][kScanPart], t[1 + N], d[N], pair[(GdpRec<N>::kPairs + 3) & ~3];
#pragma unroll
    for (int i = 0; i < (GdpRec<N>::kPairs + 3) / 4; ++i) *reinterpret_cast<float4*>(pair + 4 * i) = reinterpret_cast<const float4*>(rec.pair)[i];
    gdp_parts(rec, part, x);
#pragma unroll
    for (int i = 0; i < kScanPart; ++i) s[i] *= decay;
#pragma unroll
    for (int j = 0; j <= N; ++j) t[j] = gdp_part_dot(s, x[j]);
    gdp_part_sums(t);
    float o = t[0];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        float sk = t[1 + j];
#pragma unroll
        for (int i = 0; i < j; ++i) sk = __fmaf_rn(d[i], pair[gdp_pair(1 + i, 1 + j)], sk);
        d[j] = beta[j] * (vj[j] - sk);
        o = __fmaf_rn(d[j], pair[gdp_pair(0, 1 + j)], o);
#pragma unroll
        for (int i = 0; i < kScanPart; ++i) s[i] = __fmaf_rn(d[j], x[1 + j][i], s[i]);
    }
    return o * (1.0f / sqrtf((float) kGdpK));
}

}  // namespace granite::models::mistral5
