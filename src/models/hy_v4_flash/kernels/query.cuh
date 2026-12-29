// src/models/hy_v4_flash/kernels/query.cuh - a head's query in a window's rows. Device code only.
//
// All of a block's kQueryWarps warps make the queries of up to kPass rows for one head: q_b, then the plain part into the latents' space
// (k_b, int8 under a scale a kKeyGroup columns, the scores' factor of 1/16 in it) and the rest turned by its row's position (BF16).
#pragma once

#include "rope.cuh"
#include "units.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kQueryWarps = 16;

/// The rows' inner queries, normed and rounded.
struct QueryRows {
    int8_t q[kPass][kQueryRank];
    float s[kPass][kQueryRank / kUnit];
};
struct Query {
    int8_t codes[kPass][kLatent];
    float scale[kPass][kKeyGroups];
    uint16_t turned[kPass][kRope];
};

/// run_tiles' entries in shared memory.
template <class R>
struct SharedEntries {
    const R& in;
    int n, lane;
    __device__ __forceinline__ uint2 codes(int column) const {
        const int e = lane >> 2;
        return e < n ? *reinterpret_cast<const uint2*>(in.q[e] + column + 8 * (lane & 3)) : make_uint2(0u, 0u);
    }
    __device__ __forceinline__ void scales(int unit, float (&s)[2]) const {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 2 * (lane & 3) + i;
            s[i] = e < n ? in.s[e][unit] : 0.0f;
        }
    }
    __device__ __forceinline__ void sums(int unit, float (&s)[2]) const {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 2 * (lane & 3) + i;
            s[i] = e < n ? in.sum[e][unit] : 0.0f;
        }
    }
};
using QueryEntries = SharedEntries<QueryRows>;

/// `in` from rows q [n][kQueryRank] and their inverse root mean squares.
__device__ __forceinline__ void round_queries(QueryRows& in, const float* q, const float* inv, const float* norm, int n) {
    constexpr int kUnits = kQueryRank / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll 1
    for (int i = warp; i < n * kUnits; i += kQueryWarps) {
        const int row = i / kUnits, unit = i % kUnits;
        const float v = q[(size_t) row * kQueryRank + 32 * unit + lane] * inv[row] * __ldg(norm + 32 * unit + lane);
        const Scale s(warp_max(fabsf(v)));
        in.q[row][32 * unit + lane] = (int8_t) s.code(v);
        if (lane == 0) in.s[row][unit] = s.s;
    }
}
/// The queries of head `head`, of the rows at positions first, first + 1, .. The memory of `query` may be that of `taken`, and `in`
/// is free for others after the first barrier.
__device__ __forceinline__ void head_queries(Query& out, const QueryRows& in, float (&query)[kPass][kHeadDim], float (&taken)[kPass][kLatent],
                                             const HeadWeights& w, const uint64_t* turns, int head, int first, int n) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    static_assert(kHeadDim == 16 * kQueryWarps && kLatent == 32 * kQueryWarps);
    {   // q_b, a warp a tile of 16 rows
        constexpr int kCols = kQueryRank / kTileCols;
        TileSums f;
        run_tiles<iq::Q8_0>(f, w.q_b.w + ((size_t) head * kQueryWarps + warp) * kCols * kTileBytes<iq::Q8_0>, nullptr, QueryEntries{in, n, lane}, 0, kCols);
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int i = 0; i < 2; ++i) query[2 * c + i][16 * warp + g + 8 * r] = f.v[r][i];
    }
    __syncthreads();
#pragma unroll 1
    for (int e = warp; e < n; e += kQueryWarps) {
        const Angle turn(turns, first + e, lane);
        const float a = query[e][kPlain + 2 * lane], b = query[e][kPlain + 2 * lane + 1];
        out.turned[e][2 * lane] = (uint16_t) bf_bits(turn.first(a, b)), out.turned[e][2 * lane + 1] = (uint16_t) bf_bits(turn.second(a, b));
    }
    {   // k_b, a warp a unit of 32 rows
        constexpr int kUnits = kPlain / 16;
        UnitSums f;
        run_units(f, w.k_b + ((size_t) head * kQueryWarps + warp) * kUnits * kUnitBytes, 0, kUnits, [&](int unit) {
            if (g >= n) return make_uint2(0u, 0u);
            const float4 v = *reinterpret_cast<const float4*>(query[g] + 16 * unit + 4 * c);
            return make_uint2(bf_bits(v.x) | bf_bits(v.y) << 16, bf_bits(v.z) | bf_bits(v.w) << 16);
        });
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int i = 0; i < 2; ++i) taken[2 * c + i][32 * warp + g + 8 * r] = f.v[r][i];
    }
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < n * kKeyGroups; i += kQueryWarps) {
        const int e = i / kKeyGroups, group = i % kKeyGroups;
        const float a = taken[e][group * kKeyGroup + lane], b = taken[e][group * kKeyGroup + 32 + lane];
        const Scale s(warp_max(fmaxf(fabsf(a), fabsf(b))));
        out.codes[e][group * kKeyGroup + lane] = (int8_t) s.code(a), out.codes[e][group * kKeyGroup + 32 + lane] = (int8_t) s.code(b);
        if (lane == 0) out.scale[e][group] = __fmul_rn(s.s, 1.0f / 16);
    }
    __syncthreads();
}

}  // namespace
}  // namespace granite::models::hy_v4_flash
