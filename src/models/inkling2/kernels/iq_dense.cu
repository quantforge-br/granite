// src/models/inkling2/kernels/iq_dense.cu - a decode window's dense products over tiles of a GGUF's rows (iq_dense.hpp).
//
// A block takes kTiles tiles of one part, whose type picks the code that reads them, and cuts a tile's columns in three
// between its warps. A step of 32 columns is an exact integer product; its scales take it to fp32, a warp adds its steps
// in column order and the three parts add in order, so an output's bits are the same beside any others.
#include "iq_experts.cuh"

#include "granite/log.hpp"
#include "granite/models/inkling2/iq_dense.hpp"

#include <type_traits>

namespace granite::models::inkling2 {
namespace iqx {
namespace {

constexpr int kTiles = 2, kSplit = 3, kDenseWarps = kTiles * kSplit;
constexpr int kEach = kGroups / kSplit;   // a warp's blocks of 256 columns
static_assert(kGroups % kSplit == 0);

// A step's sums (rows g and g + 8 by tokens 2 t and 2 t + 1), times the rows' and the tokens' scales, into s.
template <int S, class W>
__device__ __forceinline__ void dense_step(const W& w, int lane, uint32_t b0, uint32_t b1, float s0, float s1, float (&s)[4]) {
    uint32_t a[4];
    w.template step<S>(nullptr, a);
    int c[4] = {0, 0, 0, 0};
    mma_s8(c, a, b0, b1);
    if constexpr (W::kHalves == 1) {
        const int l0 = w.scale(2 * S, 0), l1 = w.scale(2 * S, 1);
        c[0] *= l0; c[1] *= l0; c[2] *= l1; c[3] *= l1;
    } else {   // the second 16 columns' scale times the step, and the difference times its first 16 (lanes t = 0, 1)
        const int l0 = w.scale(2 * S + 1, 0), l1 = w.scale(2 * S + 1, 1);
        const int d0 = w.scale(2 * S, 0) - l0, d1 = w.scale(2 * S, 1) - l1;
        const uint32_t keep = lane & 2 ? 0u : 0xffffffffu;
        int e[4] = {0, 0, 0, 0};
        mma_s8(e, a, b0 & keep, b1 & keep);
        c[0] = c[0] * l0 + e[0] * d0; c[1] = c[1] * l0 + e[1] * d0;
        c[2] = c[2] * l1 + e[2] * d1; c[3] = c[3] * l1 + e[3] * d1;
    }
    s[0] = __fmaf_rn((float) c[0], s0, s[0]); s[1] = __fmaf_rn((float) c[1], s1, s[1]);
    s[2] = __fmaf_rn((float) c[2], s0, s[2]); s[3] = __fmaf_rn((float) c[3], s1, s[3]);
}

// Blocks [g0, g0 + kEach) of 256 columns, at `wp`, into the lane's sums f.
template <int TY, int MT, class A>
__device__ __forceinline__ void dense_run(const uint8_t* wp, const A& act, int lane, int g0, int ncols, float (&f)[4]) {
    using W = iq::Iq<TY>;
    constexpr size_t kBytes = (size_t) iq::block_bytes(TY) * 16;
    const int t = lane & 3, tk = lane >> 2, e0 = 2 * t < MT ? 2 * t : 0, e1 = 2 * t < MT ? 2 * t + 1 : 1;
    const bool on = tk < ncols;
    W b;
    for (int g = g0; g < g0 + kEach; ++g) {
        b.load(wp + (size_t) (g - g0) * kBytes, lane);
        b.open(lane);
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f}, m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const auto one = [&](auto step) {
            constexpr int S = decltype(step)::value;
            uint2 x = make_uint2(0, 0);
            if (on) x = reinterpret_cast<const uint2*>(&act.x[tk][4 * g + (S >> 1)][t])[S & 1];
            const int k = 8 * g + S;
            if constexpr (W::kFlush == 1) b.open_part(S);
            dense_step<S>(b, lane, x.x, x.y, act.s[e0][k], act.s[e1][k], s);
            if constexpr (W::kMins) {
                const float m0 = (float) b.min_scale(2 * S, 0), m1 = (float) b.min_scale(2 * S, 1);
                m[0] = __fmaf_rn(m0, act.m[e0][k], m[0]); m[1] = __fmaf_rn(m0, act.m[e1][k], m[1]);
                m[2] = __fmaf_rn(m1, act.m[e0][k], m[2]); m[3] = __fmaf_rn(m1, act.m[e1][k], m[3]);
            }
            if constexpr (W::kFlush == 1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    f[j] = __fmaf_rn(b.d[j >> 1], s[j], f[j]);
                    s[j] = 0.0f;
                }
            }
        };
        one(std::integral_constant<int, 0>{}); one(std::integral_constant<int, 1>{});
        one(std::integral_constant<int, 2>{}); one(std::integral_constant<int, 3>{});
        one(std::integral_constant<int, 4>{}); one(std::integral_constant<int, 5>{});
        one(std::integral_constant<int, 6>{}); one(std::integral_constant<int, 7>{});
        if constexpr (W::kFlush == 8) {
#pragma unroll
            for (int j = 0; j < 4; ++j) f[j] = __fmaf_rn(b.d[j >> 1], s[j], f[j]);
        }
        if constexpr (W::kMins) {
#pragma unroll
            for (int j = 0; j < 4; ++j) f[j] = __fmaf_rn(-b.dm[j >> 1], m[j], f[j]);
        }
    }
}

template <int MT>
__global__ void __launch_bounds__(32 * kDenseWarps) dense_kernel(const DenseCall c, int ncols) {
    __shared__ Acts<MT, kGroups * 4, true> act;
    __shared__ float sum[kTiles][kSplit][32][4];
    int x = blockIdx.x, p = 0;
    for (; p + 1 < c.n; ++p) {
        const int n = (c.part[p].rows + kDenseTile * kTiles - 1) / (kDenseTile * kTiles);
        if (x < n) break;
        x -= n;
    }
    const DensePart& w = c.part[p];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tile = x * kTiles + warp / kSplit, part = warp % kSplit;
    const bool live = tile * kDenseTile < w.rows;
    act.stage(static_cast<const Q81*>(w.x), kWidth / 32, ncols, [](int e) { return e; });
    __syncthreads();
    float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (live) {
        switch (w.type) {
#define GRANITE_CASE(TY)                                                                                             \
    case iq::TY:                                                                                                     \
        dense_run<iq::TY, MT>(w.w + ((size_t) tile * kGroups + part * kEach) * iq::block_bytes(iq::TY) * 16, act,    \
                              lane, part * kEach, ncols, f);                                                         \
        break
            GRANITE_CASE(Q8_0); GRANITE_CASE(Q4_K); GRANITE_CASE(Q5_K); GRANITE_CASE(Q6_K); GRANITE_CASE(IQ4_XS);
#undef GRANITE_CASE
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) sum[warp / kSplit][part][lane][j] = f[j];
    __syncthreads();
    // four rows a lane, sixteen a store: tokens warp, warp + kDenseWarps, .. of both tiles
    for (int i = threadIdx.x >> 2; i < kTiles * ncols; i += 8 * kDenseWarps) {
        const int tl = i / ncols, e = i % ncols, r0 = (x * kTiles + tl) * kDenseTile + 4 * (threadIdx.x & 3);
        float v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = 4 * (threadIdx.x & 3) + r, from = 4 * (row & 7) + (e >> 1), j = 2 * (row >> 3) + (e & 1);
            v[r] = __fadd_rn(__fadd_rn(sum[tl][0][from][j], sum[tl][1][from][j]), sum[tl][2][from][j]);
        }
        float* y = w.y + (size_t) e * w.ld + r0;
        if (r0 + 4 <= w.rows && reinterpret_cast<uintptr_t>(y) % 16 == 0) {
            *reinterpret_cast<float4*>(y) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
            for (int r = 0; r0 + r < w.rows && r < 4; ++r) y[r] = v[r];
        }
    }
}

}  // namespace
}  // namespace iqx

#define GRANITE_INKLING2_DENSE_TYPES(X) X(8) X(12) X(13) X(14) X(23)

bool dense_supported(int ty) noexcept {
#define GRANITE_IS(T) || ty == T
    return false GRANITE_INKLING2_DENSE_TYPES(GRANITE_IS);
#undef GRANITE_IS
}

size_t dense_row_bytes(int ty) noexcept {
    return dense_supported(ty) ? (size_t) iqx::kGroups * (size_t) granite::kernels::iq::tile_unit(ty).bytes : 0;
}

void tile_dense(int ty, uint8_t* w, int64_t rows, void* stream) {
    const int r = (int) ((rows + kDenseTile - 1) / kDenseTile * kDenseTile);
    switch (ty) {
#define GRANITE_CASE(T) case T: iqx::tile_rows<T>(w, 0, 0, r, kWidth, 1, (cudaStream_t) stream); break;
        GRANITE_INKLING2_DENSE_TYPES(GRANITE_CASE)
#undef GRANITE_CASE
    }
}

void dense_rows(const DenseCall& c, int ncols, void* stream) {
    if (ncols <= 0 || c.n <= 0) return;
    unsigned blocks = 0;
    bool ok = ncols <= kDecodeRows && c.n <= kMaxDenseParts;
    for (int i = 0; ok && i < c.n; ++i) {
        ok = dense_supported(c.part[i].type) && c.part[i].rows > 0;
        blocks += (unsigned) ((c.part[i].rows + kDenseTile * iqx::kTiles - 1) / (kDenseTile * iqx::kTiles));
    }
    if (!ok) {
        granite::log::error("granite", "inkling2 dense_rows: %d parts for %d rows", c.n, ncols);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    if (ncols <= 4) iqx::dense_kernel<4><<<blocks, 32 * iqx::kDenseWarps, 0, s>>>(c, ncols);
    else iqx::dense_kernel<8><<<blocks, 32 * iqx::kDenseWarps, 0, s>>>(c, ncols);
    iqx::check("dense_rows");
}

}  // namespace granite::models::inkling2
