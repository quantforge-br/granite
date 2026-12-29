// src/models/hy_v4_flash/kernels/units.cuh - what a warp's lanes read of a matrix and add of it. Device code only.
//
// Two forms. A tile: 16 rows by 256 columns of GGUF's blocks (granite/kernels/iq_tile.cuh, nibbles.cuh), eight int8 steps `mma m16n8k32`; lane
// 4 g + t has rows g and g + 8. A unit: 32 rows by 16 columns of BF16 (tools/convert/units32.py), two steps `mma m16n8k16`;
// lane 4 g + t has rows g, g + 8, g + 16, g + 24. The second operand has eight entries, a row of a window each: the lane holds
// entry g's columns, and the sums it gets are those of entries 2 t and 2 t + 1.
//
// An integer product adds onto 1.5 2^23 instead of zero. Its sum c, below 2^22 in size, then has the bits of the float
// 1.5 2^23 + c, and a subtraction makes c of it: no conversion.
#pragma once

#include "granite/models/hy_v4_flash/kernels.hpp"

#include "nibbles.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <type_traits>

namespace granite::models::hy_v4_flash {
namespace {

namespace iq = granite::kernels::iq;

inline void check_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("hy_v4_flash ") + what + ": " + cudaGetErrorString(e));
}
inline void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("hy_v4_flash ") + what);
}

constexpr int kBiasBits = 0x4b400000;      // 1.5 2^23
constexpr float kBias = 12582912.0f;
template <int TY>
constexpr size_t kTileBytes = tile_bytes(TY);
template <int COLS>
constexpr size_t kUnitRow = unit_row(COLS);   // of units, each with its rows 16 .. 31 in its second half

__device__ __forceinline__ float bf(uint32_t bits) { return __uint_as_float(bits << 16); }
/// The nearest BF16 value's bits, ties to even.
__device__ __forceinline__ uint32_t bf_bits(float x) {
    const uint32_t v = __float_as_uint(x);
    return (v + 0x7fffu + ((v >> 16) & 1u)) >> 16;
}
/// 1 / x, the nearest, of an x from 2^-126 to below 2^126: __frcp_rn without its question whether x is another, a branch that keeps what a
/// lane does for one value apart from what it does for the next.
__device__ __forceinline__ float inverse(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return __fmaf_rn(r, -__fmaf_rn(x, r, -1.0f), r);
}
/// Below -87 it is what it is there, 1.6e-38.
__device__ __forceinline__ float sigmoid(float x) { return inverse(1.0f + expf(-fmaxf(x, -87.0f))); }
__device__ __forceinline__ float silu(float x) { return __fmul_rn(x, sigmoid(x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/// c = bias + a b: c[0], c[1] row g by entries 2 t and 2 t + 1, c[2], c[3] row g + 8.
__device__ __forceinline__ void mma8(int (&c)[4], const uint32_t* a, uint2 b) {
    constexpr int z = kBiasBits;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(z));
}
/// c += a b, on top of mma8's.
__device__ __forceinline__ void mma8_more(int (&c)[4], const uint32_t* a, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ float whole(int c) { return __fsub_rn(__int_as_float(c), kBias); }   // exact

/// c += a b, 16 rows by 16 columns.
__device__ __forceinline__ void mma_bf16(float (&c)[2][2], const uint4& a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[1][0]), "+f"(c[1][1]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ void mma_f16(float (&c)[2][2], const uint4& a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[1][0]), "+f"(c[1][1]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

/// The scale of values of at most `amax` as int8 codes, and its inverse.
struct Scale {
    float s, inv;
    __device__ __forceinline__ explicit Scale(float amax) {
        s = __int_as_float(__float_as_int(__fmul_rn(amax, 1.0f / 127.0f)) + 3 & ~3);   // amax / 127, or a rounding over it
        inv = amax < 1e-30f ? 0.0f : inverse(s);
        if (amax < 1e-30f) s = 0.0f;
    }
    /// The nearest, ties to even: the last bits of 1.5 2^23 + x / s, which is 127 in size at the most. An addition, not a conversion.
    static __device__ __forceinline__ int code(float x, float inv) { return __float_as_int(__fadd_rn(__fmul_rn(x, inv), kBias)) - kBiasBits; }
    __device__ __forceinline__ int code(float x) const { return code(x, inv); }
};
/// A warp's 32 values as int8 under one scale, a lane a value: group `at` of a rounded row.
__device__ __forceinline__ void put_unit(float x, const Act8& out, size_t at) {
    const Scale s(warp_max(fabsf(x)));
    const int q = s.code(x), lane = threadIdx.x & 31;
    out.q[at * kUnit + lane] = (int8_t) q;
    if (out.sum) {
        const int all = __reduce_add_sync(0xffffffffu, q);
        if (lane == 0) out.sum[at] = __fmul_rn(s.s, (float) all);
    }
    if (lane == 0) out.s[at] = s.s;
}

// ---- products -------------------------------------------------------------------------------------------------------------

/// A lane's fp32 sums of a tile's rows: v[r][i] of row g + 8 r and entry 2 t + i.
struct TileSums {
    float v[2][2] = {};
    template <int S, class W>
    __device__ __forceinline__ void add(const W& w, const uint32_t* grid, int lane, uint2 b, const float* s, const float* sum) {
        uint32_t a[4];
        int c[4];
        w.template step<S>(grid, a);
        mma8(c, a, b);
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = whole(c[i]);
        if constexpr (W::kHalves == 2) {
            // the step's second scale times all of it, and what the first has over that times its first 16 columns, lanes 4 g, 4 g + 1
            const uint32_t keep = lane & 2 ? 0u : 0xffffffffu;
            mma8(c, a, make_uint2(b.x & keep, b.y & keep));
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int l = w.scale(2 * S + 1, r), more = w.scale(2 * S, r) - l;
#pragma unroll
                for (int i = 0; i < 2; ++i) x[2 * r + i] = __fmaf_rn(whole(c[2 * r + i]), (float) more, __fmul_rn(x[2 * r + i], (float) l));
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float k = w.d[r];
            if constexpr (W::kHalves == 1 && !std::is_same_v<W, iq::Iq<iq::Q8_0>>) k = __fmul_rn(k, (float) w.scale(2 * S, r));
#pragma unroll
            for (int i = 0; i < 2; ++i) v[r][i] = __fmaf_rn(x[2 * r + i], __fmul_rn(k, s[i]), v[r][i]);
            if constexpr (W::kMins) {
                const float m = -__fmul_rn(w.dm[r], (float) w.min_scale(2 * S, r));
#pragma unroll
                for (int i = 0; i < 2; ++i) v[r][i] = __fmaf_rn(m, sum[i], v[r][i]);
            }
        }
    }
};

// Copies into shared memory that a thread does not wait for before copies_wait().
__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copy4(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copies_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

/// Where a warp finds the rounded rows of its eight entries: entry e is row `row[e]` of `x`, below 0: none.
template <class Row>
struct Entries {
    const Act8& x;
    int cols, lane;
    Row row;
    __device__ __forceinline__ uint2 codes(int column) const {   // of the lane's own entry, columns 8 t .. 8 t + 7 of the 32 from `column` on
        const int r = row(lane >> 2);
        return r < 0 ? make_uint2(0u, 0u) : __ldg(reinterpret_cast<const uint2*>(x.q + (size_t) r * cols + column + 8 * (lane & 3)));
    }
    __device__ __forceinline__ void scales(int unit, float (&s)[2]) const { read(x.s, unit, s); }   // of the entries its sums are of
    __device__ __forceinline__ void sums(int unit, float (&s)[2]) const { read(x.sum, unit, s); }
    __device__ __forceinline__ void read(const float* from, int unit, float (&s)[2]) const {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = row(2 * (lane & 3) + i);
            s[i] = r < 0 ? 0.0f : __ldg(from + (size_t) r * (cols / kUnit) + unit);
        }
    }
};
template <class Row>
__device__ __forceinline__ Entries<Row> entries(const Act8& x, int cols, int lane, const Row& row) { return {x, cols, lane, row}; }

/// Adds the products of tiles first .. first + n - 1 of a row of tiles at `w` with the entries.
/// kAhead: a lane has the next tile on its way while it is at one; of Q8_0 that is 40 more words.
template <int TY, bool kAhead = TY != iq::Q8_0, class E>
__device__ __forceinline__ void run_tiles(TileSums& f, const uint8_t* w, const uint32_t* grid, const E& x, int first, int n) {
    using W = iq::Iq<TY>;
    constexpr size_t kBytes = kTileBytes<TY>;
    const int lane = threadIdx.x & 31;
    W b, next;
    w += first * kBytes;
    if (kAhead) next.load(w, lane);
#pragma unroll 1
    for (int k = 0; k < n; ++k, w += kBytes) {
        if (kAhead) {
            b = next;
            if (k + 1 < n) next.load(w + kBytes, lane);
        } else {
            b.load(w, lane);
        }
        b.open(lane);
        const int column = (first + k) * kTileCols, unit = column / kUnit;
        const auto one = [&](auto step) {
            constexpr int S = decltype(step)::value;
            if constexpr (W::kFlush < 8)
                if constexpr (S % W::kFlush == 0) b.open_part(S / W::kFlush);
            float s[2], sum[2] = {};
            x.scales(unit + S, s);
            if constexpr (W::kMins) x.sums(unit + S, sum);
            f.add<S>(b, grid, lane, x.codes(column + S * kUnit), s, sum);
        };
        one(std::integral_constant<int, 0>{}); one(std::integral_constant<int, 1>{}); one(std::integral_constant<int, 2>{});
        one(std::integral_constant<int, 3>{}); one(std::integral_constant<int, 4>{}); one(std::integral_constant<int, 5>{});
        one(std::integral_constant<int, 6>{}); one(std::integral_constant<int, 7>{});
    }
}
/// run_tiles of Q8_0 in two halves: a warp asks for its first tile, does what does not need it, and then has it.
struct TilesAsked {
    static constexpr size_t kBytes = kTileBytes<iq::Q8_0>;
    const uint8_t* w;
    int first, n;
    iq::Iq<iq::Q8_0> b;
    __device__ __forceinline__ TilesAsked(const uint8_t* row, int first, int n) : w(row + first * kBytes), first(first), n(n) { b.load(w, threadIdx.x & 31); }
    template <class E>
    __device__ __forceinline__ void run(TileSums& f, const E& x) {
        const int lane = threadIdx.x & 31;
#pragma unroll 1
        for (int k = 0; k < n; ++k, w += kBytes) {
            if (k > 0) b.load(w, lane);
            b.open(lane);
            const int column = (first + k) * kTileCols, unit = column / kUnit;
            const auto one = [&](auto step) {
                constexpr int S = decltype(step)::value;
                if constexpr (iq::Iq<iq::Q8_0>::kFlush < 8)
                    if constexpr (S % iq::Iq<iq::Q8_0>::kFlush == 0) b.open_part(S / iq::Iq<iq::Q8_0>::kFlush);
                float s[2];
                const float sum[2] = {};
                x.scales(unit + S, s);
                f.add<S>(b, nullptr, lane, x.codes(column + S * kUnit), s, sum);
            };
            one(std::integral_constant<int, 0>{}); one(std::integral_constant<int, 1>{}); one(std::integral_constant<int, 2>{});
            one(std::integral_constant<int, 3>{}); one(std::integral_constant<int, 4>{}); one(std::integral_constant<int, 5>{});
            one(std::integral_constant<int, 6>{}); one(std::integral_constant<int, 7>{});
        }
    }
};
/// The type's table into shared memory, by all of the block's threads.
template <int TY>
__device__ __forceinline__ void stage_grid(uint32_t* grid) {
    using G = iq::Grid<TY>;
    if constexpr (G::kWords > 0) {
#pragma unroll 1
        for (int i = threadIdx.x; i < G::kWords; i += blockDim.x) grid[i] = G::at(i);
        __syncthreads();
    }
}

/// A lane's fp32 sums of a BF16 unit's rows: v[r][i] of row g + 8 r and entry 2 t + i.
struct UnitSums {
    float v[4][2] = {};
};
constexpr int kAhead = 4;   // units on their way to a lane
/// Adds the products of units first .. first + n - 1 of a row of units at `w`. x(k): the lane's four values of unit k's columns, those
/// of its own entry, columns 4 t .. 4 t + 3.
template <class X>
__device__ __forceinline__ void run_units(UnitSums& f, const uint8_t* w, int first, int n, const X& x) {
    const int lane = threadIdx.x & 31;
    const uint8_t* const at = w + (size_t) first * kUnitBytes + 16 * lane;
    uint4 a[kAhead][2];
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
        if (i < n) a[i][0] = iq::ld4(at + kUnitBytes * i), a[i][1] = iq::ld4(at + kUnitBytes * i + 512);
#pragma unroll 1
    for (int i = 0; i < n; i += kAhead)
#pragma unroll
        for (int j = 0; j < kAhead; ++j) {
            if (i + j >= n) break;
            const uint2 b = x(first + i + j);
            mma_bf16(*reinterpret_cast<float(*)[2][2]>(f.v), a[j][0], b);
            mma_bf16(*reinterpret_cast<float(*)[2][2]>(f.v + 2), a[j][1], b);
            if (i + j + kAhead < n) {
                const uint8_t* const next = at + (size_t) kUnitBytes * (i + j + kAhead);
                a[j][0] = iq::ld4(next), a[j][1] = iq::ld4(next + 512);
            }
        }
}
/// run_units in two halves, as TilesAsked.
struct UnitsAsked {
    const uint8_t* at;
    int first, n;
    uint4 a[kAhead][2];
    __device__ __forceinline__ UnitsAsked(const uint8_t* w, int first, int n) : at(w + (size_t) first * kUnitBytes + 16 * (threadIdx.x & 31)), first(first), n(n) {
#pragma unroll
        for (int i = 0; i < kAhead; ++i)
            if (i < n) a[i][0] = iq::ld4(at + kUnitBytes * i), a[i][1] = iq::ld4(at + kUnitBytes * i + 512);
    }
    template <class X>
    __device__ __forceinline__ void run(UnitSums& f, const X& x) {
#pragma unroll 1
        for (int i = 0; i < n; i += kAhead)
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
                if (i + j >= n) break;
                const uint2 b = x(first + i + j);
                mma_bf16(*reinterpret_cast<float(*)[2][2]>(f.v), a[j][0], b);
                mma_bf16(*reinterpret_cast<float(*)[2][2]>(f.v + 2), a[j][1], b);
                if (i + j + kAhead < n) {
                    const uint8_t* const next = at + (size_t) kUnitBytes * (i + j + kAhead);
                    a[j][0] = iq::ld4(next), a[j][1] = iq::ld4(next + 512);
                }
            }
    }
};
/// x of run_units for rows of `cols` BF16 values: entry e is row first + e of T.
struct BfRows {
    const uint16_t* row;
    bool mine;
    __device__ __forceinline__ BfRows(const uint16_t* x, int cols, int first, int T) {
        const int lane = threadIdx.x & 31, e = first + (lane >> 2);
        mine = e < T;
        row = x + (size_t) (mine ? e : 0) * cols + 4 * (lane & 3);
    }
    __device__ __forceinline__ uint2 operator()(int unit) const { return mine ? __ldg(reinterpret_cast<const uint2*>(row + 16 * unit)) : make_uint2(0u, 0u); }
};

/// Sums as lanes leave them for others: of a tile [r][i][lane], of a unit the same with four r.
template <int R>
struct Left {
    float v[R][2][32];
    template <class S>
    __device__ __forceinline__ void put(const S& s) {
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int r = 0; r < R; ++r) v[r][0][lane] = s.v[r][0], v[r][1][lane] = s.v[r][1];
    }
    /// Of row `r` of the tile or unit and entry `e`.
    __device__ __forceinline__ float at(int r, int e) const { return v[r >> 3][e & 1][4 * (r & 7) + (e >> 1)]; }
};

/// A value's bits in the order of the values, never 0 for a number.
__device__ __forceinline__ uint32_t order(float x) {
    const uint32_t v = __float_as_uint(x + 0.0f);
    return v & 0x80000000u ? ~v : v | 0x80000000u;
}
/// The sum of v over the block's threads before this one, and over all of them.
template <int WARPS>
__device__ __forceinline__ int before(int v, int (&warps)[WARPS], int& all) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += y;
    }
    if (lane == 31) warps[warp] = x;
    __syncthreads();
    int below = 0;
    all = 0;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        const int s = warps[w];
        if (w < warp) below += s;
        all += s;
    }
    __syncthreads();
    return below + x - v;
}

/// switch over a tensor's type: CASE(TY) for each of a set.
#define GRANITE_HY_GATE_TYPES(X) X(IQ4_XS_N) X(Q4_K)
#define GRANITE_HY_EXPERT_TYPES(X) X(Q1_0_N) X(IQ2_XXS_N) X(IQ2_XS_N) X(IQ2_S_N) X(IQ3_XXS)

}  // namespace
}  // namespace granite::models::hy_v4_flash
