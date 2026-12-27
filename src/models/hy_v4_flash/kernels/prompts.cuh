// src/models/hy_v4_flash/kernels/prompts.cuh - the products of a prompt's rows. Device code only.
//
// The arithmetic bounds them, not the weights' bytes, so a warp brings a piece of its rows of the matrix into registers once and
// multiplies it by up to kEntries rows, whose columns the block's warps share in shared memory. Those come a stage ahead: every
// barrier is a stage's, and between two of them a warp has a hundred products that do not wait for one another.
//
// A value's sum is a window's (units.cuh) but for the order of its additions: here it goes along all of the columns. Which rows are
// beside it changes nothing.
#pragma once

#include "units.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kPromptWarps = 8, kPromptThreads = 32 * kPromptWarps;
constexpr int kEntries = 128, kEights = kEntries / 8;

__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copy4(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copies_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

/// UNITS pieces of 32 bytes of each entry: 32 int8 columns with their scales, or 16 BF16 ones. Piece u of entry e is at place
/// u ^ (e & 3): the lanes of a warp then read from every bank.
template <int UNITS, bool SCALED, bool SUMS>
struct alignas(16) Stage {
    uint4 x[kEntries][2 * UNITS];
    float2 s[SCALED ? UNITS : 1][SCALED ? kEntries / 2 : 1];       // of two entries
    float2 sum[SUMS ? UNITS : 1][SUMS ? kEntries / 2 : 1];
    /// The lane's eight bytes of unit u, of entry 8 n + g.
    __device__ __forceinline__ uint2 at(int n, int u) const {
        const int lane = threadIdx.x & 31, g = lane >> 2;
        return reinterpret_cast<const uint2*>(&x[8 * n + g][(u ^ (g & 3)) << 1])[lane & 3];
    }
};

/// Brings a stage of `ne` entries: entry e is row `row(e)`, of `width` bytes, of the values, from byte `from` on.
template <int UNITS, bool SCALED, bool SUMS, class Row>
__device__ __forceinline__ void bring(Stage<UNITS, SCALED, SUMS>& to, const uint8_t* x, const float* s, const float* sum, size_t width, size_t from, int ne, const Row& row) {
#pragma unroll 1
    for (int i = threadIdx.x; i < ne * 2 * UNITS; i += kPromptThreads) {
        const int e = i / (2 * UNITS), at = i % (2 * UNITS);
        copy16(&to.x[e][at ^ (e & 3) << 1], x + (size_t) row(e) * width + from + 16 * at);
    }
    if constexpr (SCALED) {
#pragma unroll 1
        for (int i = threadIdx.x; i < ne * UNITS; i += kPromptThreads) {
            const int e = i / UNITS, u = i % UNITS;
            const size_t at = (size_t) row(e) * (width / kUnit) + from / kUnit + u;
            copy4(reinterpret_cast<float*>(&to.s[u][e >> 1]) + (e & 1), s + at);
            if constexpr (SUMS) copy4(reinterpret_cast<float*>(&to.sum[u][e >> 1]) + (e & 1), sum + at);
        }
    }
    copies_commit();
}

// ---- tiles of GGUF's blocks -------------------------------------------------------------------------------------------------

constexpr int kTileUnits = kTileCols / kUnit;
template <int TY> constexpr bool kOffsets = iq::Iq<TY>::kMins;
template <int TY>
struct TileRoom {
    Stage<kTileUnits, true, kOffsets<TY>> stage[2];
    uint32_t grid[iq::Grid<TY>::kWords > 0 ? iq::Grid<TY>::kWords : 1];
};

/// A tile's values in a lane's registers.
template <int TY>
struct Tile {
    using W = iq::Iq<TY>;
    static constexpr bool kTwo = W::kHalves == 2, kMins = W::kMins;
    uint32_t a[kTileUnits][4];
    float k[kTileUnits][2];                                          // of rows g and g + 8, what the step's products are times
    float more[kTwo ? kTileUnits : 1][2];                            // with a scale for 16 columns: the first's over the second's
    float off[kMins ? kTileUnits : 1][2];
    template <int S>
    __device__ __forceinline__ void step(W& w, const uint32_t* grid) {
        if constexpr (W::kFlush < 8)
            if constexpr (S % W::kFlush == 0) w.open_part(S / W::kFlush);
        w.template step<S>(grid, a[S]);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float d = w.d[r];
            if constexpr (kTwo) {
                const int l = w.scale(2 * S + 1, r);
                more[S][r] = __fmul_rn(d, (float) (w.scale(2 * S, r) - l));
                d = __fmul_rn(d, (float) l);
            } else if constexpr (W::kHalves == 1 && TY != iq::Q8_0) {
                d = __fmul_rn(d, (float) w.scale(2 * S, r));
            }
            k[S][r] = d;
            if constexpr (kMins) off[S][r] = -__fmul_rn(w.dm[r], (float) w.min_scale(2 * S, r));
        }
    }
    __device__ __forceinline__ Tile(W& w, const uint32_t* grid, int lane) {
        w.open(lane);
        step<0>(w, grid), step<1>(w, grid), step<2>(w, grid), step<3>(w, grid), step<4>(w, grid), step<5>(w, grid), step<6>(w, grid), step<7>(w, grid);
    }
    /// f[2 r + i] += the products of row g + 8 r by entries 2 t + i of the stage's eight n.
    template <class Room>
    __device__ __forceinline__ void add(float (&f)[4], const Room& at, int n) const {
        const int lane = threadIdx.x & 31, t = lane & 3;
#pragma unroll
        for (int S = 0; S < kTileUnits; ++S) {
            const uint2 b = at.at(n, S);
            const float2 both = at.s[S][4 * n + t];
            const float s[2] = {both.x, both.y};
            int c[4];
            mma8(c, a[S], b);
            if constexpr (kTwo) {
                const uint32_t keep = lane & 2 ? 0u : 0xffffffffu;   // the first 16 columns are lanes 4 g and 4 g + 1's
                int e[4];
                mma8(e, a[S], make_uint2(b.x & keep, b.y & keep));
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    f[i] = __fmaf_rn(__fmaf_rn(whole(e[i]), more[S][i >> 1], __fmul_rn(whole(c[i]), k[S][i >> 1])), s[i & 1], f[i]);
            } else {
                // a scale's last two bits are zero, so 1.5 2^23 times it is exact, and one operation takes it off and scales
                const float z[2] = {__fmul_rn(s[0], -kBias), __fmul_rn(s[1], -kBias)};
#pragma unroll
                for (int i = 0; i < 4; ++i) f[i] = __fmaf_rn(__fmaf_rn(__int_as_float(c[i]), s[i & 1], z[i & 1]), k[S][i >> 1], f[i]);
            }
            if constexpr (kMins) {
                const float2 sum = at.sum[S][4 * n + t];
#pragma unroll
                for (int i = 0; i < 4; ++i) f[i] = __fmaf_rn(off[S][i >> 1], i & 1 ? sum.y : sum.x, f[i]);
            }
        }
    }
};

/// Where the 256 columns of a tile are: whole rows, or a card's half of each apart from the other's.
struct Whole {
    const Act8& x;
    int cols;
    __device__ __forceinline__ const Act8& of(int) const { return x; }
    __device__ __forceinline__ int width() const { return cols; }
    __device__ __forceinline__ int from(int tile) const { return tile * kTileCols; }
};
struct Halves {
    const Act8 (&x)[kCards];
    int cols;                  // of a half
    __device__ __forceinline__ const Act8& of(int tile) const { return x[tile / (cols / kTileCols)]; }
    __device__ __forceinline__ int width() const { return cols; }
    __device__ __forceinline__ int from(int tile) const { return tile % (cols / kTileCols) * kTileCols; }
};

/// f[m][n] = the sums of a warp's M rows of tiles, the first at w, each of `tiles` tiles, by entries 8 n .. 8 n + 7 of `ne`. Row e of the
/// entries is row(e) of x.
template <int TY, int M, class X, class Row>
__device__ __forceinline__ void tile_product(float (&f)[M][kEights][4], TileRoom<TY>& room, const uint8_t* w, int tiles, const X& x, int ne, const Row& row) {
    using W = iq::Iq<TY>;
    constexpr bool kAhead = TY != iq::Q8_0;   // its tile is 34 words a lane, too many to have two of
    constexpr size_t kBytes = kTileBytes<TY>;
    const int lane = threadIdx.x & 31;
    const auto fetch = [&](int k) {
        const Act8& at = x.of(k);
        bring(room.stage[k & 1], reinterpret_cast<const uint8_t*>(at.q), at.s, at.sum, x.width(), x.from(k), ne, row);
    };
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int n = 0; n < kEights; ++n) f[m][n][0] = f[m][n][1] = f[m][n][2] = f[m][n][3] = 0.0f;
    W next;
    fetch(0);
    if (kAhead) next.load(w, lane);
#pragma unroll 1
    for (int k = 0; k < tiles; ++k) {
        copies_wait();
        __syncthreads();   // the stage is there, and nobody reads the one before it any more
        if (k + 1 < tiles) fetch(k + 1);
        const auto& at = room.stage[k & 1];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            W raw;
            if (kAhead) {
                raw = next;
                const int after = m + 1 < M ? (m + 1) * tiles + k : k + 1;
                if (m + 1 < M || k + 1 < tiles) next.load(w + (size_t) after * kBytes, lane);
            } else {
                raw.load(w + (size_t) (m * tiles + k) * kBytes, lane);
            }
            const Tile<TY> tile(raw, room.grid, lane);
#pragma unroll
            for (int n = 0; n < kEights; ++n) {
                if (8 * n >= ne) break;
                tile.add(f[m][n], at, n);
            }
        }
    }
    __syncthreads();
}

// ---- BF16 units ---------------------------------------------------------------------------------------------------------------

template <int UNITS>
struct UnitRoom {
    Stage<UNITS, false, false> stage[2];
};
/// f[n] = the sums of a warp's 32 rows, `units` units from w on, by entries 8 n .. 8 n + 7: f[n][2 r + i] of row g + 8 r and entry 2 t + i.
template <int UNITS, class Row>
__device__ __forceinline__ void unit_product(float (&f)[kEights][8], UnitRoom<UNITS>& room, const uint8_t* w, int units, const uint16_t* x, int ne, const Row& row) {
    constexpr int kReady = 2;
    const int lane = threadIdx.x & 31, stages = units / UNITS;
    const auto fetch = [&](int k) {
        bring(room.stage[k & 1], reinterpret_cast<const uint8_t*>(x), nullptr, nullptr, (size_t) units * 32, (size_t) k * UNITS * 32, ne, row);
    };
    w += 16 * lane;
#pragma unroll
    for (int n = 0; n < kEights; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) f[n][i] = 0.0f;
    uint4 a[kReady][2];
#pragma unroll
    for (int i = 0; i < kReady; ++i) a[i][0] = iq::ld4(w + kUnitBytes * i), a[i][1] = iq::ld4(w + kUnitBytes * i + 512);
    fetch(0);
#pragma unroll 1
    for (int k = 0; k < stages; ++k) {
        copies_wait();
        __syncthreads();
        if (k + 1 < stages) fetch(k + 1);
        const auto& at = room.stage[k & 1];
#pragma unroll
        for (int u = 0; u < UNITS; ++u) {
            const uint4 now[2] = {a[u % kReady][0], a[u % kReady][1]};
            const int ahead = k * UNITS + u + kReady;
            if (ahead < units) a[u % kReady][0] = iq::ld4(w + (size_t) ahead * kUnitBytes), a[u % kReady][1] = iq::ld4(w + (size_t) ahead * kUnitBytes + 512);
#pragma unroll
            for (int n = 0; n < kEights; ++n) {
                if (8 * n >= ne) break;
                const uint2 b = at.at(n, u);
                mma_bf16(*reinterpret_cast<float(*)[2][2]>(f[n]), now[0], b);
                mma_bf16(*reinterpret_cast<float(*)[2][2]>(f[n] + 4), now[1], b);
            }
        }
    }
    __syncthreads();
}

/// The same of columns that the block has: x(n, unit), the lane's eight bytes of unit `unit` of entry 8 n + g.
template <int N, class X>
__device__ __forceinline__ void block_units(float (&f)[N][8], const uint8_t* w, int units, int ne, const X& x) {
    constexpr int kReady = 2;
    w += 16 * (threadIdx.x & 31);
#pragma unroll
    for (int n = 0; n < N; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) f[n][i] = 0.0f;
    uint4 a[kReady][2];
#pragma unroll
    for (int i = 0; i < kReady; ++i) a[i][0] = iq::ld4(w + kUnitBytes * i), a[i][1] = iq::ld4(w + kUnitBytes * i + 512);
#pragma unroll 1
    for (int first = 0; first < units; first += kReady)
#pragma unroll
        for (int i = 0; i < kReady; ++i) {
            const uint4 now[2] = {a[i][0], a[i][1]};
            const int u = first + i, ahead = u + kReady;
            if (ahead < units) a[i][0] = iq::ld4(w + (size_t) ahead * kUnitBytes), a[i][1] = iq::ld4(w + (size_t) ahead * kUnitBytes + 512);
#pragma unroll
            for (int n = 0; n < N; ++n) {
                if (8 * n >= ne) break;
                const uint2 b = x(n, u);
                mma_bf16(*reinterpret_cast<float(*)[2][2]>(f[n]), now[0], b);
                mma_bf16(*reinterpret_cast<float(*)[2][2]>(f[n] + 4), now[1], b);
            }
        }
}

/// put(entry, row, value) for each of a lane's values, `row` among the warp's; R: how many rows of a tile or unit are eight apart.
template <int R, class Put>
__device__ __forceinline__ void each_value(const float (&f)[kEights][2 * R], int ne, const Put& put) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int n = 0; n < kEights; ++n)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 8 * n + 2 * t + i;
            if (e >= ne) continue;
#pragma unroll
            for (int r = 0; r < R; ++r) put(e, 8 * r + g, f[n][2 * r + i]);
        }
}

/// A lane's values of a warp's 16 rows, and its neighbour's of the next 16, as int8 under one scale: entry e's into row to(e) of `out`, from
/// column `col` on, the first of the 32. `top` is the block's, free between two barriers.
template <class To>
__device__ __forceinline__ void round_pairs(const float (&f)[kEights][4], int ne, const Act8& out, int cols, int col, float (&top)[kPromptWarps][kEntries], const To& to) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int n = 0; n < kEights; ++n)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (8 * n >= ne) break;
            float most = fmaxf(fabsf(f[n][i]), fabsf(f[n][2 + i]));
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
            if (g == 0) top[warp][8 * n + 2 * t + i] = most;
        }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < kEights; ++n)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 8 * n + 2 * t + i;
            if (e >= ne) continue;
            const Scale s(fmaxf(top[warp][e], top[warp ^ 1][e]));
            const size_t row = to(e);
#pragma unroll
            for (int r = 0; r < 2; ++r) out.q[row * cols + col + 16 * (warp & 1) + 8 * r + g] = (int8_t) s.code(f[n][2 * r + i]);
            if (g == 0 && (warp & 1) == 0) out.s[row * (cols / kUnit) + col / kUnit] = s.s;
        }
    __syncthreads();
}

/// A lane's values of a warp's 32 rows, of the eight entries n, as int8 under one scale: entry e's into row to(e) of `out`, from column `col`
/// on; below 0: nowhere.
template <class To>
__device__ __forceinline__ void round_unit(const float (&f)[8], int n, const Act8& out, int cols, int col, const To& to) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = 8 * n + 2 * t + i;
        float most = fmaxf(fmaxf(fabsf(f[i]), fabsf(f[2 + i])), fmaxf(fabsf(f[4 + i]), fabsf(f[6 + i])));
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
        const Scale s(most);
        int code[4], all = 0;
#pragma unroll
        for (int r = 0; r < 4; ++r) all += code[r] = s.code(f[2 * r + i]);
        if (out.sum != nullptr)
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) all += __shfl_xor_sync(0xffffffffu, all, o);
        const long row = to(e);
        if (row < 0) continue;
#pragma unroll
        for (int r = 0; r < 4; ++r) out.q[row * cols + col + 8 * r + g] = (int8_t) code[r];
        if (g != 0) continue;
        out.s[row * (cols / kUnit) + col / kUnit] = s.s;
        if (out.sum != nullptr) out.sum[row * (cols / kUnit) + col / kUnit] = __fmul_rn(s.s, (float) all);
    }
}

/// Which rows of a prompt a block has: the blocks of a part of a matrix go one after the other over them.
struct Pass {
    int first, n;
    __device__ __forceinline__ Pass(int pass, int T) : first(pass * kEntries), n(min(T - pass * kEntries, kEntries)) {}
    __device__ __forceinline__ int operator()(int e) const { return first + e; }
};
inline int passes(int T) { return (T + kEntries - 1) / kEntries; }

/// A kernel's shared memory, which it asks for at its launch: more than a kernel may declare.
template <class Kernel>
void allow_shared(Kernel* kernel, size_t bytes, const char* what) {
    require(bytes <= 99 * 1024, what);
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) check_launch(what);
}

}  // namespace
}  // namespace granite::models::hy_v4_flash
