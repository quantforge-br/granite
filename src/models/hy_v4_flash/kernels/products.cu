// src/models/hy_v4_flash/kernels/products.cu - a window's products that are nothing but products (granite/models/hy_v4_flash/kernels.hpp): the
// latents and the output gate, an attention's output, the first layer's dense block and the head.
//
// A block has some rows of a matrix, and its warps split their columns. A warp's sum goes along its columns; the warps' sums are
// added in their order. The rows of a launch that take the longest come first, one a block. Q8_0 is the drafter's type.
#include "words.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kWarps = 4, kThreads = 32 * kWarps;
constexpr int kMostBlocks = 82 * 6;

/// The warps' sums of a row and entry, in their order.
template <int R, int N>
__device__ __forceinline__ float added(const Left<R> (&part)[N], int r, int e) {
    float v = part[0].at(r, e);
#pragma unroll
    for (int p = 1; p < N; ++p) v = __fadd_rn(v, part[p].at(r, e));
    return v;
}

/// The products of 32 rows of a BF16 matrix of COLS columns: into y [T][ld], from column `col` on.
template <int COLS>
__device__ __forceinline__ void unit_rows(Left<4> (&part)[kWarps], const uint8_t* w, const uint16_t* x, int first, int T, float* y, int64_t ld, int col) {
    constexpr int kUnits = COLS / 16 / kWarps;
    static_assert(kUnits * kWarps * 16 == COLS);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = min(T - first, kPass);
    UnitSums f;
    run_units(f, w, warp * kUnits, kUnits, BfRows(x, COLS, first, T));
    part[warp].put(f);
    __syncthreads();
#pragma unroll 1
    for (int e = warp; e < n; e += kWarps) y[(first + e) * ld + col + lane] = added(part, lane, e);
    __syncthreads();
}

template <int TY>
__global__ void __launch_bounds__(kThreads) open_kernel(const LatentWeights l, const uint8_t* __restrict__ key, const uint8_t* __restrict__ gate,
                                                        int heads, const uint16_t* __restrict__ b, const Act8 x, int T, const Opened out) {
    constexpr int kQ = kQueryRank / 32, kKv = kKeyRow / 32, kKey = kIndexDim / 32, kTiles = kEmbd / kTileCols;
    __shared__ uint32_t grid[iq::Grid<TY>::kWords > 0 ? iq::Grid<TY>::kWords : 1];
    __shared__ union {
        Left<4> unit[kWarps];
        Left<2> tile[kWarps];
    } part;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int latents = kQ + kKv + (key != nullptr ? kKey : 0), items = latents + heads * kHeadDim / kTileRows;
    stage_grid<TY>(grid);
#pragma unroll 1
    for (int item = blockIdx.x; item < items; item += gridDim.x)
#pragma unroll 1
        for (int first = 0; first < T; first += kPass) {
            if (item < latents) {
                const int which = item < kQ ? 0 : item < kQ + kKv ? 1 : 2, tile = item - (which == 0 ? 0 : which == 1 ? kQ : kQ + kKv);
                const uint8_t* const w = (which == 0 ? l.q_a : which == 1 ? l.kv_a : key) + (size_t) tile * (kEmbd / 16) * kUnitBytes;
                unit_rows<kEmbd>(part.unit, w, b, first, T, which == 0 ? out.q : which == 1 ? out.kv : out.key,
                                 which == 0 ? kQueryRank : which == 1 ? kKeyRow : kIndexDim, 32 * tile);
                continue;
            }
            const int tile = item - latents, n = min(T - first, kPass);
            TileSums f;
            run_tiles<TY>(f, gate + (size_t) tile * kTiles * kTileBytes<TY>, grid, entries(x, kEmbd, lane, [&](int e) { return e < n ? first + e : -1; }),
                          warp * (kTiles / kWarps), kTiles / kWarps);
            part.tile[warp].put(f);
            __syncthreads();
#pragma unroll 1
            for (int i = tid; i < kTileRows * n; i += kThreads)
                out.gate[(size_t) (first + i / kTileRows) * heads * kHeadDim + tile * kTileRows + i % kTileRows] = added(part.tile, i % kTileRows, i / kTileRows);
            __syncthreads();
        }
}

// attn_output: a block a tile of 16 rows
template <int TY>
__global__ void __launch_bounds__(kThreads) out_kernel(const uint8_t* __restrict__ w, int heads, const Act8 x, int T, const ToBoth to) {
    __shared__ uint32_t grid[iq::Grid<TY>::kWords > 0 ? iq::Grid<TY>::kWords : 1];
    __shared__ Left<2> part[kWarps];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, tile = blockIdx.x, tiles = heads * kHeadDim / kTileCols, from = warp * tiles / kWarps;
    stage_grid<TY>(grid);
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
        TileSums f;
        run_tiles<TY>(f, w + (size_t) tile * tiles * kTileBytes<TY>, grid, entries(x, heads * kHeadDim, lane, [&](int e) { return e < n ? first + e : -1; }),
                      from, (warp + 1) * tiles / kWarps - from);
        part[warp].put(f);
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < 2 * n; i += kThreads) {
            const int e = i >> 1, r = 8 * (i & 1);
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = added(part, r + k, e);
            to.put(first + e, tile * kTileRows + r, v);
        }
        __syncthreads();
    }
}

// The dense block's hidden values: two warps the gate's half of the columns, two the other projection's.
__global__ void __launch_bounds__(kThreads) dense_in_kernel(const DenseWeights w, const uint16_t* __restrict__ x, int T, uint16_t* __restrict__ hidden) {
    __shared__ Left<4> part[kWarps];
    constexpr int kUnits = kEmbd / 16 / 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, tile = blockIdx.x;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
        UnitSums f;
        run_units(f, (warp < 2 ? w.gate : w.up) + (size_t) tile * 2 * kUnits * kUnitBytes, (warp & 1) * kUnits, kUnits, BfRows(x, kEmbd, first, T));
        part[warp].put(f);
        __syncthreads();
#pragma unroll 1
        for (int e = warp; e < n; e += kWarps) {
            const float g = __fadd_rn(part[0].at(lane, e), part[1].at(lane, e)), u = __fadd_rn(part[2].at(lane, e), part[3].at(lane, e));
            hidden[(size_t) (first + e) * (kDenseFf / 2) + 32 * tile + lane] = (uint16_t) bf_bits(__fmul_rn(silu(g), u));
        }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(kThreads) dense_out_kernel(const uint8_t* __restrict__ w, const uint16_t* __restrict__ x, int T, const ToBoth to) {
    __shared__ Left<4> part[kWarps];
    constexpr int kCols = kDenseFf / 2, kUnits = kCols / 16 / kWarps;
    static_assert(kUnits * kWarps * 16 == kCols);
    const int tid = threadIdx.x, warp = tid >> 5, tile = blockIdx.x;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
        UnitSums f;
        run_units(f, w + (size_t) tile * (kCols / 16) * kUnitBytes, warp * kUnits, kUnits, BfRows(x, kCols, first, T));
        part[warp].put(f);
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < 4 * n; i += kThreads) {
            const int e = i >> 2, r = 8 * (i & 3);
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = added(part, r + k, e);
            to.put(first + e, 32 * tile + r, v);
        }
        __syncthreads();
    }
}

template <int TY>
__global__ void __launch_bounds__(kThreads) head_kernel(const uint8_t* __restrict__ w, const Act8 x, int T, float* __restrict__ logits, int64_t ld) {
    constexpr int kTiles = kEmbd / kTileCols, kRowTiles = kVocab / 2 / kTileRows;
    __shared__ uint32_t grid[iq::Grid<TY>::kWords > 0 ? iq::Grid<TY>::kWords : 1];
    __shared__ Left<2> part[kWarps];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    stage_grid<TY>(grid);
#pragma unroll 1
    for (int tile = blockIdx.x; tile < kRowTiles; tile += gridDim.x)
#pragma unroll 1
        for (int first = 0; first < T; first += kPass) {
            const int n = min(T - first, kPass);
            TileSums f;
            run_tiles<TY>(f, w + (size_t) tile * kTiles * kTileBytes<TY>, grid, entries(x, kEmbd, lane, [&](int e) { return e < n ? first + e : -1; }),
                          warp * (kTiles / kWarps), kTiles / kWarps);
            part[warp].put(f);
            __syncthreads();
#pragma unroll 1
            for (int i = tid; i < kTileRows * n; i += kThreads)
                logits[(first + i / kTileRows) * ld + tile * kTileRows + i % kTileRows] = added(part, i % kTileRows, i / kTileRows);
            __syncthreads();
        }
}

bool window_rows(int T) { return T >= 1 && T <= kRows; }

}  // namespace

void attention_open(const LatentWeights& w, const uint8_t* index_key, const Tiles& gate, int heads, const uint16_t* b, const Act8& x, int T,
                    const Opened& out, void* stream) {
    require(window_rows(T) && (index_key == nullptr) == (out.key == nullptr), "attention_open: rows");
    const int items = (kQueryRank + kKeyRow + (index_key ? kIndexDim : 0)) / 32 + heads * kHeadDim / kTileRows;
    switch (gate.type) {
#define GRANITE_HY_CASE(TY)                                                                                                                     \
    case iq::TY:                                                                                                                                \
        open_kernel<iq::TY><<<items < kMostBlocks ? items : kMostBlocks, kThreads, 0, (cudaStream_t) stream>>>(w, index_key, gate.w, heads, b, x, T, out); \
        break;
        GRANITE_HY_GATE_TYPES(GRANITE_HY_CASE) GRANITE_HY_CASE(Q8_0)
#undef GRANITE_HY_CASE
        default: throw std::runtime_error("hy_v4_flash attention_open: no kernel for the gate's type");
    }
    check_launch("attention_open");
}
void attention_out(const Tiles& w, int heads, const Act8& x, int T, uint16_t* own, const Link& link, void* stream) {
    require(window_rows(T), "attention_out: rows");
    switch (w.type) {
#define GRANITE_HY_CASE(TY)                                                                                                      \
    case iq::TY: out_kernel<iq::TY><<<kEmbd / kTileRows, kThreads, 0, (cudaStream_t) stream>>>(w.w, heads, x, T, ToBoth{own, link}); break;
        GRANITE_HY_GATE_TYPES(GRANITE_HY_CASE) GRANITE_HY_CASE(Q8_0)
#undef GRANITE_HY_CASE
        default: throw std::runtime_error("hy_v4_flash attention_out: no kernel for its type");
    }
    check_launch("attention_out");
}
void dense_in(const DenseWeights& w, const uint16_t* x, int T, uint16_t* hidden, void* stream) {
    require(window_rows(T), "dense_in: rows");
    dense_in_kernel<<<kDenseFf / 2 / 32, kThreads, 0, (cudaStream_t) stream>>>(w, x, T, hidden);
    check_launch("dense_in");
}
void dense_out(const DenseWeights& w, const uint16_t* hidden, int T, uint16_t* own, const Link& link, void* stream) {
    require(window_rows(T), "dense_out: rows");
    dense_out_kernel<<<kEmbd / 32, kThreads, 0, (cudaStream_t) stream>>>(w.down, hidden, T, ToBoth{own, link});
    check_launch("dense_out");
}
void head_rows(const Tiles& w, const Act8& x, int T, float* logits, int64_t ld, void* stream) {
    require(window_rows(T), "head_rows: rows");
    require(w.type == iq::IQ3_S, "head_rows: no kernel for its type");
    head_kernel<iq::IQ3_S><<<kMostBlocks, kThreads, 0, (cudaStream_t) stream>>>(w.w, x, T, logits, ld);
    check_launch("head_rows");
}

}  // namespace granite::models::hy_v4_flash
