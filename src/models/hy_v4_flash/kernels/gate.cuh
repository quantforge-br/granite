// src/models/hy_v4_flash/kernels/gate.cuh - the output gate of an attention's heads, gate x, by blocks beside those of the heads. Device code only.
#pragma once

#include "units.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kGateParts = 4;                              // of a row's columns, each a warp's
/// Of a block with at most TILES tiles of 16 rows.
template <int TILES>
struct GateSums {
    Left<2> part[TILES][kGateParts];
    int done[TILES];                                       // of a tile's parts
};

/// A part of one of the gate's tiles.
constexpr int kGateAcross = kEmbd / kTileCols, kGateEach = kGateAcross / kGateParts;
template <int TY, class E>
__device__ __forceinline__ void gate_part(Left<2>& to, const uint8_t* w, int tile, int part, const E& x) {
    TileSums f;
    run_tiles<TY>(f, w + (size_t) tile * kGateAcross * kTileBytes<TY>, nullptr, x, part * kGateEach, kGateEach);
    to.put(f);
}
/// Value `row` of a tile and row `e`, from the parts.
__device__ __forceinline__ float gate_sum(const Left<2> (&part)[kGateParts], int row, int e) {
    float v = part[0].at(row, e);
#pragma unroll
    for (int p = 1; p < kGateParts; ++p) v = __fadd_rn(v, part[p].at(row, e));
    return v;
}

/// Of `tiles` of the gate's [..][kEmbd], tile_of(0), tile_of(1), ..: those of places `block`, block + blocks, ..., a warp a part of a tile's columns, for
/// rows `first` .. first + n - 1 of x, n <= kPass. The last of a tile's warps adds the parts up: put(e, col, v) of row first + e. Every thread of the
/// block's calls it.
template <int TY, int TILES, class Tile, class Put>
__device__ __forceinline__ void gate_rows(GateSums<TILES>& S, int block, int blocks, const uint8_t* w, int tiles, const Tile& tile_of, const Act8& x, int first, int n,
                                          const Put& put) {
    static_assert(iq::Grid<TY>::kWords == 0 && TILES <= 128);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, warps = blockDim.x / 32;
    if (tid < TILES) S.done[tid] = 0;
    __syncthreads();
#pragma unroll 1
    for (int i = warp;; i += warps) {
        const int mine = i / kGateParts, place = block + mine * blocks;
        if (place >= tiles) break;
        const int tile = tile_of(place);
        gate_part<TY>(S.part[mine][i % kGateParts], w, tile, i % kGateParts, entries(x, kEmbd, lane, [&](int e) { return e < n ? first + e : -1; }));
        __syncwarp();
        __threadfence_block();
        const int before = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(&S.done[mine], 1) : 0, 0);
        if (before != kGateParts - 1) continue;
        __threadfence_block();
#pragma unroll 1
        for (int j = lane; j < kTileRows * n; j += 32) put(j / kTileRows, tile * kTileRows + j % kTileRows, gate_sum(S.part[mine], j % kTileRows, j / kTileRows));
    }
    __syncthreads();
}

/// Whether there is a gate_rows for a type of the gate's.
inline bool gate_type(int type) {
    bool known = false;
#define GRANITE_HY_CASE(TY) known = known || type == iq::TY;
    GRANITE_HY_GATE_TYPES(GRANITE_HY_CASE)
#undef GRANITE_HY_CASE
    return known;
}

}  // namespace
}  // namespace granite::models::hy_v4_flash
