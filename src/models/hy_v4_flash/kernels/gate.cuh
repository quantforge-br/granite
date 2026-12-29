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

/// Tiles `block`, block + blocks, ... of the gate's [cols][kEmbd], a warp a part of a tile's columns, for rows `first` .. first + n - 1 of x, n <= kPass.
/// The last of a tile's warps adds the parts up: put(e, col, v) of row first + e. Every thread of the block's calls it.
template <int TY, int TILES, class Put>
__device__ __forceinline__ void gate_rows(GateSums<TILES>& S, int block, int blocks, const uint8_t* w, int cols, const Act8& x, int first, int n, const Put& put) {
    constexpr int kAcross = kEmbd / kTileCols, kEach = kAcross / kGateParts;
    static_assert(iq::Grid<TY>::kWords == 0 && TILES <= 128);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, warps = blockDim.x / 32;
    if (tid < TILES) S.done[tid] = 0;
    __syncthreads();
#pragma unroll 1
    for (int i = warp;; i += warps) {
        const int mine = i / kGateParts, part = i % kGateParts, tile = block + mine * blocks;
        if (tile >= cols / kTileRows) break;
        TileSums f;
        run_tiles<TY>(f, w + (size_t) tile * kAcross * kTileBytes<TY>, nullptr, entries(x, kEmbd, lane, [&](int e) { return e < n ? first + e : -1; }), part * kEach, kEach);
        S.part[mine][part].put(f);
        __syncwarp();
        __threadfence_block();
        const int before = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(&S.done[mine], 1) : 0, 0);
        if (before != kGateParts - 1) continue;
        __threadfence_block();
#pragma unroll 1
        for (int j = lane; j < kTileRows * n; j += 32) {
            float v = S.part[mine][0].at(j % kTileRows, j / kTileRows);
#pragma unroll
            for (int p = 1; p < kGateParts; ++p) v = __fadd_rn(v, S.part[mine][p].at(j % kTileRows, j / kTileRows));
            put(j / kTileRows, tile * kTileRows + j % kTileRows, v);
        }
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
