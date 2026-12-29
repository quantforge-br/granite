// src/models/hy_v4_flash/kernels/window_open.cu - what the heads of a sliding layer have in common (granite/models/hy_v4_flash/kernels.hpp): a
// window's inner queries, normed and rounded, and its latents and rope parts in the ring.
//
// A block has 32 rows of one of the two matrices, and with them 32 columns of every row of the window. A row's norm is over all of its columns:
// each block leaves its part of the squares in memory, counts itself and waits until all have, and adds the parts in their order. So a row's bits
// depend on the row alone. Then it rounds its own columns. A block waits for others, so all of the launch are on the card at once.
#include "rope.cuh"
#include "words.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kWarps = 4, kThreads = 32 * kWarps;
constexpr int kQueryBlocks = kQueryRank / 32, kLatentBlocks = kLatent / 32, kRopeBlocks = kRope / 32;
constexpr int kBlocks = kQueryBlocks + kLatentBlocks + kRopeBlocks;
static_assert(kBlocks <= 82 && kKeyGroup == 64);
static_assert(kWindowSquares == kRows * (kQueryBlocks + kLatentBlocks));

__device__ __forceinline__ void put_code(WindowTile& tile, int row, int col, int code) {
    tile.keys[col / 32][4 * (row & 7) + col % 32 / 8][col % 8 / 4 * 8 + (row >> 3) * 4 + col % 4] = (int8_t) code;
    tile.columns[col / 16][4 * (col & 7) + row / 4][(col >> 3 & 1) * 4 + row % 4] = (uint8_t) (code + 128);
}
__device__ __forceinline__ void put_rope(WindowTile& tile, int row, int col, uint32_t bits) {
    tile.rope[col / 16][4 * (row & 7) + col % 16 / 4][col % 4 / 2 * 4 + (row >> 3) * 2 + col % 2] = (uint16_t) bits;
}

__global__ void __launch_bounds__(kThreads) window_open_kernel(const LatentWeights l, const uint16_t* __restrict__ b, const Place* at, int T, WindowTile* ring,
                                                               const WindowRows o, uint32_t* abort) {
    __shared__ Left<4> part[kWarps];
    __shared__ float value[kRows][32], inv[kRows];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, pos = at->pos;
    const bool query = blockIdx.x < kQueryBlocks;
    const int unit = query ? blockIdx.x : blockIdx.x - kQueryBlocks;
    const auto stored = [&](int t) -> WindowTile& { return ring[(pos + t) % kRing / kTileRows]; };
    const auto slot = [&](int t) { return (pos + t) % kTileRows; };

    constexpr int kUnits = kEmbd / 16 / kWarps;
    const uint8_t* const w = (query ? l.q_a : l.kv_a) + unit * kUnitRow<kEmbd>;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        UnitSums f;
        run_units(f, w, warp * kUnits, kUnits, BfRows(b, kEmbd, first, T));
        part[warp].put(f);
        __syncthreads();
#pragma unroll 1
        for (int e = warp; e < min(T - first, kPass); e += kWarps) {
            float v = part[0].at(lane, e);
#pragma unroll
            for (int p = 1; p < kWarps; ++p) v = __fadd_rn(v, part[p].at(lane, e));
            value[first + e][lane] = v;
        }
        __syncthreads();
    }

    if (!query && unit >= kLatentBlocks) {   // 16 pairs of the rope part, turned
#pragma unroll 1
        for (int i = tid; i < T * 16; i += kThreads) {
            const int t = i / 16, pair = i % 16, col = 32 * (unit - kLatentBlocks) + 2 * pair;
            const Angle turn(kTurnsWindow, pos + t + at->shift, col / 2);
            const float x = value[t][2 * pair], y = value[t][2 * pair + 1];
            put_rope(stored(t), slot(t), col, bf_bits(turn.first(x, y))), put_rope(stored(t), slot(t), col + 1, bf_bits(turn.second(x, y)));
        }
        return;
    }

    // ---- the rows' norms
    const int parts = query ? kQueryBlocks : kLatentBlocks;
    float* const squares = o.squares + (query ? 0 : kRows * kQueryBlocks);
    uint32_t* const arrived = o.arrived + (query ? 0 : 2);   // the blocks that have left their parts, and those that have seen everyone's
#pragma unroll 1
    for (int t = warp; t < T; t += kWarps) {
        const float v = value[t][lane], s = warp_sum(__fmul_rn(v, v));
        if (lane == 0) squares[t * parts + unit] = s;
        if (!query) o.kv[(size_t) t * kLatent + 32 * unit + lane] = v;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        volatile uint32_t* const count = arrived;
        atomicAdd(arrived, 1u);
        for (Patience wait(abort); *count < (uint32_t) parts && wait.more();) {}
        if (atomicAdd(arrived + 1, 1u) == (uint32_t) parts - 1) arrived[0] = arrived[1] = 0u;
        __threadfence();
    }
    __syncthreads();
    if (tid < T) {
        const volatile float* const mine = squares + tid * parts;
        float s = 0.0f;
#pragma unroll 16
        for (int k = 0; k < parts; ++k) s = __fadd_rn(s, mine[k]);
        inv[tid] = rsqrtf(__fmaf_rn(s, query ? 1.0f / kQueryRank : 1.0f / kLatent, kNormEps));
    }
    __syncthreads();

    // ---- the block's columns under their scales; a scale of the latents is over a neighbour's columns too
    const float norm = __ldg((query ? l.q_norm : l.kv_norm) + 32 * unit + lane), next = query ? 0.0f : __ldg(l.kv_norm + 32 * (unit ^ 1) + lane);
#pragma unroll 1
    for (int t = warp; t < T; t += kWarps) {
        const float v = value[t][lane] * inv[t] * norm;
        if (query) {
            const Scale s(warp_max(fabsf(v)));
            o.q.q[(size_t) t * kQueryRank + 32 * unit + lane] = (int8_t) s.code(v);
            if (lane == 0) o.q.s[t * kQueryBlocks + unit] = s.s;
            continue;
        }
        const float other = *const_cast<const volatile float*>(o.kv + (size_t) t * kLatent + 32 * (unit ^ 1) + lane) * inv[t] * next;
        const Scale s(warp_max(fmaxf(fabsf(v), fabsf(other))));
        put_code(stored(t), slot(t), 32 * unit + lane, s.code(v));
        if (lane == 0) stored(t).scale[unit / 2][slot(t)] = s.s;
    }
}

}  // namespace

void window_open(const LatentWeights& l, const uint16_t* b, const Place* at, int T, WindowTile* ring, const WindowRows& o, uint32_t* abort, void* stream) {
    require(T >= 1 && T <= kRows, "window_open: rows");
    window_open_kernel<<<kBlocks, kThreads, 0, (cudaStream_t) stream>>>(l, b, at, T, ring, o, abort);
    check_launch("window_open");
}

}  // namespace granite::models::hy_v4_flash
