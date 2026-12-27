// src/models/hy_v4_flash/kernels/window.cu - the attention of a sliding layer's heads over a window's rows (granite/models/hy_v4_flash/kernels.hpp).
//
// A block has one head and does all of it: the query (q_b), taken into the latents' space (k_b), its scores against the last
// kWindow rows of the ring, their probabilities, the weighted sum of the latents, the value (v_b) times the output gate. Every head
// reads the same ring; what differs, and has to come from memory, is the head's three matrices, and a processor each streams them.
//
// The ring's rows go in tiles of 16 by their absolute position, and a row's sums go tile by tile, the oldest first: tiles outside its
// window add zeros. So its bits do not depend on the window it came in. The launch's own rows are not in the ring yet when a block
// reads it: each block rounds them itself, into its own copy of the tiles they fall in, and the first head's block stores them.
//
// The latents' sum has FP16 products: a code x, as a byte x + 128, is the low half of the FP16 value 1152 + x, so that a mask makes
// two of them, and 1152 times the weights' sum comes off in the end.
#include "rope.cuh"
#include "words.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kWarps = 16, kThreads = 32 * kWarps;
constexpr int kTiles = kWindow / kTileRows + 2;            // the most tiles that a pass's rows see
constexpr int kOwnTiles = 2;                               // that a launch's rows fall in
constexpr float kLift = 64.0f;                             // of the probabilities, over FP16's subnormal range
constexpr float kOffset = 1152.0f;

struct Shared {
    WindowTile mine[kOwnTiles];
    union {
        struct {
            int8_t q[kPass][kQueryRank];
            float s[kPass][kQueryRank / kUnit], squares[kPass + kRows][kQueryRank / kUnit], inv[kPass + kRows];
        } in;
        struct {
            float p[kPass][kTiles * kTileRows];            // the scores, then the probabilities
            float top[kPass][kTiles], inv[kPass];
        } seen;
    };
    union {
        float query[kPass][kHeadDim];
        float taken[kPass][kLatent];
        struct {
            uint16_t latent[kPass][kLatent];
            Left<4> part[kWarps];
        } out;
    };
    int8_t codes[kPass][kLatent];                          // the query in the latents' space
    float scale[kPass][kKeyGroups];
    uint16_t turned[kPass][kRope];
    float weights[kWarps][kPass][4];
};
static_assert(sizeof(Shared) <= 99 * 1024);
extern __shared__ __align__(16) char shared_memory[];

/// A row's place in a tile, for a tile in shared memory as for one in the ring.
__device__ __forceinline__ void put_code(WindowTile& tile, int row, int col, int code) {
    tile.keys[col / 32][4 * (row & 7) + col % 32 / 8][col % 8 / 4 * 8 + (row >> 3) * 4 + col % 4] = (int8_t) code;
    tile.columns[col / 16][4 * (col & 7) + row / 4][(col >> 3 & 1) * 4 + row % 4] = (uint8_t) (code + 128);
}
__device__ __forceinline__ void put_rope(WindowTile& tile, int row, int col, uint32_t bits) {
    tile.rope[col / 16][4 * (row & 7) + col % 16 / 4][col % 4 / 2 * 4 + (row >> 3) * 2 + col % 2] = (uint16_t) bits;
}

/// run_tiles' entries in shared memory.
struct Queries {
    const Shared& S;
    int n, lane;
    __device__ __forceinline__ uint2 codes(int column) const {
        const int e = lane >> 2;
        return e < n ? *reinterpret_cast<const uint2*>(S.in.q[e] + column + 8 * (lane & 3)) : make_uint2(0u, 0u);
    }
    __device__ __forceinline__ void scales(int unit, float (&s)[2]) const {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 2 * (lane & 3) + i;
            s[i] = e < n ? S.in.s[e][unit] : 0.0f;
        }
    }
};

__global__ void __launch_bounds__(kThreads, 1) heads_kernel(const LatentWeights l, const HeadWeights w, int heads, const Opened o, const Place* at, int T,
                                                            WindowTile* ring, const Act8 out) {
    Shared& S = *reinterpret_cast<Shared*>(shared_memory);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int head = blockIdx.x, first = blockIdx.y * kPass, n = min(T - first, kPass), pos = at->pos;
    const bool stores = head == 0 && first == 0;
    const int own = pos / kTileRows;                       // the first of the launch's own tiles
    const auto ring_tile = [&](int tile) -> WindowTile& { return ring[tile % (kRing / kTileRows)]; };

    // ---- the launch's rows: the pass's queries, and everyone's latents, normed and rounded
#pragma unroll 1
    for (int i = tid; i < kOwnTiles * (int) (sizeof(WindowTile) / 16); i += kThreads) {
        constexpr int kWords = sizeof(WindowTile) / 16;
        reinterpret_cast<uint4*>(S.mine)[i] = reinterpret_cast<const uint4*>(&ring_tile(own + i / kWords))[i % kWords];
    }
    constexpr int kQ = kQueryRank / 32, kL = kLatent / 32;
#pragma unroll 1
    for (int i = warp; i < n * kQ + T * kL; i += kWarps) {
        const bool query = i < n * kQ;
        const int row = query ? i / kQ : (i - n * kQ) / kL, unit = query ? i % kQ : (i - n * kQ) % kL;
        const float v = query ? o.q[(size_t) (first + row) * kQueryRank + 32 * unit + lane] : o.kv[(size_t) row * kKeyRow + 32 * unit + lane];
        const float s = warp_sum(__fmul_rn(v, v));
        if (lane == 0) S.in.squares[query ? row : kPass + row][unit] = s;
    }
    __syncthreads();
    if (tid < kPass + kRows) {
        const bool query = tid < kPass;
        if (query ? tid < n : tid - kPass < T) {
            float s = S.in.squares[tid][0];
#pragma unroll 1
            for (int k = 1; k < (query ? kQ : kL); ++k) s = __fadd_rn(s, S.in.squares[tid][k]);
            S.in.inv[tid] = rsqrtf(__fmaf_rn(s, query ? 1.0f / kQueryRank : 1.0f / kLatent, kNormEps));
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < n * kQ; i += kWarps) {
        const int row = i / kQ, unit = i % kQ;
        const float v = o.q[(size_t) (first + row) * kQueryRank + 32 * unit + lane] * S.in.inv[row] * __ldg(l.q_norm + 32 * unit + lane);
        const Scale s(warp_max(fabsf(v)));
        S.in.q[row][32 * unit + lane] = (int8_t) s.code(v);
        if (lane == 0) S.in.s[row][unit] = s.s;
    }
#pragma unroll 1
    for (int i = warp; i < T * (kKeyGroups + 1); i += kWarps) {
        const int row = i / (kKeyGroups + 1), group = i % (kKeyGroups + 1), p = pos + row, slot = p % kTileRows;
        WindowTile &mine = S.mine[p / kTileRows - own], &stored = ring_tile(p / kTileRows);
        const float* const kv = o.kv + (size_t) row * kKeyRow + group * kKeyGroup;
        if (group == kKeyGroups) {
            const Angle turn(kTurnsWindow, p, lane);
            const float a = kv[2 * lane], b = kv[2 * lane + 1];
            const uint32_t x = bf_bits(turn.first(a, b)), y = bf_bits(turn.second(a, b));
            put_rope(mine, slot, 2 * lane, x), put_rope(mine, slot, 2 * lane + 1, y);
            if (stores) put_rope(stored, slot, 2 * lane, x), put_rope(stored, slot, 2 * lane + 1, y);
            continue;
        }
        float v[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) v[k] = kv[32 * k + lane] * S.in.inv[kPass + row] * __ldg(l.kv_norm + group * kKeyGroup + 32 * k + lane);
        const Scale s(warp_max(fmaxf(fabsf(v[0]), fabsf(v[1]))));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int code = s.code(v[k]), col = group * kKeyGroup + 32 * k + lane;
            put_code(mine, slot, col, code);
            if (stores) put_code(stored, slot, col, code);
        }
        if (lane == 0) {
            mine.scale[group][slot] = s.s;
            if (stores) stored.scale[group][slot] = s.s;
        }
    }
    __syncthreads();

    // ---- the query: q_b, a warp a tile of 16 rows
    {
        constexpr int kCols = kQueryRank / kTileCols;
        TileSums f;
        run_tiles<iq::Q8_0>(f, w.q_b.w + ((size_t) head * kWarps + warp) * kCols * kTileBytes<iq::Q8_0>, nullptr, Queries{S, n, lane}, 0, kCols);
        __syncthreads();   // the codes are read: their place is the query's no more
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int i = 0; i < 2; ++i) S.query[2 * c + i][16 * warp + g + 8 * r] = f.v[r][i];
    }
    __syncthreads();
#pragma unroll 1
    for (int e = warp; e < n; e += kWarps) {
        const Angle turn(kTurnsWindow, pos + first + e, lane);
        const float a = S.query[e][kPlain + 2 * lane], b = S.query[e][kPlain + 2 * lane + 1];
        S.turned[e][2 * lane] = (uint16_t) bf_bits(turn.first(a, b)), S.turned[e][2 * lane + 1] = (uint16_t) bf_bits(turn.second(a, b));
    }
    // ---- its plain values in the latents' space: k_b, a warp a unit of 32 rows
    {
        constexpr int kUnits = kPlain / 16;
        UnitSums f;
        run_units(f, w.k_b + ((size_t) head * kWarps + warp) * kUnits * kUnitBytes, 0, kUnits, [&](int unit) {
            if (g >= n) return make_uint2(0u, 0u);
            const float4 v = *reinterpret_cast<const float4*>(S.query[g] + 16 * unit + 4 * c);
            return make_uint2(bf_bits(v.x) | bf_bits(v.y) << 16, bf_bits(v.z) | bf_bits(v.w) << 16);
        });
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int i = 0; i < 2; ++i) S.taken[2 * c + i][32 * warp + g + 8 * r] = f.v[r][i];
    }
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < n * kKeyGroups; i += kWarps) {
        const int e = i / kKeyGroups, group = i % kKeyGroups;
        const float a = S.taken[e][group * kKeyGroup + lane], b = S.taken[e][group * kKeyGroup + 32 + lane];
        const Scale s(warp_max(fmaxf(fabsf(a), fabsf(b))));
        S.codes[e][group * kKeyGroup + lane] = (int8_t) s.code(a), S.codes[e][group * kKeyGroup + 32 + lane] = (int8_t) s.code(b);
        if (lane == 0) S.scale[e][group] = __fmul_rn(s.s, 1.0f / 16);
    }
    __syncthreads();

    // ---- the scores: a warp a tile at a time
    const int oldest = max(pos + first - kWindow + 1, 0) / kTileRows, tiles = (pos + first + n - 1) / kTileRows - oldest + 1;
    const auto tile_at = [&](int k) -> const WindowTile& { return oldest + k >= own ? S.mine[oldest + k - own] : ring_tile(oldest + k); };
    {
        uint2 q[kLatent / 32], turned[kRope / 16];
        float scale[kKeyGroups][2];
#pragma unroll
        for (int k = 0; k < kLatent / 32; ++k) q[k] = g < n ? *reinterpret_cast<const uint2*>(S.codes[g] + 32 * k + 8 * c) : make_uint2(0u, 0u);
#pragma unroll
        for (int k = 0; k < kRope / 16; ++k) turned[k] = g < n ? *reinterpret_cast<const uint2*>(S.turned[g] + 16 * k + 4 * c) : make_uint2(0u, 0u);
#pragma unroll
        for (int k = 0; k < kKeyGroups; ++k)
#pragma unroll
            for (int i = 0; i < 2; ++i) scale[k][i] = 2 * c + i < n ? S.scale[2 * c + i][k] : 0.0f;
#pragma unroll 1
        for (int k = warp; k < tiles; k += kWarps) {
            const WindowTile& tile = tile_at(k);
            uint4 keys[kLatent / 32], rope[kRope / 16];
            float each[kKeyGroups][2];
#pragma unroll
            for (int s = 0; s < kLatent / 32; ++s) keys[s] = *reinterpret_cast<const uint4*>(tile.keys[s][lane]);
#pragma unroll
            for (int s = 0; s < kRope / 16; ++s) rope[s] = *reinterpret_cast<const uint4*>(tile.rope[s][lane]);
#pragma unroll
            for (int s = 0; s < kKeyGroups; ++s) each[s][0] = tile.scale[s][g], each[s][1] = tile.scale[s][g + 8];
            float v[2][2] = {}, turn[2][2] = {};
#pragma unroll
            for (int s = 0; s < kKeyGroups; ++s) {
                int sum[4];
                mma8(sum, &keys[2 * s].x, q[2 * s]);
                mma8_more(sum, &keys[2 * s + 1].x, q[2 * s + 1]);
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int i = 0; i < 2; ++i) v[r][i] = __fmaf_rn(whole(sum[2 * r + i]), __fmul_rn(each[s][r], scale[s][i]), v[r][i]);
            }
#pragma unroll
            for (int s = 0; s < kRope / 16; ++s) mma_bf16(turn, rope[s], turned[s]);
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int i = 0; i < 2; ++i) S.seen.p[2 * c + i][k * kTileRows + g + 8 * r] = __fmaf_rn(turn[r][i], 1.0f / 16, v[r][i]);
        }
    }
    __syncthreads();

    // ---- the probabilities, a warp two tiles of a row; the sink takes its share of them and gives nothing
    const float sink = __ldg(w.sinks + head);
    const auto sees = [&](int e, int k) {   // whether row e of the pass sees the lane's key of tiles k, k + 1
        const int p = (oldest + k) * kTileRows + lane, row = pos + first + e;
        return k * kTileRows + lane < tiles * kTileRows && p <= row && p > row - kWindow;
    };
#pragma unroll 1
    for (int i = warp; i < n * (kTiles / 2); i += kWarps) {
        const int e = i / (kTiles / 2), k = i % (kTiles / 2) * 2;
        const float top = warp_max(sees(e, k) ? S.seen.p[e][k * kTileRows + lane] : -INFINITY);
        if (lane == 0) S.seen.top[e][k / 2] = top;
    }
    __syncthreads();
    if (tid < n) {
        float top = sink;
#pragma unroll
        for (int k = 0; k < kTiles / 2; ++k) top = fmaxf(top, S.seen.top[tid][k]);
        S.seen.inv[tid] = top;
    }
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < n * (kTiles / 2); i += kWarps) {
        const int e = i / (kTiles / 2), k = i % (kTiles / 2) * 2;
        float& place = S.seen.p[e][k * kTileRows + lane];
        float p = sees(e, k) ? expf(__fsub_rn(place, S.seen.inv[e])) : 0.0f;
        place = p;
#pragma unroll
        for (int d = 8; d; d >>= 1) p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, d));
        if (lane % kTileRows == 0) S.seen.top[e][k + lane / kTileRows] = p;
    }
    __syncthreads();
    if (tid < n) {
        const float top = S.seen.inv[tid];
        float all = S.seen.top[tid][0];
#pragma unroll
        for (int k = 1; k < kTiles; ++k) all = __fadd_rn(all, S.seen.top[tid][k]);
        S.seen.inv[tid] = __fdiv_rn(kLift, __fadd_rn(all, expf(__fsub_rn(sink, top))));
    }
    __syncthreads();

    // ---- the latents' sum: a warp 32 of their columns
    {
        const int group = warp * 32 / kKeyGroup;
        const float inv = g < n ? S.seen.inv[g] : 0.0f;
        float sum[2][2][2] = {}, all = 0.0f;
#pragma unroll 1
        for (int k = 0; k < tiles; ++k) {
            const WindowTile& tile = tile_at(k);
            const uint2 x[2] = {*reinterpret_cast<const uint2*>(tile.columns[2 * warp][lane]), *reinterpret_cast<const uint2*>(tile.columns[2 * warp + 1][lane])};
            const float4 s = *reinterpret_cast<const float4*>(tile.scale[group] + 4 * c);
            const float4 p = g < n ? *reinterpret_cast<const float4*>(S.seen.p[g] + k * kTileRows + 4 * c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint2 b = make_uint2(half2_bits(p.x * inv * s.x, p.z * inv * s.z), half2_bits(p.y * inv * s.y, p.w * inv * s.w));
            all = __fadd_rn(all, __fadd_rn(__fadd_rn(half_low(b.x), half_low(b.y)), __fadd_rn(half_high(b.x), half_high(b.y))));
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const auto even = [](uint32_t v) { return (v & 0x00ff00ffu) | 0x64006400u; };
                mma_f16(sum[i], make_uint4(even(x[i].x), even(x[i].y), even(x[i].x >> 8), even(x[i].y >> 8)), b);
            }
        }
        S.weights[warp][g][c] = all;
        __syncthreads();   // nor are the query's values read any more
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float* const a = S.weights[warp][2 * c + j];
                const float off = __fmul_rn(kOffset, __fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3])));
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    S.out.latent[2 * c + j][32 * warp + 16 * i + 8 * r + g] = (uint16_t) bf_bits(__fmul_rn(__fsub_rn(sum[i][r][j], off), 1.0f / kLift));
            }
    }
    __syncthreads();

    // ---- the value: v_b, two warps a unit of 32 rows, times the output gate
    {
        constexpr int kUnits = kLatent / 16;
        UnitSums f;
        run_units(f, w.v_b + ((size_t) head * (kHeadDim / 32) + warp / 2) * kUnits * kUnitBytes, warp % 2 * (kUnits / 2), kUnits / 2,
                  [&](int unit) { return g < n ? *reinterpret_cast<const uint2*>(S.out.latent[g] + 16 * unit + 4 * c) : make_uint2(0u, 0u); });
        S.out.part[warp].put(f);
    }
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < n * (kHeadDim / 32); i += kWarps) {
        const int e = i / (kHeadDim / 32), unit = i % (kHeadDim / 32);
        const size_t col = ((size_t) (first + e) * heads + head) * kHeadDim + 32 * unit;
        const float v = __fadd_rn(S.out.part[2 * unit].at(lane, e), S.out.part[2 * unit + 1].at(lane, e));
        put_unit(__fmul_rn(v, sigmoid(o.gate[col + lane])), out, col / kUnit);
    }
}

}  // namespace

void window_heads(const LatentWeights& l, const HeadWeights& w, int heads, const Opened& o, const Place* at, int T, WindowTile* ring, const Act8& out,
                  void* stream) {
    static_assert(kLatent % kKeyGroup == 0 && kKeyGroup == 64 && kRing >= kWindow + kRows + 2 * kTileRows && kTiles % 2 == 0);
    require(T >= 1 && T <= kRows && w.q_b.type == iq::Q8_0, "window_heads: rows");
    if (cudaFuncSetAttribute(heads_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Shared)) != cudaSuccess) check_launch("window_heads");
    heads_kernel<<<dim3(heads, (T + kPass - 1) / kPass), kThreads, sizeof(Shared), (cudaStream_t) stream>>>(l, w, heads, o, at, T, ring, out);
    check_launch("window_heads");
}

}  // namespace granite::models::hy_v4_flash
