// src/models/hy_v4_flash/kernels/window.cu - the attention of a sliding layer's heads over a window's rows (granite/models/hy_v4_flash/kernels.hpp).
//
// Two blocks do all of a head, each with half of the latents' columns: the query (q_b), taken into the latents' space (k_b), its scores
// against the last kWindow rows of the ring, their probabilities, the weighted sum of the latents, the value (v_b) times the output gate.
// Every head reads the same ring; what differs, and has to come from memory, is the head's three matrices, and more processors stream
// them faster. The two tell each other, in words of the card's memory (words.cuh), the halves of the query, of each score and of each value.
//
// The heads leave some processors idle, and the memory too while they read the ring from the cache. Blocks of their own make the output gate
// there, which a head only needs in the end: they come first in the launch and wait for nothing, so that whoever waits for them has them.
//
// The ring's rows go in tiles of 16 by their absolute position, and a row's sums go tile by tile, the oldest first: tiles outside its
// window add zeros. So its bits do not depend on the window it came in. The launch's own rows are not in the ring yet when a block
// reads it: each block rounds them itself, into its own copy of the tiles they fall in, and the first head's blocks store them.
//
// The latents' sum has FP16 products: a code x, as a byte x + 128, is the low half of the FP16 value 1152 + x, so that a mask makes
// two of them, and 1152 times the weights' sum comes off in the end.
#include "query.cuh"
#include "words.cuh"

#include <cstddef>

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kWarps = kQueryWarps, kThreads = 32 * kWarps;
constexpr int kTiles = kWindow / kTileRows + 2;            // the most tiles that a pass's rows see
constexpr int kOwnTiles = 2;                               // that a launch's rows fall in
constexpr float kLift = 64.0f;                             // of the probabilities, over FP16's subnormal range
constexpr float kOffset = 1152.0f;
constexpr int kSides = 2;                                  // a head's blocks
constexpr int kCols = kLatent / kSides, kGroups = kKeyGroups / kSides;   // the latents' columns of a block, and their scales
constexpr int kHalfHead = kHeadDim / kSides;               // the query's and the value's rows that it finishes
constexpr int kGateBlocks = 82 - kSides * kHeadsWide / kCards;   // with a processor each, and the heads of a pass
constexpr int kGateParts = 4;                              // of a row's columns, each a warp's
constexpr int kGateTiles = (kHeadsWide / kCards * kHeadDim / kTileRows + kGateBlocks - 1) / kGateBlocks;   // the most tiles of 16 rows of a block

/// What a block tells the other one of its head.
struct Told {
    uint32_t query[kPass][kHalfHead / 2];                  // BF16, two a word
    uint32_t score[kPass][kTiles * kTileRows];
    uint32_t value[kPass][kHalfHead];
};
static_assert(sizeof(Told) == sizeof(uint32_t) * kPass * kToldWords && sizeof(Told) % 16 == 0);

struct Shared {
    WindowTile mine[kOwnTiles];                            // but for the other block's columns
    union {
        struct {
            QueryRows q;
            float squares[kPass + kRows][kQueryRank / kUnit], inv[kPass + kRows];
        } in;
        struct {
            float p[kPass][kTiles * kTileRows];            // the scores, then the probabilities
            float top[kPass][kTiles], inv[kPass];
        } seen;
    };
    union {
        Left<2> tile[kWarps];
        Left<4> unit[kWarps];
    } part;
    uint16_t query[kPass][kPlain], latent[kPass][kCols];   // BF16
    float unturned[kPass][kRope];
    int8_t codes[kPass][kCols];
    float scale[kPass][kGroups];
    uint16_t turned[kPass][kRope];
    float weights[kWarps][kPass][4];
};
struct GateSums {
    Left<2> part[kGateTiles][kGateParts];
    int done[kGateTiles];                                  // of a tile's parts
};
static_assert(sizeof(Shared) <= 99 * 1024 && sizeof(GateSums) <= sizeof(Shared) && kGateTiles <= 32 * kWarps);
extern __shared__ __align__(16) char shared_memory[];

__device__ __forceinline__ void tell(uint32_t* to, uint32_t bits) { *const_cast<volatile uint32_t*>(to) = filled(bits); }
/// A told word's bits, once it is there; empties the word.
__device__ __forceinline__ uint32_t hear(uint32_t* from, uint32_t* abort) {
    volatile uint32_t* const word = from;
    uint32_t w = *word;
    for (Patience wait(abort); w == 0u && wait.more();) w = *word;
    *word = 0u;
    return ~w;
}

/// A row's place in a tile, for a tile in shared memory as for one in the ring.
__device__ __forceinline__ void put_code(WindowTile& tile, int row, int col, int code) {
    tile.keys[col / 32][4 * (row & 7) + col % 32 / 8][col % 8 / 4 * 8 + (row >> 3) * 4 + col % 4] = (int8_t) code;
    tile.columns[col / 16][4 * (col & 7) + row / 4][(col >> 3 & 1) * 4 + row % 4] = (uint8_t) (code + 128);
}
__device__ __forceinline__ void put_rope(WindowTile& tile, int row, int col, uint32_t bits) {
    tile.rope[col / 16][4 * (row & 7) + col % 16 / 4][col % 4 / 2 * 4 + (row >> 3) * 2 + col % 2] = (uint16_t) bits;
}

/// A gate block's: every kGateBlocks-th tile of 16 rows, a warp a part of its columns. The last of a tile's warps adds the parts up.
template <int TY>
__device__ __forceinline__ void gate_rows(GateSums& S, const uint8_t* w, int heads, const Act8& x, int T, uint32_t* words) {
    constexpr int kAcross = kEmbd / kTileCols, kEach = kAcross / kGateParts;
    static_assert(iq::Grid<TY>::kWords == 0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cols = heads * kHeadDim;
    if (tid < kGateTiles) S.done[tid] = 0;
    __syncthreads();
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
#pragma unroll 1
        for (int i = warp;; i += kWarps) {
            const int mine = i / kGateParts, part = i % kGateParts, tile = blockIdx.x + mine * kGateBlocks;
            if (tile >= cols / kTileRows) break;
            TileSums f;
            run_tiles<TY>(f, w + (size_t) tile * kAcross * kTileBytes<TY>, nullptr, entries(x, kEmbd, lane, [&](int e) { return e < n ? first + e : -1; }), part * kEach, kEach);
            S.part[mine][part].put(f);
            __syncwarp();
            __threadfence_block();
            const int before = __shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(&S.done[mine], 1) : 0, 0);
            if (before != kGateParts - 1) continue;
            __threadfence_block();
            if (lane == 0) S.done[mine] = 0;
#pragma unroll 1
            for (int j = lane; j < kTileRows * n; j += 32) {
                float v = S.part[mine][0].at(j % kTileRows, j / kTileRows);
#pragma unroll
                for (int p = 1; p < kGateParts; ++p) v = __fadd_rn(v, S.part[mine][p].at(j % kTileRows, j / kTileRows));
                tell(words + (size_t) (first + j / kTileRows) * cols + tile * kTileRows + j % kTileRows, __float_as_uint(v));
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kThreads, 1) heads_kernel(const LatentWeights l, const HeadWeights w, int heads, const Opened o, const Act8 x, const Place* at, int T,
                                                            WindowTile* ring, const Act8 out, Told* told, uint32_t* gate, uint32_t* abort) {
    if (blockIdx.x < kGateBlocks) {
        GateSums& sums = *reinterpret_cast<GateSums*>(shared_memory);
#define GRANITE_HY_CASE(TY) if (w.gate.type == iq::TY) gate_rows<iq::TY>(sums, w.gate.w, heads, x, T, gate);
        GRANITE_HY_GATE_TYPES(GRANITE_HY_CASE)
#undef GRANITE_HY_CASE
        return;
    }
    Shared& S = *reinterpret_cast<Shared*>(shared_memory);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int block = blockIdx.x - kGateBlocks, side = block % kSides, head = block / kSides % heads, first = block / kSides / heads * kPass;
    const int n = min(T - first, kPass), pos = at->pos;
    const bool stores = head == 0 && first == 0;
    const int own = pos / kTileRows;                       // the first of the launch's own tiles
    const auto ring_tile = [&](int tile) -> WindowTile& { return ring[tile % (kRing / kTileRows)]; };
    Told* const both = told + block / kSides * kSides;
    Told &to = both[side], &from = both[1 - side];

    // The head's matrices are most of what a block waits for: the first of each are on their way while the warps do what comes before.
    constexpr int kAcross = kQueryRank / kTileCols, kPlainUnits = kPlain / 16, kValueUnits = kLatent / 16 / kSides;

    // ---- the launch's rows: the pass's queries, and everyone's latents, normed and rounded
    const auto bring = [&](size_t offset, int words) {     // of the own tiles, 16 bytes a word
#pragma unroll 1
        for (int i = tid; i < kOwnTiles * words; i += kThreads)
            reinterpret_cast<uint4*>(reinterpret_cast<char*>(&S.mine[i / words]) + offset)[i % words] =
                reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(&ring_tile(own + i / words)) + offset)[i % words];
    };
    constexpr int kKeyBytes = sizeof(WindowTile::keys) / kSides, kColumnBytes = sizeof(WindowTile::columns) / kSides;
    bring(offsetof(WindowTile, keys) + side * kKeyBytes, kKeyBytes / 16);
    bring(offsetof(WindowTile, columns) + side * kColumnBytes, kColumnBytes / 16);
    bring(offsetof(WindowTile, scale), sizeof(WindowTile::scale) / 16);
    if (side == 1) bring(offsetof(WindowTile, rope), sizeof(WindowTile::rope) / 16);
    constexpr int kQ = kQueryRank / 32, kL = kLatent / 32;
#pragma unroll 1
    for (int i = warp; i < n * kQ + T * kL; i += kWarps) {
        const bool query = i < n * kQ;
        const int row = query ? i / kQ : (i - n * kQ) / kL, unit = query ? i % kQ : (i - n * kQ) % kL;
        const float v = query ? o.q[(size_t) (first + row) * kQueryRank + 32 * unit + lane] : o.kv[(size_t) row * kKeyRow + 32 * unit + lane];
        const float s = warp_sum(__fmul_rn(v, v));
        if (lane == 0) S.in.squares[query ? row : kPass + row][unit] = s;
    }
    TilesAsked q_b(w.q_b.w + ((size_t) (head * kSides + side) * (kHalfHead / kTileRows) + warp / 2) * kAcross * kTileBytes<iq::Q8_0>, warp % 2 * (kAcross / 2), kAcross / 2);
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
    round_queries(S.in.q, o.q + (size_t) first * kQueryRank, S.in.inv, l.q_norm, n);
#pragma unroll 1
    for (int i = warp; i < T * (kGroups + side); i += kWarps) {   // the second block's have the rope part after them
        const int row = i / (kGroups + side), k = i % (kGroups + side), group = side * kGroups + k, p = pos + row, slot = p % kTileRows;
        WindowTile &mine = S.mine[p / kTileRows - own], &stored = ring_tile(p / kTileRows);
        const float* const kv = o.kv + (size_t) row * kKeyRow + group * kKeyGroup;
        if (k == kGroups) {
            const Angle turn(kTurnsWindow, p + at->shift, lane);
            const float a = kv[2 * lane], b = kv[2 * lane + 1];
            const uint32_t x = bf_bits(turn.first(a, b)), y = bf_bits(turn.second(a, b));
            put_rope(mine, slot, 2 * lane, x), put_rope(mine, slot, 2 * lane + 1, y);
            if (stores) put_rope(stored, slot, 2 * lane, x), put_rope(stored, slot, 2 * lane + 1, y);
            continue;
        }
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) v[j] = kv[32 * j + lane] * S.in.inv[kPass + row] * __ldg(l.kv_norm + group * kKeyGroup + 32 * j + lane);
        const Scale s(warp_max(fmaxf(fabsf(v[0]), fabsf(v[1]))));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int code = s.code(v[j]), col = group * kKeyGroup + 32 * j + lane;
            put_code(mine, slot, col, code);
            if (stores) put_code(stored, slot, col, code);
        }
        if (lane == 0) {
            mine.scale[group][slot] = s.s;
            if (stores) stored.scale[group][slot] = s.s;
        }
    }
    __syncthreads();

    // ---- the query: q_b, two warps a tile of 16 rows; its last kRope rows turned are the second block's alone
    {
        TileSums f;
        q_b.run(f, QueryEntries{S.in.q, n, lane});
        S.part.tile[warp].put(f);
    }
    UnitsAsked k_b(w.k_b + ((size_t) (head * kSides + side) * (kCols / 32) + warp / 2) * kPlainUnits * kUnitBytes, warp % 2 * (kPlainUnits / 2), kPlainUnits / 2);
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < n * (kHalfHead / 32); i += kWarps) {
        const int e = i / (kHalfHead / 32), r = i % (kHalfHead / 32) * 32 + lane, row = side * kHalfHead + r;
        const float v = __fadd_rn(S.part.tile[r / kTileRows * 2].at(r % kTileRows, e), S.part.tile[r / kTileRows * 2 + 1].at(r % kTileRows, e));
        if (row < kPlain) S.query[e][row] = (uint16_t) bf_bits(v);
        else S.unturned[e][row - kPlain] = v;
    }
    __syncthreads();
    {
        constexpr int kWords[kSides] = {kHalfHead / 2, (kPlain - kHalfHead) / 2};
        static_assert(kWords[0] % 32 == 0 && kWords[1] % 32 == 0);
        const int tells = kWords[side] / 32, hears = kWords[1 - side] / 32;
#pragma unroll 1
        for (int i = warp; i < n * tells; i += kWarps) {
            const int e = i / tells, k = i % tells * 32 + lane;
            tell(&to.query[e][k], reinterpret_cast<const uint32_t*>(S.query[e])[side * (kHalfHead / 2) + k]);
        }
        if (side == 1) {
#pragma unroll 1
            for (int e = warp; e < n; e += kWarps) {
                const Angle turn(kTurnsWindow, pos + at->shift + first + e, lane);
                const float a = S.unturned[e][2 * lane], b = S.unturned[e][2 * lane + 1];
                S.turned[e][2 * lane] = (uint16_t) bf_bits(turn.first(a, b)), S.turned[e][2 * lane + 1] = (uint16_t) bf_bits(turn.second(a, b));
            }
        }
#pragma unroll 1
        for (int i = warp; i < n * hears; i += kWarps) {
            const int e = i / hears, k = i % hears * 32 + lane;
            reinterpret_cast<uint32_t*>(S.query[e])[(1 - side) * (kHalfHead / 2) + k] = hear(&from.query[e][k], abort);
        }
    }
    __syncthreads();
    const auto unit_sum = [&](int unit, int e) { return __fadd_rn(S.part.unit[2 * unit].at(lane, e), S.part.unit[2 * unit + 1].at(lane, e)); };
    {   // k_b, two warps a unit of 32 rows
        UnitSums f;
        k_b.run(f, [&](int unit) { return g < n ? *reinterpret_cast<const uint2*>(S.query[g] + 16 * unit + 4 * c) : make_uint2(0u, 0u); });
        S.part.unit[warp].put(f);
    }
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < n * kGroups; i += kWarps) {
        const int e = i / kGroups, group = i % kGroups;
        const float a = unit_sum(2 * group, e), b = unit_sum(2 * group + 1, e);
        const Scale s(warp_max(fmaxf(fabsf(a), fabsf(b))));
        S.codes[e][group * kKeyGroup + lane] = (int8_t) s.code(a), S.codes[e][group * kKeyGroup + 32 + lane] = (int8_t) s.code(b);
        if (lane == 0) S.scale[e][group] = __fmul_rn(s.s, 1.0f / 16);
    }
    __syncthreads();

    // ---- the scores: a warp a tile at a time, over the block's columns, the second block's with the rope part; then the other's on top
    const int oldest = max(pos + first - kWindow + 1, 0) / kTileRows, tiles = (pos + first + n - 1) / kTileRows - oldest + 1;
    const auto tile_at = [&](int k) -> const WindowTile& { return oldest + k >= own ? S.mine[oldest + k - own] : ring_tile(oldest + k); };
    {
        uint2 q[kCols / 32], turned[kRope / 16];
        float scale[kGroups][2];
#pragma unroll
        for (int k = 0; k < kCols / 32; ++k) q[k] = g < n ? *reinterpret_cast<const uint2*>(S.codes[g] + 32 * k + 8 * c) : make_uint2(0u, 0u);
#pragma unroll
        for (int k = 0; k < kRope / 16; ++k) turned[k] = side == 1 && g < n ? *reinterpret_cast<const uint2*>(S.turned[g] + 16 * k + 4 * c) : make_uint2(0u, 0u);
#pragma unroll
        for (int k = 0; k < kGroups; ++k)
#pragma unroll
            for (int i = 0; i < 2; ++i) scale[k][i] = 2 * c + i < n ? S.scale[2 * c + i][k] : 0.0f;
#pragma unroll 1
        for (int k = warp; k < tiles; k += kWarps) {
            const WindowTile& tile = tile_at(k);
            uint4 keys[kCols / 32], rope[kRope / 16];
            float each[kGroups][2];
#pragma unroll
            for (int s = 0; s < kCols / 32; ++s) keys[s] = *reinterpret_cast<const uint4*>(tile.keys[side * (kCols / 32) + s][lane]);
            if (side == 1) {
#pragma unroll
                for (int s = 0; s < kRope / 16; ++s) rope[s] = *reinterpret_cast<const uint4*>(tile.rope[s][lane]);
            }
#pragma unroll
            for (int s = 0; s < kGroups; ++s) each[s][0] = tile.scale[side * kGroups + s][g], each[s][1] = tile.scale[side * kGroups + s][g + 8];
            float v[2][2] = {}, turn[2][2] = {};
#pragma unroll
            for (int s = 0; s < kGroups; ++s) {
                int sum[4];
                mma8(sum, &keys[2 * s].x, q[2 * s]);
                mma8_more(sum, &keys[2 * s + 1].x, q[2 * s + 1]);
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int i = 0; i < 2; ++i) v[r][i] = __fmaf_rn(whole(sum[2 * r + i]), __fmul_rn(each[s][r], scale[s][i]), v[r][i]);
            }
            if (side == 1) {
#pragma unroll
                for (int s = 0; s < kRope / 16; ++s) mma_bf16(turn, rope[s], turned[s]);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int i = 0; i < 2; ++i) S.seen.p[2 * c + i][k * kTileRows + g + 8 * r] = __fmaf_rn(turn[r][i], 1.0f / 16, v[r][i]);
        }
    }
    UnitsAsked v_b(w.v_b + ((size_t) head * (kHeadDim / 32) + warp / 2) * (kLatent / 16) * kUnitBytes, side * kValueUnits + warp % 2 * (kValueUnits / 2), kValueUnits / 2);
    __syncthreads();
    {
        const int words = tiles * (kTileRows / 4);
#pragma unroll 1
        for (int i = tid; i < n * words; i += kThreads) {
            const uint4 v = reinterpret_cast<const uint4*>(S.seen.p[i / words])[i % words];
            bk::ll_send(to.score[i / words] + 4 * (i % words), make_uint4(filled(v.x), filled(v.y), filled(v.z), filled(v.w)));
        }
#pragma unroll 1
        for (int i = tid; i < n * words; i += kThreads) {
            uint32_t* const heard = from.score[i / words] + 4 * (i % words);
            const uint4 v = take_words(heard, abort);
            bk::ll_send(heard, make_uint4(0u, 0u, 0u, 0u));
            float4& p = reinterpret_cast<float4*>(S.seen.p[i / words])[i % words];
            p = make_float4(__fadd_rn(p.x, __uint_as_float(~v.x)), __fadd_rn(p.y, __uint_as_float(~v.y)), __fadd_rn(p.z, __uint_as_float(~v.z)),
                            __fadd_rn(p.w, __uint_as_float(~v.w)));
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

    // ---- the latents' sum: a warp 16 of their columns
    {
        const int column = side * (kCols / 16) + warp, group = column * 16 / kKeyGroup;
        const float inv = g < n ? S.seen.inv[g] : 0.0f;
        float sum[2][2] = {}, all = 0.0f;
        struct Cells {
            uint2 x;
            float4 s;
        };
        const auto cells = [&](int k) {
            const WindowTile& tile = tile_at(k);
            return Cells{*reinterpret_cast<const uint2*>(tile.columns[column][lane]), *reinterpret_cast<const float4*>(tile.scale[group] + 4 * c)};
        };
        constexpr int kSoon = 8;   // tiles on their way to a lane
        Cells soon[kSoon];
#pragma unroll
        for (int j = 0; j < kSoon; ++j)
            if (j < tiles) soon[j] = cells(j);
#pragma unroll 1
        for (int from_tile = 0; from_tile < tiles; from_tile += kSoon)
#pragma unroll
            for (int j = 0; j < kSoon; ++j) {
                const int k = from_tile + j;
                if (k >= tiles) break;
                const uint2 x = soon[j].x;
                const float4 s = soon[j].s;
                const float4 p = g < n ? *reinterpret_cast<const float4*>(S.seen.p[g] + k * kTileRows + 4 * c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const uint2 b = make_uint2(half2_bits(p.x * inv * s.x, p.z * inv * s.z), half2_bits(p.y * inv * s.y, p.w * inv * s.w));
                all = __fadd_rn(all, __fadd_rn(__fadd_rn(half_low(b.x), half_low(b.y)), __fadd_rn(half_high(b.x), half_high(b.y))));
                const auto even = [](uint32_t v) { return (v & 0x00ff00ffu) | 0x64006400u; };
                mma_f16(sum, make_uint4(even(x.x), even(x.y), even(x.x >> 8), even(x.y >> 8)), b);
                if (k + kSoon < tiles) soon[j] = cells(k + kSoon);
            }
        S.weights[warp][g][c] = all;
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float* const a = S.weights[warp][2 * c + j];
            const float off = __fmul_rn(kOffset, __fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3])));
#pragma unroll
            for (int r = 0; r < 2; ++r)
                S.latent[2 * c + j][16 * warp + 8 * r + g] = (uint16_t) bf_bits(__fmul_rn(__fsub_rn(sum[r][j], off), 1.0f / kLift));
        }
    }
    __syncthreads();

    // ---- the value: v_b over the block's columns, two warps a unit of 32 rows; then the other's on top, times the output gate
    {
        UnitSums f;
        v_b.run(f, [&](int unit) { return g < n ? *reinterpret_cast<const uint2*>(S.latent[g] + 16 * (unit - side * kValueUnits) + 4 * c) : make_uint2(0u, 0u); });
        S.part.unit[warp].put(f);
    }
    __syncthreads();
    constexpr int kEnds = kHalfHead / 32;                  // the units that a block finishes
#pragma unroll 1
    for (int i = warp; i < n * kEnds; i += kWarps) tell(&to.value[i / kEnds][i % kEnds * 32 + lane], __float_as_uint(unit_sum((1 - side) * kEnds + i % kEnds, i / kEnds)));
#pragma unroll 1
    for (int i = warp; i < n * kEnds; i += kWarps) {
        const int e = i / kEnds, unit = side * kEnds + i % kEnds;
        const size_t col = ((size_t) (first + e) * heads + head) * kHeadDim + 32 * unit;
        const float v = __fadd_rn(unit_sum(unit, e), __uint_as_float(hear(&from.value[e][i % kEnds * 32 + lane], abort)));
        put_unit(__fmul_rn(v, sigmoid(__uint_as_float(hear(gate + col + lane, abort)))), out, col / kUnit);
    }
}

}  // namespace

void window_heads(const LatentWeights& l, const HeadWeights& w, int heads, const Opened& o, const Act8& x, const Place* at, int T, WindowTile* ring, const Act8& out,
                  uint32_t* told, uint32_t* abort, void* stream) {
    static_assert(kLatent % kKeyGroup == 0 && kKeyGroup == 64 && kRing >= kWindow + kRows + 2 * kTileRows && kTiles % 2 == 0);
    require(T >= 1 && T <= kRows && heads <= kHeadsWide / kCards && w.q_b.type == iq::Q8_0, "window_heads: rows");
    bool known = false;
#define GRANITE_HY_CASE(TY) known = known || w.gate.type == iq::TY;
    GRANITE_HY_GATE_TYPES(GRANITE_HY_CASE)
#undef GRANITE_HY_CASE
    require(known, "window_heads: no kernel for the gate's type");
    if (cudaFuncSetAttribute(heads_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Shared)) != cudaSuccess) check_launch("window_heads");
    heads_kernel<<<kGateBlocks + kSides * heads * ((T + kPass - 1) / kPass), kThreads, sizeof(Shared), (cudaStream_t) stream>>>(
        l, w, heads, o, x, at, T, ring, out, reinterpret_cast<Told*>(told), told + (size_t) 2 * kRows * heads * kToldWords, abort);
    check_launch("window_heads");
}

}  // namespace granite::models::hy_v4_flash
