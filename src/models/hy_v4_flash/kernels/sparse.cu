// src/models/hy_v4_flash/kernels/sparse.cu - the attention of a sparse layer over a window's rows (granite/models/hy_v4_flash/kernels.hpp).
//
// The first launch has a block for each thing the rows' products lead to: a head's query, two of the indexer's units of 32 rows (the
// halves of a head's query), the indexer's weights, the rows' latents into the cache, the pools they complete. The matrices are what takes time,
// and a processor each streams them.
//
// A row then reads its own list of pools, 16 a part, and a block has a part for all of the heads: they are the eight columns of a
// product, twice, and read the rows once. The parts of a row depend on its list alone, so its bits do not depend on the window it
// came in. A part leaves the mean of its latents by its own probabilities; its top score and its sum weigh it against the others.
// The parts leave some processors idle, all along or in their last round, and read little: blocks after them make the output gate there.
#include "gate.cuh"
#include "query.cuh"
#include "words.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kWarps = kQueryWarps, kThreads = 32 * kWarps;
constexpr int kHeads = kHeadsSparse / kCards;

__device__ __forceinline__ float inverse_rms(float squares, int n) { return rsqrtf(__fmaf_rn(squares, 1.0f / n, kNormEps)); }

// ---- the queries, and what the rows leave behind ----

constexpr int kIndexBlocks = 2 * kIndexHeads, kWeightHeads = 4, kWeightBlocks = kIndexHeads / kWeightHeads;

struct HeadMemory {
    QueryRows rows;
    union {
        float squares[kPass][kQueryRank / 32];
        float query[kPass][kHeadDim];
        float taken[kPass][kLatent];
    };
    float inv[kPass];
    Query q;
};
struct IndexMemory {
    uint16_t x[kPass][kQueryRank];
    float squares[kPass][kQueryRank / 32], inv[kPass];
    Left<4> part[2][kWarps / 2];
};
struct PoolMemory {
    uint16_t x[kRows][kIndexDim];
    float squares[kRows][kIndexDim / 32], inv[kRows];
    float own[kRows][2][kIndexDim];                         // the rows' values and gates
    float pooled[kRows / kPool][kIndexDim];
};

/// inv[e] of rows q [n][COLS], through squares [n][COLS / 32].
template <int COLS, int N>
__device__ __forceinline__ void norms(const float* q, int n, float (&squares)[N][COLS / 32], float (&inv)[N]) {
    constexpr int kUnits = COLS / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#pragma unroll 1
    for (int i = warp; i < n * kUnits; i += kWarps) {
        const float v = q[(size_t) 32 * i + lane], s = warp_sum(__fmul_rn(v, v));
        if (lane == 0) squares[i / kUnits][i % kUnits] = s;
    }
    __syncthreads();
    if (tid < n) {
        float s = squares[tid][0];
#pragma unroll 1
        for (int k = 1; k < kUnits; ++k) s = __fadd_rn(s, squares[tid][k]);
        inv[tid] = inverse_rms(s, COLS);
    }
    __syncthreads();
}

__device__ __forceinline__ void head_block(HeadMemory& S, const LatentWeights& l, const HeadWeights& w, int head, const Opened& o, int pos, int T, const SparseWork& k) {
    const int tid = threadIdx.x;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
        const float* const q = o.q + (size_t) first * kQueryRank;
        norms<kQueryRank>(q, n, S.squares, S.inv);
        round_queries(S.rows, q, S.inv, l.q_norm, n);
        __syncthreads();
        head_queries(S.q, S.rows, S.query, S.taken, w, kTurnsSparse, head, pos + first, n);
#pragma unroll 1
        for (int i = tid; i < n * kLatent / 16; i += kThreads) {
            const int e = i / (kLatent / 16), at = i % (kLatent / 16);
            const size_t to = (size_t) (first + e) * kHeads + head;
            reinterpret_cast<uint4*>(k.codes + to * kLatent)[at] = reinterpret_cast<const uint4*>(S.q.codes[e])[at];
            if (at < kRope / 8) reinterpret_cast<uint4*>(k.turned + to * kRope)[at] = reinterpret_cast<const uint4*>(S.q.turned[e])[at];
            if (at < kKeyGroups) k.scale[to * kKeyGroups + at] = S.q.scale[e][at];
        }
        __syncthreads();
    }
}

// Two units of 32 rows: a half of an indexer head's query.
__device__ __forceinline__ void index_block(IndexMemory& S, const LatentWeights& l, const IndexWeights& x, int block, const Opened& o, int pos, int T,
                                            const SparseWork& k) {
    constexpr int kUnits = kQueryRank / 16, kSplit = kWarps / 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, head = block / 2, half = block % 2;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
        const float* const q = o.q + (size_t) first * kQueryRank;
        norms<kQueryRank>(q, n, S.squares, S.inv);
#pragma unroll 1
        for (int i = tid; i < n * kQueryRank; i += kThreads) {
            const int e = i / kQueryRank, c = i % kQueryRank;
            S.x[e][c] = (uint16_t) bf_bits(q[i] * S.inv[e] * __ldg(l.q_norm + c));
        }
        __syncthreads();
        UnitSums f;
        run_units(f, x.query + (size_t) (2 * block + warp / kSplit) * kUnits * kUnitBytes, warp % kSplit * (kUnits / kSplit), kUnits / kSplit,
                  [&](int unit) { return (lane >> 2) < n ? *reinterpret_cast<const uint2*>(S.x[lane >> 2] + 16 * unit + 4 * (lane & 3)) : make_uint2(0u, 0u); });
        S.part[warp / kSplit][warp % kSplit].put(f);
        __syncthreads();
#pragma unroll 1
        for (int i = warp; i < 2 * n; i += kWarps) {
            const int e = i >> 1, unit = i & 1;
            const auto sum = [&](int r) {
                float v = S.part[unit][0].at(r, e);
#pragma unroll
                for (int p = 1; p < kSplit; ++p) v = __fadd_rn(v, S.part[unit][p].at(r, e));
                return v;
            };
            float v = sum(lane);
            if (half == 1) {
                const Angle turn(kTurnsSparse, pos + first + e, 16 * unit + lane / 2);
                const float other = __shfl_xor_sync(0xffffffffu, v, 1);
                v = lane & 1 ? turn.second(other, v) : turn.first(v, other);
            }
            const Scale s(warp_max(fabsf(v)));
            const size_t to = (size_t) (first + e) * kIndexHeads + head;
            k.index[to * kIndexDim + 64 * half + 32 * unit + lane] = (int8_t) s.code(v);
            if (lane == 0) k.index_scale[to * (kIndexDim / 32) + 2 * half + unit] = s.s;
        }
        __syncthreads();
    }
}

// The weights of kWeightHeads of the indexer's heads, four warps a head.
__device__ __forceinline__ void weight_block(float (&part)[kRows][kWarps], const IndexWeights& x, int block, const uint16_t* b, int T, const SparseWork& k) {
    constexpr int kSplit = kWarps / kWeightHeads, kUnits = kEmbd / 32 / kSplit;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, head = block * kWeightHeads + warp / kSplit, at = warp % kSplit * kUnits * 32 + lane;
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
#pragma unroll 4
        for (int u = 0; u < kUnits; ++u) s = __fmaf_rn(__ldg(x.weight + (size_t) head * kEmbd + at + 32 * u), bf(__ldg(b + (size_t) t * kEmbd + at + 32 * u)), s);
        s = warp_sum(s);
        if (lane == 0) part[t][warp] = s;
    }
    __syncthreads();
    if (tid < T * kWeightHeads) {
        const int t = tid / kWeightHeads, h = tid % kWeightHeads;
        const float* const p = part[t] + h * kSplit;
        static_assert(kSplit == 4 && kIndexDim * kIndexHeads == 2048);
        constexpr float kInverseRoot = 0.022097086912079608f;   // 1 / sqrt(2048)
        k.index_weight[t * kIndexHeads + block * kWeightHeads + h] = __fmul_rn(__fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3])), kInverseRoot);
    }
}

/// The smallest FP16 value that is not below x >= 0.
__device__ __forceinline__ uint32_t half_above(float x) {
    const uint32_t h = bk::half_bits(x);
    return h + (bk::half_value(h) < x);
}

// The rows' latents and keys into the cache, from its row `first` on.
__device__ __forceinline__ void latent_block(float (&squares)[kRows][kKeyRow / 32], float (&inv)[kRows], const LatentWeights& l, const float* kv, int pos, int T,
                                             const SparseCache& cache, size_t first) {
    constexpr int kUnits = kLatent / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#pragma unroll 1
    for (int i = warp; i < T * kUnits; i += kWarps) {
        const float v = kv[(size_t) (i / kUnits) * kKeyRow + i % kUnits * 32 + lane], s = warp_sum(__fmul_rn(v, v));
        if (lane == 0) squares[i / kUnits][i % kUnits] = s;
    }
    __syncthreads();
    if (tid < T) {
        float s = squares[tid][0];
#pragma unroll 1
        for (int k = 1; k < kUnits; ++k) s = __fadd_rn(s, squares[tid][k]);
        inv[tid] = inverse_rms(s, kLatent);
    }
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < T * (kKeyGroups + 1); i += kWarps) {
        const int row = i / (kKeyGroups + 1), group = i % (kKeyGroups + 1);
        const size_t p = first + row;
        const float* const from = kv + (size_t) row * kKeyRow + group * kKeyGroup;
        if (group == kKeyGroups) {
            const Angle turn(kTurnsSparse, pos + row, lane);
            const float a = from[2 * lane], b = from[2 * lane + 1];
            *reinterpret_cast<uint32_t*>(basin_rope(cache, p) + 2 * lane) = bf_bits(turn.first(a, b)) | bf_bits(turn.second(a, b)) << 16;
            continue;
        }
        float v[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) v[k] = from[32 * k + lane] * inv[row] * __ldg(l.kv_norm + group * kKeyGroup + 32 * k + lane);
        const uint32_t bits = half_above(__fmul_rn(warp_max(fmaxf(fabsf(v[0]), fabsf(v[1]))), 1.0f / 127.0f));
        const float s = bk::half_value(bits), over = s == 0.0f ? 0.0f : __fdiv_rn(1.0f, s);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int q;
            asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q) : "f"(__fmul_rn(v[k], over)));
            basin_latent(cache, p)[group * kKeyGroup + 32 * k + lane] = (int8_t) q;
        }
        if (lane == 0) basin_scale(cache, p)[group] = (uint16_t) bits;
    }
}

// The rows' index keys, and the pools whose last row is one of them: a mean of the four rows' values by the softmax of their gates. A pool
// turns by its first row's position.
__device__ __forceinline__ void pool_block(PoolMemory& S, const IndexWeights& x, const float* key, const Place& at, int T, const SparseCache& c) {
    const int pos = at.pos;
    constexpr int kUnits = kIndexDim / 16, kTiles = kIndexDim / 32;
    static_assert(kWarps == 2 * kTiles * (kRows / kPass) && kTail >= kRows + kPool);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2;
    norms<kIndexDim>(key, T, S.squares, S.inv);
#pragma unroll 1
    for (int i = tid; i < T * kIndexDim; i += kThreads)
        S.x[i / kIndexDim][i % kIndexDim] = (uint16_t) bf_bits(key[i] * S.inv[i / kIndexDim] * __ldg(x.key_norm + i % kIndexDim));
    __syncthreads();
    {
        const int first = warp / (2 * kTiles) * kPass, gate = warp / kTiles % 2, tile = warp % kTiles;
        UnitSums f;
        run_units(f, (gate ? x.gate : x.value) + (size_t) tile * kUnits * kUnitBytes, 0, kUnits, [&](int unit) {
            return first + g < T ? *reinterpret_cast<const uint2*>(S.x[first + g] + 16 * unit + 4 * (lane & 3)) : make_uint2(0u, 0u);
        });
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = first + 2 * (lane & 3) + i;
            if (row >= T) continue;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int col = 32 * tile + g + 8 * r;
                const float v = gate ? __fadd_rn(f.v[r][i], __ldg(x.place + (pos + row) % kPool * kIndexDim + col)) : f.v[r][i];
                S.own[row][gate][col] = v;
                c.tail[((size_t) ((pos + row) % kTail) * 2 + gate) * kIndexDim + col] = v;
            }
        }
    }
    __syncthreads();
    const int oldest = pos / kPool, pools = (pos + T) / kPool - oldest;   // that are complete now, and were not
#pragma unroll 1
    for (int i = warp; i < pools * kTiles; i += kWarps) {
        const int pool = i / kTiles, col = i % kTiles * 32 + lane;
        float v[kPool], e[kPool];
#pragma unroll
        for (int k = 0; k < kPool; ++k) {
            const int p = (oldest + pool) * kPool + k;
            const float* const from = p >= pos ? S.own[p - pos][0] : c.tail + (size_t) (p % kTail) * 2 * kIndexDim;
            v[k] = from[col], e[k] = from[kIndexDim + col];
        }
        const float top = fmaxf(fmaxf(e[0], e[1]), fmaxf(e[2], e[3]));
        float all = 0.0f, sum = 0.0f;
#pragma unroll
        for (int k = 0; k < kPool; ++k) {
            const float a = expf(__fsub_rn(e[k], top));
            all = __fadd_rn(all, a), sum = __fmaf_rn(a, v[k], sum);
        }
        S.pooled[pool][col] = __fdiv_rn(sum, all);
    }
    __syncthreads();
    norms<kIndexDim>(S.pooled[0], pools, S.squares, S.inv);
#pragma unroll 1
    for (int i = warp; i < pools * 2; i += kWarps) {   // a half of a key, a pair of values a lane
        const int pool = i >> 1, half = i & 1, number = oldest + pool, slot = number % kTileRows;
        PoolTile& tile = *basin_pool(c, number);
        const float* const from = S.pooled[pool] + 64 * half + 2 * lane;
        const float* const norm = x.norm + 64 * half + 2 * lane;
        float a = from[0] * S.inv[pool] * __ldg(norm), b = from[1] * S.inv[pool] * __ldg(norm + 1);
        if (half) {
            const int row = number * kPool + at.shift;
            const Angle turn(kTurnsSparse, number * kPool < pos ? at.open : RopePos{row, row, row}, lane);
            const float y = turn.second(a, b);
            a = turn.first(a, b), b = y;
        }
        const Scale s(warp_max(fmaxf(fabsf(a), fabsf(b))));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int col = 64 * half + 2 * lane + k;
            tile.keys[col / 32][4 * (slot & 7) + col % 32 / 8][col % 8 / 4 * 8 + (slot >> 3) * 4 + col % 4] = (int8_t) s.code(k ? b : a);
        }
        if (lane == 0) tile.scale[half][slot] = s.s;
    }
}

__global__ void __launch_bounds__(kThreads, 1) open_kernel(const LatentWeights l, const HeadWeights w, const IndexWeights x, const Opened o,
                                                           const uint16_t* __restrict__ b, const Place* at, int T, const SparseCache c, const SparseWork k) {
    __shared__ union Memory {
        HeadMemory head;
        IndexMemory index;
        float weights[kRows][kWarps];
        struct {
            float squares[kRows][kKeyRow / 32], inv[kRows];
        } latent;
        PoolMemory pool;
        __device__ Memory() {}
    } S;
    const int turned = at->pos + at->shift;                // the first row's rotary position
    int block = blockIdx.x;
    if (block < kHeads) return head_block(S.head, l, w, block, o, turned, T, k);
    if ((block -= kHeads) < kIndexBlocks) return index_block(S.index, l, x, block, o, turned, T, k);
    if ((block -= kIndexBlocks) < kWeightBlocks) return weight_block(S.weights, x, block, b, T, k);
    if (block == kWeightBlocks) return latent_block(S.latent.squares, S.latent.inv, l, o.kv, turned, T, c, (size_t) at->pos);
    pool_block(S.pool, x, o.key, *at, T, c);
}

// A draft block's: its rows' latents stay among themselves, and its rows all read what the row before them did.
__global__ void __launch_bounds__(kThreads, 1) draft_open_kernel(const LatentWeights l, const HeadWeights w, const Opened o, const int32_t* __restrict__ picked,
                                                                 const DraftPlace* at, int T, const LatentRows own, const SparseWork k) {
    __shared__ union Memory {
        HeadMemory head;
        struct {
            float squares[kRows][kKeyRow / 32], inv[kRows];
        } latent;
        __device__ Memory() {}
    } S;
    if (blockIdx.x < kHeads) return head_block(S.head, l, w, blockIdx.x, o, at->at.pos + at->at.shift, T, k);
    const int32_t* const from = picked + (size_t) at->row * (kPools + 1);
#pragma unroll 1
    for (int i = threadIdx.x; i <= kPools; i += kThreads) k.picked[i] = from[i];
    SparseCache own_cache;
    own_cache.latent = own.latent;
    own_cache.scale = own.scale;
    own_cache.rope = own.rope;
    latent_block(S.latent.squares, S.latent.inv, l, o.kv, at->at.pos + at->at.shift, T, own_cache, 0);
}

// ---- the choice of pools ----

constexpr int kScoreWarps = 8, kScoreBlocks = 80, kIndexSteps = kIndexDim / 32;

__global__ void __launch_bounds__(32 * kScoreWarps) score_kernel(const Place* at, int T, const SparseCache c, const SparseWork k) {
    __shared__ int8_t q[kRows][kIndexHeads][kIndexDim];
    __shared__ float scale[kRows][kIndexHeads][kIndexSteps], weight[kRows][kIndexHeads];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, col4 = lane & 3;
    const int tiles = ((at->pos + T - 1) / kPool + kTileRows - 1) / kTileRows, blocks = gridDim.x;   // of the pools before the last row's own
    if ((int) blockIdx.x * kScoreWarps >= tiles) return;
#pragma unroll 1
    for (int i = tid; i < T * kIndexHeads * kIndexDim / 16; i += 32 * kScoreWarps) reinterpret_cast<uint4*>(q)[i] = reinterpret_cast<const uint4*>(k.index)[i];
#pragma unroll 1
    for (int i = tid; i < T * kIndexHeads; i += 32 * kScoreWarps) {
        reinterpret_cast<float4*>(scale)[i] = reinterpret_cast<const float4*>(k.index_scale)[i];
        weight[0][i] = k.index_weight[i];
    }
    __syncthreads();
#pragma unroll 1
    for (int n = blockIdx.x * kScoreWarps + warp; n < tiles; n += blocks * kScoreWarps) {
        const PoolTile& tile = *basin_pool(c, (size_t) n * kTileRows);
        uint4 keys[kIndexSteps];
        float each[2][2];
#pragma unroll
        for (int s = 0; s < kIndexSteps; ++s) keys[s] = *reinterpret_cast<const uint4*>(tile.keys[s][lane]);
#pragma unroll
        for (int h = 0; h < 2; ++h) each[h][0] = tile.scale[h][g], each[h][1] = tile.scale[h][g + 8];
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            float score[2] = {};
#pragma unroll
            for (int half = 0; half < kIndexHeads; half += 8) {
                float v[2][2] = {};
#pragma unroll
                for (int s = 0; s < kIndexSteps; ++s) {
                    int sum[4];
                    mma8(sum, &keys[s].x, *reinterpret_cast<const uint2*>(q[t][half + g] + 32 * s + 8 * col4));
#pragma unroll
                    for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int i = 0; i < 2; ++i) v[r][i] = __fmaf_rn(whole(sum[2 * r + i]), __fmul_rn(each[s >> 1][r], scale[t][half + 2 * col4 + i][s]), v[r][i]);
                }
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int i = 0; i < 2; ++i) score[r] = __fmaf_rn(weight[t][half + 2 * col4 + i], fmaxf(v[r][i], 0.0f), score[r]);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int d = 2; d; d >>= 1) score[r] = __fadd_rn(score[r], __shfl_xor_sync(0xffffffffu, score[r], d));
                if (col4 == 0) k.scores[(size_t) t * k.pools + (size_t) n * kTileRows + g + 8 * r] = score[r];
            }
        }
    }
}

// The best kBest of a row's scores: a block a row. Three rounds find the last score that is in, 11, 11 and 10 bits of its order at a time; the threads keep
// the scores in registers.
constexpr int kPickThreads = 512, kKeys = kMostPools / kPickThreads, kBest = kPools - 1, kBins = 2048, kCopies = 4;

__global__ void __launch_bounds__(kPickThreads, 1) pick_kernel(const Place* at, int first, const SparseWork k) {
    __shared__ int bins[kCopies][kBins], warps[kPickThreads / 32], cut[2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = blockIdx.x;
    const int own = (at->pos + first + row) / kPool;          // the row's own pool: the others are before it
    int32_t* const out = k.picked + (size_t) (first + row) * (kPools + 1);
    if (own <= kBest) {
#pragma unroll 1
        for (int i = tid; i <= own; i += kPickThreads) out[1 + i] = i;
        if (tid == 0) out[0] = own + 1;
        return;
    }
    if (tid == 0) out[0] = kPools, out[kPools] = own;
    // a warp has consecutive scores, 32 at a time
    const float* const scores = k.scores + (size_t) row * k.pools;
    const int per = (own + kPickThreads - 1) / kPickThreads, base = warp * 32 * per + lane;
    uint32_t key[kKeys];
#pragma unroll
    for (int j = 0; j < kKeys; ++j) {
        if (j >= per) break;
        key[j] = base + 32 * j < own ? order(scores[base + 32 * j]) : 0u;   // no score's
    }
    uint32_t last = 0;
    int above = 0;                                            // the scores over `last`, as far as its bits are known
    constexpr int kShift[3] = {21, 10, 0}, kBits[3] = {11, 11, 10};
#pragma unroll
    for (int round = 0; round < 3; ++round) {
        const int shift = kShift[round], top = shift + kBits[round];
        const uint32_t digits = (1u << kBits[round]) - 1;
#pragma unroll 1
        for (int i = tid; i < kCopies * kBins; i += kPickThreads) bins[0][i] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kKeys; ++j) {
            if (j >= per) break;
            if (key[j] != 0 && (round == 0 || key[j] >> (top & 31) == last >> (top & 31))) atomicAdd(&bins[warp % kCopies][key[j] >> shift & digits], 1);
        }
        __syncthreads();
        int each[kBins / kPickThreads], sum = 0, all;
#pragma unroll
        for (int i = 0; i < kBins / kPickThreads; ++i) {      // a thread has four bins, the first thread the highest
            const int bin = kBins - 1 - (tid * (kBins / kPickThreads) + i);
            each[i] = bins[0][bin] + bins[1][bin] + bins[2][bin] + bins[3][bin];
            sum += each[i];
        }
        int over = above + before(sum, warps, all);
        if (over < kBest && over + sum >= kBest) {
            int i = 0;
            while (over + each[i] < kBest) over += each[i++];
            cut[0] = kBins - 1 - (tid * (kBins / kPickThreads) + i), cut[1] = over;
        }
        __syncthreads();
        last |= (uint32_t) cut[0] << shift, above = cut[1];
        __syncthreads();
    }
    // those over it, and of its equals the first
    int equals = 0, all;
#pragma unroll
    for (int j = 0; j < kKeys; ++j) {
        if (j >= per) break;
        equals += __popc(__ballot_sync(0xffffffffu, key[j] == last));
    }
    int seen = above + before(lane == 0 ? equals : 0, warps, all);
    seen = __shfl_sync(0xffffffffu, seen, 0);                 // before the warp's own
    uint32_t in[kKeys];
    int count = 0;
#pragma unroll
    for (int j = 0; j < kKeys; ++j) {
        if (j >= per) break;
        const uint32_t same = __ballot_sync(0xffffffffu, key[j] == last);
        in[j] = __ballot_sync(0xffffffffu, key[j] > last || (key[j] == last && seen + __popc(same & ((1u << lane) - 1u)) < kBest));
        seen += __popc(same), count += __popc(in[j]);
    }
    int to = before(lane == 0 ? count : 0, warps, all);
    to = __shfl_sync(0xffffffffu, to, 0);
#pragma unroll
    for (int j = 0; j < kKeys; ++j) {
        if (j >= per) break;
        if (in[j] >> lane & 1u) out[1 + to + __popc(in[j] & ((1u << lane) - 1u))] = base + 32 * j;
        to += __popc(in[j]);
    }
}

// ---- the heads ----

constexpr int kPartPools = kPools / kSparseParts, kPartRows = kPartPools * kPool, kPartTiles = kPartRows / kTileRows;
constexpr float kLift = 64.0f, kOffset = 1152.0f;            // as window.cu's

struct PartMemory {
    // the rows' 16-byte pieces, each exchanged with another of its eight so that a fragment's come from different banks
    uint4 latent[kPartRows][kLatent / 16], rope[kPartRows][kRope / 8];
    float scale[kPartRows][kKeyGroups];
    int8_t codes[kHeads][kLatent];
    uint16_t turned[kHeads][kRope];
    float query_scale[kHeads][kKeyGroups];
    float half[2][kHeads][kPartRows];                         // of the scores, then the second the probabilities
    float weights[kWarps][8][4];
};
static_assert(sizeof(PartMemory) <= 99 * 1024);
extern __shared__ __align__(16) char part_memory[];

/// Four 8 x 8 pieces of 16-bit values: of rows `row` .. row + 15 of a, pieces `at` and at + 1.
template <bool TURNED, int N>
__device__ __forceinline__ uint4 fragment(const uint4 (&a)[kPartRows][N], int row, int at) {
    const int lane = threadIdx.x & 31, r = row + (lane & 15), piece = at + (lane >> 4);
    const uint32_t from = (uint32_t) __cvta_generic_to_shared(&a[r][piece ^ (r & 7)]);
    uint4 v;
    if constexpr (TURNED) asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(from));
    else asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(from));
    return v;
}

constexpr int kGateLeast = 16, kGateTiles = kHeads * kHeadDim / kTileRows / kGateLeast;   // blocks at the least, and the tiles of one then
static_assert(sizeof(GateSums<kGateTiles>) <= sizeof(PartMemory));
/// How many blocks make the gate beside `parts` others: as many as leave no processor idle.
int gate_blocks(int parts) {
    const int idle = 82 - parts % 82;
    return idle < kGateLeast ? idle + 82 : idle;
}

// DRAFT: the rows are a draft block's, which read the first list, up to the row before them. Blocks from `parts` on have the gate of rows x.
template <bool DRAFT>
__global__ void __launch_bounds__(kThreads, 1) heads_kernel(const Place* at, const SparseCache c, const SparseWork k, int parts, const Tiles gate, const Act8 x, int T,
                                                            float* __restrict__ gates) {
    if constexpr (!DRAFT)
        if ((int) blockIdx.x >= parts) {
            GateSums<kGateTiles>& sums = *reinterpret_cast<GateSums<kGateTiles>*>(part_memory);
#pragma unroll 1
            for (int first = 0; first < T; first += kPass) {
                const auto put = [&](int e, int col, float v) { gates[(size_t) (first + e) * kHeads * kHeadDim + col] = v; };
#define GRANITE_HY_CASE(TY) \
    if (gate.type == iq::TY) gate_rows<iq::TY>(sums, blockIdx.x - parts, gridDim.x - parts, gate.w, kHeads * kHeadDim / kTileRows, [](int tile) { return tile; }, x, first, min(T - first, kPass), put);
                GRANITE_HY_GATE_TYPES(GRANITE_HY_CASE)
#undef GRANITE_HY_CASE
            }
            return;
        }
    PartMemory& S = *reinterpret_cast<PartMemory*>(part_memory);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, u = lane & 3;
    const int part = blockIdx.x % kSparseParts, row = blockIdx.x / kSparseParts, pos = DRAFT ? at->pos - 1 : at->pos + row;
    const int32_t* const picked = k.picked + (DRAFT ? 0 : (size_t) row * (kPools + 1));
    const int pools = min(picked[0] - part * kPartPools, kPartPools);
    float* const leaves = k.parts + ((size_t) row * kSparseParts + part) * kHeads * 2;
    if (pools <= 0) {
        if (tid < 2 * kHeads) leaves[tid] = tid & 1 ? 0.0f : -INFINITY;
        return;
    }
    const auto position = [&](int cell) {                     // of a part's row, below 0: none
        if (cell >= pools * kPool) return -1;
        const int p = picked[1 + part * kPartPools + cell / kPool] * kPool + cell % kPool;
        return p <= pos ? p : -1;
    };
    // ---- the rows and the queries
    constexpr int kPieces = kLatent / 16;
#pragma unroll 1
    for (int i = tid; i < pools * kPool * kPieces; i += kThreads) {
        const int cell = i / kPieces, piece = i % kPieces;
        const size_t p = max(position(cell), 0);
        S.latent[cell][piece ^ (cell & 7)] = reinterpret_cast<const uint4*>(basin_latent(c, p))[piece];
        if (piece < kRope / 8) S.rope[cell][piece ^ (cell & 7)] = reinterpret_cast<const uint4*>(basin_rope(c, p))[piece];
        if (piece >= kPieces - kKeyGroups) S.scale[cell][piece - (kPieces - kKeyGroups)] = bk::half_value(basin_scale(c, p)[piece - (kPieces - kKeyGroups)]);
    }
#pragma unroll 1
    for (int i = tid; i < kHeads * kPieces; i += kThreads) {
        const int head = i / kPieces, piece = i % kPieces;
        const size_t from = (size_t) row * kHeads + head;
        reinterpret_cast<uint4*>(S.codes[head])[piece] = reinterpret_cast<const uint4*>(k.codes + from * kLatent)[piece];
        if (piece < kRope / 8) reinterpret_cast<uint4*>(S.turned[head])[piece] = reinterpret_cast<const uint4*>(k.turned + from * kRope)[piece];
        if (piece < kKeyGroups) S.query_scale[head][piece] = k.scale[from * kKeyGroups + piece];
    }
    __syncthreads();
    const int tiles = (pools * kPool + kTileRows - 1) / kTileRows;
    // ---- the scores: a warp half of the columns, 16 rows and eight heads
    static_assert(kWarps == 2 * 2 * kPartTiles && kHeads == 16);
    {
        const int half = warp >> 3, heads = (warp >> 2 & 1) * 8, tile = warp & 3;
        if (tile < tiles) {
            float v[2][2] = {}, turn[2][2] = {};
#pragma unroll
            for (int n = 0; n < kKeyGroups / 2; ++n) {
                const int group = half * (kKeyGroups / 2) + n;
                int sum[4];
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int step = 2 * group + s;
                    const uint4 a = fragment<false>(S.latent, tile * kTileRows, 2 * step);
                    const int8_t* const q = S.codes[heads + g] + 32 * step + 4 * u;
                    const uint2 b = make_uint2(*reinterpret_cast<const uint32_t*>(q), *reinterpret_cast<const uint32_t*>(q + 16));
                    if (s == 0) mma8(sum, &a.x, b);
                    else mma8_more(sum, &a.x, b);
                }
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int i = 0; i < 2; ++i)
                        v[r][i] = __fmaf_rn(whole(sum[2 * r + i]), __fmul_rn(S.scale[tile * kTileRows + g + 8 * r][group], S.query_scale[heads + 2 * u + i][group]), v[r][i]);
            }
#pragma unroll
            for (int s = half * 2; s < half * 2 + 2; ++s) {
                const uint4 a = fragment<false>(S.rope, tile * kTileRows, 2 * s);
                const uint16_t* const q = S.turned[heads + g] + 16 * s + 2 * u;
                mma_bf16(turn, a, make_uint2(*reinterpret_cast<const uint32_t*>(q), *reinterpret_cast<const uint32_t*>(q + 8)));
            }
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int i = 0; i < 2; ++i) S.half[half][heads + 2 * u + i][tile * kTileRows + g + 8 * r] = __fmaf_rn(turn[r][i], 1.0f / 16, v[r][i]);
        }
    }
    __syncthreads();
    // ---- the part's probabilities: a warp a head
    {
        float s[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int cell = 32 * i + lane;
            s[i] = position(cell) < 0 ? -INFINITY : __fadd_rn(S.half[0][warp][cell], S.half[1][warp][cell]);
        }
        const float top = warp_max(fmaxf(s[0], s[1]));
#pragma unroll
        for (int i = 0; i < 2; ++i) s[i] = expf(__fsub_rn(s[i], top));
        const float all = warp_sum(__fadd_rn(s[0], s[1])), inv = __fdiv_rn(kLift, all);
#pragma unroll
        for (int i = 0; i < 2; ++i) S.half[1][warp][32 * i + lane] = __fmul_rn(s[i], inv);
        if (lane == 0) leaves[2 * warp] = top, leaves[2 * warp + 1] = all;
    }
    __syncthreads();
    // ---- the latents' means: a warp 32 columns
#pragma unroll
    for (int heads = 0; heads < kHeads; heads += 8) {
        const int group = warp * 32 / kKeyGroup;
        float sum[2][2][2] = {}, all = 0.0f;
#pragma unroll 1
        for (int tile = 0; tile < tiles; ++tile) {
            const uint4 x = fragment<true>(S.latent, tile * kTileRows, 2 * warp);
            const auto weight = [&](int n) {
                const int cell = tile * kTileRows + n;
                return cell < pools * kPool ? __fmul_rn(S.half[1][heads + g][cell], S.scale[cell][group]) : 0.0f;
            };
            const uint2 b = make_uint2(half2_bits(weight(2 * u), weight(2 * u + 1)), half2_bits(weight(2 * u + 8), weight(2 * u + 9)));
            all = __fadd_rn(all, __fadd_rn(__fadd_rn(half_low(b.x), half_high(b.x)), __fadd_rn(half_low(b.y), half_high(b.y))));
            // a byte x of the first or the second of a pair, as the FP16 value 1152 + x
            const auto even = [](uint32_t v) { return ((v ^ 0x80808080u) & 0x00ff00ffu) | 0x64006400u; };
            mma_f16(sum[0], make_uint4(even(x.x), even(x.x >> 8), even(x.y), even(x.y >> 8)), b);
            mma_f16(sum[1], make_uint4(even(x.z), even(x.z >> 8), even(x.w), even(x.w >> 8)), b);
        }
        S.weights[warp][g][u] = all;
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float* const a = S.weights[warp][2 * u + j];
            const float off = __fmul_rn(kOffset, __fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3])));
            uint16_t* const to = k.means + (((size_t) row * kSparseParts + part) * kHeads + heads + 2 * u + j) * kLatent + 32 * warp + 2 * g;
#pragma unroll
            for (int i = 0; i < 2; ++i)
                *reinterpret_cast<uint32_t*>(to + 16 * i) = half2_bits(__fmul_rn(__fsub_rn(sum[i][0][j], off), 1.0f / kLift), __fmul_rn(__fsub_rn(sum[i][1][j], off), 1.0f / kLift));
        }
        __syncwarp();
    }
}

// ---- the values ----

constexpr int kValueUnits = 4, kValueBlocks = kHeads * kHeadDim / (32 * kValueUnits);

/// A draft block's rows for each other: a head's scores of them, a warp's part each, then row e's shares of the rows up to it.
struct OwnShares {
    float part[kWarps][kPass][kPass], share[kPass][kPass];
};
__device__ __forceinline__ void own_scores(OwnShares& S, const LatentRows& own, const SparseWork& k, int head, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, group = warp * 32 / kKeyGroup;
    const auto query = [&](int e) { return (size_t) e * kHeads + head; };
    static_assert(kLatent == 32 * kWarps && kRope == 16 * 4);
    int c[4];
    const uint2 x = g < T ? *reinterpret_cast<const uint2*>(own.latent + g * kLatent + 32 * warp + 8 * t) : make_uint2(0u, 0u);
    const uint32_t a[4] = {x.x, 0u, x.y, 0u};
    mma8(c, a, g < T ? *reinterpret_cast<const uint2*>(k.codes + query(g) * kLatent + 32 * warp + 8 * t) : make_uint2(0u, 0u));
    float turn[2][2] = {};
    if (warp < 4) {
        const uint2 y = g < T ? *reinterpret_cast<const uint2*>(own.rope + g * kRope + 16 * warp + 4 * t) : make_uint2(0u, 0u);
        mma_bf16(turn, make_uint4(y.x, 0u, y.y, 0u), g < T ? *reinterpret_cast<const uint2*>(k.turned + query(g) * kRope + 16 * warp + 4 * t) : make_uint2(0u, 0u));
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = 2 * t + i;
        S.part[warp][e][g] = e < T && g < T ? __fmaf_rn(whole(c[i]), __fmul_rn(bk::half_value(own.scale[g * kKeyGroups + group]), k.scale[query(e) * kKeyGroups + group]),
                                                      __fmul_rn(turn[0][i], 1.0f / 16))
                                            : 0.0f;
    }
}

// A block has kValueUnits units of 32 of a head's values, four warps a unit.
template <bool DRAFT>
__global__ void __launch_bounds__(kThreads) values_kernel(const HeadWeights w, const float* __restrict__ gate, int T, const LatentRows own, const SparseWork k, const Act8 out) {
    __shared__ float share[kPass][kSparseParts];
    __shared__ std::conditional_t<DRAFT, OwnShares, char> block;
    __shared__ uint16_t latent[kPass][kLatent];
    __shared__ Left<4> part[kValueUnits][kWarps / kValueUnits];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, head = blockIdx.x / (kValueBlocks / kHeads), from = blockIdx.x % (kValueBlocks / kHeads) * kValueUnits;
    const float sink = __ldg(w.sinks + head);
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
        if constexpr (DRAFT) {
            own_scores(block, own, k, head, T);
            __syncthreads();
        }
        if (warp < n) {   // a row's parts: their shares of the probabilities, the sink's gives nothing
            const float* const p = k.parts + (((size_t) (first + warp) * kSparseParts + lane) * kHeads + head) * 2;
            static_assert(kSparseParts == 32);
            float near = -INFINITY;                           // the score of a row of the block
            if constexpr (DRAFT)
                if (lane <= warp) {
                    near = block.part[0][warp][lane];
#pragma unroll
                    for (int i = 1; i < kWarps; ++i) near = __fadd_rn(near, block.part[i][warp][lane]);
                }
            const float top = p[0], most = fmaxf(warp_max(fmaxf(top, near)), sink), s = __fmul_rn(expf(__fsub_rn(top, most)), p[1]);
            const float mine = DRAFT ? expf(__fsub_rn(near, most)) : 0.0f, all = __fadd_rn(warp_sum(__fadd_rn(s, mine)), expf(__fsub_rn(sink, most)));
            share[warp][lane] = __fdiv_rn(s, all);
            if constexpr (DRAFT)
                if (lane < kPass) block.share[warp][lane] = __fdiv_rn(mine, all);
        }
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < n * kLatent / 2; i += kThreads) {
            const int e = i / (kLatent / 2), c = i % (kLatent / 2) * 2;
            float a = 0.0f, b = 0.0f;
            const uint16_t* const x = k.means + (size_t) (first + e) * kSparseParts * kHeads * kLatent + (size_t) head * kLatent + c;
#pragma unroll 4
            for (int p = 0; p < kSparseParts; ++p) {
                const float s = share[e][p];
                if (s == 0.0f) continue;                      // nor is there a mean of a part without rows
                const uint32_t v = *reinterpret_cast<const uint32_t*>(x + (size_t) p * kHeads * kLatent);
                a = __fmaf_rn(s, half_low(v), a), b = __fmaf_rn(s, half_high(v), b);
            }
            if constexpr (DRAFT)
#pragma unroll 1
                for (int row = 0; row <= e; ++row) {
                    const float s = __fmul_rn(block.share[e][row], bk::half_value(own.scale[row * kKeyGroups + c / kKeyGroup]));
                    a = __fmaf_rn(s, (float) own.latent[row * kLatent + c], a), b = __fmaf_rn(s, (float) own.latent[row * kLatent + c + 1], b);
                }
            *reinterpret_cast<uint32_t*>(latent[e] + c) = bf_bits(a) | bf_bits(b) << 16;
        }
        __syncthreads();
        constexpr int kUnits = kLatent / 16, kSplit = kWarps / kValueUnits;
        UnitSums f;
        run_units(f, w.v_b + ((size_t) head * (kHeadDim / 32) + from + warp / kSplit) * kUnits * kUnitBytes, warp % kSplit * (kUnits / kSplit), kUnits / kSplit,
                  [&](int unit) { return (lane >> 2) < n ? *reinterpret_cast<const uint2*>(latent[lane >> 2] + 16 * unit + 4 * (lane & 3)) : make_uint2(0u, 0u); });
        part[warp / kSplit][warp % kSplit].put(f);
        __syncthreads();
#pragma unroll 1
        for (int i = warp; i < n * kValueUnits; i += kWarps) {
            const int e = i / kValueUnits, unit = i % kValueUnits;
            const size_t col = ((size_t) (first + e) * kHeads + head) * kHeadDim + 32 * (from + unit);
            const Left<4>* const p = part[unit];
            const float v = __fadd_rn(__fadd_rn(p[0].at(lane, e), p[1].at(lane, e)), __fadd_rn(p[2].at(lane, e), p[3].at(lane, e)));
            put_unit(__fmul_rn(v, sigmoid(gate[col + lane])), out, col / kUnit);
        }
        __syncthreads();
    }
}

bool window_rows(int T) { return T >= 1 && T <= kRows; }
bool draft_rows(int T) { return T >= 1 && T <= kDrafts; }
template <bool DRAFT>
void launch_heads(const Place* at, int T, const SparseCache& c, const SparseWork& k, const Tiles& gate, const Act8& x, float* gates, void* stream) {
    if (cudaFuncSetAttribute(heads_kernel<DRAFT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PartMemory)) != cudaSuccess) check_launch("sparse_heads");
    const int parts = kSparseParts * T;
    heads_kernel<DRAFT><<<parts + (DRAFT ? 0 : gate_blocks(parts)), kThreads, sizeof(PartMemory), (cudaStream_t) stream>>>(at, c, k, parts, gate, x, T, gates);
    check_launch("sparse_heads");
}

}  // namespace

void sparse_open(const LatentWeights& l, const HeadWeights& w, const IndexWeights& x, int heads, const Opened& o, const uint16_t* b, const Place* at, int T,
                 const SparseCache& c, const SparseWork& k, void* stream) {
    require(window_rows(T) && heads == kHeads && w.q_b.type == iq::Q8_0, "sparse_open: rows");
    open_kernel<<<kHeads + kIndexBlocks + kWeightBlocks + 2, kThreads, 0, (cudaStream_t) stream>>>(l, w, x, o, b, at, T, c, k);
    check_launch("sparse_open");
}
void sparse_score(const Place* at, int T, const SparseCache& c, const SparseWork& k, void* stream) {
    require(window_rows(T) && k.pools % kTileRows == 0, "sparse_score: rows");
    score_kernel<<<kScoreBlocks, 32 * kScoreWarps, 0, (cudaStream_t) stream>>>(at, T, c, k);
    check_launch("sparse_score");
}
void sparse_pick(const Place* at, int first, int T, const SparseWork& k, void* stream) {
    require(T >= 1 && T <= kScoreRows && k.pools <= kMostPools, "sparse_pick: rows");
    pick_kernel<<<T, kPickThreads, 0, (cudaStream_t) stream>>>(at, first, k);
    check_launch("sparse_pick");
}
void sparse_heads(const Tiles& gate, int heads, const Act8& x, const Place* at, int T, const SparseCache& c, const SparseWork& k, float* gates, void* stream) {
    require(window_rows(T) && heads == kHeads && gate_type(gate.type), "sparse_heads: rows");
    launch_heads<false>(at, T, c, k, gate, x, gates, stream);
}
void sparse_values(const HeadWeights& w, int heads, const float* gate, int T, const SparseWork& k, const Act8& out, void* stream) {
    require(window_rows(T) && heads == kHeads, "sparse_values: rows");
    values_kernel<false><<<kValueBlocks, kThreads, 0, (cudaStream_t) stream>>>(w, gate, T, {}, k, out);
    check_launch("sparse_values");
}
void draft_queries(const LatentWeights& l, const HeadWeights& w, int heads, const Opened& o, const int32_t* picked, const DraftPlace* at, int T, const LatentRows& own,
                   const SparseWork& s, void* stream) {
    require(draft_rows(T) && heads == kHeads && w.q_b.type == iq::Q8_0, "draft_queries: rows");
    draft_open_kernel<<<kHeads + 1, kThreads, 0, (cudaStream_t) stream>>>(l, w, o, picked, at, T, own, s);
    check_launch("draft_queries");
}
void draft_heads(int heads, const DraftPlace* at, int T, const SparseCache& c, const SparseWork& s, void* stream) {
    require(draft_rows(T) && heads == kHeads, "draft_heads: rows");
    launch_heads<true>(&at->at, T, c, s, {}, {}, nullptr, stream);
}
void draft_values(const HeadWeights& w, int heads, const float* gate, int T, const LatentRows& own, const SparseWork& s, const Act8& out, void* stream) {
    require(draft_rows(T) && heads == kHeads, "draft_values: rows");
    values_kernel<true><<<kValueBlocks, kThreads, 0, (cudaStream_t) stream>>>(w, gate, T, own, s, out);
    check_launch("draft_values");
}

}  // namespace granite::models::hy_v4_flash
