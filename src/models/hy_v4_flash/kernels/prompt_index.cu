// src/models/hy_v4_flash/kernels/prompt_index.cu - which cells the rows of a prompt read in a sparse layer (granite/models/hy_v4_flash/kernels.hpp).
//
// The scores of kScoreRows rows are there at a time; sparse_pick takes the best of each. A block has the queries of kScoreBlock rows and goes
// over the pools, sixteen a warp.
#include "prompts.cuh"
#include "rope.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kStageUnits = 8, kIndexUnits = kIndexDim / 32;

// ---- the queries ----

constexpr int kQueryUnits = kIndexHeads * kIndexUnits;
__global__ void __launch_bounds__(kPromptThreads) queries_kernel(const uint8_t* __restrict__ w, const uint16_t* __restrict__ b, const float2* __restrict__ angles, int T,
                                                                 const Act8 out) {
    extern __shared__ __align__(16) char shared[];
    constexpr int kUnits = kQueryRank / 16;
    const int unit = blockIdx.y * kPromptWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, part = unit % kIndexUnits - kIndexUnits / 2;
    const Pass rows(blockIdx.x, T);
    float f[kEights][8];
    unit_product(f, *reinterpret_cast<UnitRoom<kStageUnits>*>(shared), w + (size_t) unit * kUnits * kUnitBytes, kUnits, b, rows.n, rows);
#pragma unroll 1
    for (int n = 0; n < kEights; ++n) {
        if (8 * n >= rows.n) break;
        if (part >= 0)                                         // the half that turns: lanes 4 g + t of an even and the next odd g have a pair
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float mine = f[n][2 * r + i], other = __shfl_xor_sync(0xffffffffu, mine, 4);
                    const Angle turn(__ldg(angles + (size_t) rows(min(8 * n + 2 * t + i, rows.n - 1)) * (kRope / 2) + (32 * part + 8 * r + g) / 2));
                    f[n][2 * r + i] = g & 1 ? turn.second(other, mine) : turn.first(mine, other);
                }
        round_unit(f[n], n, out, kIndexHeads * kIndexDim, 32 * unit, [&](int e) { return e < rows.n ? (long) rows(e) : -1l; });
    }
}

// The weights of eight of the indexer's heads for kWeightRows rows. A lane keeps its columns' part of the matrix.
constexpr int kWeightRows = 64, kWeightHeads = 8;
__global__ void __launch_bounds__(kPromptThreads) weights_kernel(const float* __restrict__ w, const uint16_t* __restrict__ x, int T, float* __restrict__ out) {
    constexpr int kEach = kEmbd / kPromptThreads;
    __shared__ float part[kWeightRows][kWeightHeads][kPromptWarps];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, first = blockIdx.y * kWeightRows, n = min(T - first, kWeightRows);
    float m[kEach][kWeightHeads];
#pragma unroll
    for (int c = 0; c < kEach; ++c)
#pragma unroll
        for (int h = 0; h < kWeightHeads; ++h) m[c][h] = w[(size_t) (blockIdx.x * kWeightHeads + h) * kEmbd + c * kPromptThreads + tid];
#pragma unroll 1
    for (int t = 0; t < n; ++t) {
        float s[kWeightHeads] = {};
#pragma unroll
        for (int c = 0; c < kEach; ++c) {
            const float v = bf(__ldg(x + (size_t) (first + t) * kEmbd + c * kPromptThreads + tid));
#pragma unroll
            for (int h = 0; h < kWeightHeads; ++h) s[h] = __fmaf_rn(m[c][h], v, s[h]);
        }
        // the lanes' sums: each step leaves a lane half of its heads
#pragma unroll
        for (int half = kWeightHeads / 2, bit = 1; half; half >>= 1, bit <<= 1)
#pragma unroll
            for (int h = 0; h < half; ++h) {
                const bool high = lane & bit;
                s[h] = __fadd_rn(high ? s[half + h] : s[h], __shfl_xor_sync(0xffffffffu, high ? s[h] : s[half + h], bit));
            }
#pragma unroll
        for (int o = kWeightHeads; o < 32; o <<= 1) s[0] = __fadd_rn(s[0], __shfl_xor_sync(0xffffffffu, s[0], o));
        if (lane < kWeightHeads) part[t][(lane & 1) * 4 + (lane & 2) + (lane >> 2)][warp] = s[0];
    }
    __syncthreads();
    static_assert(kWeightRows * kWeightHeads == 2 * kPromptThreads && kIndexDim * kIndexHeads == 2048);
#pragma unroll
    for (int i = tid; i < kWeightRows * kWeightHeads; i += kPromptThreads) {
        const int t = i / kWeightHeads, h = i % kWeightHeads;
        if (t >= n) continue;
        float s = part[t][h][0];
#pragma unroll
        for (int p = 1; p < kPromptWarps; ++p) s = __fadd_rn(s, part[t][h][p]);
        out[(size_t) (first + t) * kIndexHeads + blockIdx.x * kWeightHeads + h] = __fmul_rn(s, 0.022097086912079608f);   // 1 / sqrt(2048)
    }
}

// ---- the pools ----

// The rows' own keys, normed: a warp a row.
__global__ void __launch_bounds__(256) keys_kernel(const float* __restrict__ key, const float* __restrict__ norm, int T, uint16_t* __restrict__ x) {
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); t < T; t += gridDim.x * (blockDim.x / 32)) {
        const float4 v = *reinterpret_cast<const float4*>(key + (size_t) t * kIndexDim + 4 * lane), gain = *reinterpret_cast<const float4*>(norm + 4 * lane);
        const float s = __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, __fmul_rn(v.x, v.x))));
        const float inv = rsqrtf(__fmaf_rn(warp_sum(s), 1.0f / kIndexDim, kNormEps));
        *reinterpret_cast<uint2*>(x + (size_t) t * kIndexDim + 4 * lane) =
            make_uint2(bf_bits(v.x * inv * gain.x) | bf_bits(v.y * inv * gain.y) << 16, bf_bits(v.z * inv * gain.z) | bf_bits(v.w * inv * gain.w) << 16);
    }
}
// Their values and gates: four warps each.
__global__ void __launch_bounds__(kPromptThreads) own_kernel(const IndexWeights w, const uint16_t* __restrict__ x, const Place* at, int T, float* __restrict__ own) {
    extern __shared__ __align__(16) char shared[];
    constexpr int kUnits = kIndexDim / 16;
    static_assert(kPromptWarps == 2 * kIndexUnits && kUnits == kStageUnits);
    const int warp = threadIdx.x >> 5, gate = warp / kIndexUnits, unit = warp % kIndexUnits, pos = at->pos;
    const Pass rows(blockIdx.x, T);
    float f[kEights][8];
    unit_product(f, *reinterpret_cast<UnitRoom<kStageUnits>*>(shared), (gate ? w.gate : w.value) + (size_t) unit * kUnits * kUnitBytes, kUnits, x, rows.n, rows);
    each_value<4>(f, rows.n, Apart<float>{own + ((size_t) rows.first * 2 + gate) * kIndexDim + 32 * unit, 2 * kIndexDim},
                  [&](int e, int r, float v) { return gate ? __fadd_rn(v, __ldg(w.place + (pos + rows(e)) % kPool * kIndexDim + 32 * unit + r)) : v; });
}
// The pools whose last row is one of them, a warp a pool: a mean of the four rows' values by the softmax of their gates, turned by the first
// one's position.
__global__ void __launch_bounds__(256) pools_kernel(const float* __restrict__ norm, const float* __restrict__ own, const Place* at, const RopePos* __restrict__ places, int T,
                                                    const SparseCache c) {
    const int lane = threadIdx.x & 31, pos = at->pos, end = (pos + T) / kPool;
#pragma unroll 1
    for (int pool = pos / kPool + blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); pool < end; pool += gridDim.x * (blockDim.x / 32)) {
        float v[kIndexUnits], s = 0.0f;
#pragma unroll
        for (int u = 0; u < kIndexUnits; ++u) {
            float x[kPool], e[kPool];
#pragma unroll
            for (int k = 0; k < kPool; ++k) {
                const int p = pool * kPool + k;
                const float* const from = (p >= pos ? own + (size_t) (p - pos) * 2 * kIndexDim : c.tail + (size_t) (p % kTail) * 2 * kIndexDim) + 32 * u + lane;
                x[k] = from[0], e[k] = from[kIndexDim];
            }
            const float top = fmaxf(fmaxf(e[0], e[1]), fmaxf(e[2], e[3]));
            float all = 0.0f, sum = 0.0f;
#pragma unroll
            for (int k = 0; k < kPool; ++k) {
                const float a = expf(__fsub_rn(e[k], top));
                all = __fadd_rn(all, a), sum = __fmaf_rn(a, x[k], sum);
            }
            v[u] = __fdiv_rn(sum, all), s = __fmaf_rn(v[u], v[u], s);
        }
        const float inv = rsqrtf(__fmaf_rn(warp_sum(s), 1.0f / kIndexDim, kNormEps));
        PoolTile& tile = *basin_pool(c, pool);
        const int slot = pool % kTileRows;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float y[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int col = 64 * half + 32 * k + lane;
                y[k] = v[2 * half + k] * inv * __ldg(norm + col);
                if (half) {
                    const Angle turn(kTurnsSparse, pool * kPool < pos ? at->open : places[pool * kPool - pos], (32 * k + lane) / 2);
                    const float other = __shfl_xor_sync(0xffffffffu, y[k], 1);
                    y[k] = lane & 1 ? turn.second(other, y[k]) : turn.first(y[k], other);
                }
            }
            const Scale d(warp_max(fmaxf(fabsf(y[0]), fabsf(y[1]))));
#pragma unroll
            for (int k = 0; k < 2; ++k)
                tile.keys[2 * half + k][4 * (slot & 7) + lane / 8][lane % 8 / 4 * 8 + (slot >> 3) * 4 + lane % 4] = (int8_t) d.code(y[k]);
            if (lane == 0) tile.scale[half][slot] = d.s;
        }
    }
}
__global__ void __launch_bounds__(256) tail_kernel(const float* __restrict__ own, const Place* at, int T, float* __restrict__ tail) {
    const int first = max(T - kTail, 0);
#pragma unroll 1
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (T - first) * 2 * kIndexDim; i += gridDim.x * blockDim.x) {
        const int t = first + i / (2 * kIndexDim), col = i % (2 * kIndexDim);
        tail[(size_t) ((at->pos + t) % kTail) * 2 * kIndexDim + col] = own[(size_t) t * 2 * kIndexDim + col];
    }
}

// ---- the scores ----

constexpr int kScoreBlock = 32, kSegments = 32;
struct ScoreMemory {
    int8_t q[kScoreBlock][kIndexHeads][kIndexDim];
    float scale[kScoreBlock][kIndexUnits][kIndexHeads], weight[kScoreBlock][kIndexHeads];
};
__global__ void __launch_bounds__(kPromptThreads) score_kernel(const Place* at, int first, int T, const SparseCache c, const SparseWork k) {
    extern __shared__ __align__(16) char shared[];
    ScoreMemory& S = *reinterpret_cast<ScoreMemory*>(shared);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, col4 = lane & 3;
    const int from = blockIdx.y * kScoreBlock, n = min(T - from, kScoreBlock), before = (at->pos + first + from + n - 1) / kPool;   // the last row's own pool
    const int tiles = (before + kTileRows - 1) / kTileRows;
    if (before < kPools || (int) blockIdx.x * kPromptWarps >= tiles) return;   // sparse_pick takes them all
    const size_t row = first + from;
#pragma unroll 1
    for (int i = tid; i < n * kIndexHeads * kIndexDim / 16; i += kPromptThreads)
        reinterpret_cast<uint4*>(S.q)[i] = reinterpret_cast<const uint4*>(k.index + row * kIndexHeads * kIndexDim)[i];
#pragma unroll 1
    for (int i = tid; i < n * kIndexHeads; i += kPromptThreads) {
        const int t = i / kIndexHeads, h = i % kIndexHeads;
        const float4 s = reinterpret_cast<const float4*>(k.index_scale + row * kQueryUnits)[i];
        S.scale[t][0][h] = s.x, S.scale[t][1][h] = s.y, S.scale[t][2][h] = s.z, S.scale[t][3][h] = s.w;
        S.weight[t][h] = k.index_weight[row * kIndexHeads + i];
    }
    __syncthreads();
#pragma unroll 1
    for (int m = blockIdx.x * kPromptWarps + warp; m < tiles; m += gridDim.x * kPromptWarps) {
        const PoolTile& tile = *basin_pool(c, (size_t) m * kTileRows);
        uint4 keys[kIndexUnits];
        float each[2][2];
#pragma unroll
        for (int s = 0; s < kIndexUnits; ++s) keys[s] = *reinterpret_cast<const uint4*>(tile.keys[s][lane]);
#pragma unroll
        for (int h = 0; h < 2; ++h) each[h][0] = tile.scale[h][g], each[h][1] = tile.scale[h][g + 8];
#pragma unroll 1
        for (int t = 0; t < n; ++t) {
            float score[2] = {};
#pragma unroll
            for (int half = 0; half < kIndexHeads; half += 8) {
                float v[4] = {};
#pragma unroll
                for (int s = 0; s < kIndexUnits; ++s) {
                    int sum[4];
                    mma8(sum, &keys[s].x, *reinterpret_cast<const uint2*>(S.q[t][half + g] + 32 * s + 8 * col4));
                    const float2 d = *reinterpret_cast<const float2*>(&S.scale[t][s][half + 2 * col4]);
                    // a scale's last two bits are zero, so 1.5 2^23 times it is exact, and one operation takes it off and scales
                    const float z[2] = {__fmul_rn(d.x, -kBias), __fmul_rn(d.y, -kBias)};
#pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] = __fmaf_rn(__fmaf_rn(__int_as_float(sum[i]), i & 1 ? d.y : d.x, z[i & 1]), each[s >> 1][i >> 1], v[i]);
                }
                const float2 weight = *reinterpret_cast<const float2*>(&S.weight[t][half + 2 * col4]);
#pragma unroll
                for (int i = 0; i < 4; ++i) score[i >> 1] = __fmaf_rn(i & 1 ? weight.y : weight.x, fmaxf(v[i], 0.0f), score[i >> 1]);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int d = 2; d; d >>= 1) score[r] = __fadd_rn(score[r], __shfl_xor_sync(0xffffffffu, score[r], d));
                if (col4 == 0) k.scores[(size_t) (from + t) * k.pools + (size_t) m * kTileRows + g + 8 * r] = score[r];
            }
        }
    }
}

// ---- what rows read together ----

constexpr int kReadThreads = 512;
struct ReadMemory {
    uint32_t map[kMostPools / 4];                             // a byte a pool
    int warps[kReadThreads / 32];
};
__global__ void __launch_bounds__(kReadThreads) read_kernel(const Place* at, int T, const PromptSparse k) {
    extern __shared__ __align__(16) char shared[];
    ReadMemory& S = *reinterpret_cast<ReadMemory*>(shared);
    const int tid = threadIdx.x, pos = at->pos, first = (pos / kTogether + blockIdx.x) * kTogether, low = max(first, pos), high = min(first + kTogether, pos + T);
    if (low >= high) {
        if (tid == 0) k.many[blockIdx.x] = 0;
        return;
    }
    const int words = (high - 1) / kPool / 4 + 1;
#pragma unroll 1
    for (int i = tid; i < words; i += kReadThreads) S.map[i] = 0;
    __syncthreads();
#pragma unroll 1
    for (int row = low; row < high; ++row) {
        const int32_t* const picked = k.k.picked + (size_t) (row - pos) * (kPools + 1);
        const int n = picked[0];
#pragma unroll 1
        for (int i = tid; i < n; i += kReadThreads) atomicOr(&S.map[picked[1 + i] / 4], 1u << (8 * (picked[1 + i] % 4) + row - first));
    }
    __syncthreads();
    const int per = (words + kReadThreads - 1) / kReadThreads;
    int mine = 0, all;
#pragma unroll 1
    for (int i = tid * per; i < min((tid + 1) * per, words); ++i)
#pragma unroll
        for (int b = 0; b < 4; ++b) mine += (S.map[i] >> (8 * b) & 255u) != 0;
    int to = before(mine, S.warps, all);
    uint32_t* const out = k.read + (size_t) blockIdx.x * kMostTogether;
#pragma unroll 1
    for (int i = tid * per; i < min((tid + 1) * per, words); ++i)
#pragma unroll
        for (int b = 0; b < 4; ++b)
            if (const uint32_t rows = S.map[i] >> (8 * b) & 255u) out[to++] = (uint32_t) (4 * i + b) << 8 | rows;
    if (tid == 0) k.many[blockIdx.x] = all;
}

bool prompt_rows(int T) { return T >= 1 && T <= kChunk; }
constexpr int kRowBlocks = 82 * 4;

}  // namespace

void prompt_index(const IndexWeights& w, const uint16_t* b, const uint16_t* x, const float* key, const Place* at, const RopePos* places, const float* angles, int T,
                  const SparseCache& c, const PromptSparse& k, void* stream) {
    require(prompt_rows(T), "prompt_index: rows");
    static_assert(kIndexDim / 2 == kRope);
    static_assert(kQueryUnits % kPromptWarps == 0 && kIndexHeads == 2 * kWeightHeads);
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr size_t kBytes = sizeof(UnitRoom<kStageUnits>);
    allow_shared(queries_kernel, kBytes, "prompt_index"), allow_shared(own_kernel, kBytes, "prompt_index");
    if (b != nullptr) {
        queries_kernel<<<dim3(passes(T), kQueryUnits / kPromptWarps), kPromptThreads, kBytes, st>>>(w.query, b, reinterpret_cast<const float2*>(angles), T, {k.k.index, k.k.index_scale, nullptr});
        weights_kernel<<<dim3(kIndexHeads / kWeightHeads, (T + kWeightRows - 1) / kWeightRows), kPromptThreads, 0, st>>>(w.weight, x, T, k.k.index_weight);
    }
    keys_kernel<<<std::min((T + 7) / 8, kRowBlocks), 256, 0, st>>>(key, w.key_norm, T, k.key);
    own_kernel<<<passes(T), kPromptThreads, kBytes, st>>>(w, k.key, at, T, k.own);
    pools_kernel<<<std::min(T / (8 * kPool) + 1, kRowBlocks), 256, 0, st>>>(w.norm, k.own, at, places, T, c);
    tail_kernel<<<32, 256, 0, st>>>(k.own, at, T, c.tail);
    check_launch("prompt_index");
}
void prompt_choose(const Place* at, int T, const SparseCache& c, const PromptSparse& k, void* stream) {
    require(prompt_rows(T) && k.k.pools % kTileRows == 0 && k.k.pools <= kMostPools, "prompt_choose: rows");
    static_assert(kScoreRows % kScoreBlock == 0);
    const cudaStream_t st = (cudaStream_t) stream;
    allow_shared(score_kernel, sizeof(ScoreMemory), "prompt_choose"), allow_shared(read_kernel, sizeof(ReadMemory), "prompt_choose");
    for (int first = 0; first < T; first += kScoreRows) {
        const int n = std::min(T - first, kScoreRows);
        score_kernel<<<dim3(kSegments, (n + kScoreBlock - 1) / kScoreBlock), kPromptThreads, sizeof(ScoreMemory), st>>>(at, first, n, c, k.k);
        sparse_pick(at, first, n, k.k, stream);
    }
    read_kernel<<<prompt_unions(T), kReadThreads, sizeof(ReadMemory), st>>>(at, T, k);
    check_launch("prompt_choose");
}

}  // namespace granite::models::hy_v4_flash
