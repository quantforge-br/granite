// src/models/hy_v4_flash/kernels/prompts.cu - a prompt's products (granite/models/hy_v4_flash/kernels.hpp) but the experts' and the
// attention's: prompts.cuh has how a block goes along a matrix.
//
// A block has kPromptWarps warps' rows of a matrix for kEntries of the prompt's. The blocks of one part of a matrix go one after the
// other over the rows, so that those side by side read the same weights.
#include "prompts.cuh"
#include "rope.cuh"
#include "words.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kTwo = 2;                                       // rows of tiles a warp has
constexpr int kPartRows = kPromptWarps * kTwo * kTileRows;     // of a matrix in tiles that a block has
constexpr int kPartUnits = kPromptWarps * 32;                  // and of one in BF16 units
constexpr int kStageUnits = 8;

__device__ __forceinline__ uint16_t half_of(float x) { return (uint16_t) bk::half_bits(x); }

// ---- an attention's first products ----

// Blocks of the gate, then of q_a, kv_a and the indexer's key; the first of them is `from`.
template <int TY>
__global__ void __launch_bounds__(kPromptThreads) open_kernel(const LatentWeights l, const uint8_t* __restrict__ key, const uint8_t* __restrict__ gate, int heads, int from,
                                                              const uint16_t* __restrict__ b, const Act8 x, int T, const Opened out, uint16_t* __restrict__ sigmoids) {
    extern __shared__ __align__(16) char shared[];
    const int warp = threadIdx.x >> 5, parts = heads * kHeadDim / kPartRows, block = from + blockIdx.y;
    const Pass rows(blockIdx.x, T);
    if (block < parts) {
        auto& room = *reinterpret_cast<TileRoom<TY>*>(shared);
        stage_grid<TY>(room.grid);
        const int tile = (block * kPromptWarps + warp) * kTwo;
        float f[kTwo][kEights][4];
        tile_product<TY>(f, room, gate + (size_t) tile * (kEmbd / kTileCols) * kTileBytes<TY>, kEmbd / kTileCols, Whole{x, kEmbd}, rows.n, rows);
#pragma unroll
        for (int m = 0; m < kTwo; ++m)
            each_value<2>(f[m], rows.n, [&](int e, int r, float v) {
                sigmoids[(size_t) rows(e) * heads * kHeadDim + (tile + m) * kTileRows + r] = half_of(sigmoid(v));
            });
        return;
    }
    constexpr int kQ = kQueryRank / 32, kKv = kKeyRow / 32;
    const int unit = (block - parts) * kPromptWarps + warp, all = kQ + kKv + (key != nullptr ? kIndexDim / 32 : 0);
    const int which = unit < kQ ? 0 : unit < kQ + kKv ? 1 : 2, at = unit - (which == 0 ? 0 : which == 1 ? kQ : kQ + kKv);
    const uint8_t* const w = which == 0 ? l.q_a : which == 1 || unit >= all ? l.kv_a : key;
    float* const y = which == 0 ? out.q : which == 1 ? out.kv : out.key;
    const int ld = which == 0 ? kQueryRank : which == 1 ? kKeyRow : kIndexDim;
    float f[kEights][8];
    unit_product(f, *reinterpret_cast<UnitRoom<kStageUnits>*>(shared), w + (unit < all ? (size_t) at * (kEmbd / 16) * kUnitBytes : 0), kEmbd / 16, b, rows.n, rows);
    if (unit < all) each_value<4>(f, rows.n, [&](int e, int r, float v) { y[(size_t) rows(e) * ld + 32 * at + r] = v; });
}

// The inner queries, normed: int8 for the heads, BF16 for the indexer. A warp a row.
__global__ void __launch_bounds__(256) inner_kernel(const float* __restrict__ q, const float* __restrict__ norm, int T, const Act8 out, uint16_t* __restrict__ b) {
    constexpr int kUnits = kQueryRank / 32;
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); t < T; t += gridDim.x * (blockDim.x / 32)) {
        const float* const from = q + (size_t) t * kQueryRank;
        float s = 0.0f;
#pragma unroll 4
        for (int u = 0; u < kUnits; ++u) {
            const float v = from[32 * u + lane];
            s = __fmaf_rn(v, v, s);
        }
        const float inv = rsqrtf(__fmaf_rn(warp_sum(s), 1.0f / kQueryRank, kNormEps));
#pragma unroll 1
        for (int u = 0; u < kUnits; ++u) {
            const float v = from[32 * u + lane] * inv * __ldg(norm + 32 * u + lane);
            put_unit(v, out, (size_t) t * kUnits + u);
            if (b != nullptr) b[(size_t) t * kQueryRank + 32 * u + lane] = (uint16_t) bf_bits(v);
        }
    }
}

__global__ void __launch_bounds__(256) angles_kernel(const RopePos* __restrict__ places, int T, float2* __restrict__ window, float2* __restrict__ sparse) {
#pragma unroll 1
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * (kRope / 2); i += gridDim.x * blockDim.x) {
        const RopePos at = places[i / (kRope / 2)];
        const int pair = i % (kRope / 2);
        const Angle a(kTurnsWindow, at, pair), b(kTurnsSparse, at, pair);
        window[i] = make_float2(a.c, a.s), sparse[i] = make_float2(b.c, b.s);
    }
}

/// Lanes 4 m + t (m = 0 .. 3) of eight groups of four have a column m of four bytes each, a byte a row: lane m's row m of them.
__device__ __forceinline__ uint32_t across(uint32_t mine, int m) {
    const bool low = !(m & 2), even = !(m & 1);
    const uint32_t far = __shfl_xor_sync(0xffffffffu, mine, 8);
    const uint32_t half = __byte_perm(low ? mine : far, low ? far : mine, low ? 0x5410 : 0x7632);     // two rows of columns m % 2 and m % 2 + 2
    const uint32_t near = __shfl_xor_sync(0xffffffffu, half, 4);
    return __byte_perm(even ? half : near, even ? near : half, even ? 0x6240 : 0x7351);
}

// A head's queries: q_b, then the plain part into the latents' space, the rest turned by the rows' positions.
struct QueryMemory {
    union {
        TileRoom<iq::Q8_0> room;
        uint16_t plain[kEntries][kPlain + 16];               // a row is a piece longer than its values, as a stage's are
    };
    float top[kPromptWarps][kEntries];
    int head, first;                                          // the block's: a warp has no register left for them after q_b
};
__global__ void __launch_bounds__(kPromptThreads) queries_kernel(const HeadWeights w, int heads, const Act8 inner, const float2* __restrict__ angles, const Rounds rounds,
                                                                 int8_t* __restrict__ codes, float* __restrict__ scale, uint16_t* __restrict__ turned) {
    extern __shared__ __align__(16) char shared[];
    QueryMemory& S = *reinterpret_cast<QueryMemory*>(shared);
    static_assert(kPartRows == kHeadDim && kLatent == 2 * kPartUnits && kKeyGroup == 64 && kPlain % 64 == 0);
    const Share share(rounds, blockIdx.x);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, n = share.n;
    if (n == 0) return;
    if (threadIdx.x == 0) S.head = share.part, S.first = share.first;
    const auto rows = [&](int e) { return S.first + e; };
    {
        constexpr int kTiles = kQueryRank / kTileCols;
        float f[kTwo][kEights][4];
        const int tile = warp * kTwo;
        tile_product<iq::Q8_0>(f, S.room, w.q_b.w + ((size_t) share.part * (kHeadDim / kTileRows) + tile) * kTiles * kTileBytes<iq::Q8_0>, kTiles, Whole{inner, kQueryRank}, n, share);
#pragma unroll
        for (int m = 0; m < kTwo; ++m) {
            const int col = (tile + m) * kTileRows;
            if (col < kPlain) {
                each_value<2>(f[m], n, [&](int e, int r, float v) { S.plain[e][col + r] = (uint16_t) bf_bits(v); });
                continue;
            }
            // lanes 4 g + t of an even and the next odd g have the halves of two pairs, 8 columns apart: the even one turns the first, the other the second
            const int odd = g & 1, c = col - kPlain + 8 * odd + g - odd;
#pragma unroll
            for (int k = 0; k < kEights; ++k)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int e = 8 * k + 2 * t + i;
                    if (8 * k >= n) break;
                    const float low = f[m][k][i], high = f[m][k][2 + i], mine = odd ? high : low, other = __shfl_xor_sync(0xffffffffu, odd ? low : high, 4);
                    if (e >= n) continue;
                    const Angle turn(__ldg(angles + (size_t) rows(e) * (kRope / 2) + c / 2));
                    const float a = odd ? other : mine, b = odd ? mine : other;
                    *reinterpret_cast<uint32_t*>(turned + ((size_t) rows(e) * heads + S.head) * kRope + c) = bf_bits(turn.first(a, b)) | bf_bits(turn.second(a, b)) << 16;
                }
        }
    }
    __syncthreads();
    constexpr int kUnits = kPlain / 16;
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int unit = half * kPromptWarps + warp, group = unit / 2;
        float f[kEights][8];
        block_units(f, w.k_b + ((size_t) S.head * (kLatent / 32) + unit) * kUnits * kUnitBytes, kUnits, n,
                    [&](int k, int u) { return *reinterpret_cast<const uint2*>(S.plain[8 * k + g] + 16 * u + 4 * t); });
        // a scale for 64 of them: two warps'
#pragma unroll
        for (int k = 0; k < kEights; ++k)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (8 * k >= n) break;
                float top = fmaxf(fmaxf(fabsf(f[k][i]), fabsf(f[k][2 + i])), fmaxf(fabsf(f[k][4 + i]), fabsf(f[k][6 + i])));
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
                if (g == 0) S.top[warp][8 * k + 2 * t + i] = top;
            }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kEights; ++k)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int e = 8 * k + 2 * t + i;
                if (8 * k >= n) break;
                const Scale s(fmaxf(S.top[warp][min(e, n - 1)], S.top[warp ^ 1][min(e, n - 1)]));
                uint32_t four = 0;
#pragma unroll
                for (int r = 0; r < 4; ++r) four |= (uint32_t) (uint8_t) s.code(f[k][2 * r + i]) << (8 * r);
                four = across(four, g & 3);
                if (e >= n) continue;
                const size_t to = (size_t) rows(e) * heads + S.head;
                *reinterpret_cast<uint32_t*>(codes + to * kLatent + 32 * unit + 8 * (g & 3) + (g & 4)) = four;
                if (g == 0 && (warp & 1) == 0) scale[to * kKeyGroups + group] = __fmul_rn(s.s, 1.0f / 16);
            }
        __syncthreads();
    }
}

// attn_output: the card's part, FP16
template <int TY>
__global__ void __launch_bounds__(kPromptThreads) out_kernel(const uint8_t* __restrict__ w, int cols, const Act8 x, const Rounds rounds, uint16_t* __restrict__ own) {
    extern __shared__ __align__(16) char shared[];
    auto& room = *reinterpret_cast<TileRoom<TY>*>(shared);
    const Share rows(rounds, blockIdx.x);
    if (rows.n == 0) return;
    stage_grid<TY>(room.grid);
    const int tile = (rows.part * kPromptWarps + (threadIdx.x >> 5)) * kTwo;
    float f[kTwo][kEights][4];
    tile_product<TY>(f, room, w + (size_t) tile * (cols / kTileCols) * kTileBytes<TY>, cols / kTileCols, Whole{x, cols}, rows.n, rows);
#pragma unroll
    for (int m = 0; m < kTwo; ++m)
        each_value<2>(f[m], rows.n, [&](int e, int r, float v) { own[(size_t) rows(e) * kEmbd + (tile + m) * kTileRows + r] = half_of(v); });
}

// ---- the first layer's dense block ----

// Four warps have the gate's rows and four the other projection's: what those leave in place of their operands.
__global__ void __launch_bounds__(kPromptThreads) dense_in_kernel(const DenseWeights w, const uint16_t* __restrict__ x, int T, uint16_t* __restrict__ hidden) {
    extern __shared__ __align__(16) char shared[];
    constexpr int kHalfWarps = kPromptWarps / 2;
    float(&up)[kHalfWarps][kEights][8][32] = *reinterpret_cast<float(*)[kHalfWarps][kEights][8][32]>(shared);
    static_assert(sizeof(up) <= sizeof(UnitRoom<kStageUnits>));
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, unit = blockIdx.y * kHalfWarps + warp % kHalfWarps;
    const Pass rows(blockIdx.x, T);
    float f[kEights][8];
    unit_product(f, *reinterpret_cast<UnitRoom<kStageUnits>*>(shared), (warp < kHalfWarps ? w.gate : w.up) + (size_t) unit * (kEmbd / 16) * kUnitBytes, kEmbd / 16, x,
                 rows.n, rows);
    if (warp >= kHalfWarps)
#pragma unroll
        for (int n = 0; n < kEights; ++n)
#pragma unroll
            for (int i = 0; i < 8; ++i) up[warp - kHalfWarps][n][i][lane] = f[n][i];
    __syncthreads();
    if (warp >= kHalfWarps) return;
#pragma unroll
    for (int n = 0; n < kEights; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) f[n][i] = __fmul_rn(silu(f[n][i]), up[warp][n][i][lane]);
    each_value<4>(f, rows.n, [&](int e, int r, float v) { hidden[(size_t) rows(e) * (kDenseFf / 2) + 32 * unit + r] = (uint16_t) bf_bits(v); });
}

/// 32 rows a warp of a BF16 matrix that leads to the residual, `cols` columns: with `more` [T][kEmbd] added, FP16.
__global__ void __launch_bounds__(kPromptThreads) back_kernel(const uint8_t* __restrict__ w, int cols, const uint16_t* __restrict__ x, int T, const float* __restrict__ more,
                                                              uint16_t* __restrict__ own) {
    extern __shared__ __align__(16) char shared[];
    const int unit = blockIdx.y * kPromptWarps + (threadIdx.x >> 5);
    const Pass rows(blockIdx.x, T);
    float f[kEights][8];
    unit_product(f, *reinterpret_cast<UnitRoom<kStageUnits>*>(shared), w + (size_t) unit * (cols / 16) * kUnitBytes, cols / 16, x, rows.n, rows);
    each_value<4>(f, rows.n, [&](int e, int r, float v) {
        const size_t at = (size_t) rows(e) * kEmbd + 32 * unit + r;
        own[at] = half_of(more != nullptr ? __fadd_rn(v, more[at]) : v);
    });
}

// ---- the n-gram table ----

constexpr int kVectors = kStreams + 1, kHalf = kEmbd / kCards;
constexpr float kRowEps = 1.1920928955078125e-7f;

// The table's rows, normed and weighed: a warp a token.
__global__ void __launch_bounds__(256) grams_kernel(const float* __restrict__ norm, const uint16_t* __restrict__ rows, const int32_t* __restrict__ valid, int T,
                                                    uint16_t* __restrict__ x) {
    constexpr int kSteps = kEngramWidth / 32;
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); t < T; t += gridDim.x * (blockDim.x / 32))
#pragma unroll 1
        for (int r = 0; r < kEngramRows; ++r) {
            const size_t at = ((size_t) t * kEngramRows + r) * kEngramWidth + lane;
            float v[kSteps], s[kSteps];
#pragma unroll
            for (int k = 0; k < kSteps; ++k) v[k] = bf(rows[at + 32 * k]), s[k] = warp_sum(__fmul_rn(v[k], v[k]));
            const float inv = valid[t] ? rsqrtf(__fmaf_rn(__fadd_rn(__fadd_rn(s[0], s[1]), s[2]), 1.0f / kEngramWidth, kRowEps)) : 0.0f;
#pragma unroll
            for (int k = 0; k < kSteps; ++k) x[at + 32 * k] = (uint16_t) bf_bits(__fmul_rn(__fmul_rn(v[k], inv), __ldg(norm + r * kEngramWidth + 32 * k + lane)));
        }
}
__global__ void __launch_bounds__(kPromptThreads) keys_kernel(const EngramWeights w, int card, const uint16_t* __restrict__ x, int T, uint16_t* __restrict__ own) {
    extern __shared__ __align__(16) char shared[];
    const int unit = blockIdx.y * kPromptWarps + (threadIdx.x >> 5), vector = unit / (kHalf / 32), col = unit % (kHalf / 32) * 32;
    const Pass rows(blockIdx.x, T);
    float f[kEights][8];
    unit_product(f, *reinterpret_cast<UnitRoom<kStageUnits>*>(shared), w.kv + (size_t) unit * (kEngramIn / 16) * kUnitBytes, kEngramIn / 16, x, rows.n, rows);
    each_value<4>(f, rows.n, [&](int e, int r, float v) {
        own[((size_t) rows(e) * kVectors + vector) * kHalf + col + r] = half_of(__fadd_rn(v, __ldg(w.kv_bias + vector * kEmbd + card * kHalf + col + r)));
    });
}

bool prompt_rows(int T) { return T >= 1 && T <= kChunk; }
template <int TY>
constexpr size_t kOpenShared = std::max(sizeof(TileRoom<TY>), sizeof(UnitRoom<kStageUnits>));
constexpr int kRowBlocks = 82 * 4;                             // of kernels whose warps take a row each

}  // namespace

void prompt_open(const LatentWeights& w, const uint8_t* index_key, const Tiles& gate, int heads, const uint16_t* b, const Act8& x, int T, const Opened& out,
                 uint16_t* sigmoids, void* stream) {
    require(prompt_rows(T) && (index_key == nullptr) == (out.key == nullptr) && heads * kHeadDim % kPartRows == 0, "prompt_open: rows");
    static_assert(kQueryRank % kPartUnits == 0);
    const int units = (kQueryRank + kKeyRow + (index_key ? kIndexDim : 0)) / 32, gates = heads * kHeadDim / kPartRows, from = sigmoids ? 0 : gates + kQueryRank / kPartUnits,
              parts = gates + (units + kPromptWarps - 1) / kPromptWarps - from;
    switch (gate.type) {
#define GRANITE_HY_CASE(TY)                                                                                                                                        \
    case iq::TY:                                                                                                                                                   \
        allow_shared(open_kernel<iq::TY>, kOpenShared<iq::TY>, "prompt_open");                                                                                     \
        open_kernel<iq::TY><<<dim3(passes(T), parts), kPromptThreads, kOpenShared<iq::TY>, (cudaStream_t) stream>>>(w, index_key, gate.w, heads, from, b, x, T, out, sigmoids); \
        break;
        GRANITE_HY_GATE_TYPES(GRANITE_HY_CASE)
#undef GRANITE_HY_CASE
        default: throw std::runtime_error("hy_v4_flash prompt_open: no kernel for the gate's type");
    }
    check_launch("prompt_open");
}
void prompt_inner(const LatentWeights& w, const float* q, int T, const Act8& out, uint16_t* b, void* stream) {
    require(prompt_rows(T), "prompt_inner: rows");
    inner_kernel<<<std::min((T + 7) / 8, kRowBlocks), 256, 0, (cudaStream_t) stream>>>(q, w.q_norm, T, out, b);
    check_launch("prompt_inner");
}
void prompt_angles(const RopePos* places, int T, const RowAngles& out, void* stream) {
    require(prompt_rows(T), "prompt_angles: rows");
    angles_kernel<<<std::min((T * (kRope / 2) + 255) / 256, kRowBlocks), 256, 0, (cudaStream_t) stream>>>(places, T, reinterpret_cast<float2*>(out.window),
                                                                                                         reinterpret_cast<float2*>(out.sparse));
    check_launch("prompt_angles");
}
void prompt_queries(const HeadWeights& w, int heads, const Act8& inner, const float* angles, int T, const HeadQueries& out, void* stream) {
    require(prompt_rows(T) && w.q_b.type == iq::Q8_0, "prompt_queries: rows");
    allow_shared(queries_kernel, sizeof(QueryMemory), "prompt_queries");
    const Rounds rounds(T, heads);
    queries_kernel<<<rounds.blocks, kPromptThreads, sizeof(QueryMemory), (cudaStream_t) stream>>>(w, heads, inner, reinterpret_cast<const float2*>(angles), rounds, out.codes, out.scale,
                                                                                                  out.turned);
    check_launch("prompt_queries");
}
void prompt_attention_out(const Tiles& w, int heads, const Act8& x, int T, uint16_t* own, void* stream) {
    require(prompt_rows(T) && kEmbd % kPartRows == 0, "prompt_attention_out: rows");
    const Rounds rounds(T, kEmbd / kPartRows);
    switch (w.type) {
#define GRANITE_HY_CASE(TY)                                                                                                                                        \
    case iq::TY:                                                                                                                                                   \
        allow_shared(out_kernel<iq::TY>, sizeof(TileRoom<iq::TY>), "prompt_attention_out");                                                                        \
        out_kernel<iq::TY><<<rounds.blocks, kPromptThreads, sizeof(TileRoom<iq::TY>), (cudaStream_t) stream>>>(w.w, heads * kHeadDim, x, rounds, own); \
        break;
        GRANITE_HY_GATE_TYPES(GRANITE_HY_CASE)
#undef GRANITE_HY_CASE
        default: throw std::runtime_error("hy_v4_flash prompt_attention_out: no kernel for its type");
    }
    check_launch("prompt_attention_out");
}
void prompt_dense(const DenseWeights& w, const uint16_t* x, int T, uint16_t* hidden, uint16_t* own, void* stream) {
    require(prompt_rows(T), "prompt_dense: rows");
    static_assert(kDenseFf / 2 % (kPartUnits / 2) == 0 && kDenseFf / 2 / 16 % kStageUnits == 0);
    constexpr size_t kBytes = sizeof(UnitRoom<kStageUnits>);
    allow_shared(dense_in_kernel, kBytes, "prompt_dense"), allow_shared(back_kernel, kBytes, "prompt_dense");
    dense_in_kernel<<<dim3(passes(T), kDenseFf / 2 / (kPartUnits / 2)), kPromptThreads, kBytes, (cudaStream_t) stream>>>(w, x, T, hidden);
    back_kernel<<<dim3(passes(T), kEmbd / kPartUnits), kPromptThreads, kBytes, (cudaStream_t) stream>>>(w.down, kDenseFf / 2, hidden, T, nullptr, own);
    check_launch("prompt_dense");
}
void prompt_engram(const EngramWeights& w, int card, const uint16_t* rows, const int32_t* valid, int T, uint16_t* x, uint16_t* own, void* stream) {
    require(prompt_rows(T), "prompt_engram: rows");
    static_assert(kVectors * kHalf % kPartUnits == 0);
    allow_shared(keys_kernel, sizeof(UnitRoom<kStageUnits>), "prompt_engram");
    grams_kernel<<<std::min((T + 7) / 8, kRowBlocks), 256, 0, (cudaStream_t) stream>>>(w.row_norm, rows, valid, T, x);
    keys_kernel<<<dim3(passes(T), kVectors * kHalf / kPartUnits), kPromptThreads, sizeof(UnitRoom<kStageUnits>), (cudaStream_t) stream>>>(w, card, x, T, own);
    check_launch("prompt_engram");
}
void prompt_back(const uint8_t* w, int cols, const uint16_t* x, int T, const float* more, uint16_t* own, void* stream) {
    require(prompt_rows(T) && cols / 16 % kStageUnits == 0, "prompt_back: rows");
    allow_shared(back_kernel, sizeof(UnitRoom<kStageUnits>), "prompt_back");
    back_kernel<<<dim3(passes(T), kEmbd / kPartUnits), kPromptThreads, sizeof(UnitRoom<kStageUnits>), (cudaStream_t) stream>>>(w, cols, x, T, more, own);
    check_launch("prompt_back");
}

}  // namespace granite::models::hy_v4_flash
