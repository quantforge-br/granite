// src/models/hy_v4_flash/kernels/draft.cu - the drafter's own launches (granite/models/hy_v4_flash/kernels.hpp): its rows between two
// sublayers, its feed-forward blocks, and the drafts one after the other.
//
// A step's block has a row. In what goes from draft to draft every block of a launch reads the same few words of the other card: the
// last block to be through with them empties them, and only then sends what the other card answers. That block also adds what
// all of them made, in their order.
#include "words.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kHalf = kEmbd / kCards, kTokens = kVocab / kCards;

/// The block's threads, when all are through with what came before: true for all of them in the last of `blocks` blocks.
__device__ __forceinline__ bool last_block(uint32_t* count, int blocks, bool& last) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(count, 1u) == (uint32_t) blocks - 1;
        if (last) *count = 0u;
        __threadfence();
    }
    __syncthreads();
    return last;
}
/// N words of the other card for everyone in the block; they stay.
template <int N>
__device__ __forceinline__ void see_words(uint32_t (&got)[N], const uint32_t* from, uint32_t* abort) {
#pragma unroll 1
    for (int i = threadIdx.x; i < N / 4; i += blockDim.x) reinterpret_cast<uint4*>(got)[i] = take_words(from + 4 * i, abort);
}
__device__ __forceinline__ void empty_words(uint32_t* words, int n) {
#pragma unroll 1
    for (int i = threadIdx.x; i < n / 4; i += blockDim.x) reinterpret_cast<uint4*>(words)[i] = make_uint4(0u, 0u, 0u, 0u);
}
__device__ __forceinline__ float bf_of(const uint32_t* words, int c) { return bf(words[c / 2] >> (16 * (c & 1)) & 0xffffu); }

/// One rounded row in shared memory, the first of a product's eight entries.
struct Single {
    const int8_t* q;
    const float* s;
    int lane;
    __device__ __forceinline__ uint2 codes(int column) const { return lane < 4 ? *reinterpret_cast<const uint2*>(q + column + 8 * lane) : make_uint2(0u, 0u); }
    __device__ __forceinline__ void scales(int unit, float (&v)[2]) const { v[0] = (lane & 3) == 0 ? s[unit] : 0.0f, v[1] = 0.0f; }
};
/// The kEmbd values x(c), normed and weighed, as int8 from the group's first on. `part` is the warps' own.
template <int WARPS, class X>
__device__ __forceinline__ void round_row(const X& x, const float* weigh, int8_t* q, float* scale, float (&part)[WARPS]) {
    constexpr int kUnits = kEmbd / kUnit;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float sum = 0.0f;
#pragma unroll 1
    for (int u = warp; u < kUnits; u += WARPS) {
        const float v = x(kUnit * u + lane);
        sum = __fmaf_rn(v, v, sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) part[warp] = sum;
    __syncthreads();
    sum = part[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) sum = __fadd_rn(sum, part[w]);
    const float inv = rsqrtf(__fmaf_rn(sum, 1.0f / kEmbd, kNormEps));
#pragma unroll 1
    for (int u = warp; u < kUnits; u += WARPS) {
        const float v = __fmul_rn(__fmul_rn(x(kUnit * u + lane), inv), __ldg(weigh + kUnit * u + lane));
        const Scale s(warp_max(fabsf(v)));
        q[kUnit * u + lane] = (int8_t) s.code(v);
        if (lane == 0) scale[u] = s.s;
    }
    __syncthreads();
}
__device__ __forceinline__ uint4 four(const float (&v)[4]) {
    return make_uint4(filled(__float_as_uint(v[0])), filled(__float_as_uint(v[1])), filled(__float_as_uint(v[2])), filled(__float_as_uint(v[3])));
}
/// A token's embedding to the other card, by all of the block's threads.
__device__ __forceinline__ void send_token(const uint16_t* row, uint32_t* to) {
#pragma unroll 1
    for (int i = threadIdx.x; i < kEmbd / 8; i += blockDim.x) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(row) + i);
        bk::ll_send(to + 4 * i, make_uint4(filled(v.x), filled(v.y), filled(v.z), filled(v.w)));
    }
}

// ---- the block's rows ----

constexpr int kWarps = 4, kThreads = 32 * kWarps, kFuseBlocks = kHalf / kTileRows;

// A block has 16 of the card's rows of the matrix.
__global__ void __launch_bounds__(kThreads) fuse_kernel(const DraftWeights w, int card, const uint16_t* __restrict__ embd, const DraftPlace* at, const uint16_t* __restrict__ states,
                                                        const DraftWork k, uint32_t* abort) {
    __shared__ struct {
        __align__(16) uint32_t token[kEmbd / 2];
        __align__(16) int8_t q[2 * kEmbd];
        float scale[2 * kEmbd / kUnit], squares[kWarps];
        Left<2> part[kWarps];
        bool last;
    } S;
    constexpr int kTiles = 2 * kEmbd / kTileCols, kPieces = kEmbd / 8 / kFuseBlocks;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = at->token - card * kTokens;
    const bool here = row >= 0 && row < kTokens;
    if (here) {
#pragma unroll 1
        for (int i = tid; i < kEmbd / 8; i += kThreads) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(embd + (size_t) row * kEmbd) + i);
            reinterpret_cast<uint4*>(S.token)[i] = v;
            if (i / kPieces == blockIdx.x && k.token_link.to != nullptr) bk::ll_send(k.token_link.to + 4 * i, make_uint4(filled(v.x), filled(v.y), filled(v.z), filled(v.w)));
        }
        __syncthreads();
    } else {
        see_words(S.token, k.token_link.from, abort);
        if (last_block(k.count, kFuseBlocks, S.last)) empty_words(k.token_link.from, kEmbd / 2);
#pragma unroll 1
        for (int i = tid; i < kEmbd / 2; i += kThreads) S.token[i] = ~S.token[i];
        __syncthreads();
    }
    if (tid < kPieces) reinterpret_cast<uint4*>(k.token)[blockIdx.x * kPieces + tid] = reinterpret_cast<const uint4*>(S.token)[blockIdx.x * kPieces + tid];
    const uint16_t* const state = states + (size_t) at->row * kEmbd;
    round_row([&](int c) { return bf_of(S.token, c); }, w.token_norm, S.q, S.scale, S.squares);
    round_row([&](int c) { return bf(state[c]); }, w.state_norm, S.q + kEmbd, S.scale + kEmbd / kUnit, S.squares);
    TileSums f;
    run_tiles<iq::Q8_0>(f, w.fuse.w + (size_t) blockIdx.x * kTiles * kTileBytes<iq::Q8_0>, nullptr, Single{S.q, S.scale, lane}, warp * (kTiles / kWarps), kTiles / kWarps);
    S.part[warp].put(f);
    __syncthreads();
    if (tid < kTileRows / 4) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 4 * tid + i;
            v[i] = S.part[0].at(r, 0);
#pragma unroll
            for (int p = 1; p < kWarps; ++p) v[i] = __fadd_rn(v[i], S.part[p].at(r, 0));
        }
        const int col = blockIdx.x * kTileRows + 4 * tid;
        *reinterpret_cast<float4*>(k.fused + col) = make_float4(v[0], v[1], v[2], v[3]);
        if (k.fused_link.to != nullptr) bk::ll_send(k.fused_link.to + col, four(v));
    }
}

constexpr int kStepWarps = 8, kStepThreads = 32 * kStepWarps, kEach = kEmbd / kStepThreads;
static_assert(kEach * kStepThreads == kEmbd);

__global__ void __launch_bounds__(kStepThreads) step_kernel(const DraftWeights w, int card, const DraftAdd a, const DraftRead r, int T, const DraftWork k, uint32_t* abort) {
    __shared__ struct {
        __align__(16) uint32_t got[kEmbd / 2];
        float part[kStepWarps];
        bool last;
    } S;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = blockIdx.x;
    const auto column = [&](int i) { return kUnit * (warp + kStepWarps * i) + lane; };
    const auto total = [&](float v) {                          // everyone's, in the warps' order
        v = warp_sum(v);
        if (lane == 0) S.part[warp] = v;
        __syncthreads();
        v = S.part[0];
#pragma unroll
        for (int i = 1; i < kStepWarps; ++i) v = __fadd_rn(v, S.part[i]);
        __syncthreads();
        return v;
    };
    const auto root = [](float squares) { return rsqrtf(__fmaf_rn(squares, 1.0f / kEmbd, kNormEps)); };
    float* const row = k.x + (size_t) t * kEmbd;
    float v[kEach];
    if (a.own == nullptr) {
        const bool fused = t < kFusedRows;
        if (fused) {
            see_words(S.got, k.fused_link.from, abort);
            if (last_block(k.count, T < kFusedRows ? T : kFusedRows, S.last)) empty_words(k.fused_link.from, kHalf);
        }
        const uint16_t* const embd = t ? w.mask : k.token;
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            const int c = column(i);
            v[i] = bf(embd[c]);
            if (fused) v[i] = __fmaf_rn(c / kHalf == card ? k.fused[c % kHalf] : __uint_as_float(~S.got[c % kHalf]), __ldg(w.gate[t] + c), v[i]);
        }
    } else {
        uint32_t* const from = a.link.from + (size_t) t * (kEmbd / 2);
#pragma unroll 1
        for (int i = tid; i < kEmbd / 8; i += kStepThreads) {
            reinterpret_cast<uint4*>(S.got)[i] = take_words(from + 4 * i, abort);
            reinterpret_cast<uint4*>(from)[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        const uint16_t* const own = a.own + (size_t) t * kEmbd;
        float squares = 0.0f;
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            const int c = column(i);
            v[i] = __fadd_rn(bk::half_value(own[c]), bk::half_value(~S.got[c / 2] >> (16 * (c & 1)) & 0xffffu));
            squares = __fmaf_rn(v[i], v[i], squares);
        }
        const float scale = a.norm != nullptr ? root(total(squares)) : 1.0f;
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            const int c = column(i);
            v[i] = __fmaf_rn(scale, a.norm != nullptr ? __fmul_rn(v[i], __ldg(a.norm + c)) : v[i], row[c]);
        }
    }
    float squares = 0.0f;
#pragma unroll
    for (int i = 0; i < kEach; ++i) row[column(i)] = v[i], squares = __fmaf_rn(v[i], v[i], squares);
    const float inv = root(total(squares));
    squares = 0.0f;
    float sure = 0.0f;
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        const int c = column(i);
        v[i] = __fmul_rn(__fmul_rn(v[i], inv), __ldg(r.norm + c));
        if (r.b != nullptr) r.b[(size_t) t * kEmbd + c] = (uint16_t) bf_bits(v[i]);
        put_unit(v[i], r.q, ((size_t) t * kEmbd + c) / kUnit);
        if (r.last) squares = __fmaf_rn(v[i], v[i], squares), sure = __fmaf_rn(v[i], __ldg(w.confidence + c), sure);
    }
    if (!r.last) return;
    const float again = root(total(squares));
    sure = total(sure);
    if (tid == 0) k.chance[t] = sure;
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        const int c = column(i);
        put_unit(__fmul_rn(__fmul_rn(v[i], again), __ldg(w.correct_state_norm + c)), r.state, ((size_t) t * kEmbd + c) / kUnit);
    }
}

// ---- the products of two matrices with a row, tile by tile ----

constexpr int kPairWarps = 8, kPairThreads = 32 * kPairWarps;

// A block has 32 rows of both: a warp half of the columns of 16 of one.
template <bool LEAD>
__global__ void __launch_bounds__(kPairThreads) in_kernel(const uint8_t* __restrict__ w, const Act8 x, int T, const Act8 hidden, float* __restrict__ lead) {
    __shared__ Left<2> part[kPairWarps];
    constexpr int kTiles = kEmbd / kTileCols, kCols = (LEAD ? kEmbd : kDraftFf) / kCards;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    TileSums f;
    run_tiles<iq::Q8_0>(f, w + (size_t) (blockIdx.x * 4 + (warp >> 1)) * kTiles * kTileBytes<iq::Q8_0>, nullptr, entries(x, kEmbd, lane, [&](int e) { return e < T ? e : -1; }),
                        (warp & 1) * (kTiles / 2), kTiles / 2);
    part[warp].put(f);
    __syncthreads();
    static_assert(kPairWarps == kPass);
    if (warp >= T) return;
    const auto sum = [&](int up) {
        const Left<2>* const p = part + 4 * (lane >> 4) + 2 * up;
        return __fadd_rn(p[0].at(lane & 15, warp), p[1].at(lane & 15, warp));
    };
    const float g = sum(0), u = sum(1);
    if constexpr (LEAD) lead[(size_t) warp * 2 * kCols + 32 * blockIdx.x + lane] = g, lead[((size_t) warp * 2 + 1) * kCols + 32 * blockIdx.x + lane] = u;
    else put_unit(__fmul_rn(silu(g), u), hidden, (size_t) warp * (kCols / kUnit) + blockIdx.x);
}

// ---- from draft to draft ----

/// The row of the card's embeddings that a key's token has.
__device__ __forceinline__ size_t row_of(uint64_t key, int card) { return (size_t) (~(uint32_t) key - (uint32_t) (card * kTokens)); }
/// A card's likeliest token as words, none of them zero.
__device__ __forceinline__ uint4 key_words(uint64_t key) { return make_uint4((uint32_t) (key >> 32), (uint32_t) key, 1u, 1u); }

constexpr int kCorrectBlocks = kHalf / kTileRows;

// A block has 16 of the hidden values, two warps the gate's rows and two the other projection's; then those values' part of the way down.
__global__ void __launch_bounds__(kThreads) correct_kernel(const DraftWeights w, int card, const uint16_t* __restrict__ embd, int j, const DraftWork k, uint32_t* abort) {
    __shared__ struct {
        __align__(16) uint32_t token[kEmbd / 2];
        __align__(16) int8_t q[kEmbd];
        float scale[kEmbd / kUnit], squares[kWarps];
        Left<2> part[kWarps];
        __align__(8) uint16_t hidden[kTileRows];
        uint64_t theirs;
        bool last;
    } S;
    constexpr int kTiles = kEmbd / kTileCols;
    static_assert(kThreads == kDraftRank);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // ---- the token before the row
    const uint16_t* from = k.token;
    if (j > 0) {
        if (tid == 0) {
            const uint4 v = take_words(k.best_link.from, abort);
            S.theirs = (uint64_t) v.x << 32 | v.y;
        }
        see_words(S.token, k.token_link.from, abort);
        __syncthreads();
        const uint64_t mine = k.best[0];
        from = mine > S.theirs ? embd + row_of(mine, card) * kEmbd : nullptr;
    }
    if (from != nullptr) {
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < kEmbd / 8; i += kThreads) reinterpret_cast<uint4*>(S.token)[i] = reinterpret_cast<const uint4*>(from)[i];
    } else {
#pragma unroll 1
        for (int i = tid; i < kEmbd / 2; i += kThreads) S.token[i] = ~S.token[i];
    }
    __syncthreads();
    round_row([&](int c) { return bf_of(S.token, c); }, w.correct_token_norm, S.q, S.scale, S.squares);
    // ---- the hidden values
    TileSums f;
    run_tiles<iq::Q8_0>(f, w.correct_token.w + (size_t) (blockIdx.x * 2 + (warp >> 1)) * kTiles * kTileBytes<iq::Q8_0>, nullptr, Single{S.q, S.scale, lane},
                        (warp & 1) * (kTiles / 2), kTiles / 2);
    S.part[warp].put(f);
    __syncthreads();
    if (tid < kTileRows) {
        const float* const lead = k.lead + (size_t) j * 2 * kHalf + blockIdx.x * kTileRows + tid;
        const float g = __fadd_rn(lead[0], __fadd_rn(S.part[0].at(tid, 0), S.part[1].at(tid, 0)));
        const float u = __fadd_rn(lead[kHalf], __fadd_rn(S.part[2].at(tid, 0), S.part[3].at(tid, 0)));
        S.hidden[tid] = (uint16_t) bf_bits(__fmul_rn(silu(g), u));
    }
    __syncthreads();
    // ---- down: a warp 32 rows
    {
        UnitSums d;
        run_units(d, w.down + (size_t) (warp * (kHalf / 16) + blockIdx.x) * kUnitBytes, 0, 1,
                  [&](int) { return lane < 4 ? *reinterpret_cast<const uint2*>(S.hidden + 4 * lane) : make_uint2(0u, 0u); });
        if ((lane & 3) == 0)
#pragma unroll
            for (int r = 0; r < 4; ++r) k.parts[blockIdx.x * kDraftRank + 32 * warp + 8 * r + (lane >> 2)] = d.v[r][0];
    }
    if (!last_block(k.count, kCorrectBlocks, S.last)) return;
    volatile const float* const parts = k.parts + tid;
    float v = parts[0];
#pragma unroll 1
    for (int b = 1; b < kCorrectBlocks; ++b) v = __fadd_rn(v, parts[b * kDraftRank]);
    k.delta[tid] = v;
    if (j > 0) {
        empty_words(k.token_link.from, kEmbd / 2);
        if (tid == 0) *reinterpret_cast<uint4*>(k.best_link.from) = make_uint4(0u, 0u, 0u, 0u);
    }
    __threadfence_system();
    __syncthreads();
    if (tid < kDraftRank / 4 && k.delta_link.to != nullptr) {
        const float d[4] = {k.delta[4 * tid], k.delta[4 * tid + 1], k.delta[4 * tid + 2], k.delta[4 * tid + 3]};
        bk::ll_send(k.delta_link.to + 4 * tid, four(d));
    }
}

constexpr int kPickWarps = 8, kPickThreads = 32 * kPickWarps, kPickBlocks = kTokens / 32 / kPickWarps;
static_assert(kPickBlocks * 32 * kPickWarps == kTokens);

// A warp has a tile, 32 tokens.
__global__ void __launch_bounds__(kPickThreads) pick_kernel(const DraftWeights w, int card, const uint16_t* __restrict__ embd, int j, bool more, const DraftWork k, uint32_t* abort) {
    __shared__ struct {
        __align__(16) uint32_t got[kDraftRank];
        __align__(16) int8_t q[kDraftRank];
        float delta[kDraftRank], scale[kDraftRank / kUnit];
        uint64_t best[kPickWarps];
        bool last;
    } S;
    using W = iq::Iq<iq::Q8_0>;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, tile = blockIdx.x * kPickWarps + warp;
    see_words(S.got, k.delta_link.from, abort);
    __syncthreads();
    if (tid < kDraftRank) {
        const float d = __fmul_rn(__fadd_rn(k.delta[tid], __uint_as_float(~S.got[tid])), __ldg(w.scale + j));
        const Scale s(warp_max(fabsf(d)));
        S.delta[tid] = d, S.q[tid] = (int8_t) s.code(d);
        if (lane == 0) S.scale[warp] = s.s;
    }
    __syncthreads();
    W b;
    b.load(w.out.w + (size_t) tile * kTileBytes<iq::Q8_0>, lane);
    TileSums f[2];
    const Single x{S.q, S.scale, lane};
    const auto one = [&](auto step) {
        constexpr int G = decltype(step)::value, unit = G % (kDraftRank / kUnit);
        b.open_part(G);
        float s[2];
        x.scales(unit, s);
        f[G / (kDraftRank / kUnit)].template add<G>(b, nullptr, lane, x.codes(unit * kUnit), s, nullptr);
    };
    static_assert(2 * kDraftRank == kTileCols);
    one(std::integral_constant<int, 0>{}); one(std::integral_constant<int, 1>{}); one(std::integral_constant<int, 2>{}); one(std::integral_constant<int, 3>{});
    one(std::integral_constant<int, 4>{}); one(std::integral_constant<int, 5>{}); one(std::integral_constant<int, 6>{}); one(std::integral_constant<int, 7>{});
    uint64_t best = 0;
    if ((lane & 3) == 0)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int token = 32 * tile + 8 * i + (lane >> 2);
            const float v = __fadd_rn(k.logits[(size_t) j * kTokens + token], f[i >> 1].v[i & 1][0]);
            const uint64_t key = (uint64_t) order(v) << 32 | ~(uint32_t) (card * kTokens + token);
            best = key > best ? key : best;
        }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, (unsigned long long) best, o);
        best = other > best ? other : best;
    }
    if (lane == 0) S.best[warp] = best;
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int i = 1; i < kPickWarps; ++i) best = S.best[i] > best ? S.best[i] : best;
        atomicMax(reinterpret_cast<unsigned long long*>(k.best + 1), (unsigned long long) best);
    }
    if (!last_block(k.count, kPickBlocks, S.last)) return;
    best = *const_cast<volatile const uint64_t*>(k.best + 1);
    empty_words(k.delta_link.from, kDraftRank);
    __syncthreads();
    if (tid == 0) {
        k.best[0] = best, k.best[1] = 0;
        k.found[j] = best;
        float sure = __fadd_rn(k.chance[j], __ldg(w.bias));
#pragma unroll 1
        for (int i = 0; i < kDraftRank; ++i) sure = __fmaf_rn(S.delta[i], __ldg(w.confidence + kEmbd + i), sure);
        k.sure[j] = sigmoid(sure);
    }
    __threadfence_system();
    __syncthreads();
    if (!more || k.best_link.to == nullptr) return;
    if (tid == 0) bk::ll_send(k.best_link.to, key_words(best));
    send_token(embd + row_of(best, card) * kEmbd, k.token_link.to);
}

bool draft_rows(int T) { return T >= 1 && T <= kDrafts; }

}  // namespace

void draft_fuse(const DraftWeights& w, int card, const uint16_t* embd, const DraftPlace* at, const uint16_t* states, const DraftWork& k, uint32_t* abort, void* stream) {
    require(w.fuse.type == iq::Q8_0, "draft_fuse: no kernel for its type");
    fuse_kernel<<<kFuseBlocks, kThreads, 0, (cudaStream_t) stream>>>(w, card, embd, at, states, k, abort);
    check_launch("draft_fuse");
}
void draft_step(const DraftWeights& w, int card, const DraftAdd& a, const DraftRead& r, int T, const DraftWork& k, uint32_t* abort, void* stream) {
    require(draft_rows(T), "draft_step: rows");
    step_kernel<<<T, kStepThreads, 0, (cudaStream_t) stream>>>(w, card, a, r, T, k, abort);
    check_launch("draft_step");
}
void draft_in(const Tiles& w, const Act8& x, int T, const Act8& hidden, void* stream) {
    require(draft_rows(T) && w.type == iq::Q8_0, "draft_in: rows");
    in_kernel<false><<<kDraftFf / kCards / 32, kPairThreads, 0, (cudaStream_t) stream>>>(w.w, x, T, hidden, nullptr);
    check_launch("draft_in");
}
void draft_lead(const Tiles& w, const Act8& x, int T, float* lead, void* stream) {
    require(draft_rows(T) && w.type == iq::Q8_0, "draft_lead: rows");
    in_kernel<true><<<kHalf / 32, kPairThreads, 0, (cudaStream_t) stream>>>(w.w, x, T, {}, lead);
    check_launch("draft_lead");
}
void draft_correct(const DraftWeights& w, int card, const uint16_t* embd, int j, const DraftWork& k, uint32_t* abort, void* stream) {
    require(j >= 0 && j < kDrafts && w.correct_token.type == iq::Q8_0, "draft_correct: row");
    correct_kernel<<<kCorrectBlocks, kThreads, 0, (cudaStream_t) stream>>>(w, card, embd, j, k, abort);
    check_launch("draft_correct");
}
void draft_pick(const DraftWeights& w, int card, const uint16_t* embd, int j, bool more, const DraftWork& k, uint32_t* abort, void* stream) {
    require(j >= 0 && j < kDrafts && w.out.type == iq::Q8_0, "draft_pick: row");
    pick_kernel<<<kPickBlocks, kPickThreads, 0, (cudaStream_t) stream>>>(w, card, embd, j, more, k, abort);
    check_launch("draft_pick");
}

}  // namespace granite::models::hy_v4_flash
