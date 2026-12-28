// src/models/hy_v4_flash/kernels/streams.cu - the four streams between two sublayers (granite/models/hy_v4_flash/kernels.hpp), and what the
// n-gram table adds to them.
//
// A step over a row needs three of the row's sums, each of what the one before it made: the norm of the sublayer's output, the norm
// of the streams with it in them, the norm of their mix. With v the output times its weights and k_s what stream s takes of it,
// the new streams are h_s + k_s v, and every one of those sums is a combination of products of h_s, v and the mixer's rows, whose
// coefficients are known once all of them are. So the row is read once and summed once.
//
// kStreamParts blocks share a row. Each leaves its sums in memory and counts itself, waits until all have, and adds the parts in
// their order; so the row's bits depend on the row alone. It then writes its columns, which it still has in registers.
//
// A window's row has blocks of its own, a thread a column. A prompt has rows enough for the warps: one of them has all of a block's
// columns of a row, so that its lanes bring their sums together once for six columns each, and the block has the mixer's columns in
// shared memory for the rows of its other warps. The rows go to kStreamChains chains, a warp of each part's block for one of them, all
// on the card at once. A warp leaves a row's sums, goes on to the chain's next row, and takes the row up again a turn later, when the
// others' parts have long been there: its columns are in registers.
//
// A turn's sums and count have a place for every turn that a part of the chain can still be busy with. One that leaves its part of
// turn n has finished turn n - 1 - LAG, so all had left their part of that turn and finished turn n - 2 - 2 LAG: with 2 LAG + 2
// places nobody reads what is there any more. A place's count goes on from turn to turn.
#include "words.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kCols = kEmbd / kStreamParts, kWarps = kCols / 32, kSums = 64;
static_assert(kCols == 32 * kWarps && kWarps == 6);

/// What a launch adds to the streams, of a thread's column.
struct Added {
    float v;         ///< the sublayer's output times its weights, not normed; a token's embedding
    float u;         ///< not weighted
    bool normed;     ///< whether the output is still to be normed
    float post[kStreams];
};

/// The words of a block's columns, 192 values as 96 words, by eight columns a thread; everyone's after it.
__device__ __forceinline__ void take_block(uint32_t (&got)[kCols / 2], uint32_t* from, uint32_t* abort) {
    const int tid = threadIdx.x;
    if ((tid & 7) == 0) {
        *reinterpret_cast<uint4*>(got + tid / 2) = take_words(from + tid / 2, abort);
        *reinterpret_cast<uint4*>(from + tid / 2) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
}

__device__ __forceinline__ Added added_by(const Update& u, const float* post, int t, int first, uint32_t (&got)[kCols / 2], uint32_t* abort) {
    const int tid = threadIdx.x, col = first + tid;
    Added a = {0.0f, 0.0f, false, {0.0f, 0.0f, 0.0f, 0.0f}};
    if (u.tokens != nullptr) {
        const int row = u.tokens[t] - u.first;
        uint32_t w;
        if (row >= 0 && row < kVocab / 2) {
            const uint16_t* const e = u.embd + (size_t) row * kEmbd;
            if ((tid & 7) == 0 && u.link.to != nullptr) {
                const uint4 x = __ldg(reinterpret_cast<const uint4*>(e + col));
                bk::ll_send(u.link.to + ((size_t) t * kEmbd + col) / 2, make_uint4(filled(x.x), filled(x.y), filled(x.z), filled(x.w)));
            }
            w = __ldg(e + col);
        } else if (u.embd_other != nullptr) {
            w = u.embd_other[(size_t) (u.tokens[t] - (kVocab / 2 - u.first)) * kEmbd + col];
        } else {
            take_block(got, u.link.from + ((size_t) t * kEmbd + first) / 2, abort);
            w = ~got[tid / 2] >> (16 * (tid & 1)) & 0xffffu;
        }
        a.v = bf(w);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) a.post[s] = 1.0f;
    } else if (u.own != nullptr) {
        a.u = bk::half_value(u.own[(size_t) t * kEmbd + col]);
        if (u.other != nullptr) {
            a.u = __fadd_rn(a.u, bk::half_value(u.other[(size_t) t * kEmbd + col]));
        } else if (u.link.from != nullptr) {
            take_block(got, u.link.from + ((size_t) t * kEmbd + first) / 2, abort);
            a.u = __fadd_rn(a.u, bk::half_value(~got[tid / 2] >> (16 * (tid & 1)) & 0xffffu));
        }
        a.v = __fmul_rn(a.u, __ldg(u.norm + col));
        a.normed = true;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) a.post[s] = post[t * kStreams + s];
    }
    return a;
}

/// Where the parts of a chain's turns are, of SUMS sums each.
template <int LAG, int SUMS>
struct Turns {
    static constexpr int kPlaces = 2 * LAG + 2;
    float* sums;            ///< [chains][kPlaces][kStreamParts][SUMS]
    uint32_t* arrived;      ///< [chains][kPlaces + 1], the last: the parts that are done
    __device__ __forceinline__ volatile float* place(int chain, int turn) const {
        return sums + (size_t) (chain * kPlaces + turn % kPlaces) * (kStreamParts * SUMS);
    }
    __device__ __forceinline__ uint32_t* counts(int chain) const { return arrived + chain * (kPlaces + 1); }
    /// One more part of a turn is there.
    __device__ __forceinline__ void count(int chain, int turn) const { atomicAdd(counts(chain) + turn % kPlaces, 1u); }
    /// Waits until all of a turn's are. `last`: the chain has none after it.
    __device__ __forceinline__ void wait(int chain, int turn, bool last, uint32_t* abort) const {
        volatile uint32_t* const count = counts(chain) + turn % kPlaces;
        const uint32_t whole = (uint32_t) (turn / kPlaces + 1) * kStreamParts;
        for (Patience wait(abort); *count < whole && wait.more();) {}
        // the last part that has seen them all empties the counts for the next launch
        if (last && atomicAdd(counts(chain) + kPlaces, 1u) == kStreamParts - 1)
#pragma unroll
            for (int i = 0; i <= kPlaces; ++i) counts(chain)[i] = 0u;
        __threadfence();
    }
};
/// Brings a warp's sums of its lanes' x together: lane l has numbers l N / 32 .. + N / 32 - 1 of them, first in x.
template <int N>
__device__ __forceinline__ void fold(float (&x)[N]) {
    const int lane = threadIdx.x & 31;
    const auto half = [&](auto count, int apart) {
        constexpr int n = decltype(count)::value;
        const bool high = lane & apart;
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float give = high ? x[i] : x[i + n], keep = high ? x[i + n] : x[i];
            x[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, give, apart));
        }
    };
    half(std::integral_constant<int, N / 2>{}, 16), half(std::integral_constant<int, N / 4>{}, 8), half(std::integral_constant<int, N / 8>{}, 4);
    half(std::integral_constant<int, N / 16>{}, 2), half(std::integral_constant<int, N / 32>{}, 1);
}
using BlockTurns = Turns<0, kSums>;      // a chain is a line of blocks
/// Leaves the block's sums over its columns of each thread's x as its part of a turn.
__device__ __forceinline__ void leave_sums(float (&x)[kSums], float (&part)[kWarps][kSums], const BlockTurns& turns, int turn) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    fold(x);
    part[warp][2 * lane] = x[0], part[warp][2 * lane + 1] = x[1];
    __syncthreads();
    if (tid < kSums) {
        float s = part[0][tid];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) s = __fadd_rn(s, part[w][tid]);
        turns.place(blockIdx.y, turn)[blockIdx.x * kSums + tid] = s;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) turns.count(blockIdx.y, turn);
}
/// A turn's sums over the whole row, once all of its blocks have left theirs. `last`: the group has none after it.
__device__ __forceinline__ void take_sums(float (&all)[kSums], const BlockTurns& turns, int turn, bool last, uint32_t* abort) {
    const int tid = threadIdx.x;
    if (tid == 0) turns.wait(blockIdx.y, turn, last, abort);
    __syncthreads();
    if (tid < kSums) {
        const volatile float* const parts = turns.place(blockIdx.y, turn);
        float s = parts[tid];
#pragma unroll
        for (int p = 1; p < kStreamParts; ++p) s = __fadd_rn(s, parts[p * kSums + tid]);
        all[tid] = s;
    }
    __syncthreads();
}

/// f(s, z) for each pair of streams s <= z.
template <class F>
__device__ __forceinline__ void pairs(const F& f) {
    int at = 0;
#pragma unroll
    for (int s = 0; s < kStreams; ++s)
#pragma unroll
        for (int z = s; z < kStreams; ++z) f(s, z, at++);
}
constexpr int kWith = 10, kOwn = 14, kPlainOwn = 15, kMixed = 16;   // places in the sums, then the mixer's with the output

/// What a row's sums say of its step.
struct Taken {
    float k[kStreams];       ///< what each stream takes of v
    float read[kStreams];    ///< what the next sublayer reads of each stream
    float inv;               ///< and the norm of that
    float mix;               ///< the lane's of the mixer's numbers, lane % kMixes
};
/// Of a warp whose lanes all have the sums before kMixed in `all`, and `mixed(j, k)`, the mixer's row j times the new streams, for its own j.
template <class Mixed>
__device__ __forceinline__ Taken take_step(const float* all, bool normed, const float (&post)[kStreams], const Mix& mix, int mixes, const Mixed& mixed) {
    Taken to;
    const float scale = normed ? rsqrtf(__fmaf_rn(all[kPlainOwn], 1.0f / kEmbd, kNormEps)) : 1.0f;
    float g[10], flat = 0.0f, square = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) to.k[s] = __fmul_rn(scale, post[s]);
    pairs([&](int s, int z, int at) {
        g[at] = __fmaf_rn(__fmul_rn(to.k[s], to.k[z]), all[kOwn], __fmaf_rn(to.k[z], all[kWith + s], __fmaf_rn(to.k[s], all[kWith + z], all[at])));
        if (s == z) flat = __fadd_rn(flat, g[at]);
    });
    const float norm = rsqrtf(__fmaf_rn(flat, 1.0f / (kStreams * kEmbd), kNormEps));
    const int j = threadIdx.x % kMixes, group = j / kStreams;
    float m = j < mixes ? sigmoid(__fmaf_rn(__fmul_rn(mixed(j, scale, to.k), norm), mix.scale[group], mix.base[j])) : 0.0f;
    m = to.mix = __fadd_rn(group ? __fmul_rn(m, 2.0f) : m, kStreamEps);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) to.read[s] = __shfl_sync(0xffffffffu, m, s);
    pairs([&](int s, int z, int at) {
        const float both = __fmul_rn(__fmul_rn(to.read[s], to.read[z]), g[at]);
        square = __fadd_rn(square, s == z ? both : __fmul_rn(2.0f, both));
    });
    to.inv = rsqrtf(__fmaf_rn(square, 1.0f / kEmbd, kNormEps));
    return to;
}

// ---- a window's ----

__global__ void __launch_bounds__(kCols) streams_kernel(float* __restrict__ h, float* __restrict__ post, const Update u, const Read r, const BlockTurns turns,
                                                        uint32_t* abort) {
    __shared__ __align__(16) uint32_t got[kCols / 2];
    __shared__ float part[kWarps][kSums], all[kSums];
    __shared__ Taken C;
    const int tid = threadIdx.x, lane = tid & 31, t = blockIdx.y, first = blockIdx.x * kCols, col = first + tid;
    float* const row = h + (size_t) t * kStreams * kEmbd + col;
    if (u.done != nullptr && tid < kExpertWidth / 4 / kStreamParts / 4)
        reinterpret_cast<uint4*>(u.done + (size_t) t * (kExpertWidth / 4) + blockIdx.x * (kExpertWidth / 4 / kStreamParts))[tid] = make_uint4(0u, 0u, 0u, 0u);
    const Added a = added_by(u, post, t, first, got, abort);
    float x[kSums], y[kStreams];
#pragma unroll
    for (int i = 0; i < kSums; ++i) x[i] = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) y[s] = u.tokens != nullptr ? 0.0f : row[s * kEmbd];
    pairs([&](int s, int z, int at) { x[at] = __fmul_rn(y[s], y[z]); });
#pragma unroll
    for (int s = 0; s < kStreams; ++s) x[kWith + s] = __fmul_rn(y[s], a.v);
    x[kOwn] = __fmul_rn(a.v, a.v), x[kPlainOwn] = __fmul_rn(a.u, a.u);
    constexpr int kMixedOwn = 32;        // a stream's own, whose weight comes last
#pragma unroll
    for (int j = 0; j < kMixes; ++j) {
        if (j >= r.mixes) continue;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float f = __ldg(r.mix.fn + (size_t) (j * kStreams + s) * kEmbd + col);
            x[kMixed + j] = __fmaf_rn(f, y[s], x[kMixed + j]);
            x[kMixedOwn + j * kStreams + s] = __fmul_rn(f, a.v);
        }
    }
    leave_sums(x, part, turns, 0);
    take_sums(all, turns, 0, true, abort);
    if (tid < 32) {
        const Taken to = take_step(all, a.normed, a.post, r.mix, r.mixes, [&](int j, float, const float (&k)[kStreams]) {
            float m = all[kMixed + j];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) m = __fmaf_rn(k[s], all[kMixedOwn + j * kStreams + s], m);
            return m;
        });
        if (lane == 0) C = to;
        if (blockIdx.x == 0 && r.mixes == kMixes && lane >= kStreams && lane < kMixes) post[t * kStreams + lane - kStreams] = to.mix;
    }
    __syncthreads();
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float now = __fmaf_rn(C.k[s], a.v, y[s]);
        if (u.tokens != nullptr || u.own != nullptr) row[s * kEmbd] = now;
        v = __fmaf_rn(C.read[s], now, v);
    }
    v = __fmul_rn(__fmul_rn(v, C.inv), __ldg(r.norm + col));
    if (r.b != nullptr) r.b[(size_t) t * kEmbd + col] = (uint16_t) bf_bits(v);
    if (r.q.q != nullptr) put_unit(v, r.q, ((size_t) t * kEmbd + first) / kUnit + (tid >> 5));
}

// ---- a prompt's ----

constexpr int kRowGroups = 5, kRowWarps = kStreamChains / kRowGroups, kRowLag = 1, kRowSums = 32;
static_assert(kRowGroups * kStreamParts <= 82 && kRowGroups * kRowWarps == kStreamChains);   // a block a processor
using RowTurns = Turns<kRowLag, kRowSums>;
static_assert(kStreamChains * RowTurns::kPlaces * kStreamParts * kRowSums <= kStreamFloats && kStreamChains * (RowTurns::kPlaces + 1) <= kStreamCounts);

/// A lane's six of a part's columns: 4 lane .. + 3, and 2 lane, + 1 of those from kFours on.
constexpr int kSix = 6, kFours = 128;
static_assert(kCols == 32 * kSix && kFours == 4 * 32);
__device__ __forceinline__ void six(float (&v)[kSix], const float* from) {
    const int lane = threadIdx.x & 31;
    const float4 a = reinterpret_cast<const float4*>(from)[lane];
    const float2 b = reinterpret_cast<const float2*>(from + kFours)[lane];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y;
}
__device__ __forceinline__ void put_six(float* to, const float (&v)[kSix]) {
    const int lane = threadIdx.x & 31;
    reinterpret_cast<float4*>(to)[lane] = make_float4(v[0], v[1], v[2], v[3]);
    reinterpret_cast<float2*>(to + kFours)[lane] = make_float2(v[4], v[5]);
}
/// Three words of 16-bit values.
__device__ __forceinline__ void six_halves(uint32_t (&w)[kSix / 2], const uint16_t* from) {
    const int lane = threadIdx.x & 31;
    const uint2 a = reinterpret_cast<const uint2*>(from)[lane];
    w[0] = a.x, w[1] = a.y, w[2] = reinterpret_cast<const uint32_t*>(from + kFours)[lane];
}
/// N of a lane's values as int8 under one scale with those of the LANES lanes beside it: a unit of a rounded row, the first at `at`.
template <int LANES, int N>
__device__ __forceinline__ void put_part(const float* v, const Act8& out, size_t at) {
    static_assert(LANES * N == kUnit && (N == 2 || N == 4));
    const int lane = threadIdx.x & 31, in = lane % LANES;
    float most = 0.0f;
#pragma unroll
    for (int i = 0; i < N; ++i) most = fmaxf(most, fabsf(v[i]));
#pragma unroll
    for (int o = 1; o < LANES; o <<= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
    const Scale s(most);
    uint32_t word = 0;
    int all = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int q = s.code(v[i]);
        word |= (uint32_t) (q & 255) << (8 * i), all += q;
    }
    at += lane / LANES;
    if constexpr (N == 4) reinterpret_cast<uint32_t*>(out.q + at * kUnit)[in] = word;
    else reinterpret_cast<uint16_t*>(out.q + at * kUnit)[in] = (uint16_t) word;
    if (out.sum != nullptr) {
#pragma unroll
        for (int o = 1; o < LANES; o <<= 1) all += __shfl_xor_sync(0xffffffffu, all, o);
        if (in == 0) out.sum[at] = __fmul_rn(s.s, (float) all);
    }
    if (in == 0) out.s[at] = s.s;
}

/// What a warp has of a row between its two turns, a lane's six columns of it.
struct RowPart {
    float y[kStreams][kSix], v[kSix], post[kStreams];
};

__global__ void __launch_bounds__(32 * kRowWarps, 1) rows_kernel(float* __restrict__ h, float* __restrict__ post, const Update u, const Read r, int T,
                                                                 const RowTurns turns, uint32_t* abort) {
    __shared__ struct {
        __align__(16) float fn[kMixes][kStreams][kCols];
        __align__(16) float in[kCols], out[kCols];       // the output's weights and the next sublayer's
        __align__(16) float all[kRowWarps][kRowSums];
    } S;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, first = blockIdx.x * kCols, chain = blockIdx.y * kRowWarps + warp;
    const bool normed = u.own != nullptr, adds = normed || u.tokens != nullptr;
#pragma unroll 1
    for (int i = tid; i < (kMixes * kStreams + 2) * kCols / 4; i += 32 * kRowWarps) {
        const int vector = i / (kCols / 4), at = i % (kCols / 4);
        const float* const from = vector < r.mixes * kStreams ? r.mix.fn + (size_t) vector * kEmbd
                                  : vector == kMixes * kStreams ? u.norm : vector == kMixes * kStreams + 1 ? r.norm : nullptr;
        reinterpret_cast<float4*>(S.fn[0][0])[i] = from != nullptr ? reinterpret_cast<const float4*>(from + first)[at] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();
    const auto open = [&](RowPart& c, int t, int turn) {
        const float* const row = h + (size_t) t * kStreams * kEmbd + first;
        float plain[kSix];
        uint32_t w[kSix / 2];
#pragma unroll
        for (int i = 0; i < kSix; ++i) plain[i] = c.v[i] = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) c.post[s] = normed ? post[t * kStreams + s] : u.tokens != nullptr ? 1.0f : 0.0f;
        if (u.tokens != nullptr) {
            const int at = u.tokens[t] - u.first;
            six_halves(w, at >= 0 && at < kVocab / 2 ? u.embd + (size_t) at * kEmbd + first
                                                     : u.embd_other + (size_t) (u.tokens[t] - (kVocab / 2 - u.first)) * kEmbd + first);
#pragma unroll
            for (int i = 0; i < kSix; ++i) c.v[i] = bf(w[i / 2] >> (16 * (i & 1)) & 0xffffu);
#pragma unroll
            for (int i = 0; i < kStreams * kSix; ++i) c.y[i / kSix][i % kSix] = 0.0f;
        } else {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) six(c.y[s], row + s * kEmbd);
        }
        if (normed) {
            uint32_t o[kSix / 2];
            float weight[kSix];
            six_halves(w, u.own + (size_t) t * kEmbd + first), six_halves(o, u.other + (size_t) t * kEmbd + first), six(weight, S.in);
#pragma unroll
            for (int i = 0; i < kSix; ++i) {
                plain[i] = i & 1 ? __fadd_rn(half_high(w[i / 2]), half_high(o[i / 2])) : __fadd_rn(half_low(w[i / 2]), half_low(o[i / 2]));
                c.v[i] = __fmul_rn(plain[i], weight[i]);
            }
        }
        float x[kRowSums], given[kStreams][kSix];
#pragma unroll
        for (int i = 0; i < kRowSums; ++i) x[i] = 0.0f;
#pragma unroll
        for (int i = 0; i < kSix; ++i) {
            pairs([&](int s, int z, int at) { x[at] = __fmaf_rn(c.y[s][i], c.y[z][i], x[at]); });
#pragma unroll
            for (int s = 0; s < kStreams; ++s) x[kWith + s] = __fmaf_rn(c.y[s][i], c.v[i], x[kWith + s]), given[s][i] = __fmul_rn(c.post[s], c.v[i]);
            x[kOwn] = __fmaf_rn(c.v[i], c.v[i], x[kOwn]), x[kPlainOwn] = __fmaf_rn(plain[i], plain[i], x[kPlainOwn]);
        }
#pragma unroll
        for (int j = 0; j < kMixes; ++j)
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                float f[kSix];
                six(f, S.fn[j][s]);
#pragma unroll
                for (int i = 0; i < kSix; ++i) {
                    x[kMixed + j] = __fmaf_rn(f[i], c.y[s][i], x[kMixed + j]);
                    x[kMixed + kMixes + j] = __fmaf_rn(f[i], given[s][i], x[kMixed + kMixes + j]);
                }
            }
        fold(x);
        turns.place(chain, turn)[blockIdx.x * kRowSums + lane] = x[0];
        __threadfence();
        __syncwarp();
        if (lane == 0) turns.count(chain, turn);
    };
    const auto close = [&](const RowPart& c, int t, int turn) {
        if (lane == 0) turns.wait(chain, turn, t + kStreamChains >= T, abort);
        __syncwarp();
        const volatile float* const parts = turns.place(chain, turn) + lane;
        float mine = parts[0];
#pragma unroll
        for (int p = 1; p < kStreamParts; ++p) mine = __fadd_rn(mine, parts[p * kRowSums]);
        S.all[warp][lane] = mine;
        __syncwarp();
        float all[kMixed];
#pragma unroll
        for (int i = 0; i < kMixed; i += 4) *reinterpret_cast<float4*>(all + i) = *reinterpret_cast<const float4*>(S.all[warp] + i);
        const Taken to = take_step(all, normed, c.post, r.mix, r.mixes,
                                   [&](int j, float scale, const float (&)[kStreams]) { return __fmaf_rn(scale, S.all[warp][kMixed + kMixes + j], S.all[warp][kMixed + j]); });
        if (blockIdx.x == 0 && r.mixes == kMixes && lane >= kStreams && lane < kMixes) post[t * kStreams + lane - kStreams] = to.mix;
        float* const row = h + (size_t) t * kStreams * kEmbd + first;
        float v[kSix], weight[kSix];
#pragma unroll
        for (int i = 0; i < kSix; ++i) v[i] = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float now[kSix];
#pragma unroll
            for (int i = 0; i < kSix; ++i) now[i] = __fmaf_rn(to.k[s], c.v[i], c.y[s][i]), v[i] = __fmaf_rn(to.read[s], now[i], v[i]);
            if (adds) put_six(row + s * kEmbd, now);
        }
        six(weight, S.out);
#pragma unroll
        for (int i = 0; i < kSix; ++i) v[i] = __fmul_rn(__fmul_rn(v[i], to.inv), weight[i]);
        const size_t at = (size_t) t * kEmbd + first;
        if (r.b != nullptr) {
            uint32_t w[kSix / 2];
#pragma unroll
            for (int i = 0; i < kSix / 2; ++i) w[i] = bf_bits(v[2 * i]) | bf_bits(v[2 * i + 1]) << 16;
            reinterpret_cast<uint2*>(r.b + at)[lane] = make_uint2(w[0], w[1]);
            reinterpret_cast<uint32_t*>(r.b + at + kFours)[lane] = w[2];
        }
        if (r.q.q != nullptr) put_part<8, 4>(v, r.q, at / kUnit), put_part<16, 2>(v + 4, r.q, (at + kFours) / kUnit);
    };
    RowPart held[kRowLag + 1];
#pragma unroll 1
    for (int t = chain, turn = 0; t < T + kRowLag * kStreamChains; t += kStreamChains, ++turn) {
        if (t < T) open(held[kRowLag], t, turn);
        const int back = t - kRowLag * kStreamChains;
        if (turn >= kRowLag && back < T) close(held[0], back, turn - kRowLag);
#pragma unroll
        for (int i = 0; i < kRowLag; ++i) held[i] = held[i + 1];
    }
}

// ---- the n-gram table -----------------------------------------------------------------------------------------------------

constexpr int kVectors = kStreams + 1, kHalf = kEmbd / kCards;
constexpr float kRowEps = 1.1920928955078125e-7f;
constexpr int kOpenWarps = 4;

// A layer's rows for one token, from the host's memory
constexpr int kFetchThreads = kEngramIn / 8;
__global__ void __launch_bounds__(kFetchThreads) engram_fetch_kernel(const EngramFeed from, const Place* at, int layer, int T, uint16_t* __restrict__ rows,
                                                                     int32_t* __restrict__ valid, uint32_t* abort) {
    const int tid = threadIdx.x, t = blockIdx.x, e = layer + blockIdx.y;
    const uint32_t turn = at->turn, slot = turn % kFeedSlots;
    if (tid == 0) {
        volatile const uint32_t* const ready = from.ready + 2 * slot + (layer > 0);
        for (Patience wait(abort); *ready != turn && wait.more();) {}
        __threadfence_system();
    }
    __syncthreads();
    // volatile: what an earlier window left of this slot in a cache is not this window's
    const uint4 v = peek(reinterpret_cast<const uint32_t*>(from.rows + ((size_t) slot * kEngramLayers * kRows + e * T + t) * kEngramIn) + 4 * tid);
    reinterpret_cast<uint4*>(rows + ((size_t) e * kRows + t) * kEngramIn)[tid] = v;
    if (layer == 0 && tid == 0) valid[t] = *const_cast<volatile const int32_t*>(from.valid + slot * kRows + t);
}

// 32 of the card's columns of a key or of the value: the rows normed and weighed, then their product with the warps' columns
__global__ void __launch_bounds__(32 * kOpenWarps) engram_open_kernel(const EngramWeights w, int card, const uint16_t* __restrict__ rows,
                                                                      const int32_t* __restrict__ valid, int T, const Link kv) {
    __shared__ uint16_t x[kPass][kEngramIn];
    __shared__ float ss[kPass][kEngramRows][kEngramWidth / 32];
    __shared__ Left<4> part[kOpenWarps];
    constexpr int kUnits = kEngramIn / 16 / kOpenWarps, kGroups = kEngramIn / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, tile = blockIdx.x, vector = tile / (kHalf / 32);
    const int column = card * kHalf + tile % (kHalf / 32) * 32;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
#pragma unroll 1
        for (int i = warp; i < n * kGroups; i += kOpenWarps) {
            const int e = i / kGroups, g = i % kGroups;
            const float v = bf(__ldg(rows + (size_t) (first + e) * kEngramIn + 32 * g + lane));
            const float s = warp_sum(__fmul_rn(v, v));
            if (lane == 0) ss[e][g / 3][g % 3] = s;
        }
        __syncthreads();
#pragma unroll 1
        for (int i = warp; i < n * kGroups; i += kOpenWarps) {
            const int e = i / kGroups, g = i % kGroups;
            const float* const s = ss[e][g / 3];
            const float inv = valid[first + e] ? rsqrtf(__fmaf_rn(__fadd_rn(__fadd_rn(s[0], s[1]), s[2]), 1.0f / kEngramWidth, kRowEps)) : 0.0f;
            const float v = bf(__ldg(rows + (size_t) (first + e) * kEngramIn + 32 * g + lane));
            x[e][32 * g + lane] = (uint16_t) bf_bits(__fmul_rn(__fmul_rn(v, inv), __ldg(w.row_norm + 32 * g + lane)));
        }
        __syncthreads();
        UnitSums f;
        const int entry = lane >> 2;
        run_units(f, w.kv + (size_t) tile * (kEngramIn / 16) * kUnitBytes, warp * kUnits, kUnits,
                  [&](int unit) { return entry < n ? *reinterpret_cast<const uint2*>(x[entry] + 16 * unit + 4 * (lane & 3)) : make_uint2(0u, 0u); });
        part[warp].put(f);
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < 4 * n; i += 32 * kOpenWarps) {
            const int e = i >> 2, r = 8 * (i & 3);
            uint32_t o[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float s = part[0].at(r + 2 * k + j, e);
#pragma unroll
                    for (int p = 1; p < kOpenWarps; ++p) s = __fadd_rn(s, part[p].at(r + 2 * k + j, e));
                    v[j] = __fadd_rn(s, __ldg(w.kv_bias + vector * kEmbd + column + r + 2 * k + j));
                }
                o[k] = filled(half2_bits(v[0], v[1]));
            }
            const size_t at = (((size_t) (first + e) * kVectors + vector) * kEmbd + column + r) / 2;
            *reinterpret_cast<uint4*>(kv.from + at) = make_uint4(o[0], o[1], o[2], o[3]);
            if (kv.to != nullptr) bk::ll_send(kv.to + at, make_uint4(o[0], o[1], o[2], o[3]));
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kCols) engram_add_kernel(const EngramWeights w, float* __restrict__ h, const float* __restrict__ post, const Update u,
                                                           const EngramKeys kv, const int32_t* __restrict__ valid, int T, const BlockTurns turns,
                                                           uint32_t* abort) {
    __shared__ __align__(16) uint32_t got[kCols / 2], words[kVectors][kCols / 2];
    __shared__ float part[kWarps][kSums], all[kSums];
    const int tid = threadIdx.x, first = blockIdx.x * kCols, col = first + tid;
#pragma unroll 1
    for (int t = blockIdx.y, turn = 0; t < T; t += gridDim.y, ++turn) {
        float* const row = h + (size_t) t * kStreams * kEmbd + col;
        if (u.done != nullptr && tid < kExpertWidth / 4 / kStreamParts / 4)
            reinterpret_cast<uint4*>(u.done + (size_t) t * (kExpertWidth / 4) + blockIdx.x * (kExpertWidth / 4 / kStreamParts))[tid] = make_uint4(0u, 0u, 0u, 0u);
        const Added a = added_by(u, post, t, first, got, abort);
        float y[kStreams], key[kVectors], x[kSums];
#pragma unroll
        for (int i = 0; i < kVectors; ++i) {
            if (kv.halves[0] != nullptr) {
                key[i] = bk::half_value(kv.halves[col / kHalf][((size_t) t * kVectors + i) * kHalf + col % kHalf]);
                continue;
            }
            take_block(words[i], kv.link.from + (((size_t) t * kVectors + i) * kEmbd + first) / 2, abort);
            key[i] = bk::half_value(~words[i][tid / 2] >> (16 * (tid & 1)) & 0xffffu);
        }
#pragma unroll
        for (int i = 0; i < kSums; ++i) x[i] = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            y[s] = row[s * kEmbd];
            const float k = __fmul_rn(key[s], __ldg(w.gate + s * kEmbd + col));
            x[s] = __fmul_rn(y[s], y[s]), x[4 + s] = __fmul_rn(y[s], a.v), x[8 + s] = __fmul_rn(key[s], key[s]);
            x[12 + s] = __fmul_rn(y[s], k), x[16 + s] = __fmul_rn(a.v, k);
        }
        x[20] = __fmul_rn(a.v, a.v), x[21] = __fmul_rn(a.u, a.u), x[22] = __fmul_rn(key[kStreams], key[kStreams]);
        leave_sums(x, part, turns, turn);
        take_sums(all, turns, turn, t + (int) gridDim.y >= T, abort);
        const float scale = a.normed ? rsqrtf(__fmaf_rn(all[21], 1.0f / kEmbd, kNormEps)) : 1.0f;
        const float value = valid[t] ? key[kStreams] * rsqrtf(__fmaf_rn(all[22], 1.0f / kEmbd, kRowEps)) * __ldg(w.gain + col) : 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float k = __fmul_rn(scale, a.post[s]);
            const float hh = __fmaf_rn(__fmul_rn(k, k), all[20], __fmaf_rn(__fmul_rn(2.0f, k), all[4 + s], all[s]));
            const float dot = __fmaf_rn(k, all[16 + s], all[12 + s]) * rsqrtf(__fmaf_rn(hh, 1.0f / kEmbd, kRowEps)) *
                              rsqrtf(__fmaf_rn(all[8 + s], 1.0f / kEmbd, kRowEps)) * 0.018042195912175804f;   // kEmbd^-1/2
            const float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
            row[s * kEmbd] = __fmaf_rn(value, __fadd_rn(gate, __ldg(w.scale + s * kEmbd + col)), __fmaf_rn(k, a.v, y[s]));
        }
    }
}

int stream_groups(int T) { return T <= kRows ? T : kStreamGroups; }

}  // namespace

void streams(float* h, float* post, const Update& u, const Read& r, int T, float* sums, uint32_t* arrived, uint32_t* abort, void* stream) {
    require(T >= 1 && T <= kChunk && (r.mixes == kMixes || r.mixes == kStreams), "streams: rows");
    if (T <= kRows) {
        streams_kernel<<<dim3(kStreamParts, T), kCols, 0, (cudaStream_t) stream>>>(h, post, u, r, {sums, arrived}, abort);
    } else {
        require(u.link.from == nullptr && u.done == nullptr && (u.own == nullptr || u.other != nullptr) && (u.tokens == nullptr || u.embd_other != nullptr),
                "streams: a prompt's rows come by themselves");
        rows_kernel<<<dim3(kStreamParts, kRowGroups), 32 * kRowWarps, 0, (cudaStream_t) stream>>>(h, post, u, r, T, {sums, arrived}, abort);
    }
    check_launch("streams");
}
void engram_fetch(const EngramFeed& from, const Place* at, bool first, int T, uint16_t* rows, int32_t* valid, uint32_t* abort, void* stream) {
    require(T >= 1 && T <= kRows, "engram_fetch: rows");
    engram_fetch_kernel<<<dim3(T, first ? 1 : kEngramLayers - 1), kFetchThreads, 0, (cudaStream_t) stream>>>(from, at, first ? 0 : 1, T, rows, valid, abort);
    check_launch("engram_fetch");
}
void engram_open(const EngramWeights& w, int card, const uint16_t* rows, const int32_t* valid, int T, const Link& kv, void* stream) {
    require(T >= 1 && T <= kRows, "engram_open: rows");
    engram_open_kernel<<<kVectors * kHalf / 32, 32 * kOpenWarps, 0, (cudaStream_t) stream>>>(w, card, rows, valid, T, kv);
    check_launch("engram_open");
}
void engram_add(const EngramWeights& w, float* h, const float* post, const Update& u, const EngramKeys& kv, const int32_t* valid, int T, float* sums,
                uint32_t* arrived, uint32_t* abort, void* stream) {
    require(T >= 1 && T <= kChunk && (T <= kRows || kv.link.from == nullptr) && u.tokens == nullptr, "engram_add: rows");
    engram_add_kernel<<<dim3(kStreamParts, stream_groups(T)), kCols, 0, (cudaStream_t) stream>>>(w, h, post, u, kv, valid, T, {sums, arrived}, abort);
    check_launch("engram_add");
}

}  // namespace granite::models::hy_v4_flash
