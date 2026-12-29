// src/models/mistral5/kernels/idx.cu - the sparse attention's indexer (granite/models/mistral5/kernels.hpp): idx_scores, every
// row's score of each of its keys, and idx_topk, the keys it attends to.
//
// A (row, head, key) dot is eight products of 16 dims in one order and the heads' sum the same additions, whatever rows are
// beside it, so a window's row has the bits it has in a prompt chunk. An E4M3 code widens by moving bits to 2^-120 of its
// value (kv_code.cuh): the queries carry 2^60 and the heads' weights the other 2^60.
//
// idx_topk's block holds a short row's scores in its registers. A long row it reads once: it keeps the keys above a floor in
// shared memory, in their positions' order, and whenever the list may fill, cuts it to its top_k, whose least is the next
// floor. The first floor comes from a sample of the row; a row where fewer than top_k keys pass it starts again without one,
// so the answer does not depend on the sample. A window's long row is first sifted by several blocks, which leave the last
// one a list in place of the row. A window's kernel is a few microseconds, much of it instructions: absent keys are NaN, which
// every comparison and least passes over, in place of masks and branches.
#include "granite/models/mistral5/kernels.hpp"
#include "bf16_mma.cuh"
#include "kv_code.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

constexpr int kHeads = 4, kSteps = kIdxDim / 16;
constexpr int kWindow = 8;   // a window's rows, at most
constexpr int kSms = 82;     // a card's

/// A lane's codes of two keys, `most` the first position without one, and their scales; then its operands of the products.
struct Keys {
    uint32_t w[2][kSteps];
    float scale[2];
    __device__ __forceinline__ void load(const uint8_t* idx, int64_t cs, int key, int most, int t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint8_t* const row = idx + (size_t) (key + i) * cs;
            const bool in = key + i < most;
#pragma unroll
            for (int s = 0; s < kSteps; ++s) w[i][s] = in ? __ldg(reinterpret_cast<const uint32_t*>(row + 16 * s + 4 * t)) : 0u;
            scale[i] = in ? __ldg(reinterpret_cast<const float*>(row + kIdxDim)) : 0.f;
        }
    }
    __device__ __forceinline__ void operands(uint32_t (&a)[kSteps][4]) const {
#pragma unroll
        for (int s = 0; s < kSteps; ++s)
#pragma unroll
            for (int i = 0; i < 2; ++i) a[s][i] = widen<KvFmt::Fp8, 0, 1>(w[i][s], w[i][s]), a[s][2 + i] = widen<KvFmt::Fp8, 2, 3>(w[i][s], w[i][s]);
    }
};
__device__ __forceinline__ uint2 pack_query(float4 v) {
    return make_uint2(pack_bf16(v.x * 0x1p60f, v.y * 0x1p60f), pack_bf16(v.z * 0x1p60f, v.w * 0x1p60f));
}

/// A key's score as idx_topk takes it: finite, so that a pass over the scores always parts them. NaN is the least. This file is
/// built without fast math: with subnormals flushed, a pass over scores less than a normal number apart would not part them.
__device__ __forceinline__ float bounded(float v) { return fminf(fmaxf(v, -1e37f), 1e37f); }

// ---- a window's scores --------------------------------------------------------------------------------------------------
constexpr int kWindowWarps = 8, kTurns = 4;   // a warp's turns of 16 keys each
// CT tiles of eight columns, two rows' four heads each.
template <int CT>
__global__ void __launch_bounds__(32 * kWindowWarps) score_window_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                                                         const int32_t* __restrict__ pos, int rows, int top_k,
                                                                         const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores,
                                                                         int64_t ld) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int most = 0;   // the most keys a scored row has
#pragma unroll
    for (int r = 0; r < 2 * CT; ++r)
        if (r < rows && pos[r] >= top_k) most = max(most, pos[r] + 1);
    const int first = (blockIdx.x * kTurns * kWindowWarps + (threadIdx.x >> 5)) * 16;
    if (first >= most) return;
    Keys next;
    next.load(idx, cs, first + 2 * g, most, t);
    uint2 b[CT][kSteps];   // column g: row g / 4 of the tile's two, head g % 4
    float2 w[CT];          // the lane's two heads' weights, of row t / 2
    int n[CT];
#pragma unroll
    for (int c = 0; c < CT; ++c) {
        const int r = 2 * c + (g >> 2), mine = 2 * c + (t >> 1);
#pragma unroll
        for (int s = 0; s < kSteps; ++s)
            b[c][s] = r < rows ? pack_query(__ldg(reinterpret_cast<const float4*>(qf + (r * kHeads + (g & 3)) * kIdxDim + 16 * s + 4 * t))) : make_uint2(0u, 0u);
        w[c] = make_float2(0.f, 0.f), n[c] = 0;
        if (mine < rows && pos[mine] >= top_k) {
            const float* const from = qw + mine * kHeads + 2 * (t & 1);
            w[c] = make_float2(from[0] * 0x1p60f, from[1] * 0x1p60f), n[c] = pos[mine] + 1;
        }
    }
#pragma unroll 1
    for (int turn = 0; turn < kTurns; ++turn) {
        const int key = first + turn * 16 * kWindowWarps + 2 * g;
        if (key - 2 * g >= most) return;
        uint32_t a[kSteps][4];
        next.operands(a);
        const float ks[2] = {next.scale[0], next.scale[1]};
        if (turn + 1 < kTurns) next.load(idx, cs, key + 16 * kWindowWarps, most, t);
#pragma unroll
        for (int c = 0; c < CT; ++c) {
            float acc[4] = {};
#pragma unroll
            for (int s = 0; s < kSteps; ++s) mma_bf16(acc, a[s], b[c][s].x, b[c][s].y);
            float v[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                v[k] = __fadd_rn(__fmul_rn(w[c].x, fmaxf(acc[2 * k], 0.f)), __fmul_rn(w[c].y, fmaxf(acc[2 * k + 1], 0.f)));
                v[k] = bounded(__fmul_rn(__fadd_rn(v[k], __shfl_xor_sync(0xffffffffu, v[k], 1)), ks[k]));
            }
            if (!(t & 1) && key < n[c]) *reinterpret_cast<float2*>(scores + (size_t) (2 * c + (t >> 1)) * ld + key) = make_float2(v[0], v[1]);
        }
    }
}

// ---- a prompt chunk's scores --------------------------------------------------------------------------------------------
// A block keeps 64 rows' queries in shared memory, as a lane's operands of each product, and goes through a segment of the keys.
constexpr int kThreads = 512, kWarps = kThreads / 32;
constexpr int kRowsBlock = 64, kGroups = kRowsBlock / 8;

struct ScoreSmem {
    alignas(16) uint4 q[kGroups][kHeads][kSteps / 2][32];   // of eight rows' head: a lane's operands of two products
    float2 w[kGroups][kHeads][4];                           // the heads' weights of rows 2 t, 2 t + 1
    int n[kRowsBlock];                                      // a row's keys; 0: not scored
};

__global__ void __launch_bounds__(kThreads) score_rows_kernel(const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos,
                                                              int rows, int top_k, const uint8_t* __restrict__ idx, int64_t cs, int segment,
                                                              float* __restrict__ scores, int64_t ld) {
    extern __shared__ __align__(16) char smem[];
    auto& S = *reinterpret_cast<ScoreSmem*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, warp = tid >> 5;
    const int r0 = blockIdx.x * kRowsBlock, live = min(rows - r0, kRowsBlock);
#pragma unroll 1
    for (int i = tid; i < kGroups * kHeads * (kSteps / 2) * 32; i += kThreads) {
        const int j = i >> 5 & 3, h = i >> 7 & 3, r = (i >> 9) * 8 + g;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < live) {
            const float4* const from = reinterpret_cast<const float4*>(qf + ((size_t) (r0 + r) * kHeads + h) * kIdxDim + 32 * j + 4 * t);
            const uint2 a = pack_query(from[0]), b = pack_query(from[4]);
            v = make_uint4(a.x, a.y, b.x, b.y);
        }
        S.q[i >> 9][h][j][lane] = v;
    }
    if (tid < kRowsBlock * kHeads / 2) {   // (row pair, head)
        const int r = 2 * (tid >> 2), h = tid & 3;
        const auto weight = [&](int i) { return i < live ? qw[(size_t) (r0 + i) * kHeads + h] * 0x1p60f : 0.f; };
        S.w[r >> 3][h][r >> 1 & 3] = make_float2(weight(r), weight(r + 1));
    }
    if (tid < kRowsBlock) {
        const int n = tid < live ? pos[r0 + tid] + 1 : 0;
        S.n[tid] = n > top_k ? n : 0;
    }
    __syncthreads();
    int most = max(S.n[lane], S.n[lane + 32]);
#pragma unroll
    for (int i = 16; i; i >>= 1) most = max(most, __shfl_xor_sync(0xffffffffu, most, i));
    const int end = min(most, ((int) blockIdx.y + 1) * segment);
    int key = blockIdx.y * segment + 16 * warp + 2 * g;   // the lane's keys: this one and the next
    Keys next;
    if (key - 2 * g < end) next.load(idx, cs, key, most, t);
#pragma unroll 1
    while (key - 2 * g < end) {
        uint32_t a[kSteps][4];
        next.operands(a);
        const float ks[2] = {next.scale[0], next.scale[1]};
        const int now = key;
        key += 16 * kWarps;
        if (key - 2 * g < end) next.load(idx, cs, key, most, t);
#pragma unroll 1
        for (int e = 0; 8 * e < live; ++e) {
            float m[kHeads][4];
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                float acc[4] = {};
#pragma unroll
                for (int j = 0; j < kSteps / 2; ++j) {
                    const uint4 b = S.q[e][h][j][lane];
                    mma_bf16(acc, a[2 * j], b.x, b.y);
                    mma_bf16(acc, a[2 * j + 1], b.z, b.w);
                }
                const float2 w = S.w[e][h][t];
#pragma unroll
                for (int i = 0; i < 4; ++i) m[h][i] = __fmul_rn(i & 1 ? w.y : w.x, fmaxf(acc[i], 0.f));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {   // rows 2 t + i
                const int n = S.n[8 * e + 2 * t + i];
                const auto score = [&](int k) {
                    return bounded(__fmul_rn(__fadd_rn(__fadd_rn(m[0][2 * k + i], m[1][2 * k + i]), __fadd_rn(m[2][2 * k + i], m[3][2 * k + i])), ks[k]));
                };
                if (now < n)   // the key after a row's last lies in its scratch
                    *reinterpret_cast<float2*>(scores + (size_t) (r0 + 8 * e + 2 * t + i) * ld + now) = make_float2(score(0), score(1));
            }
        }
    }
}

// ---- the top_k ----------------------------------------------------------------------------------------------------------
// T: a block's threads. 512 for few rows; 256 for a prompt chunk's, two blocks an SM, one's rounds over the other's loads.
constexpr int kList = 5120;   // the keys the list holds
constexpr int kFew = 64;      // the keys whose order is counted directly
template <int T> constexpr int kRound = 4 * T;   // the scores between two looks at the list's length

struct TopSmem {
    float2 list[kList];   // a score and its position
    int hist[1024];
    float2 few[kFew], bound;
    float4 range[8];
    int sums[16], part, above, left, filled;
};
static_assert(sizeof(TopSmem) <= 49152);

/// The sum of `v` over the block's threads before this one; `all`: over all of them.
template <int T>
__device__ __forceinline__ int before(TopSmem& S, int v, int& all) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int s = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int o = __shfl_up_sync(0xffffffffu, s, d);
        if (lane >= d) s += o;
    }
    if (lane == 31) S.sums[warp] = s;
    __syncthreads();
    int first = 0;
    all = 0;
#pragma unroll
    for (int i = 0; i < T / 128; ++i) {
        const int4 four = reinterpret_cast<const int4*>(S.sums)[i];
        const int sums[4] = {four.x, four.y, four.z, four.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (4 * i + j == warp) first = all;
            all += sums[j];
        }
    }
    __syncthreads();
    return first + s - v;
}

/// A thread's keys: N scores, NaN for none, and their positions, listed or one after another.
template <int N>
struct Listed {
    static constexpr int size = N;
    float x[N], y[N];
    __device__ __forceinline__ float at(int j) const { return y[j]; }
};
template <int N>
struct Run {
    static constexpr int size = N;
    float x[N];
    int first;
    __device__ __forceinline__ float at(int j) const { return (float) (first + j); }
};

/// The last of some keys in their order: the larger score first, the lower position on a tie.
struct Bound {
    float score, at;
    __device__ __forceinline__ bool holds(float x, float y) const { return (x > score) | ((x == score) & (y <= at)); }
};
/// The `want`-th of the at most kFew keys whose `v` is a number, S.few and S.filled being clear: every pair of them compared.
template <int T, class Keys>
__device__ __forceinline__ Bound bound_of_few(TopSmem& S, const Keys& own, const float (&v)[Keys::size], int want) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int j = 0; j < Keys::size; ++j)
        if (v[j] == v[j]) S.few[atomicAdd(&S.filled, 1)] = make_float2(own.x[j], own.at(j));
    __syncthreads();
    // T / kFew lanes count those up to one of them
    constexpr int kLanes = T / kFew;
    const float2 e = S.few[tid / kLanes];
    int to = 0;
#pragma unroll
    for (int i = 0; i < kFew / kLanes; ++i) {
        const float2 o = S.few[i * kLanes + tid % kLanes];
        to += Bound{e.x, e.y}.holds(o.x, o.y);
    }
#pragma unroll
    for (int i = kLanes / 2; i; i >>= 1) to += __shfl_xor_sync(0xffffffffu, to, i);
    if (to == want && tid % kLanes == 0) S.bound = e;
    __syncthreads();
    return {S.bound.x, S.bound.y};
}
/// The `want`-th of the block's `count` keys (0 < want <= count). A pass counts the keys in 2 T equal parts of their range and
/// goes on with the part that has it. ROUGH: the lower end of the first pass's part, -inf where all scores are one.
template <int T, bool ROUGH = false, class Keys>
__device__ __forceinline__ Bound bound_of(TopSmem& S, const Keys& own, int count, int want) {
    constexpr int N = Keys::size, kParts = 2 * T;
    const int tid = threadIdx.x;
    float v[N];   // the keys of the part by their scores; where those are one, by position
#pragma unroll
    for (int j = 0; j < N; ++j) v[j] = own.x[j];
#pragma unroll 1
    for (int left = count;;) {
        float lo = INFINITY, up = INFINITY;   // up: the largest, negated
#pragma unroll
        for (int j = 0; j < N; ++j) lo = fminf(lo, v[j]), up = fminf(up, -v[j]);
#pragma unroll
        for (int i = 16; i; i >>= 1) lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, i)), up = fminf(up, __shfl_xor_sync(0xffffffffu, up, i));
        if ((tid & 31) == 0) reinterpret_cast<float2*>(S.range)[tid >> 5] = make_float2(lo, up);
        reinterpret_cast<int2*>(S.hist)[tid] = make_int2(0, 0);
        if (tid < kFew) S.few[tid] = make_float2(NAN, NAN);
        if (tid == 0) S.filled = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < T / 64; ++i) {
            const float4 r = S.range[i];
            lo = fminf(lo, fminf(r.x, r.z)), up = fminf(up, fminf(r.y, r.w));
        }
        if (!(lo < -up)) {
            if (ROUGH) return {-INFINITY, 0.f};
            if (left <= kFew) break;
#pragma unroll
            for (int j = 0; j < N; ++j) v[j] = v[j] == v[j] ? -own.at(j) : NAN;
            __syncthreads();
            continue;
        }
        // part 0 has the largest: thread t counts parts 2 t, 2 t + 1, so those before it hold the parts above
        const float scale = (kParts - 1) / (-up - lo);
        const auto part = [&](float x) { return min((int) ((-up - x) * scale), kParts - 1); };
#pragma unroll
        for (int j = 0; j < N; ++j) atomicAdd(&S.hist[part(v[j])], v[j] == v[j]);
        __syncthreads();
        const int2 h = reinterpret_cast<const int2*>(S.hist)[tid];
        int all;
        const int above = before<T>(S, h.x + h.y, all);
        if (above < want && above + h.x + h.y >= want) {
            const bool second = above + h.x < want;
            S.part = 2 * tid + second, S.above = second ? above + h.x : above, S.left = second ? h.y : h.x;
        }
        __syncthreads();
        const int chosen = S.part;
        if constexpr (ROUGH) return {-up - (chosen + 1) / scale, 0.f};
        else {
#pragma unroll
            for (int j = 0; j < N; ++j) v[j] = part(v[j]) == chosen ? v[j] : NAN;
            left = S.left, want -= S.above;
            if (left <= kFew) break;
            __syncthreads();
        }
    }
    return bound_of_few<T>(S, own, v, want);
}
/// Of the thread's keys, those among the first top_k of the block's `count`, a bit each; `least`: the last one's score.
template <int T, class Keys>
__device__ __forceinline__ uint32_t top_of(TopSmem& S, const Keys& own, int count, int top_k, float& least) {
    Bound bound{-INFINITY, INFINITY};
    if (count > top_k) bound = bound_of<T>(S, own, count, top_k);
    least = bound.score;
    uint32_t keep = 0;
#pragma unroll
    for (int j = 0; j < Keys::size; ++j) keep |= (uint32_t) bound.holds(own.x[j], own.at(j)) << j;
    return keep;
}
/// put(place, j) for each key of `keep`, their places in the block's order from 0 on. Returns how many there are.
template <int T, int N, class Put>
__device__ __forceinline__ int in_order(TopSmem& S, uint32_t keep, const Put& put) {
    int all, to = before<T>(S, __popc(keep), all);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int is = keep >> j & 1u;
        if (is) put(to, j);
        to += is;
    }
    return all;
}

struct Row {   // a row's scores
    const float* s;
    int n;
    __device__ __forceinline__ void load(int i, float* x) const {   // four of them, NaN past the row's end
        float4 v = make_float4(NAN, NAN, NAN, NAN);
        if (i < n) v = __ldg(reinterpret_cast<const float4*>(s + i));
        x[0] = v.x, x[1] = i + 1 < n ? v.y : NAN, x[2] = i + 2 < n ? v.z : NAN, x[3] = i + 3 < n ? v.w : NAN;
    }
    /// The thread's own of the T N scores from `from` on.
    template <int T, int N>
    __device__ __forceinline__ Run<N> run(int from) const {
        const int share = min(((n - from + T - 1) / T + 3) / 4 * 4, N);
        Run<N> own;
        own.first = from + threadIdx.x * share;
#pragma unroll
        for (int j = 0; j < N; j += 4) load(j < share ? own.first + j : n, own.x + j);
        return own;
    }
};

/// A floor that somewhat more than top_k of the row's scores should pass, from a sample: scores apart from each other for a
/// row of few, by fours, whose neighbours are alike, for one of many.
template <int T>
__device__ __forceinline__ float floor_of(TopSmem& S, const Row& row, int top_k) {
    constexpr int N = 4096 / T, kBeside = T == 512 ? 1 : 4;
    const int own = T == 512 || row.n > 65536 ? N : N / 2, sample = own * T;
    Run<N> mine;
#pragma unroll
    for (int j = 0; j < N; j += kBeside) {
        const int64_t i = threadIdx.x + j / kBeside * T;
        if (kBeside == 1) mine.x[j] = __ldg(row.s + i * row.n / sample);
        else row.load(j < own ? (int) (i * (row.n / 4) / (sample / 4)) * 4 : row.n, mine.x + j);
    }
    const float share = (float) top_k * sample / row.n;   // of the sample; some deviations past it
    const int want = (int) (share + (kBeside == 1 ? 4.f : 5.f) * sqrtf(share));
    return want < sample ? bound_of<T, true>(S, mine, sample, want).score : -INFINITY;   // a row of hardly more than top_k: all of it
}

/// Rows of at most T N keys, held in the block's registers.
template <int T, int N>
__global__ void __launch_bounds__(T, 512 / T) top_short_kernel(const float* __restrict__ scores, int64_t ld, const int32_t* __restrict__ pos, int top_k,
                                                               int32_t* __restrict__ sel) {
    __shared__ TopSmem S;
    const int r = blockIdx.x;
    const Row row{scores + (size_t) r * ld, pos[r] + 1};
    if (row.n <= top_k) return;
    const auto own = row.run<T, N>(0);
    float least;
    in_order<T, N>(S, top_of<T>(S, own, row.n, top_k, least), [&](int to, int j) { sel[(size_t) r * top_k + to] = (int) own.at(j); });
}

// A window's long rows are sifted first: `parts` blocks a row, each 16,384 of its scores to its own list of at most kPart.
constexpr int kSift = 16384, kPart = 4096;
struct Sieve {
    float2* list;  // [rows][parts][kPart]
    int* count;    // [rows][parts]; more than kPart: not all are there
    int parts;
};
__global__ void __launch_bounds__(512, 1) sift_kernel(const float* __restrict__ scores, int64_t ld, const int32_t* __restrict__ pos, int top_k,
                                                      const Sieve sieve) {
    constexpr int T = 512, N = kSift / T;
    __shared__ TopSmem S;
    const int part = blockIdx.x, r = blockIdx.y, from = part * kSift;
    const Row row{scores + (size_t) r * ld, pos[r] + 1};
    if (row.n <= top_k) return;
    int count = 0;
    if (from < row.n) {
        const auto own = row.run<T, N>(from);
        const float floor = floor_of<T>(S, row, top_k);
        uint32_t pass = 0;
#pragma unroll
        for (int j = 0; j < N; ++j) pass |= (uint32_t) (own.x[j] > floor) << j;
        float2* const list = sieve.list + ((size_t) r * sieve.parts + part) * kPart;
        count = in_order<T, N>(S, pass, [&](int to, int j) { if (to < kPart) list[to] = make_float2(own.x[j], own.at(j)); });
    }
    if (threadIdx.x == 0) sieve.count[(size_t) r * sieve.parts + part] = count;
}

template <int T>
__global__ void __launch_bounds__(T, 512 / T) top_long_kernel(const float* __restrict__ scores, int64_t ld, const int32_t* __restrict__ pos, int top_k,
                                                              const Sieve sieve, int32_t* __restrict__ sel) {
    constexpr int N = kList / T + 1;
    __shared__ TopSmem S;
    const int tid = threadIdx.x, r = blockIdx.x;
    const Row row{scores + (size_t) r * ld, pos[r] + 1};
    if (row.n <= top_k) return;
    const auto take = [&](int count) {   // the thread's own of the list
        const int share = (count + T - 1) / T | 1, first = tid * share;   // odd: no two lanes in a bank
        Listed<N> own;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float2 e = j < share && first + j < count ? S.list[first + j] : make_float2(NAN, 0.f);
            own.x[j] = e.x, own.y[j] = e.y;
        }
        return own;
    };
    int count = 0;
    if (sieve.parts) {   // the parts' lists, one after another, if they hold the answer
#pragma unroll 1
        for (int p = tid; p < sieve.parts; p += T) S.hist[p] = sieve.count[(size_t) r * sieve.parts + p];
        __syncthreads();
        bool all = true;
#pragma unroll 1
        for (int p = 0; p < sieve.parts; ++p) all = all && S.hist[p] <= kPart, count += S.hist[p];
        if (!all || count > kList) count = 0;
        if (count >= top_k) {
            const float2* list = sieve.list + (size_t) r * sieve.parts * kPart;
#pragma unroll 1
            for (int p = 0, at = 0; p < sieve.parts; at += S.hist[p++], list += kPart)
#pragma unroll 1
                for (int i = tid; i < S.hist[p]; i += T)
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.list[at + i])), "l"(list + i));
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
    }
    float floor = sieve.parts || row.n <= kList ? -INFINITY : floor_of<T>(S, row, top_k);
#pragma unroll 1
    while (count < top_k) {
        count = 0;
        float ahead[2][4];
        row.load(4 * tid, ahead[0]), row.load(kRound<T> + 4 * tid, ahead[1]);
#pragma unroll 1
        for (int from = 0; from < row.n; from += kRound<T>) {
            if (count > kList - kRound<T>) {   // the list to its own top_k: what comes later is past all of them on a tie
                __syncthreads();
                const auto own = take(count);
                count = in_order<T, N>(S, top_of<T>(S, own, count, top_k, floor), [&](int to, int j) { S.list[to] = make_float2(own.x[j], own.y[j]); });
            }
            float x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) x[j] = ahead[0][j], ahead[0][j] = ahead[1][j];
            row.load(from + 2 * kRound<T> + 4 * tid, ahead[1]);
            uint32_t pass = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) pass |= (uint32_t) (x[j] > floor) << j;
            count += in_order<T, 4>(S, pass, [&](int to, int j) { S.list[count + to] = make_float2(x[j], from + 4 * tid + j); });
        }
        floor = -INFINITY;
        __syncthreads();
    }
    const auto own = take(count);
    float least;
    in_order<T, N>(S, top_of<T>(S, own, count, top_k, least), [&](int to, int j) { sel[(size_t) r * top_k + to] = (int) own.y[j]; });
}

/// The blocks a window's long row is sifted by.
int parts_of(int rows, int64_t max_keys) { return rows > kWindow || max_keys <= kSift ? 0 : (int) ((max_keys + kSift - 1) / kSift); }
void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c, int64_t max_keys,
                float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kHeads || ld % 4 || max_keys > 0xFFFFFF) throw std::invalid_argument("mistral5 idx_scores: the heads or the scores' rows");
    const cudaStream_t st = (cudaStream_t) stream;
    if (rows <= kWindow) {
        const auto launch = [&](auto kernel) {
            constexpr int keys = 16 * kWindowWarps * kTurns;
            kernel<<<(unsigned) ((max_keys + keys - 1) / keys), 32 * kWindowWarps, 0, st>>>(qf, qw, pos, rows, top_k, c.idx, idx_stride(c), scores, ld);
        };
        if (rows <= 2) launch(score_window_kernel<1>);
        else if (rows <= 4) launch(score_window_kernel<2>);
        else launch(score_window_kernel<4>);
    } else {
        // a segment's blocks fill the card's turns; its queries' way into shared memory is worth some 100 keys a warp
        const unsigned across = (unsigned) ((rows + kRowsBlock - 1) / kRowsBlock);
        int segment = 0;
        int64_t least = 0;
        for (int s = 512; s <= 8192; s += 256) {
            const int64_t blocks = (max_keys + s - 1) / s * across, cost = (blocks + kSms - 1) / kSms * (s + 128);
            if (!segment || cost < least) segment = s, least = cost;
        }
        cudaFuncSetAttribute(score_rows_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(ScoreSmem));
        score_rows_kernel<<<dim3(across, (unsigned) ((max_keys + segment - 1) / segment)), kThreads, sizeof(ScoreSmem), st>>>(
            qf, qw, pos, rows, top_k, c.idx, idx_stride(c), segment, scores, ld);
    }
    check("idx_scores");
}

void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel, void* scratch, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (top_k > kList - kRound<512> || ld % 4 || max_keys > 0xFFFFFF) throw std::invalid_argument("mistral5 idx_topk: top_k or the scores' rows");
    const cudaStream_t st = (cudaStream_t) stream;
    const auto short_rows = [&](auto kernel, int threads) { kernel<<<(unsigned) rows, threads, 0, st>>>(scores, ld, pos, top_k, sel); };
    const auto long_rows = [&](auto kernel, int threads) {
        Sieve sieve{};
        if (const int parts = parts_of(rows, max_keys)) {
            sieve = {static_cast<float2*>(scratch), reinterpret_cast<int*>(static_cast<float2*>(scratch) + (size_t) rows * parts * kPart), parts};
            sift_kernel<<<dim3((unsigned) parts, (unsigned) rows), 512, 0, st>>>(scores, ld, pos, top_k, sieve);
        }
        kernel<<<(unsigned) rows, threads, 0, st>>>(scores, ld, pos, top_k, sieve, sel);
    };
    if (rows <= kSms) {
        if (max_keys <= 4096) short_rows(top_short_kernel<512, 8>, 512);
        else if (max_keys <= 8192) short_rows(top_short_kernel<512, 16>, 512);
        else if (max_keys <= 16384) short_rows(top_short_kernel<512, 32>, 512);
        else long_rows(top_long_kernel<512>, 512);
    } else if (max_keys <= 4096) short_rows(top_short_kernel<256, 16>, 256);
    else if (max_keys <= 8192) short_rows(top_short_kernel<256, 32>, 256);
    else long_rows(top_long_kernel<256>, 256);
    check("idx_topk");
}

size_t idx_topk_scratch_bytes(int rows, int, int64_t max_keys) {
    rows = std::min(rows, kWindow);
    return std::max<size_t>((size_t) rows * parts_of(rows, max_keys) * (kPart * sizeof(float2) + sizeof(int)), 16);
}

}  // namespace granite::models::mistral5
