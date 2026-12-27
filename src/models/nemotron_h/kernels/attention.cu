// src/models/nemotron_h/kernels/attention.cu - the causal attention of a card's sixteen query heads over its one key and value
// head (granite/models/nemotron_h/kernels.hpp), on the FP16 tensor cores: a warp a row, whose heads are a product's sixteen rows.
//
// Block (x, y) has ROWS rows and split y of the positions: of the tiles of kTile positions those whose index is y past a multiple
// of the splits. A tile's keys and values come to shared memory for all of the block's rows, kStage positions at a time and a
// stage ahead of the ones in use; a chunk's block has a processor to itself, so that each reads them once for all of its warps.
// Then, per sixteen positions, a warp takes the scores q K^T, an online softmax a head (the probabilities rounded to FP16, their
// sum the rounded ones') and P V into the head's 128 sums, in fp32. The splits' partial sums meet in merge_kernel, which also
// rounds the row for attn_out.
#include "units.cuh"

#include <algorithm>

namespace granite::models::nemotron_h {
namespace {

constexpr int kTile = 64;
constexpr int kFewRows = 8, kManyRows = 16;      // of a block: a window's or a drafter's, a chunk's
constexpr int kStage = 32;                       // positions a block has at a time, while those after them are on their way
constexpr int kSplits = 64;                      // of a window's positions
constexpr int kMostParts = 8192;                 // rows times splits the scratch has room for
static_assert(kMostParts >= kChunk && kMostParts >= kRows * kSplits && kTile % kStage == 0 && kStage % (2 * kManyRows) == 0);
constexpr int kProcessors = 82;
constexpr int64_t kPositionNs = 100, kPartNs = 24;   // of a block's position, and of a row's split in the merge
constexpr int kPart = kHeadDim + 4;              // a head's partial: the 128 sums, the largest score, the sum
constexpr int kRowLd = kHeadDim / 2 + 4;         // words between a tile's rows: a read's lanes take 32 banks
constexpr float kNeg = -1e30f;
constexpr float kScoreLog2 = 0.08838834764831845f * 1.4426950408889634f;   // kHeadDim^-1/2 log2(e)

/// c += a b: a 16 x 16 (lane 4 g + c: rows g and g + 8, columns 2 c, 2 c + 1, then those 8 on), b 16 x 8.
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t half2_word(float x, float y) {
    const __half2 v = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&v);
}
// Two products' second operands in one read: four 8 x 8 matrices, lane 8 m + r giving the address of matrix m's row r. Lane
// 4 g + c takes of each row g's columns 2 c, 2 c + 1; transposed, column g's rows 2 c, 2 c + 1. `bytes` is a literal.
#define GRANITE_ROWS4(w, addr, bytes)                                                                          \
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+" #bytes "];\n"                   \
                 : "=r"((w)[0]), "=r"((w)[1]), "=r"((w)[2]), "=r"((w)[3]) : "r"(addr))
#define GRANITE_COLS4(w, addr, bytes)                                                                          \
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4+" #bytes "];\n"             \
                 : "=r"((w)[0]), "=r"((w)[1]), "=r"((w)[2]), "=r"((w)[3]) : "r"(addr))

/// What a row reads of the cells, 0 .. end - 1: those of the conversation up to the row itself.
struct Causal {
    struct Row {
        int end, hi;
        __device__ __forceinline__ bool past(int cell) const { return cell >= hi; }
        __device__ __forceinline__ bool cuts(int cell) const { return cell + 16 > hi; }
        __device__ __forceinline__ bool reads(int cell) const { return cell < hi; }
    };
    const Place* at;
    /// Of row t of a block whose last is `last`.
    __device__ __forceinline__ Row row(int t, int last, int) const { return {at->pos + last + 1, at->pos + t + 1}; }
};
/// Those of a drafter's ring: a cell holds the last position up to the block's last that falls on it.
struct Ring {
    struct Row {
        int end, newest, last, from, to;   // the last position and its cell; the positions the row reads
        __device__ __forceinline__ bool past(int) const { return false; }
        __device__ __forceinline__ bool cuts(int) const { return true; }
        __device__ __forceinline__ bool reads(int cell) const {
            const int back = newest - cell, p = last - (back < 0 ? back + end : back);
            return p >= from && p <= to;
        }
    };
    const Place* at;
    const int32_t* floor;
    int cells, window;
    bool causal;
    __device__ __forceinline__ Row row(int t, int, int T) const {
        const int pos = at->pos, last = pos + T - 1;
        return {cells, last % cells, last, max(max(*floor, 0), pos + t - window + 1), causal ? pos + t : last};
    }
};

template <int ROWS, class Reads>
__global__ void __launch_bounds__(32 * ROWS, kManyRows / ROWS) attend_kernel(const float* __restrict__ q, const Cells cells, const Reads reads, int T,
                                                                             float* __restrict__ part) {
    __shared__ __align__(16) uint32_t ks[2][kStage][kRowLd], vs[2][kStage][kRowLd];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int first = blockIdx.x * ROWS, t = first + warp, split = blockIdx.y, splits = gridDim.y;
    const bool live = t < T;
    const typename Reads::Row its = reads.row(t, min(first + ROWS, T) - 1, T);
    const int end = its.end;   // of what the block's rows read
    if (split * kTile >= end) {   // a short conversation: the split has nothing
        if (live && c == 0)
#pragma unroll
            for (int h = g; h < kHeadsShare; h += 8) {
                float* const o = part + (((size_t) t * kHeadsShare + h) * splits + split) * kPart;
                o[kHeadDim] = kNeg, o[kHeadDim + 1] = 0.0f;
            }
        return;
    }
    uint32_t qa[kHeadDim / 16][4];
    {
        const float2* const row = reinterpret_cast<const float2*>(q + (size_t) (live ? t : first) * kQShare + g * kHeadDim) + c;
#pragma unroll
        for (int s = 0; s < kHeadDim / 16; ++s)
#pragma unroll
            for (int k = 0; k < 4; ++k) {   // row g, row g + 8, then their later columns
                const float2 v = row[8 * s + 4 * (k >> 1) + 8 * (kHeadDim / 2) * (k & 1)];
                qa[s][k] = half2_word(v.x * kScoreLog2, v.y * kScoreLog2);
            }
    }
    float m0 = kNeg, m1 = kNeg, l0 = 0.0f, l1 = 0.0f, acc[kHeadDim / 8][4] = {};
    // the split's stages, in order: a tile has kTile / kStage of them
    const auto base_of = [&](int n) { return (split + n / (kTile / kStage) * splits) * kTile + n % (kTile / kStage) * kStage; };
    const auto fetch = [&](int n) {   // of a thread's positions of stage n eight values of the key and of the value
        const int key = tid >> 4, j = tid & 15, base = base_of(n);
#pragma unroll
        for (int i = key; i < kStage; i += 2 * ROWS) {
            const int p = base + i;
            uint4 *const kd = reinterpret_cast<uint4*>(ks[n & 1][i]) + j, *const vd = reinterpret_cast<uint4*>(vs[n & 1][i]) + j;
            if (p >= end) {
                *kd = *vd = make_uint4(0u, 0u, 0u, 0u);
                continue;
            }
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"((uint32_t) __cvta_generic_to_shared(kd)), "l"(reinterpret_cast<const uint4*>(cells.k + (size_t) p * kHeadDim) + j) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"((uint32_t) __cvta_generic_to_shared(vd)), "l"(reinterpret_cast<const uint4*>(cells.v + (size_t) p * kHeadDim) + j) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    fetch(0);
#pragma unroll 1
    for (int n = 0, base = base_of(0); base < end; base = base_of(++n)) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // the stage is there, and nobody reads the one before it any more
        if (base_of(n + 1) < end) fetch(n + 1);
        const auto& kt = ks[n & 1];
        const auto& vt = vs[n & 1];
        if (live)
#pragma unroll 1
            for (int sub = 0; sub < kStage / 16; ++sub) {
                const int sb = base + 16 * sub;
                if (its.past(sb)) break;
                float s0[4] = {}, s1[4] = {};
                // the rows of ks for the scores: of the first 8 positions (lanes 0 .. 15) and the last, a lane's 8 values and the
                // next 8 lanes' 8 after them; of vs for the sums: the first 8 and the last by turns of 8 lanes, the later 16
                // lanes 8 values on
                const int r = lane & 7, m = lane >> 3;
                const uint32_t ka = (uint32_t) __cvta_generic_to_shared(kt[16 * sub + r + 8 * (m >> 1)] + 4 * (m & 1));
                const uint32_t va = (uint32_t) __cvta_generic_to_shared(vt[16 * sub + r + 8 * (m & 1)] + 4 * (m >> 1));
#define GRANITE_SCORES(s)                                                                                      \
    {                                                                                                          \
        uint32_t kb[4];                                                                                        \
        GRANITE_ROWS4(kb, ka, 32 * s);                                                                         \
        mma_f16(s0, qa[s], kb[0], kb[1]);                                                                      \
        mma_f16(s1, qa[s], kb[2], kb[3]);                                                                      \
    }
                GRANITE_SCORES(0) GRANITE_SCORES(1) GRANITE_SCORES(2) GRANITE_SCORES(3)
                GRANITE_SCORES(4) GRANITE_SCORES(5) GRANITE_SCORES(6) GRANITE_SCORES(7)
#undef GRANITE_SCORES
                // the lane's positions 2 c, 2 c + 1, 8 + 2 c, 9 + 2 c of the sixteen: head g's scores, then head g + 8's
                float x[8] = {s0[0], s0[1], s1[0], s1[1], s0[2], s0[3], s1[2], s1[3]};
                if (its.cuts(sb))
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        if (!its.reads(sb + 2 * c + (e & 1) + (e & 2) * 4)) x[e] = x[e + 4] = -INFINITY;
                float a0 = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])), a1 = fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]));
                a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 1)), a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 1));
                a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 2)), a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 2));
                const float n0 = fmaxf(m0, a0), n1 = fmaxf(m1, a1), f0 = exp2f(m0 - n0), f1 = exp2f(m1 - n1);
                m0 = n0, m1 = n1;
                __half2 p[4];   // head g's, head g + 8's, then their later positions
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int from = 4 * (e & 1) + (e & 2);
                    const float n = e & 1 ? n1 : n0;
                    p[e] = __floats2half2_rn(exp2f(x[from] - n), exp2f(x[from + 1] - n));
                }
                l0 = l0 * f0 + ((__low2float(p[0]) + __high2float(p[0])) + (__low2float(p[2]) + __high2float(p[2])));
                l1 = l1 * f1 + ((__low2float(p[1]) + __high2float(p[1])) + (__low2float(p[3]) + __high2float(p[3])));
                if (__any_sync(0xffffffffu, f0 != 1.0f || f1 != 1.0f))
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) acc[n][0] *= f0, acc[n][1] *= f0, acc[n][2] *= f1, acc[n][3] *= f1;
                const uint32_t pa[4] = {*reinterpret_cast<const uint32_t*>(p), *reinterpret_cast<const uint32_t*>(p + 1),
                                        *reinterpret_cast<const uint32_t*>(p + 2), *reinterpret_cast<const uint32_t*>(p + 3)};
#define GRANITE_SUMS(i)                                                                                        \
    {                                                                                                          \
        uint32_t vb[4];                                                                                        \
        GRANITE_COLS4(vb, va, 32 * i);                                                                         \
        mma_f16(acc[2 * i], pa, vb[0], vb[1]);                                                                 \
        mma_f16(acc[2 * i + 1], pa, vb[2], vb[3]);                                                             \
    }
                GRANITE_SUMS(0) GRANITE_SUMS(1) GRANITE_SUMS(2) GRANITE_SUMS(3)
                GRANITE_SUMS(4) GRANITE_SUMS(5) GRANITE_SUMS(6) GRANITE_SUMS(7)
#undef GRANITE_SUMS
            }
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) l0 += __shfl_xor_sync(0xffffffffu, l0, o), l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    if (!live) return;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        float* const o = part + (((size_t) t * kHeadsShare + g + 8 * e) * splits + split) * kPart;
        if (c == 0) o[kHeadDim] = e ? m1 : m0, o[kHeadDim + 1] = e ? l1 : l0;
#pragma unroll
        for (int n = 0; n < kHeadDim / 8; ++n) *reinterpret_cast<float2*>(o + 8 * n + 2 * c) = make_float2(acc[n][2 * e], acc[n][2 * e + 1]);
    }
}

// Block (head, row), a thread a value: the row's splits as one softmax, in the splits' order. A split with nothing has sums nobody
// wrote, and they are not read. Then the head's 128 values as four groups of int8.
constexpr int kFew = 8;                          // splits whose partials a thread has registers for: all of them at once
constexpr int kMostSplits = 512;
static_assert(kSplits <= kMostSplits && kMostParts / (kRows + 1) <= kMostSplits && kDraftCells / kTile <= kMostSplits);

__global__ void __launch_bounds__(kHeadDim) merge_kernel(const float* __restrict__ part, int splits, const Act8 out) {
    __shared__ float weight[kMostSplits], sum[kMostSplits], most[kHeadDim / 32];
    const int tid = threadIdx.x, lane = tid & 31;
    const size_t head = (size_t) blockIdx.y * kHeadsShare + blockIdx.x;
    const float* const p = part + head * splits * kPart;
    float m = kNeg, l = 0.0f, a = 0.0f;
    if (splits <= kFew) {
        float pm[kFew], pl[kFew], pa[kFew];
#pragma unroll
        for (int i = 0; i < kFew; ++i) {
            const float* const pb = p + (size_t) (i < splits ? i : 0) * kPart;
            pm[i] = i < splits ? pb[kHeadDim] : kNeg, pl[i] = pb[kHeadDim + 1], pa[i] = pb[tid];
        }
#pragma unroll
        for (int i = 0; i < kFew; ++i) m = fmaxf(m, pm[i]);
#pragma unroll
        for (int i = 0; i < kFew; ++i) {
            if (pm[i] == kNeg) continue;
            const float w = exp2f(pm[i] - m);
            l = __fmaf_rn(pl[i], w, l), a = __fmaf_rn(pa[i], w, a);
        }
    } else {
        // a thread a split: its largest score, then its weight; below zero: the split has nothing
#pragma unroll 1
        for (int i = tid; i < splits; i += kHeadDim) {
            const float* const pb = p + (size_t) i * kPart + kHeadDim;
            weight[i] = pb[0], sum[i] = pb[1];
            m = fmaxf(m, pb[0]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) most[tid >> 5] = m;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < kHeadDim / 32; ++w) m = fmaxf(m, most[w]);
#pragma unroll 1
        for (int i = tid; i < splits; i += kHeadDim) weight[i] = weight[i] == kNeg ? -1.0f : exp2f(weight[i] - m);
        __syncthreads();
        constexpr int kReads = 16;
#pragma unroll 1
        for (int i = 0; i < splits; i += kReads) {
            float w[kReads], pa[kReads];
#pragma unroll
            for (int e = 0; e < kReads; ++e) {
                w[e] = i + e < splits ? weight[i + e] : -1.0f;
                if (!(w[e] < 0.0f)) pa[e] = p[(size_t) (i + e) * kPart + tid];
            }
#pragma unroll
            for (int e = 0; e < kReads; ++e)
                if (!(w[e] < 0.0f)) l = __fmaf_rn(sum[i + e], w[e], l), a = __fmaf_rn(pa[e], w[e], a);
        }
    }
    const float v = __fdividef(a, l);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const Scale s(amax, 127.0f);
    out.q[head * kHeadDim + tid] = (uint8_t) s.s8(v);
    if (lane == 0) out.s[(head * kHeadDim + tid) / kUnit] = s.s;
}

/// The splits of a call's positions. A window's are always the same, so a row's bits are those of any width; a chunk's take the
/// least time in waves of blocks, one a processor.
int splits_of(int64_t T, int64_t end) {
    if (T <= kRows) return kSplits;
    const int64_t rows = (T + kManyRows - 1) / kManyRows, most = kMostParts / T, tiles = (end + kTile - 1) / kTile;
    const auto waves = [&](int64_t n) { return (rows * n + kProcessors - 1) / kProcessors; };
    // nanoseconds: the fullest processor's blocks, then the partial sums out and back in
    const auto cost = [&](int64_t n) { return waves(n) * ((tiles + n - 1) / n) * kTile * kPositionNs + n * T * kPartNs; };
    int64_t best = 1;
    for (int64_t n = 2; n <= most; ++n)
        if (cost(n) < cost(best)) best = n;
    return (int) best;
}

}  // namespace

size_t attention_scratch_floats() { return (size_t) kMostParts * kHeadsShare * kPart; }

void attention(const float* q, const Cells& cells, const Place* at, int T, int64_t end, float* scratch, const Act8& out, void* stream) {
    const int splits = splits_of(T, end);
    const auto launch = [&](auto rows) {
        constexpr int R = decltype(rows)::value;
        attend_kernel<R><<<dim3((T + R - 1) / R, splits), 32 * R, 0, (cudaStream_t) stream>>>(q, cells, Causal{at}, T, scratch);
    };
    if (T <= kRows) launch(std::integral_constant<int, kFewRows>{});
    else launch(std::integral_constant<int, kManyRows>{});
    check_launch("attention");
    merge_kernel<<<dim3(kHeadsShare, T), kHeadDim, 0, (cudaStream_t) stream>>>(scratch, splits, out);
    check_launch("attention's merge");
}
void draft_attention(const float* q, const Cells& ring, int cells, const Place* at, const int32_t* floor, int window, bool causal, int T,
                     float* scratch, const Act8& out, void* stream) {
    const int splits = cells / kTile;
    if (T < 1 || T > kBlock || cells % kTile || cells > kDraftCells || window < 1 || window + T > cells) throw std::runtime_error("nemotron_h draft_attention: the ring");
    static_assert(kBlock <= kFewRows);
    attend_kernel<kFewRows><<<dim3(1, splits), 32 * kFewRows, 0, (cudaStream_t) stream>>>(q, ring, Ring{at, floor, cells, window, causal}, T, scratch);
    check_launch("draft_attention");
    merge_kernel<<<dim3(kHeadsShare, T), kHeadDim, 0, (cudaStream_t) stream>>>(scratch, splits, out);
    check_launch("draft_attention's merge");
}

}  // namespace granite::models::nemotron_h
