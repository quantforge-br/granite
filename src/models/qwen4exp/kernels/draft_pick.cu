// src/models/qwen4exp/kernels/draft_pick.cu - the choice of the drafts (see draft_block.hpp).
//
// The first kernel ranks every run of kRun places of a draft's logits, a warp its own part first; the second takes a draft's
// candidates out of its runs' and scores each pair of neighbours at once. The host then walks the drafts.
#include "granite/models/qwen4exp/kernels/draft_block.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp::kernels {
namespace {

constexpr int kDrafts = kDraftRows - 1, kTop = kDraftTop, kRank = kDraftRank;
constexpr int kRun = 4096, kRankThreads = 512, kRankWarps = kRankThreads / 32, kHeld = kRun / kRankThreads;
constexpr int kPairThreads = 256;

/// A place and its logit as one number: the larger logit first, then the lower place.
using Key = unsigned long long;
constexpr Key kNone = 0;
__device__ __forceinline__ Key key_of(float v, int place) {
    const unsigned b = __float_as_uint(v);
    const unsigned up = b & 0x80000000u ? ~b : b | 0x80000000u;   // floats in their order as unsigned integers
    return (Key) up << 32 | (unsigned) ~place;
}
__device__ __forceinline__ int place_of(Key k) { return (int) ~(unsigned) k; }
__device__ __forceinline__ float logit_of(Key k) {
    const unsigned up = (unsigned) (k >> 32);
    return __uint_as_float(up & 0x80000000u ? up & 0x7fffffffu : ~up);
}

/// Grid (runs, drafts): tops [draft][run][kTop], in order.
__global__ void __launch_bounds__(kRankThreads) rank_kernel(const float* __restrict__ logits, int width, Key* __restrict__ tops) {
    __shared__ Key best[kRankWarps][kTop];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, first = blockIdx.x * kRun;
    const float* const row = logits + (size_t) blockIdx.y * width;
    Key own[kHeld];
#pragma unroll
    for (int i = 0; i < kHeld; i += 4) {
        const int at = first + 4 * tid + i * kRankThreads;
        float4 v = {};
        if (at + 4 <= width) v = *reinterpret_cast<const float4*>(row + at);
        else {
            if (at < width) v.x = row[at];
            if (at + 1 < width) v.y = row[at + 1];
            if (at + 2 < width) v.z = row[at + 2];
        }
        own[i] = at < width ? key_of(v.x, at) : kNone;
        own[i + 1] = at + 1 < width ? key_of(v.y, at + 1) : kNone;
        own[i + 2] = at + 2 < width ? key_of(v.z, at + 2) : kNone;
        own[i + 3] = at + 3 < width ? key_of(v.w, at + 3) : kNone;
    }
#pragma unroll
    for (int n = 0; n < kTop; ++n) {
        Key most = own[0];
#pragma unroll
        for (int i = 1; i < kHeld; ++i) most = own[i] > most ? own[i] : most;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const Key other = __shfl_xor_sync(0xffffffffu, most, o);
            most = other > most ? other : most;
        }
#pragma unroll
        for (int i = 0; i < kHeld; ++i) own[i] = own[i] == most ? kNone : own[i];
        if (lane == 0) best[warp][n] = most;
    }
    __syncthreads();
    // a thread a warp's candidate: its rank is the count of better ones
    if (tid < kRankWarps * kTop) {
        const Key k = best[tid / kTop][tid % kTop];
        int rank = tid % kTop;   // of its own warp's list
#pragma unroll
        for (int w = 0; w < kRankWarps; ++w)
            if (w != tid / kTop)
#pragma unroll
                for (int n = 0; n < kTop; ++n) rank += best[w][n] > k || (best[w][n] == k && w < tid / kTop);
        if (rank < kTop) tops[((size_t) blockIdx.y * gridDim.x + blockIdx.x) * kTop + rank] = k;
    }
}

/// Grid (drafts): a draft's candidates and those of the draft before it, then the selector's scores of their pairs.
__global__ void __launch_bounds__(kPairThreads) pair_kernel(const DraftPick p, const Key* __restrict__ tops, int runs) {
    __shared__ Key top[2][kTop];
    __shared__ __align__(16) float a[kRank][kTop], b[kRank][kTop];   // the candidates before times h, the candidates
    __shared__ float part[kTop][kTop][8];
    const int tid = threadIdx.x, d = blockIdx.x;
    for (int side = 0; side < 2; ++side) {   // 0: this draft's, 1: those before
        if (side > d) break;
        const Key* const from = tops + (size_t) (d - side) * runs * kTop;
        for (int i = tid; i < runs * kTop; i += kPairThreads) {
            const Key k = from[i];
            int rank = i % kTop;
            for (int r = 0; r < runs && rank < kTop; ++r) {
                if (r == i / kTop) continue;
                for (int n = 0; n < kTop; ++n) {
                    const Key other = from[r * kTop + n];
                    if (other < k || (other == k && r > i / kTop)) break;   // (a run's list is in order)
                    ++rank;
                }
            }
            if (rank < kTop) top[side][rank] = k;
        }
    }
    __syncthreads();
    const auto token = [&](int side, int n) {
        if (side > d) return *p.anchor;
        const int at = place_of(top[side][n]);
        return (p.map ? p.map[at] : at) + (at >= p.boundary ? p.offset : 0);
    };
    if (tid < kTop) {
        p.out->token[d][tid] = token(0, tid);
        p.out->logit[d][tid] = logit_of(top[0][tid]);
    }
    {   // a thread eight ranks of two candidates' rows
        const int r = tid % (kRank / 8) * 8, n = tid / (kRank / 8);
        const float4 h0 = *reinterpret_cast<const float4*>(p.h + (size_t) d * kRank + r), h1 = *reinterpret_cast<const float4*>(p.h + (size_t) d * kRank + r + 4);
        const float h[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
        for (int i = n; i < kTop; i += kPairThreads / (kRank / 8)) {
            const uint4 x = *reinterpret_cast<const uint4*>(p.before + (size_t) token(1, i) * kRank + r);
            const uint4 y = *reinterpret_cast<const uint4*>(p.after + (size_t) token(0, i) * kRank + r);
            const unsigned xw[4] = {x.x, x.y, x.z, x.w}, yw[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                a[r + j][i] = __uint_as_float(j & 1 ? xw[j / 2] & 0xffff0000u : xw[j / 2] << 16) * h[j];
                b[r + j][i] = __uint_as_float(j & 1 ? yw[j / 2] & 0xffff0000u : yw[j / 2] << 16);
            }
        }
    }
    __syncthreads();
    // a thread four candidates before by four, over a sixteenth of the ranks
    const int i4 = tid % 4 * 4, j4 = tid / 4 % 4 * 4, slice = tid / 16;
    float s[4][4] = {};
#pragma unroll
    for (int r = 0; r < kRank / 16; ++r) {
        const float4 x = *reinterpret_cast<const float4*>(&a[slice * (kRank / 16) + r][i4]), y = *reinterpret_cast<const float4*>(&b[slice * (kRank / 16) + r][j4]);
        const float xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = fmaf(xs[i], ys[j], s[i][j]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float two = s[i][j] + __shfl_xor_sync(0xffffffffu, s[i][j], 16);   // a warp has two slices
            if (!(slice & 1)) part[i4 + i][j4 + j][slice / 2] = two;
        }
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += part[tid / kTop][tid % kTop][i];
    p.out->pair[d][tid / kTop][tid % kTop] = sum;
}

int runs_of(int width) { return (width + kRun - 1) / kRun; }

}  // namespace

std::size_t draft_pick_scratch_bytes(int width) { return (std::size_t) kDrafts * runs_of(width) * kTop * sizeof(Key); }

void draft_pick(const DraftPick& p, void* scratch, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    Key* const tops = static_cast<Key*>(scratch);
    const int runs = runs_of(p.width);
    rank_kernel<<<dim3(runs, kDrafts), kRankThreads, 0, st>>>(p.logits, p.width, tops);
    pair_kernel<<<kDrafts, kPairThreads, 0, st>>>(p, tops, runs);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("qwen4exp draft_pick: ") + cudaGetErrorString(e));
}

void draft_path(const DraftChoice& c, int32_t* ids, float* conf) {
    int before = 0;
    for (int d = 0; d < kDrafts; ++d) {
        float score[kTop];
        int best = 0;
        for (int n = 0; n < kTop; ++n) {
            score[n] = c.logit[d][n] + c.pair[d][before][n];
            if (score[n] > score[best]) best = n;
        }
        float z = 0.f;
        for (float s : score) z += std::exp(s - score[best]);
        ids[d] = c.token[d][best];
        conf[d] = 1.f / z;
        before = best;
    }
}

}  // namespace granite::models::qwen4exp::kernels
