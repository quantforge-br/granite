// src/models/inkling2/kernels/dflash2.cu - the DFlash 2 drafter's own kernels (granite/models/inkling2/dflash2_kernels.hpp).
#include "granite/models/inkling2/dflash2_kernels.hpp"

#include "draft_head.cuh"
#include "granite/kernels/head_proxy.cuh"
#include "granite/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::inkling2 {
namespace {

namespace px = granite::kernels::px;

static_assert(kDfContext == kDfTargets * kWidth, "fc reads the features side by side");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 dflash2 ") + what + ": " + cudaGetErrorString(e));
}

// ---- the context's rows -------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads) context_rows_kernel(const float* __restrict__ tap, int64_t tap_stride,
                                                                const int32_t* __restrict__ pos, float* __restrict__ out,
                                                                int32_t* __restrict__ pos3, int32_t* __restrict__ bounds) {
    constexpr int kVecs = kWidth / 4;   // a slot's float4
    const int64_t r = blockIdx.x;
    float4* dst = reinterpret_cast<float4*>(out + r * kDfContext);
    for (int i = threadIdx.x; i < kDfTargets * kVecs; i += kThreads) {
        const int k = i / kVecs;
        dst[i] = reinterpret_cast<const float4*>(tap + k * tap_stride + r * kWidth)[i - k * kVecs];
    }
    if (threadIdx.x < 3) pos3[r * 3 + threadIdx.x] = pos[r];
    if (r == 0 && bounds != nullptr && threadIdx.x < 2) bounds[threadIdx.x] = threadIdx.x ? (int32_t) gridDim.x : 0;
}

// ---- the block's inputs -------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads) block_inputs_kernel(const void* __restrict__ emb, bool emb_q8,
                                                                const int32_t* __restrict__ meta, const float* __restrict__ norm,
                                                                float eps, const float* __restrict__ mask, float* __restrict__ x,
                                                                int32_t* __restrict__ pos3) {
    __shared__ float red[kThreads / 32];
    const int t = (int) blockIdx.x;
    float* row = x + (int64_t) t * kWidth;
    if (threadIdx.x < 3) pos3[t * 3 + threadIdx.x] = meta[1] + t;
    if (t > 0) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) row[threadIdx.x + i * kThreads] = mask[threadIdx.x + i * kThreads];
        return;
    }
    float v[kPer];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        v[i] = embed_value(emb, emb_q8, meta[0], threadIdx.x + i * kThreads);
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) kWidth + eps);
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int c = threadIdx.x + i * kThreads;
        row[c] = v[i] * inv * norm[c];
    }
}

// ---- the head's likeliest tokens ----------------------------------------------------------------------------------------
//
// One block a draft row. The copy's scores are read twice: first each thread's largest, of which the kDfShortlist-th
// largest is a floor that at least kDfShortlist rows reach and few more do (a thread's rows are spread over the
// vocabulary); then the rows at or above the floor. When too many are (a thread held a run of them), the floor rises to a
// higher one of the threads' maxima and the read is made again, so the list never depends on the threads' order.

constexpr int kListThreads = 512, kListWarps = kListThreads / 32;
constexpr int kMaxima = 256;    // the first read's maxima: a pair of threads each
constexpr int kNear = 384;      // the rows at or above the floor that fit
constexpr int kFloors = 7;      // the floors tried: the maximum of rank kDfShortlist >> j
static_assert((kDfShortlist >> (kFloors - 1)) == 1 && kDfShortlist < kMaxima, "the last floor is the largest score");
static_assert(kNear <= kListThreads && kDfTop <= kDfShortlist, "a thread for each row near the best");

struct ListShared {
    Q81 x[kHeadNb];
    float mx[kMaxima];
    float floor[kFloors];
    float near_v[kNear];
    int near_r[kNear];
    int count;
    int tok[kDfShortlist];
    float ex[kDfShortlist];
};

// f(copy row, its score) for this thread's rows, eight reads of four in flight; a row past the vocabulary scores -inf.
template <class F>
__device__ __forceinline__ void scan_rows(const float* __restrict__ approx, int64_t tiles, int64_t n_vocab, F f) {
    constexpr int kFly = 8;
    const float4* a = reinterpret_cast<const float4*>(approx);
    const int64_t n = tiles * 8;   // float4 of a row's scores
    for (int64_t i = threadIdx.x; i < n; i += (int64_t) kFly * kListThreads) {
        float4 v[kFly];
#pragma unroll
        for (int j = 0; j < kFly; ++j) {
            const int64_t at = i + (int64_t) j * kListThreads;
            v[j] = at < n ? __ldcg(a + at) : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        }
#pragma unroll
        for (int j = 0; j < kFly; ++j) {
            const int64_t r = (i + (int64_t) j * kListThreads) * 4;
            const float s[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
            for (int l = 0; l < 4; ++l)
                if (r + l < tiles * 32 && token_of(r + l, tiles) < n_vocab) f((int) (r + l), s[l]);
        }
    }
}

__global__ void __launch_bounds__(kListThreads) shortlist_kernel(const uint8_t* __restrict__ head, int64_t n_vocab,
                                                                 const Q81* __restrict__ hq, const float* __restrict__ approx,
                                                                 int32_t* __restrict__ ids, float* __restrict__ raw) {
    __shared__ ListShared sh;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t r = blockIdx.x, tiles = px::tiles(n_vocab);
    const float* a = approx + r * tiles * 32;
    for (int i = tid; i < kHeadNb * 9; i += kListThreads)
        reinterpret_cast<uint32_t*>(sh.x)[i] = reinterpret_cast<const uint32_t*>(hq + r * kHeadNb)[i];
    float m = -INFINITY;
    scan_rows(a, tiles, n_vocab, [&](int, float s) { m = fmaxf(m, s); });
    if (tid < kMaxima) sh.mx[tid] = m;
    __syncthreads();
    if (tid >= kMaxima) {   // a pair of threads makes one maximum; no two threads write the same one
        const int o = tid - kMaxima;
        sh.mx[o] = fmaxf(sh.mx[o], m);
    }
    __syncthreads();
    if (tid < kMaxima) {
        const float v = sh.mx[tid];
        int rank = 0;
        for (int j = 0; j < kMaxima; ++j) rank += sh.mx[j] > v || (sh.mx[j] == v && j < tid);
        for (int j = 0; j < kFloors; ++j)
            if (rank + 1 == kDfShortlist >> j) sh.floor[j] = v;
    }
    int n = 0;
    for (int j = 0; j < kFloors; ++j) {
        __syncthreads();
        if (tid == 0) sh.count = 0;
        __syncthreads();
        const float lo = sh.floor[j];
        scan_rows(a, tiles, n_vocab, [&](int row, float s) {
            if (!(s >= lo && s > -INFINITY)) return;
            const int p = atomicAdd(&sh.count, 1);
            if (p < kNear) {
                sh.near_v[p] = s;
                sh.near_r[p] = row;
            }
        });
        __syncthreads();
        n = sh.count;
        if (n <= kNear) break;
    }
    n = min(n, kNear);   // more only when that many rows share the largest score
    __syncthreads();
    // the best kDfShortlist of them, in order
    if (tid < n) {
        const float v = sh.near_v[tid];
        const int row = sh.near_r[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += sh.near_v[j] > v || (sh.near_v[j] == v && sh.near_r[j] < row);
        if (rank < kDfShortlist) sh.tok[rank] = (int) token_of(row, tiles);
    }
    __syncthreads();
    n = min(n, kDfShortlist);
    for (int c = warp; c < n; c += kListWarps) {
        const float y = q80_dot(head + (int64_t) sh.tok[c] * kQ8Row, sh.x, kHeadNb, lane);
        if (lane == 0) sh.ex[c] = y;
    }
    __syncthreads();
    int32_t* out_i = ids + r * kDfTop;
    float* out_v = raw + r * kDfTop;
    if (tid < n) {
        const float v = sh.ex[tid];
        const int tok = sh.tok[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += sh.ex[j] > v || (sh.ex[j] == v && sh.tok[j] < tok);
        if (rank < kDfTop) {
            out_i[rank] = tok;
            out_v[rank] = v;
        }
    }
    if (tid >= n && tid < kDfTop) {
        out_i[tid] = -1;
        out_v[tid] = -INFINITY;
    }
}

// The reference: a warp per token.
__global__ void __launch_bounds__(256) head_rows_kernel(const uint8_t* __restrict__ head, int64_t n_vocab,
                                                        const Q81* __restrict__ hq, float* __restrict__ logits) {
    __shared__ Q81 x[kHeadNb];
    const int64_t r = blockIdx.y;
    for (int i = threadIdx.x; i < kHeadNb * 9; i += 256)
        reinterpret_cast<uint32_t*>(x)[i] = reinterpret_cast<const uint32_t*>(hq + r * kHeadNb)[i];
    __syncthreads();
    const int64_t v = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (v >= n_vocab) return;
    const float y = q80_dot(head + v * kQ8Row, x, kHeadNb, threadIdx.x & 31);
    if ((threadIdx.x & 31) == 0) logits[r * n_vocab + v] = y;
}

// ---- the selector's path ------------------------------------------------------------------------------------------------

constexpr int kPathWarps = 16;
static_assert(kDfTop == kPathWarps && kDfRank % 32 == 0, "a warp per candidate");

__global__ void __launch_bounds__(kPathWarps * 32) path_kernel(const int32_t* __restrict__ ids, const float* __restrict__ raw,
                                                               const float* __restrict__ s, const uint16_t* __restrict__ pred,
                                                               const uint16_t* __restrict__ succ, float cap,
                                                               const int32_t* __restrict__ anchor, int n,
                                                               int32_t* __restrict__ out_ids, float* __restrict__ conf) {
    constexpr int kWords = kDfRank / 32;
    __shared__ float ph[kDfRank];
    __shared__ float score[kDfTop];
    __shared__ int prev;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) prev = *anchor;
    for (int r = 0; r < n; ++r) {
        const int cand = ids[r * kDfTop + warp];
        const float base = raw[r * kDfTop + warp];
        float sc[kWords];
#pragma unroll
        for (int i = 0; i < kWords; ++i) sc[i] = cand >= 0 ? bf16f(succ[(int64_t) cand * kDfRank + i * 32 + lane]) : 0.f;
        __syncthreads();
        if (prev < 0) {   // no candidate in the row before: the path ends there
            if (tid == 0) {
                out_ids[r] = -1;
                conf[r] = 0.f;
            }
            continue;
        }
        if (tid < kDfRank) ph[tid] = bf16f(pred[(int64_t) prev * kDfRank + tid]) * s[r * kDfRank + tid];
        __syncthreads();
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < kWords; ++i) v += ph[i * 32 + lane] * sc[i];
        v = warp_sum(v);
        if (lane == 0) score[warp] = cand >= 0 ? base + v : -INFINITY;
        __syncthreads();
        if (tid == 0) {
            int best = 0;
            for (int k = 1; k < kDfTop; ++k)
                if (score[k] > score[best]) best = k;
            const float top = cap * tanhf(score[best] / cap);
            float z = 0.f;
            for (int k = 0; k < kDfTop; ++k)
                if (score[k] > -INFINITY) z += expf(cap * tanhf(score[k] / cap) - top);
            prev = ids[r * kDfTop + best];
            out_ids[r] = prev;
            conf[r] = prev >= 0 ? 1.f / z : 0.f;
        }
    }
}

}  // namespace

// ---- the calls ----------------------------------------------------------------------------------------------------------

void dflash2_context_rows(const float* tap, int64_t tap_stride, int rows, const int32_t* pos, float* out, int32_t* pos3,
                          int32_t* bounds, void* stream) {
    if (rows <= 0) return;
    context_rows_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(tap, tap_stride, pos, out, pos3, bounds);
    check("context rows");
}

void dflash2_block_inputs(const void* embedding, bool embed_q8, const int32_t* meta, const float* embed_norm, float eps,
                          const float* mask, int rows, float* x, int32_t* pos3, void* stream) {
    if (rows <= 0) return;
    block_inputs_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(embedding, embed_q8, meta, embed_norm, eps, mask, x, pos3);
    check("block inputs");
}

void dflash2_shortlist(const DsHead& h, const void* hq, const float* approx, int rows, int32_t* ids, float* raw, void* stream) {
    if (rows < 1 || rows > kDfDrafts) throw std::runtime_error("inkling2 dflash2 head: 1 to 7 rows");
    shortlist_kernel<<<(unsigned) rows, kListThreads, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(h.head), h.n_vocab,
                                                                                  static_cast<const Q81*>(hq), approx, ids, raw);
    check("shortlist");
}

void dflash2_head_exact(const DsHead& h, const void* hq, int rows, float* logits, void* stream) {
    head_rows_kernel<<<dim3((unsigned) ((h.n_vocab + 7) / 8), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(h.head), h.n_vocab, static_cast<const Q81*>(hq), logits);
    check("head rows");
}

void dflash2_path(const int32_t* ids, const float* raw, const float* s, const uint16_t* pred, const uint16_t* succ, float cap,
                  const int32_t* anchor, int n, int32_t* out_ids, float* conf, void* stream) {
    if (n <= 0) return;
    path_kernel<<<1, kPathWarps * 32, 0, (cudaStream_t) stream>>>(ids, raw, s, pred, succ, cap, anchor, n, out_ids, conf);
    check("path");
}

}  // namespace granite::models::inkling2
