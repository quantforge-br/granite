// src/models/muse_glimmer/kernels/draft.cu - the end of a block of drafts (granite/models/muse_glimmer/kernels.hpp): from
// each row's lists of likeliest tokens to one path and one tree through the rows' candidates.
//
// A candidate's score follows the token before it, which is a candidate of the row before: a row has at most kDraftTop x
// kDraftTop of them. draft_rows makes them all at once, a few of the tokens before to a block, with what a softmax over the
// row needs; draft_walk then only looks them up, the path and the tree a block each. The scores, the shares and the draws
// are those of candidate_path and candidate_tree (dense_ops.hpp) over the same candidates, bit for bit.
#include "granite/models/muse_glimmer/kernels.hpp"

#include "../../../kernels/cuda/philox.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace granite::models::muse_glimmer {
namespace {

namespace bk = granite::kernels;

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kRank = 256;       // the widest selector
constexpr int kLists = 64;       // the most lists of a row: two heads a lane
constexpr int kPrevs = 5;        // the tokens before a row's that a block scores
constexpr int kParts = kDraftTop / kPrevs;
static_assert(kDraftTop % kPrevs == 0 && kPrevs <= kWarps && kDraftTop <= 32 && sizeof(DraftRow) % 16 == 0);

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " + cudaGetErrorString(e));
}
void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("muse_glimmer ") + what + ": invalid arguments");
}

__device__ __forceinline__ float bf16(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }
// The order of the lists: the larger value, then the lower token.
__device__ __forceinline__ void take_first(float& v, int& id, float ov, int oid) {
    if (ov > v || (ov == v && oid < id)) v = ov, id = oid;
}
__device__ __forceinline__ void warp_first(float& v, int& id) {
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oid = __shfl_xor_sync(0xffffffffu, id, o);
        take_first(v, id, ov, oid);
    }
}

// A warp merges a row's sorted lists of `top` (id, value) pairs into their first `top`: a lane has the heads of two lists.
// sink(i, id, value) runs in lane 0; an id of n_vocab says that the lists ran out.
template <class Sink>
__device__ __forceinline__ void merge_lists(const int2* lists, int per_row, int top, int n_vocab, const Sink& sink) {
    const int lane = threadIdx.x & 31;
    const auto entry = [&](int list, int i) { return list < per_row && i < top ? lists[list * top + i] : make_int2(n_vocab, (int) 0xff800000u); };
    int2 head[2] = {entry(lane, 0), entry(lane + 32, 0)};
    int next[2] = {0, 0};
#pragma unroll 1
    for (int n = 0; n < top; ++n) {
        float v = __int_as_float(head[0].y);
        int id = head[0].x;
        take_first(v, id, __int_as_float(head[1].y), head[1].x);
        warp_first(v, id);
        if (lane == 0) sink(n, id, v);
#pragma unroll
        for (int m = 0; m < 2; ++m)
            if (id < n_vocab && head[m].x == id) head[m] = entry(lane + 32 * m, ++next[m]);
    }
}

// Block (part, p): row p's candidates after kPrevs of the row before's (after the anchor, for the first row).
__global__ void __launch_bounds__(kThreads) draft_rows_kernel(const int2* __restrict__ lists, int per_row, int top, int n_vocab,
                                                              const float* __restrict__ h, const uint16_t* __restrict__ pred,
                                                              const uint16_t* __restrict__ succ, int rank,
                                                              const int32_t* __restrict__ anchor, float scale,
                                                              DraftRow* __restrict__ out) {
    __shared__ __align__(8) int2 near[2][kLists * kDraftTop];
    __shared__ int cand[2][kDraftTop];   // the row before's and the row's
    __shared__ float val[kDraftTop], ph[kPrevs][kRank], score[kPrevs][kDraftTop], e1[kPrevs][kDraftTop], es[kPrevs][kDraftTop];
    const int p = blockIdx.y, first = blockIdx.x * kPrevs, prevs = min(p ? top - first : first ? 0 : 1, kPrevs);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n = per_row * top;
    if (prevs <= 0) return;
    for (int r = p ? 0 : 1; r < 2; ++r)
        for (int i = tid; i < n; i += kThreads) near[r][i] = lists[(size_t) (p - 1 + r) * n + i];
    if (!p && !tid) cand[0][0] = *anchor;
    __syncthreads();
    if (warp == 1 || (warp == 0 && p))
        merge_lists(near[warp], per_row, top, n_vocab, [&](int i, int id, float v) {
            cand[warp][i] = id < n_vocab ? id : -1;
            if (warp) val[i] = v;
        });
    __syncthreads();
    const float hr = tid < rank ? h[(size_t) p * rank + tid] : 0.0f;
    for (int j = 0; j < prevs; ++j)
        ph[j][tid] = tid < rank ? bf16(pred[(size_t) max(cand[0][first + j], 0) * rank + tid]) * hr : 0.0f;
    __syncthreads();
    for (int k = warp; k < top; k += kWarps) {
        const int c = cand[1][k];
        float s[kRank / 32];
#pragma unroll
        for (int q = 0; q < kRank / 32; ++q) s[q] = c >= 0 && lane + 32 * q < rank ? bf16(succ[(size_t) c * rank + lane + 32 * q]) : 0.0f;
        for (int j = 0; j < prevs; ++j) {
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < kRank / 32; ++q) v += ph[j][lane + 32 * q] * s[q];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) score[j][k] = c >= 0 ? val[k] + v : -1e30f;
        }
    }
    __syncthreads();
    DraftRow& row = out[p];
    if (first == 0 && tid < top) row.id[tid] = cand[1][tid];
    if (warp >= prevs) return;
    const bool in = lane < top;   // a warp a token before, a lane a candidate
    const float s = in ? score[warp][lane] : __int_as_float(0xff800000);
    float most = s;
    int best = lane;
    warp_first(most, best);
    const float d = s - most;
    if (in) {
        e1[warp][lane] = expf(d);
        es[warp][lane] = expf(d * scale);
        row.below[first + warp][lane] = d;
    }
    __syncwarp();
    if (lane) return;
    float z = 0.0f, zs = 0.0f;
    for (int k = 0; k < top; ++k) z += e1[warp][k], zs += es[warp][k];
    row.sum[first + warp] = z;
    row.log_scaled[first + warp] = logf(zs);
    row.best[first + warp] = best;
}

// One path: the best candidate of each row after the one before it, or a draw among them.
__device__ void walk_path(const DraftRow* rows, int D, int top, const bk::CandidateDraw& draw, DraftPicks* out) {
    __shared__ float e[kDraftTop];
    const int lane = threadIdx.x;
    if (lane >= 32) return;
    const bool in = lane < top;
    for (int p = 0, j = 0; p < D; ++p) {
        const DraftRow& row = rows[p];
        int pick = row.best[j];
        if (draw.temperature > 0.0f) {
            const float inv_t = 1.0f / draw.temperature;
            if (in) e[lane] = expf(row.below[j][lane] * inv_t);
            __syncwarp();
            if (lane == 0) {
                float zt = 0.0f, cum = 0.0f;
                for (int k = 0; k < top; ++k) zt += e[k];
                const float u = bk::philox_uniform(draw.seed, (uint64_t) (draw.pos0 + p), bk::kPhiloxDraft) * zt;
                bool found = false;
                for (int k = 0; k < top; ++k) {
                    if (draw.q_p) draw.q_p[(size_t) p * top + k] = e[k] / zt;
                    cum += e[k];
                    if (!found && u < cum) pick = k, found = true;
                }
            }
            pick = __shfl_sync(0xffffffffu, pick, 0);
        } else if (draw.q_p && in) draw.q_p[(size_t) p * top + lane] = lane == pick ? 1.0f : 0.0f;
        if (draw.q_ids && in) draw.q_ids[(size_t) p * top + lane] = row.id[lane];
        if (lane == 0) {
            out->ids[p] = row.id[pick];
            out->conf[p] = 1.0f / row.sum[j];
        }
        j = pick;
    }
}

// The tree: each node opens its row's candidates, then the best open one is the next node.
__device__ void grow_tree(const DraftRow* rows, int D, int top, int n_nodes, float scale, bk::DraftTree* out) {
    __shared__ float open[bk::kDraftTreeNodes * kDraftTop], warp_best[kWarps];
    __shared__ int warp_at[kWarps];
    __shared__ float score[bk::kDraftTreeNodes], chance[bk::kDraftTreeNodes];
    __shared__ int token[bk::kDraftTreeNodes], parent[bk::kDraftTreeNodes], depth[bk::kDraftTreeNodes], from[bk::kDraftTreeNodes];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float kShut = __int_as_float(0xff800000);   // taken, or not there
    if (tid == 0) score[0] = 0.0f, chance[0] = 1.0f, token[0] = -1, parent[0] = -1, depth[0] = 0, from[0] = 0;
    __syncthreads();
    for (int node = 0; node + 1 < n_nodes; ++node) {
        if (tid < top) {
            const int p = depth[node];
            float s = kShut;
            if (p < D && score[node] > kShut && rows[p].id[tid] >= 0)
                s = score[node] + (rows[p].below[from[node]][tid] * scale - rows[p].log_scaled[from[node]]);
            open[node * top + tid] = s;
        }
        __syncthreads();
        float s = kShut;
        int at = -1;
        for (int i = tid; i < (node + 1) * top; i += kThreads)
            if (open[i] > s) s = open[i], at = i;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, s, o);
            const int oat = __shfl_xor_sync(0xffffffffu, at, o);
            if (oat >= 0 && (os > s || (os == s && (at < 0 || oat < at)))) s = os, at = oat;
        }
        if (lane == 0) warp_best[warp] = s, warp_at[warp] = at;
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < kWarps; ++w)
                if (warp_at[w] >= 0 && (warp_best[w] > s || (warp_best[w] == s && (at < 0 || warp_at[w] < at)))) s = warp_best[w], at = warp_at[w];
            const int next = node + 1;
            if (at >= 0) {
                const int up = at / top, k = at - up * top;
                const DraftRow& row = rows[depth[up]];
                token[next] = row.id[k];
                parent[next] = up;
                depth[next] = depth[up] + 1;
                from[next] = k;
                score[next] = s;
                chance[next] = expf(row.below[from[up]][k]) / row.sum[from[up]];
                open[at] = kShut;
            } else token[next] = 0, parent[next] = 0, depth[next] = 1, from[next] = 0, score[next] = kShut, chance[next] = 0.0f;
        }
        __syncthreads();
    }
    if (tid) return;
    int n = 1;
    while (n < n_nodes && score[n] > kShut) ++n;
    out->n_nodes = n;
    for (int i = 0; i < bk::kDraftTreeNodes; ++i) {
        const bool held = i < n;
        out->tokens[i] = held ? token[i] : 0;
        out->parent[i] = held ? parent[i] : -1;
        out->depth[i] = held ? depth[i] : 0;
        out->chance[i] = held ? chance[i] : 0.0f;
    }
}

__global__ void __launch_bounds__(kThreads) draft_walk_kernel(const DraftRow* __restrict__ rows, int D, int top, int n_nodes, float scale,
                                                              bk::CandidateDraw draw, const int32_t* __restrict__ anchor,
                                                              DraftPicks* __restrict__ out) {
    __shared__ __align__(16) char held[kRows * sizeof(DraftRow)];
    const uint4* const src = reinterpret_cast<const uint4*>(rows);
    for (int i = threadIdx.x; i < D * (int) (sizeof(DraftRow) / 16); i += kThreads) reinterpret_cast<uint4*>(held)[i] = src[i];
    __syncthreads();
    const DraftRow* const in = reinterpret_cast<const DraftRow*>(held);
    if (blockIdx.x == 0) return walk_path(in, D, top, draw, out);
    grow_tree(in, D, top, n_nodes, scale, &out->tree);
    if (threadIdx.x == 0) out->tree.tokens[0] = *anchor;
}

}  // namespace

void draft_rows(const int32_t* lists, int per_row, int top, int n_vocab, const float* h, const uint16_t* pred, const uint16_t* succ,
                int rank, const int32_t* anchor, int D, float scale, DraftRow* rows, void* stream) {
    need(D > 0 && D <= kRows && top > 0 && top <= kDraftTop && per_row > 0 && per_row <= kLists && rank >= 32 && rank <= kRank &&
             rank % 32 == 0 && scale > 0.0f, "draft_rows");
    draft_rows_kernel<<<dim3(kParts, D), kThreads, 0, (cudaStream_t) stream>>>(reinterpret_cast<const int2*>(lists), per_row, top, n_vocab,
                                                                              h, pred, succ, rank, anchor, scale, rows);
    check("draft_rows");
}

void draft_walk(const DraftRow* rows, int D, int top, int n_nodes, float scale, const bk::CandidateDraw& draw, const int32_t* anchor,
                DraftPicks* out, void* stream) {
    need(D > 0 && D <= kRows && top > 0 && top <= kDraftTop && n_nodes >= 0 && n_nodes <= bk::kDraftTreeNodes && scale > 0.0f, "draft_walk");
    draft_walk_kernel<<<n_nodes > 0 ? 2 : 1, kThreads, 0, (cudaStream_t) stream>>>(rows, D, top, n_nodes, scale, draw, anchor, out);
    check("draft_walk");
}

}  // namespace granite::models::muse_glimmer
