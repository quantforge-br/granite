// src/models/qwen4exp/kernels/qsa_select.cu - the QSA block scores and top-k selection (qsa_select.hpp).
#include "granite/models/qwen4exp/kernels/qsa_select.hpp"

#include "granite/kernels/pdl.hpp"
#include "granite/log.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

namespace granite::models::qwen4exp::kernels {
namespace {

using granite::kernels::launch_pdl;
using granite::kernels::pdl_launch_dependents;
using granite::kernels::pdl_wait;

constexpr int IDX_DIM = kA3b.idx_dim, IDX_HEADS = kIdxHeads, R = 4;
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;


__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                        const float* __restrict__ dead,
                                                                        const float* __restrict__ q_idx,
                                                                        const int32_t* __restrict__ steps,
                                                                        int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float* key = (b == n_bid) ? dead : pooled + b * ps;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;                      // blocks 0..n_bid, the last possibly empty
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}


// ---- the same top-k with each query's keys read once: 1,024 threads hold up to TK_PER consecutive blocks' keys in
// registers (contexts up to 4 * 1024 * TK_PER cells), per-warp histograms, block-wide scans. The selection rule is
// block_topk_kernel's (radix threshold, ties to the lowest index, cells ascending): identical ids.
constexpr int TK_T = 1024;
constexpr int TK_PER = 33;

__device__ __forceinline__ int block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;               // exclusive per warp
        if (lane == 31) s_warp[32] = z;     // total
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}

// Called by warp zero after the per-warp histograms have been folded into one.
__device__ __forceinline__ void choose_topk_digit(const int* bins, int64_t width, int above,
                                                  int& digit, int& above_digit) {
    const int lane = threadIdx.x & 31;
    // the largest digit d with above + (bins over d) + hist[d] >= width (0 if none), as a warp scan:
    // lane l holds bins 8l..8l+7
    int h[8], loc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { h[i] = bins[lane * 8 + i]; loc += h[i]; }
    int sfx = loc;                            // inclusive sum over lanes >= this one
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xffffffffu, sfx, o);
        if (lane + o < 32) sfx += y;
    }
    int cum = above + sfx - loc;              // above plus the bins over this lane's
    int d = -1, ca = 0;
#pragma unroll
    for (int i = 7; i >= 0; --i) {
        if (d < 0 && cum + h[i] >= width) { d = lane * 8 + i; ca = cum; }
        cum += h[i];
    }
    const unsigned hit = __ballot_sync(0xffffffffu, d >= 0);
    if (hit) {
        const int src = 31 - __clz(hit);      // the highest lane with a hit holds the largest digit
        d = __shfl_sync(0xffffffffu, d, src);
        ca = __shfl_sync(0xffffffffu, ca, src);
    } else {
        d = 0;
        ca = above + sfx - h[0];                  // read on lane 0: every bin over 0
    }
    if (lane == 0) { digit = d; above_digit = ca; }
}

// A monotone coarse histogram finds a superset of the winners. Every bin at or above the cut is kept, including
// every tie. The exact radix pass only has to see those blocks. A broad boundary bin falls back to the whole row.
constexpr int kTileThreads = 256, kStripe = 16, kTile = kTileThreads * kStripe;
constexpr int kTiles = 40, kCandidates = 2 * TK_T;
constexpr int kBatch = 256;
struct Selection {
    int counts[kTiles][256];
    int start[kTiles + 1];
    int cut;
    uint2 entries[kCandidates];   // original key and block, in block order
};

__device__ __forceinline__ int coarse_bin(uint32_t key) {
    // Finer bins near high cutoffs, coarser for smaller scores. Both branches
    // are monotone, so only the number of exact radix candidates changes.
    constexpr int origin = (256 + 127 + 6) * 128;  // ordered key of 64, shifted
    const int x = (int) (key >> 16) - origin;
    return min(255, max(0, 64 + max(x, x >> 3)));
}

__device__ __forceinline__ void count_stripe(const float* row, int nb, int* counts) {
    __shared__ int bins[kTileThreads / 32][256];
    const int t = threadIdx.x, w = t >> 5;
#pragma unroll
    for (int i = 0; i < kTileThreads / 32; ++i) bins[i][t] = 0;
    __syncthreads();
    const int base = blockIdx.x * kTile + t;
#pragma unroll
    for (int i = 0; i < kStripe; ++i) {
        const int b = base + i * kTileThreads;
        if (b < nb) atomicAdd(&bins[w][coarse_bin(order_key(row[b]))], 1);
    }
    __syncthreads();
    int sum = 0;
#pragma unroll
    for (int i = 0; i < kTileThreads / 32; ++i) sum += bins[i][t];
    counts[t] = sum;
}

__global__ void count_bins(const float* scores, const int32_t* steps, int64_t stride, Selection* tmp) {
    const int q = blockIdx.y;
    const int* st = steps + q * kStepCount;
    const int nb = (st[kStepNKv] + R - 1) / R;
    if (st[kStepNKv] <= st[kStepWidth] || (int) blockIdx.x * kTile >= nb) return;
    count_stripe(scores + q * stride, nb, tmp[q].counts[blockIdx.x]);
}

__device__ __forceinline__ void stripe_offsets(Selection& tmp, int nt, int n) {
    __shared__ int bins[256], cut, above, offsets[kTiles];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int total = 0;
    for (int i = 0; i < nt; ++i) total += tmp.counts[i][t];
    bins[t] = total;
    __syncthreads();
    if (w == 0) choose_topk_digit(bins, n, 0, cut, above);
    __syncthreads();
    for (int i = w; i < nt; i += kTileThreads / 32) {
        int count = 0;
        for (int j = cut + lane; j < 256; j += 32) count += tmp.counts[i][j];
        count = __reduce_add_sync(0xffffffffu, count);
        if (lane == 0) offsets[i] = count;
    }
    __syncthreads();
    if (t == 0) {
        int sum = 0;
        for (int i = 0; i < nt; ++i) {
            tmp.start[i] = sum;
            sum += offsets[i];
        }
        tmp.cut = cut;
        tmp.start[nt] = sum;
    }
}

__global__ void select_bins(const int32_t* steps, Selection* tmp) {
    const int q = blockIdx.x;
    const int* st = steps + q * kStepCount;
    if (st[kStepNKv] <= st[kStepWidth]) return;
    const int nb = (st[kStepNKv] + R - 1) / R;
    // All but the last block have R cells. One extra block covers the tail even if it wins and holds one cell.
    stripe_offsets(tmp[q], (nb + kTile - 1) / kTile, min(nb, (st[kStepWidth] + R - 1) / R + 1));
}

__device__ __forceinline__ void filter_stripe(const float* row, int nb, Selection& tmp) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int tile = blockIdx.x, first = tmp.start[tile], cut = tmp.cut;
    if (tmp.start[tile + 1] == first) return;
    __shared__ int offsets[kTileThreads / 32];
    const int base = tile * kTile + w * 32 * kStripe + lane;
    uint32_t keys[kStripe], mask[kStripe];
    int count = 0;
#pragma unroll
    for (int i = 0; i < kStripe; ++i) {
        const int b = base + 32 * i;
        keys[i] = b < nb ? order_key(row[b]) : 0u;
        mask[i] = __ballot_sync(0xffffffffu, b < nb && coarse_bin(keys[i]) >= cut);
        count += __popc(mask[i]);
    }
    if (lane == 0) offsets[w] = count;
    __syncthreads();
    int pos = first;
#pragma unroll
    for (int i = 0; i < kTileThreads / 32; ++i)
        if (i < w) pos += offsets[i];
    const unsigned bit = 1u << lane;
#pragma unroll
    for (int i = 0; i < kStripe; ++i) {
        if (mask[i] & bit)
            tmp.entries[pos + __popc(mask[i] & (bit - 1u))] = make_uint2(keys[i], base + 32 * i);
        pos += __popc(mask[i]);
    }
}

__global__ void filter_bins(const float* scores, const int32_t* steps, int64_t stride, Selection* tmp) {
    const int q = blockIdx.y;
    const int* st = steps + q * kStepCount;
    const int nb = (st[kStepNKv] + R - 1) / R;
    if (st[kStepNKv] <= st[kStepWidth] || (int) blockIdx.x * kTile >= nb) return;
    if (tmp[q].start[(nb + kTile - 1) / kTile] <= kCandidates)
        filter_stripe(scores + q * stride, nb, tmp[q]);
}

template <int PER, bool Filter>
__device__ __forceinline__ void radix_selection(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                                               int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids,
                                               int (*hist)[256], const uint2* entries, int size) {
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = Filter ? size : n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // <= PER (the caller checks)
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[PER];
    int block[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = (int) b0 + j;
        if constexpr (Filter) {
            const uint2 e = i < b1 ? entries[i] : make_uint2(0u, 0u);
            key[j] = e.x;
            block[j] = (int) e.y;
        } else {
            key[j] = i < b1 ? order_key(sc[i]) : 0u;
            block[j] = i;
        }
    }
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (b0 + j >= b1) break;
            const int b = block[j];
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int s = 0;
#pragma unroll
            for (int w2 = 0; w2 < TK_T / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit(hist[0], width, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (b0 + j >= b1) break;
        const int b = block[j];
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    int64_t wpos = block_excl_scan(sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (b0 + j >= b1) break;
        const int b = block[j];
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (key[j] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

template <int PER>
__global__ void __launch_bounds__(TK_T) block_topk_reg_kernel(const float* scores, const int32_t* steps,
                                                               int64_t stride, int64_t cap, int32_t* ids) {
    __shared__ int hist[TK_T / 32][256];
    radix_selection<PER, false>(scores, steps, stride, cap, ids, hist, nullptr, 0);
}

// ---- a query with more blocks than the register kernel holds (contexts past 4 * 1024 * TK_PER cells): the register
// kernel's threads, per-warp histograms and warp scans, with each key read from memory again on every pass.  A
// histogram has no order, so on the four radix passes thread t reads blocks t, t + 1024, ...: a warp reads 32
// neighbours at a time.  The cells are emitted ascending in the order (warp, row, lane): warp w holds the `per` rows
// of 32 consecutive blocks from block w * 32 * per.  block_topk_kernel's selection rule (radix threshold, ties to the
// lowest index): identical ids.
__global__ void __launch_bounds__(TK_T) block_topk_wide_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids, const Selection* tmp) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_gt[TK_T / 32], s_eq[TK_T / 32];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    if (tmp) {
        const int nb = ((int) n_kv + R - 1) / R;
        const int size = tmp[qi].start[(nb + kTile - 1) / kTile];
        if (size <= kCandidates) {
            radix_selection<2, true>(scores, steps, max_blocks, cap, ids, hist, tmp[qi].entries, size);
            return;
        }
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // rows of 32 blocks per warp
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = t; b < nb; b += TK_T) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int sum = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit(hist[0], width, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);      // cells equal to thr that fit, lowest index first
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {                                     // per warp: the selected cells and the tied cells before it
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < TK_T / 32; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;   // a row without a selected block
        int pe = my_eq;                               // tied cells up to and with this lane
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}

// Most queries a decode window scores in one call with the queries in registers.
constexpr int MQ = 8;

// Permute heads and queries on load so each butterfly step needs only the registers kept by
// its partner. Heads occupy the top two lane bits, queries the next log2(NQ) bits. A shuffle at
// distance 16 or 8 flips a head bit and the remaining distances reduce queries, then dimensions.
// For every head the additions have the same pairing as the plain warp dot.
template <int NQ>
__device__ __forceinline__ float scores_of(float4 key, const float4 (&q)[NQ][IDX_HEADS], int lane) {
    static_assert(IDX_HEADS == 4 && (NQ == 2 || NQ == 4 || NQ == 8));
    float sum[NQ];
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        float d[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float4 v = q[i][h];
            d[h] = key.x * v.x + key.y * v.y + key.z * v.z + key.w * v.w;
        }
        const float a = d[0] + __shfl_xor_sync(0xffffffffu, d[2], 16);
        const float b = d[1] + __shfl_xor_sync(0xffffffffu, d[3], 16);
        sum[i] = a + __shfl_xor_sync(0xffffffffu, b, 8);
    }
#pragma unroll
    for (int n = NQ / 2; n > 0; n >>= 1)
#pragma unroll
        for (int i = 0; i < n; ++i)
            sum[i] += __shfl_xor_sync(0xffffffffu, sum[i + n], n * (8 / NQ));
    float f = sum[0];
#pragma unroll
    for (int o = 4 / NQ; o > 0; o >>= 1) f += __shfl_xor_sync(0xffffffffu, f, o);
    const float r = f > 0.0f ? f : 0.0f;
    const float g1 = __shfl_sync(0xffffffffu, r, (lane & 7) + 8), g2 = __shfl_sync(0xffffffffu, r, (lane & 7) + 16),
                g3 = __shfl_sync(0xffffffffu, r, (lane & 7) + 24);
    return ((r + g1) + g2) + g3;
}

// Block scores with the queries in registers (a lane holds its four dims of every head and query), so a CTA stages
// nothing and needs no barrier, and the next block's key row is loaded before the current one is scored. Per (block,
// query) the sums are block_scores_kernel's bit for bit. NQ holds the whole window. A shorter window
// duplicates its last query for the butterfly and writes only the real queries.
template <int NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_rg_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                           const float* __restrict__ dead,
                                                                           const float* __restrict__ q_idx,
                                                                           const int32_t* __restrict__ steps, int nq,
                                                                           int64_t max_blocks, float* __restrict__ out,
                                                                           int skip_identity) {
    pdl_launch_dependents();
    pdl_wait();
    if (skip_identity) {
        bool all = true;
        for (int q = 0; q < nq; ++q) all = all && steps[q * kStepCount + kStepNKv] <= steps[q * kStepCount + kStepWidth];
        if (all) return;
    }
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) {
        const int64_t nb = steps[q * kStepCount + kStepNBid];
        top = nb > top ? nb : top;
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    const int64_t lim = top < max_blocks ? top : max_blocks;
    if (b >= lim && b != 0) return;
    constexpr int group = 8 / NQ;
    const int qi = (lane & 7) / group;
    const bool emit = lane < 8 && lane % group == 0 && qi < nq;
    const int32_t* st = steps + min(qi, nq - 1) * kStepCount;
    const int nb = st[kStepNBid];
    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        const int qc = min(i ^ qi, nq - 1);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const int row = qc * IDX_HEADS + (h ^ (lane >> 3));
            qr[i][h] = *reinterpret_cast<const float4*>(q_idx + row * IDX_DIM + lane * 4);
        }
    }
    float* dst = out + min(qi, nq - 1) * max_blocks;
    // Every query uses the same dead key at its tail. Score it once, leaving the streamed rows uniform.
    if (b == 0) {
        const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
        float score = scores_of(kd, qr, lane);
        if (emit && nb >= 0 && nb < max_blocks) {
            if (st[kStepNKv] % R != 0) score += 1e9f;
            dst[nb] = score;
        }
    }
    if (b >= lim) return;
    float4 kp = *reinterpret_cast<const float4*>(pooled + b * ps + lane * 4);
    for (; b < lim; b += wstride) {
        const float4 cur = kp;
        if (b + wstride < lim) kp = *reinterpret_cast<const float4*>(pooled + (b + wstride) * ps + lane * 4);
        const float score = scores_of(cur, qr, lane);
        if (emit && b < nb) dst[b] = score;
    }
}

// ---- prompt rows' block scores on the BF16 tensor cores, adapted from NInfer (Apache-2.0, see THIRD_PARTY_LICENSES),
// src/ops/softmax_attention/qsa/indexer/score.cuh (indexer_score_tile). A CTA holds a tile of 32 queries' indexer heads
// as A fragments (rows (query, head), BF16) and streams the packed keys through two shared tiles of 64 blocks.
// ReLU per head, the heads summed with the original pairing. Blocks below each
// query's n_bid only; the tail block is block_scores_tail_kernel's.
constexpr int BF_QT = kScoreQueries;         // queries per CTA (8 warps x 4 queries x 4 heads)
constexpr int BF_NB = 64;                    // blocks per key stage
constexpr int BF_KS = IDX_DIM + 8;           // key row stride in BF16 values (conflict-free fragment reads)
constexpr int BF_SMEM = 2 * BF_NB * BF_KS * (int) sizeof(uint16_t);
static_assert(BF_SMEM <= 48 * 1024, "the key stages fit the default shared memory");

__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(256) pack_keys(const float* pooled, int64_t ps, int64_t rows, uint16_t* out) {
    const int64_t r = blockIdx.x * 8 + threadIdx.x / 32;
    if (r >= rows) return;
    const int j = (threadIdx.x & 31) * 4;
    const float4 x = *reinterpret_cast<const float4*>(pooled + r * ps + j);
    *reinterpret_cast<uint2*>(out + r * IDX_DIM + j) = make_uint2(bf2(x.x, x.y), bf2(x.z, x.w));
}

__global__ void __launch_bounds__(256, 2) block_scores_bf16_kernel(const uint16_t* __restrict__ pooled,
                                                                   const float* __restrict__ q_idx,
                                                                   const int32_t* __restrict__ steps, int64_t nq,
                                                                   int64_t max_blocks, int64_t reach,
                                                                   float* __restrict__ out) {
    extern __shared__ __align__(16) uint16_t ksm[];
    __shared__ int s_hi;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * BF_QT;
    // the key range: blocks below the tile's largest n_bid (each query writes below its own)
    if (t == 0) s_hi = 0;
    __syncthreads();
    if (t < BF_QT && q0 + t < nq) atomicMax(&s_hi, steps[(q0 + t) * kStepCount + kStepNBid]);
    __syncthreads();
    const int64_t hi = s_hi < reach ? s_hi : reach;
    const int64_t first = (int64_t) blockIdx.x * BF_NB, stride = (int64_t) gridDim.x * BF_NB;
    if (first >= hi) return;
    // A fragments: rows r = warp * 16 + gid (+ 8): query q0 + r / 4, indexer head r % 4
    uint32_t qa[IDX_DIM / 16][4];
    int nbid[2];
    int64_t qrow[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * 16 + gid + half * 8;
        qrow[half] = q0 + r / 4;
        nbid[half] = qrow[half] < nq ? steps[qrow[half] * kStepCount + kStepNBid] : 0;
        const float* qp = q_idx + (qrow[half] < nq ? qrow[half] : 0) * IDX_HEADS * IDX_DIM + (r % 4) * IDX_DIM;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k)
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.f, 0.f);
                if (qrow[half] < nq) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                qa[k][half + 2 * col] = bf2(v.x, v.y);
            }
    }
    auto stage = [&](int64_t b0, int buf) {
#pragma unroll
        for (int i = 0; i < BF_NB * IDX_DIM / 8 / 256; ++i) {
            const int e = i * 256 + t, row = e / (IDX_DIM / 8), col = (e % (IDX_DIM / 8)) * 8;
            const bool valid = b0 + row < hi;
            const uint16_t* src = pooled + (valid ? b0 + row : 0) * IDX_DIM + col;
            const unsigned dst = (unsigned) __cvta_generic_to_shared(ksm + (buf * BF_NB + row) * BF_KS + col);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" : : "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" : : : "memory");
    };
    stage(first, 0);
    int buf = 0;
    for (int64_t b0 = first; b0 < hi; b0 += stride) {
        // All warps have finished reading the preceding stage before its buffer is reused.
        asm volatile("cp.async.wait_group 0;" : : : "memory");
        __syncthreads();
        if (b0 + stride < hi) stage(b0 + stride, 1 - buf);
        const uint16_t* keys = ksm + buf * BF_NB * BF_KS;
        float acc[BF_NB / 8][4];
#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
            for (int n = 0; n < BF_NB / 8; n += 2) {
                const uint16_t* kr = keys + (n * 8 + (lane & 7) + (lane / 16) * 8) * BF_KS + k * 16 + (lane & 8);
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(kr);
                uint32_t x, y, z, w;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(addr));
                mma_bf16(acc[n], qa[k], x, y);
                mma_bf16(acc[n + 1], qa[k], z, w);
            }
        }
        // A head quartet reduces four key tiles, one per head lane after the last shuffle.
        const int g = gid & 3;
#pragma unroll
        for (int n = 0; n < BF_NB / 8; n += 4) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) v[l] = fmaxf(acc[n + l][j], 0.f);
                const float a = (g & 1 ? v[1] : v[0]) + __shfl_xor_sync(0xffffffffu, g & 1 ? v[0] : v[1], 4);
                const float b = (g & 1 ? v[3] : v[2]) + __shfl_xor_sync(0xffffffffu, g & 1 ? v[2] : v[3], 4);
                const float val = (g & 2 ? b : a) + __shfl_xor_sync(0xffffffffu, g & 2 ? a : b, 8);
                const int half = j / 2;
                const int64_t col = b0 + (n + g) * 8 + lid * 2 + (j & 1);
                if (col < nbid[half] && col < max_blocks)
                    out[qrow[half] * max_blocks + col] = val;
            }
        }
        buf = 1 - buf;
    }
}

// the tail block n_bid of each query: block_scores_kernel's arithmetic for that block, one warp a query
__global__ void __launch_bounds__(32) block_scores_tail_kernel(const float* __restrict__ dead,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

void fail(const char* what, cudaError_t e) {
    granite::log::error("granite", "%s: %s", what, cudaGetErrorString(e));
    std::exit(1);
}

}  // namespace

void qsa_block_scores(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx,
                      const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                      void* stream, int64_t active_blocks, bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 ||
        pooled_stride < IDX_DIM) {
        granite::log::error("granite", "qsa_block_scores: unsupported indexer geometry or pooled row stride");
        std::exit(1);
    }
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid
    if (nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not)
        static std::atomic<int> grid_of[64];   // two CTAs per SM, one for the wider register tile
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); dev = 0; }
        int gx = grid_of[dev].load(std::memory_order_acquire);
        if (gx == 0) {
            int sms = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            gx = 2 * (sms > 0 ? sms : 64);
            grid_of[dev].store(gx, std::memory_order_release);
        }
        const dim3 g((unsigned) (nq > 4 ? gx / 2 : gx));
        if (nq <= 2)
            launch_pdl(block_scores_rg_kernel<2>, g, dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, pooled,
                       pooled_stride, dead, q_idx, steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        else if (nq <= 4)
            launch_pdl(block_scores_rg_kernel<4>, g, dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, pooled,
                       pooled_stride, dead, q_idx, steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        else
            launch_pdl(block_scores_rg_kernel<8>, g, dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, pooled,
                       pooled_stride, dead, q_idx, steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) fail("qsa_block_scores rg", e);
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, pooled_stride, dead, q_idx,
                                                                              steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fail("qsa_block_scores", e);
}

void qsa_pack_keys_bf16(const float* pooled, int64_t pooled_stride, int64_t rows, uint16_t* packed, void* stream) {
    if (rows <= 0) return;
    if (pooled_stride < IDX_DIM || pooled_stride % 4 != 0) {
        granite::log::error("granite", "qsa_pack_keys_bf16: unsupported pooled row stride");
        std::exit(1);
    }
    pack_keys<<<(unsigned) ((rows + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, pooled_stride, rows, packed);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fail("qsa_pack_keys_bf16", e);
}

void qsa_block_scores_bf16(const uint16_t* packed, const float* dead, const float* q_idx,
                           const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                           void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * BF_QT) {
        granite::log::error("granite", "qsa_block_scores_bf16: unsupported indexer geometry");
        std::exit(1);
    }
    static std::atomic<int> sms_of[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); dev = 0; }
    int sms = sms_of[dev].load(std::memory_order_acquire);
    if (sms == 0) {
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 82;
        sms_of[dev].store(sms, std::memory_order_release);
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    // stripes of key stages per query tile: about four CTAs an SM over the call, and at least eight stages a CTA so
    // its queries' fragments are amortized
    const int64_t tiles = (nq + BF_QT - 1) / BF_QT, stages = (reach + BF_NB - 1) / BF_NB;
    int64_t stripes = (4 * (int64_t) sms + tiles - 1) / tiles;
    if (stripes > stages / 8) stripes = stages / 8;
    if (stripes < 1) stripes = 1;
    const cudaStream_t st = (cudaStream_t) stream;
    block_scores_bf16_kernel<<<dim3((unsigned) stripes, (unsigned) tiles), 256, BF_SMEM, st>>>(
        packed, q_idx, steps, nq, max_blocks, reach, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fail("qsa_block_scores_bf16", e);
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        granite::log::error("granite", "qsa_block_topk: unsupported geometry or cap");
        std::exit(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fail("qsa_block_topk", e);
}

uint64_t qsa_topk_scratch_bytes(int64_t nq) {
    return (uint64_t) (nq < kBatch ? nq : kBatch) * sizeof(Selection);
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, void* scratch) {
    if (nq <= 0) return;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t fit = (int64_t) TK_T * TK_PER;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        granite::log::error("granite", "qsa_block_topk: unsupported geometry or cap");
        std::exit(1);
    }
    const auto st = (cudaStream_t) stream;
    if (reach <= kTile) {
        block_topk_reg_kernel<4><<<(unsigned) nq, TK_T, 0, st>>>(scores, steps, max_blocks, cap, ids);
    } else if (scratch && reach <= kTiles * kTile) {
        auto* tmp = static_cast<Selection*>(scratch);
        const unsigned nx = (unsigned) ((reach + kTile - 1) / kTile);
        for (int64_t q = 0; q < nq; q += kBatch) {
            const unsigned n = (unsigned) (nq - q < kBatch ? nq - q : kBatch);
            const int32_t* qs = steps + q * kStepCount;
            const float* sc = scores + q * max_blocks;
            count_bins<<<dim3(nx, n), kTileThreads, 0, st>>>(sc, qs, max_blocks, tmp);
            select_bins<<<n, kTileThreads, 0, st>>>(qs, tmp);
            filter_bins<<<dim3(nx, n), kTileThreads, 0, st>>>(sc, qs, max_blocks, tmp);
            block_topk_wide_kernel<<<n, TK_T, 0, st>>>(sc, qs, max_blocks, cap, ids + q * cap, tmp);
        }
    } else if (reach > fit) {
        block_topk_wide_kernel<<<(unsigned) nq, TK_T, 0, st>>>(scores, steps, max_blocks, cap, ids, nullptr);
    } else {
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, st>>>(scores, steps, max_blocks, cap, ids);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fail("qsa_block_topk", e);
}

}  // namespace granite::models::qwen4exp::kernels
