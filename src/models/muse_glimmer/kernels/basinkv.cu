// src/models/muse_glimmer/kernels/basinkv.cu - BasinKV for the global layers (granite/models/muse_glimmer/basinkv.hpp):
// the tiles' index, the choice of a window's tiles and their way to the card. The attention over them is attn.cu's.
#include "granite/models/muse_glimmer/basinkv.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace granite::models::muse_glimmer {
namespace {

namespace bk = granite::kernels;

constexpr int kThreads = 256;
constexpr int kWords = kBasinSlots / 32;
constexpr int kFillBlocks = 256;
constexpr int kQueries = kRows * 16;
constexpr float kScoreLog2 = 0.08838834764831845f * 1.4426950408889634f;   // 128^-1/2 log2(e)

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " + cudaGetErrorString(e));
}
__device__ __forceinline__ float h2f(unsigned bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }

__global__ void __launch_bounds__(kThreads) reset_kernel(BasinKV b) {
    const int layer = blockIdx.y;
    for (int t = blockIdx.x * kThreads + threadIdx.x; t < b.tiles; t += gridDim.x * kThreads)
        b.clock.map[(size_t) layer * b.tiles + t] = t < b.hot ? (int) b.first_hot(layer) + t : -1;
}

// Block a layer: its slots' tiles from `tile` on are dropped.
__global__ void __launch_bounds__(kThreads) retire_kernel(BasinKV b, int tile) {
    const int layer = blockIdx.x, base = layer * b.tiles;
    for (int s = threadIdx.x; s < kBasinSlots; s += kThreads) {
        const int page = b.clock.owner[layer * kBasinSlots + s] - 1;
        if (page >= base + tile) bk::clock_drop(b.clock, page);
    }
}

// Block a tile, a thread a value: the least and the largest of the tile's keys.
__global__ void __launch_bounds__(kHeadDim) index_kernel(const uint8_t* __restrict__ cells, uint16_t* __restrict__ index, int first,
                                                          int64_t end) {
    const int d = threadIdx.x, tile = first + blockIdx.x;
    const int64_t p0 = (int64_t) tile * kBasinTile;
    const int n = (int) min((int64_t) kBasinTile, end - p0);
    float lo = INFINITY, hi = -INFINITY;
    for (int i = 0; i < n; ++i) {
        const uint8_t* cell = cells + (size_t) (p0 + i) * kKvCell;
        const uint32_t word = reinterpret_cast<const uint32_t*>(cell + kKvCodes)[d >> 5];
        const int code = (cell[d >> 1] >> (4 * (d & 1))) & 15;
        const float v = ((float) code + h2f(word >> 16)) * h2f(word & 0xffffu);
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    uint16_t* o = index + (size_t) tile * 2 * kHeadDim;
    o[d] = __half_as_ushort(__float2half_rn(0.5f * (lo + hi)));
    o[kHeadDim + d] = __half_as_ushort(__float2half_rn(0.5f * (hi - lo)));
}

// Block (tiles 32 x, queries 16 y): the tiles' scores, q . c + reach |q| . r in the attention's base-2 units, on the
// tensor cores: a warp four of the tiles' eights, the 16 queries a product's rows and [c | r] its 256 inner values.
constexpr int kScoreTiles = 64;
__global__ void __launch_bounds__(kThreads) score_kernel(const float* __restrict__ q, const uint16_t* __restrict__ index, int tiles,
                                                          int queries, float reach, float* __restrict__ scores) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int t0 = blockIdx.x * kScoreTiles + 8 * warp, q0 = blockIdx.y * 16;
    if (t0 >= tiles) return;
    // lane 4 g + c: tile t0 + g's values 2 c, 2 c + 1 of a step's first eight, then of its last eight
    const bool on = t0 + g < tiles;
    const uint16_t* col = index + (size_t) (on ? t0 + g : t0) * 2 * kHeadDim;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const auto two = [&](int row, int d, bool half) {
        if (row >= queries) return 0u;
        const float2 v = *reinterpret_cast<const float2*>(q + (size_t) row * kHeadDim + d);
        const float x = v.x * kScoreLog2, y = v.y * kScoreLog2;
        const __half2 h = half ? __floats2half2_rn(fabsf(x) * reach, fabsf(y) * reach) : __floats2half2_rn(x, y);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
#pragma unroll 4
    for (int s = 0; s < 2 * kHeadDim / 16; ++s) {
        const bool half = s >= kHeadDim / 16;
        const int d = 16 * (half ? s - kHeadDim / 16 : s) + 2 * c;
        const uint32_t a0 = two(q0 + g, d, half), a1 = two(q0 + g + 8, d, half), a2 = two(q0 + g, d + 8, half),
                       a3 = two(q0 + g + 8, d + 8, half);
        const uint32_t b0 = on ? *reinterpret_cast<const uint32_t*>(col + 16 * s + 2 * c) : 0u;
        const uint32_t b1 = on ? *reinterpret_cast<const uint32_t*>(col + 16 * s + 8 + 2 * c) : 0u;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    // rows g and g + 8, columns 2 c and 2 c + 1
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int row = q0 + g + 8 * (e >> 1), t = t0 + 2 * c + (e & 1);
        if (row < queries && t < tiles) scores[(size_t) row * tiles + t] = acc[e];
    }
}

// Block a query: log2 of the sum over the tiles of 2^score, what a tile's score is weighed against.
__global__ void __launch_bounds__(kThreads) total_kernel(const float* __restrict__ scores, int tiles, float* __restrict__ total) {
    __shared__ float part[kThreads / 32];
    const float* s = scores + (size_t) blockIdx.x * tiles;
    const int warp = threadIdx.x >> 5;
    const auto over = [&](auto op, float v) {
#pragma unroll
        for (int o = 16; o; o >>= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, o));
        if ((threadIdx.x & 31) == 0) part[warp] = v;
        __syncthreads();
        v = part[0];
#pragma unroll
        for (int w = 1; w < kThreads / 32; ++w) v = op(v, part[w]);
        __syncthreads();
        return v;
    };
    float m = -INFINITY;
    for (int t = threadIdx.x; t < tiles; t += kThreads) m = fmaxf(m, s[t]);
    m = over([](float a, float b) { return fmaxf(a, b); }, m);
    float l = 0.0f;
    for (int t = threadIdx.x; t < tiles; t += kThreads) l += exp2f(s[t] - m);
    l = over([](float a, float b) { return a + b; }, l);
    if (threadIdx.x == 0) total[blockIdx.x] = m + log2f(l);
}

// A tile's weight: the largest share any query gives it.
__global__ void __launch_bounds__(kThreads) weight_kernel(const float* __restrict__ scores, const float* __restrict__ total,
                                                           int tiles, int queries, float* __restrict__ weight) {
    const int t = blockIdx.x * kThreads + threadIdx.x;
    if (t >= tiles) return;
    float w = -INFINITY;
    for (int i = 0; i < queries; ++i) w = fmaxf(w, scores[(size_t) i * tiles + t] - total[i]);
    weight[t] = w;
}

// One block: of the tiles [hot, sure) the `take` that weigh most (the lower tile on a tie), with every tile of
// [0, hot) and [sure, last), in order into the list; those past the resident ones are wanted on the card. A thread holds
// 32 tiles.
constexpr int kListThreads = 1024;
__global__ void __launch_bounds__(kListThreads) list_kernel(BasinKV b, int layer, const float* __restrict__ weight, int sure,
                                                             int last, int take) {
    __shared__ uint32_t hist[256];
    __shared__ unsigned sums[kListThreads / 32];
    __shared__ uint32_t s_pre, s_want;
    const int tid = threadIdx.x, t0 = 32 * tid;
    const auto open = [&](int t) { return t >= b.hot && t < sure; };
    const auto key = [&](int t) {
        const uint32_t u = __float_as_uint(weight[t]);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };
    uint32_t keep = 0;
    for (int j = 0; j < 32; ++j)
        if (t0 + j < last && !open(t0 + j)) keep |= 1u << j;
    if (take >= sure - b.hot) {
        for (int j = 0; j < 32; ++j)
            if (open(t0 + j)) keep |= 1u << j;
    } else if (take > 0) {
        uint32_t pre = 0, mask = 0, want = take;
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            for (int j = 0; j < 32; ++j)
                if (open(t0 + j)) {
                    const uint32_t k = key(t0 + j);
                    if ((k & mask) == pre) atomicAdd(&hist[(k >> shift) & 255u], 1u);
                }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0;
                int d = 255;
                for (; d > 0 && acc + hist[d] < want; --d) acc += hist[d];
                s_pre = pre | (uint32_t) d << shift;
                s_want = want - acc;
            }
            __syncthreads();
            pre = s_pre;
            want = s_want;
            mask |= 255u << shift;
            __syncthreads();
        }
        // pre: the least key taken; want: how many tiles that have it are, the lowest first
        uint32_t ties = 0;
        for (int j = 0; j < 32; ++j)
            if (open(t0 + j)) {
                const uint32_t k = key(t0 + j);
                keep |= (uint32_t) (k > pre) << j;
                ties |= (uint32_t) (k == pre) << j;
            }
        unsigned before = bk::clock_before<kListThreads>(__popc(ties), sums);
        while (ties && before < want) {
            keep |= ties & (0u - ties);
            ties &= ties - 1;
            ++before;
        }
        __syncthreads();
    }
    unsigned at = bk::clock_before<kListThreads>(__popc(keep), sums);
    for (; keep; keep &= keep - 1) {
        const int t = t0 + __ffs(keep) - 1;
        b.list[at++] = t;
        if (t >= b.hot) bk::clock_want(b.clock, layer * b.tiles + t, layer, layer * kBasinSlots);
    }
}

__global__ void __launch_bounds__(kWords) assign_kernel(bk::BasinClock c, int layer) { bk::clock_assign<kWords>(c, layer); }

__global__ void __launch_bounds__(kThreads) fill_kernel(BasinKV b, int layer) {
    constexpr int kTileWords = (int) (kBasinTileBytes / 16);
    const int32_t* queue = b.clock.queue + layer * kBasinSlots;
    const int n = b.clock.state[bk::kBasinState * layer + 1] * kTileWords, base = layer * b.tiles;
    const uint4* host = reinterpret_cast<const uint4*>(b.host_layer(layer));
    uint4* pool = reinterpret_cast<uint4*>(b.pool);
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < n; i += kFillBlocks * kThreads) {
        const int page = queue[i / kTileWords], w = i % kTileWords;
        pool[(size_t) b.clock.map[page] * kTileWords + w] = host[(size_t) (page - base) * kTileWords + w];
    }
}

// Thread i a 16-byte word of a position's cells, every layer's.
__global__ void __launch_bounds__(kThreads) keep_kernel(BasinKV b, int64_t pos0, TreePath path) {
    constexpr int kCellWords = kKvCell / 16;
    const int i = blockIdx.x * kThreads + threadIdx.x, layer = i / kCellWords, w = i % kCellWords;
    if (layer >= b.layers) return;
    uint4* host = reinterpret_cast<uint4*>(b.host_layer(layer)) + w;
    uint4* near = reinterpret_cast<uint4*>(b.pool + b.first_hot(layer) * kBasinTileBytes) + w;
    for (int k = 1; k < path.len; ++k) {
        if (path.row[k] == k) continue;
        const uint4 v = host[(size_t) (pos0 + path.row[k]) * kCellWords];
        host[(size_t) (pos0 + k) * kCellWords] = v;
        if (pos0 + k < b.hot_cells()) near[(size_t) (pos0 + k) * kCellWords] = v;
    }
}

void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("muse_glimmer ") + what + ": invalid arguments");
}

}  // namespace

void basin_reset(const BasinKV& b, void* stream) {
    const auto st = (cudaStream_t) stream;
    const size_t slots = (size_t) b.layers * kBasinSlots;
    cudaMemsetAsync(b.clock.owner, 0, slots * 4, st);
    cudaMemsetAsync(b.clock.used, 0, slots / 8, st);
    cudaMemsetAsync(b.clock.protect, 0, slots / 8, st);
    cudaMemsetAsync(b.clock.state, 0, (size_t) b.layers * bk::kBasinState * 4, st);
    reset_kernel<<<dim3((unsigned) (b.tiles + kThreads - 1) / kThreads, (unsigned) b.layers), kThreads, 0, st>>>(b);
    check("basin_reset");
}

void basin_retire(const BasinKV& b, int tile, void* stream) {
    retire_kernel<<<(unsigned) b.layers, kThreads, 0, (cudaStream_t) stream>>>(b, tile);
    check("basin_retire");
}

void basin_index(const BasinKV& b, int layer, int first, int last, int64_t end, void* stream) {
    if (last <= first) return;
    need(first >= 0 && last <= b.tiles && end > (int64_t) (last - 1) * kBasinTile, "basin_index");
    index_kernel<<<(unsigned) (last - first), kHeadDim, 0, (cudaStream_t) stream>>>(
        b.host_layer(layer), b.index + (size_t) layer * b.tiles * 2 * kHeadDim, first, end);
    check("basin_index");
}

int basin_select(const BasinKV& b, int layer, const float* q, int n_head, int64_t pos0, int64_t T, void* stream) {
    need(layer >= 0 && layer < b.layers && n_head > 0 && n_head <= 16 && T > 0 && T <= kRows && pos0 + T <= b.ctx &&
             b.tiles <= 32 * kListThreads,
         "basin_select");
    const auto st = (cudaStream_t) stream;
    const int last = (int) ((pos0 + T - 1) / kBasinTile) + 1;
    const int sure = std::clamp((int) (pos0 / kBasinTile) - kBasinRecent, b.hot, last);
    const int take = last - b.hot <= kBasinSlots ? sure - b.hot : std::min(sure - b.hot, kBasinPick - (last - sure)), queries = (int) T * n_head;
    float* total = b.scores + (size_t) kQueries * b.tiles;
    float* weight = total + kQueries;
    if (take < sure - b.hot) {
        score_kernel<<<dim3((unsigned) (sure + kScoreTiles - 1) / kScoreTiles, (unsigned) (queries + 15) / 16), kThreads, 0, st>>>(
            q, b.index + (size_t) layer * b.tiles * 2 * kHeadDim, sure, queries, kBasinReach, b.scores);
        total_kernel<<<(unsigned) queries, kThreads, 0, st>>>(b.scores, sure, total);
        weight_kernel<<<(unsigned) (sure + kThreads - 1) / kThreads, kThreads, 0, st>>>(b.scores, total, sure, queries, weight);
    }
    list_kernel<<<1, kListThreads, 0, st>>>(b, layer, weight, sure, last, take);
    assign_kernel<<<1, kWords, 0, st>>>(b.clock, layer);
    fill_kernel<<<kFillBlocks, kThreads, 0, st>>>(b, layer);
    check("basin_select");
    return b.hot + take + last - sure;
}

void basin_keep(const BasinKV& b, int64_t pos0, const TreePath& path, void* stream) {
    if (path.len < 2) return;
    keep_kernel<<<(unsigned) (b.layers * (kKvCell / 16) + kThreads - 1) / kThreads, kThreads, 0, (cudaStream_t) stream>>>(b, pos0, path);
    check("basin_keep");
}

}  // namespace granite::models::muse_glimmer
