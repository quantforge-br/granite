// src/models/hy_v4_flash/kernels/prompt_window.cu - a prompt's latents, and the attention of a sliding layer's heads over its rows
// (granite/models/hy_v4_flash/kernels.hpp).
//
// A block has one head and kSpan rows, which are together in every run that has them: they start at a multiple of kSpan. So do the
// cells they read at multiples of kCells, and a row's bits do not depend on the run it came in.
#include "prompt_heads.cuh"
#include "rope.cuh"

namespace granite::models::hy_v4_flash {
namespace {

static_assert(kSpan == kQueries && kWindow % kSpan == 0 && kRing >= kChunk / 2 && kRing >= kWindow + kSpan);
constexpr int kSpanUnits = kSpan / 8;

/// The smallest FP16 value that is not below x >= 0.
__device__ __forceinline__ uint32_t half_above(float x) {
    const uint32_t h = bk::half_bits(x);
    return h + (bk::half_value(h) < x);
}

// A warp a row.
__global__ void __launch_bounds__(256) latents_kernel(const float* __restrict__ norm, bool sparse, const float* __restrict__ kv, const Place* at, const RopePos* __restrict__ places, int T,
                                                       const LatentRows to) {
    constexpr int kUnits = kLatent / 32;
    const int lane = threadIdx.x & 31, pos = at->pos, base = sparse ? 0 : run_base(pos);
#pragma unroll 1
    for (int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); t < T; t += gridDim.x * (blockDim.x / 32)) {
        const float* const from = kv + (size_t) t * kKeyRow;
        const size_t row = pos + t - base;
        float v[kUnits], s = 0.0f;
#pragma unroll
        for (int u = 0; u < kUnits; ++u) v[u] = from[32 * u + lane], s = __fmaf_rn(v[u], v[u], s);
        const float inv = rsqrtf(__fmaf_rn(warp_sum(s), 1.0f / kLatent, kNormEps));
#pragma unroll
        for (int group = 0; group < kKeyGroups; ++group) {
            const float a = v[2 * group] * inv * __ldg(norm + 64 * group + lane), b = v[2 * group + 1] * inv * __ldg(norm + 64 * group + 32 + lane);
            const uint32_t bits = half_above(__fmul_rn(warp_max(fmaxf(fabsf(a), fabsf(b))), 1.0f / 127.0f));
            const float d = bk::half_value(bits), over = d == 0.0f ? 0.0f : __fdiv_rn(1.0f, d);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                int q;
                asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q) : "f"(__fmul_rn(k ? b : a, over)));
                prompt_latent_at(to, row)[64 * group + 32 * k + lane] = (int8_t) q;
            }
            if (lane == 0) prompt_scale_at(to, row)[group] = (uint16_t) bits;
        }
        const Angle turn(sparse ? kTurnsSparse : kTurnsWindow, places[t], lane);
        const float a = from[kLatent + 2 * lane], b = from[kLatent + 2 * lane + 1];
        *reinterpret_cast<uint32_t*>(prompt_rope_at(to, row) + 2 * lane) = bf_bits(turn.first(a, b)) | bf_bits(turn.second(a, b)) << 16;
    }
}

// ---- the ring, a thread a word of a row ----

constexpr int kCodeWords = kLatent / 4, kRopeWords = kRope / 2, kRowWords = kCodeWords + kRopeWords + kKeyGroups;
/// Four codes' place, columns 4 w .. 4 w + 3 of row r of a tile; and two rope values', columns 2 w and 2 w + 1.
__device__ __forceinline__ int8_t* codes_at(WindowTile& tile, int r, int w) {
    const int col = 4 * w;
    return tile.keys[col / 32][4 * (r & 7) + col % 32 / 8] + col % 8 / 4 * 8 + (r >> 3) * 4;
}
__device__ __forceinline__ uint16_t* rope_at(WindowTile& tile, int r, int w) {
    const int col = 2 * w;
    return tile.rope[col / 16][4 * (r & 7) + col % 16 / 4] + col % 4 / 2 * 4 + (r >> 3) * 2;
}
__global__ void __launch_bounds__(256) out_of_ring_kernel(WindowTile* __restrict__ ring, const Place* at, const LatentRows to) {
    const int pos = at->pos, first = max(pos - kWindow, 0), n = (pos - first) * kRowWords;
#pragma unroll 1
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int p = first + i / kRowWords, w = i % kRowWords, r = p % kTileRows;
        const size_t row = p - run_base(pos);
        WindowTile& tile = ring[p % kRing / kTileRows];
        if (w < kCodeWords) *reinterpret_cast<uint32_t*>(to.latent + row * kLatent + 4 * w) = *reinterpret_cast<const uint32_t*>(codes_at(tile, r, w));
        else if (w < kCodeWords + kRopeWords) *reinterpret_cast<uint32_t*>(to.rope + row * kRope + 2 * (w - kCodeWords)) = *reinterpret_cast<const uint32_t*>(rope_at(tile, r, w - kCodeWords));
        else to.scale[row * kKeyGroups + w - kCodeWords - kRopeWords] = (uint16_t) bk::half_bits(tile.scale[w - kCodeWords - kRopeWords][r]);
    }
}
__global__ void __launch_bounds__(256) into_ring_kernel(const LatentRows from, const Place* at, int T, WindowTile* __restrict__ ring) {
    const int end = at->pos + T, first = max(at->pos, end - kRing), n = (end - first) * kRowWords;
#pragma unroll 1
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int p = first + i / kRowWords, w = i % kRowWords, r = p % kTileRows;
        const size_t row = p - run_base(at->pos);
        WindowTile& tile = ring[p % kRing / kTileRows];
        if (w < kCodeWords) {
            const uint32_t v = *reinterpret_cast<const uint32_t*>(from.latent + row * kLatent + 4 * w);
            *reinterpret_cast<uint32_t*>(codes_at(tile, r, w)) = v;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int col = 4 * w + k;
                tile.columns[col / 16][4 * (col & 7) + r / 4][(col >> 3 & 1) * 4 + r % 4] = (uint8_t) (v >> (8 * k) ^ 0x80u);
            }
        } else if (w < kCodeWords + kRopeWords) {
            *reinterpret_cast<uint32_t*>(rope_at(tile, r, w - kCodeWords)) = *reinterpret_cast<const uint32_t*>(from.rope + row * kRope + 2 * (w - kCodeWords));
        } else {
            tile.scale[w - kCodeWords - kRopeWords][r] = bk::half_value(from.scale[row * kKeyGroups + w - kCodeWords - kRopeWords]);
        }
    }
}

// ---- the heads ----

/// The cells of rows first .. first + kSpan - 1 of a run at `pos`, in positions.
struct WindowCells {
    int first, pos, end, oldest, chunks;
    __device__ __forceinline__ WindowCells(int first, int pos, int T) : first(first), pos(pos), end(pos + T) {
        oldest = max(max(first, pos) - kWindow + 1, 0) / kCells * kCells;
        chunks = (min(first + kSpan, end) - oldest + kCells - 1) / kCells;
    }
    __device__ __forceinline__ int at(int chunk, int cell) const { return oldest + chunk * kCells + cell; }
    __device__ __forceinline__ long place(const uint32_t*, int chunk, int cell) const {
        const int p = at(chunk, cell);
        return p >= max(pos - kWindow, 0) && p < end ? p - run_base(pos) : -1;
    }
    static constexpr bool kSkips = false;                      // all but a few at the ends see each other
    __device__ __forceinline__ void ahead(int, uint32_t*) const {}
    __device__ __forceinline__ void settle(int, uint32_t*) const {}
    __device__ __forceinline__ bool sees(const uint32_t*, int chunk, int cell, int query) const {
        const int p = at(chunk, cell), row = first + query;
        return row >= pos && row < end && p <= row && p > row - kWindow;
    }
};

__global__ void __launch_bounds__(kHeadThreads) window_kernel(const HeadWeights w, int heads, const HeadQueries q, const LatentRows rows, const uint16_t* __restrict__ sigmoids,
                                                                const Place* at, int T, const Act8 out) {
    extern __shared__ __align__(16) char shared[];
    HeadsMemory& S = *reinterpret_cast<HeadsMemory*>(shared);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, head = blockIdx.y;
    const int pos = at->pos, first = (pos / kSpan + blockIdx.x) * kSpan;
    if (first >= pos + T) return;
    bring_queries(S, q, [&](int e) { return first + e >= pos && first + e < pos + T ? (long) (first + e - pos) * heads + head : -1l; });
    const float sink = __ldg(w.sinks + head);
    latent_means(S, rows, WindowCells(first, pos, T), [&](int) { return sink; });
    // the values: a warp 32 of them, of half of the rows
    constexpr int kUnits = kLatent / 16, kHalves = kHeadWarps / kPromptWarps, kMine = kSpanUnits / kHalves;
    const int unit = warp / kHalves, from = warp % kHalves * kMine;
    float f[kMine][8];
    block_units(f, w.v_b + ((size_t) head * kPromptWarps + unit) * kUnits * kUnitBytes, kUnits, 8 * kMine,
                [&](int n, int at) { return *reinterpret_cast<const uint2*>(S.means[8 * (from + n) + g] + 16 * at + 4 * t); });
    const int cols = heads * kHeadDim, col = head * kHeadDim + 32 * unit;
#pragma unroll
    for (int n = 0; n < kMine; ++n) {
        const int rows = first + 8 * (from + n);               // of the eight's first
        const auto mine = [&](int e) { return first + e >= pos && first + e < pos + T; };
        if (max(rows, pos) >= min(rows + 8, pos + T)) continue;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 8 * (from + n) + 2 * t + i;
            const uint16_t* const open = sigmoids + (size_t) (mine(e) ? first + e - pos : 0) * cols + col + g;
#pragma unroll
            for (int r = 0; r < 4; ++r) f[n][2 * r + i] = mine(e) ? __fmul_rn(f[n][2 * r + i], bk::half_value(open[8 * r])) : 0.0f;
        }
        round_unit(f[n], from + n, out, cols, col, [&](int e) { return mine(e) ? (long) (first + e - pos) : -1l; });
    }
}

bool prompt_rows(int T) { return T >= 1 && T <= kChunk; }
constexpr int kRowBlocks = 82 * 4;

}  // namespace

void prompt_latents(const LatentWeights& w, bool sparse, const float* kv, const Place* at, const RopePos* places, int T, const LatentRows& to, void* stream) {
    require(prompt_rows(T), "prompt_latents: rows");
    latents_kernel<<<std::min((T + 7) / 8, kRowBlocks), 256, 0, (cudaStream_t) stream>>>(w.kv_norm, sparse, kv, at, places, T, to);
    check_launch("prompt_latents");
}
void prompt_latents(const LatentWeights& w, bool sparse, const float* kv, const Place* at, const RopePos* places, int T, const SparseCache& to, void* stream) {
    prompt_latents(w, sparse, kv, at, places, T, LatentRows{to.latent, to.scale, to.rope, to.basin}, stream);
}
void prompt_window_open(const WindowTile* ring, const Place* at, const LatentRows& to, void* stream) {
    out_of_ring_kernel<<<kRowBlocks, 256, 0, (cudaStream_t) stream>>>(const_cast<WindowTile*>(ring), at, to);
    check_launch("prompt_window_open");
}
void prompt_window_close(const LatentRows& from, const Place* at, int T, WindowTile* ring, void* stream) {
    require(prompt_rows(T), "prompt_window_close: rows");
    into_ring_kernel<<<kRowBlocks, 256, 0, (cudaStream_t) stream>>>(from, at, T, ring);
    check_launch("prompt_window_close");
}
void prompt_window(const HeadWeights& w, int heads, const HeadQueries& q, const LatentRows& rows, const uint16_t* sigmoids, const Place* at, int T, const Act8& out,
                   void* stream) {
    require(prompt_rows(T), "prompt_window: rows");
    allow_shared(window_kernel, sizeof(HeadsMemory), "prompt_window");
    window_kernel<<<dim3((T + kSpan - 1) / kSpan + 1, heads), kHeadThreads, sizeof(HeadsMemory), (cudaStream_t) stream>>>(w, heads, q, rows, sigmoids, at, T, out);
    check_launch("prompt_window");
}

}  // namespace granite::models::hy_v4_flash
