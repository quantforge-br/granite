// src/models/mistral5/kernels/draft_head.cu - a draft row's likeliest tokens by a screen of the head's signs (draft_screen in
// include/granite/models/mistral5/kernels.hpp).
//
// A sign a weight is a sixth of the head's bytes, and a row's activations against the signs, times the row's mean magnitude,
// put the likeliest tokens among the first. Three launches:
//   screen   a block estimates kScreenRows of the card's tokens, every grid-th, so that the common ones, which lie together, are
//            spread over the blocks, and leaves its best few of each column.
//   exact    the best kPassed of a column's estimates take their exact products.
//   pick     the best of those and of the other card's, in order.
#include "granite/models/mistral5/kernels.hpp"

#include "mx6.cuh"

#include <cuda_runtime.h>

#include <climits>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

constexpr int kWide = 3072, kBlocks128 = kWide / 128, kPairs = kWide / 64;   // a pair: two steps of 32 values
constexpr int kScreenWarps = 10, kScreenRows = 160 * kScreenWarps, kScreenTiles = kScreenRows / 16;
constexpr int kPieces = kWide / 256;   // a tile's signs: 16 bytes a lane each, four pairs
constexpr int kBest = 8;               // a block's candidates of a column
constexpr int kPassed = kDraftPassed, kPartRows = 16, kParts = kPassed / kPartRows;   // a column's exact products, over so many blocks
constexpr uint32_t kOnes = 0x01010101u;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}
int grid_of(int n) { return (n + kScreenRows - 1) / kScreenRows; }

/// d += a b: 16 rows of 32 values of 0 or 1 against 8 columns of int8.
__device__ __forceinline__ void mma_u8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
/// Integers in the order of the floats.
__device__ __forceinline__ int32_t ordered(float v) {
    const int32_t b = __float_as_int(v);
    return b ^ ((b >> 31) & INT_MAX);
}

// ---- the signs ------------------------------------------------------------------------------------------------------------
// Row i of block b is token i * grid + b. The signs lie [block][tile of 16 rows][piece][lane], 16 bytes each: a word of lane
// 4 g + t holds a pair's operands of the product, bit r of its bytes those of operand r, which are 0 for a weight below zero.
// The rows' mean magnitudes follow, [block][row].

/// Grid (tiles, blocks), a warp a piece.
__global__ void __launch_bounds__(32 * kPieces) signs_kernel(const uint8_t* __restrict__ w, uint4* __restrict__ signs, float* __restrict__ scales, int rows) {
    __shared__ float part[kPieces][16];
    const int lane = threadIdx.x & 31, piece = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    uint32_t out[4] = {};
    float sum[2] = {};
    for (int r = 0; r < 2; ++r) {
        const int id = (blockIdx.x * 16 + g + 8 * r) * gridDim.y + blockIdx.y, from = 4 * (id & 7) + t, high = id >> 3 & 1;
        if (id >= rows) continue;
        for (int b = 0; b < 2; ++b) {
            const uint8_t* const p = w + ((size_t) (id >> 4) * kBlocks128 + 2 * piece + b) * kTile;
            uint32_t v[12];
            for (int j = 0; j < 3; ++j) *reinterpret_cast<uint4*>(v + 4 * j) = reinterpret_cast<const uint4*>(p + 512 * j)[from];
            const uint32_t scale = reinterpret_cast<const uint32_t*>(p + 1536)[id & 15];
            for (int k = 0; k < 4; ++k) {
                uint32_t a[4];
                operands(v + 3 * k, k, scale, scale, a);
                for (int h = 0; h < 2; ++h) {
                    const uint32_t x = a[2 * h + high];
                    out[2 * b + (k >> 1)] |= (~(x >> 7) & kOnes) << (4 * (k & 1) + 2 * h + r);
                    for (int i = 0; i < 4; ++i) sum[r] += (float) abs((int) (int8_t) (x >> (8 * i))) * scale_of(scale);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 1);
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
        if (t == 0) part[piece][g + 8 * r] = sum[r];
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        float all = 0.f;
        for (int p = 0; p < kPieces; ++p) all += part[p][lane];
        scales[(size_t) blockIdx.y * kScreenRows + blockIdx.x * 16 + lane] = all / kWide;
    }
    signs[(((size_t) blockIdx.y * kScreenTiles + blockIdx.x) * kPieces + piece) * 32 + lane] = make_uint4(out[0], out[1], out[2], out[3]);
}

// ---- the screen -----------------------------------------------------------------------------------------------------------
struct Estimate {
    int32_t id;   // a row of the card's, or -1
    float value;
};
struct Screen {
    const uint4* signs;
    const float* scales;
    I8Rows x;
    Estimate* out;   // [column][block][kBest]
    int rows, cols;
};
struct ScreenSmem {
    uint4 x[kPairs][8][4];   // the columns as int8 under one scale each: a warp reads a pair's operands of all eight at once
    float value[8][kScreenRows];
    float s[8][kBlocks128], most[8];
    int32_t sum[8];
};

__global__ void __launch_bounds__(32 * kScreenWarps) screen_kernel(const Screen a) {
    extern __shared__ __align__(16) char smem[];
    ScreenSmem& S = *reinterpret_cast<ScreenSmem*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const auto word = [&](int c, int b) { return a.x.q + ((size_t) c * kBlocks128 + b) * 32 + 4 * t; };
    struct Tile {
        uint4 w[kPieces];
        float r[2];
    };
    const auto fetch = [&](Tile& n, int tile) {
        const size_t at = (size_t) blockIdx.x * kScreenTiles + tile;
#pragma unroll
        for (int p = 0; p < kPieces; ++p) n.w[p] = __ldg(a.signs + (at * kPieces + p) * 32 + lane);
        n.r[0] = __ldg(a.scales + at * 16 + g);
        n.r[1] = __ldg(a.scales + at * 16 + g + 8);
    };
    Tile next;
    fetch(next, warp);
    constexpr int kTurns = (kPairs + kScreenWarps - 1) / kScreenWarps;
    uint4 raw[kTurns];
#pragma unroll
    for (int i = 0; i < kTurns; ++i) {
        const int pair = warp + i * kScreenWarps;
        raw[i] = g < a.cols && pair < kPairs ? __ldg(reinterpret_cast<const uint4*>(word(g, pair >> 1) + 16 * (pair & 1))) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 8 * kBlocks128) S.s[tid / kBlocks128][tid % kBlocks128] = tid / kBlocks128 < a.cols ? a.x.s[tid] : 0.f;
    if (tid < 8) S.sum[tid] = 0;
    __syncthreads();
    if (tid < 8) {
        float most = 0.f;
#pragma unroll
        for (int b = 0; b < kBlocks128; ++b) most = fmaxf(most, S.s[tid][b]);
        S.most[tid] = most;
    }
    __syncthreads();
    {
        const float over = S.most[g] > 0.f ? 65536.f / S.most[g] : 0.f;
        int32_t sum = 0;
#pragma unroll
        for (int i = 0; i < kTurns; ++i) {
            const int pair = warp + i * kScreenWarps;
            if (pair >= kPairs) break;
            const int32_t f = __float2int_rn(S.s[g][pair >> 1] * over);
            uint32_t v[4] = {raw[i].x, raw[i].y, raw[i].z, raw[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t y = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int32_t q = ((int32_t) (int8_t) (v[j] >> (8 * k)) * f + 32768) >> 16;
                    sum += q;
                    y |= ((uint32_t) q & 255u) << (8 * k);
                }
                v[j] = y;
            }
            S.x[pair][g][t] = make_uint4(v[0], v[1], v[2], v[3]);
        }
        atomicAdd(&S.sum[g], sum);
    }
    __syncthreads();
    const int32_t all[2] = {S.sum[2 * t], S.sum[2 * t + 1]};
#pragma unroll 1
    for (int tile = warp; tile < kScreenTiles; tile += kScreenWarps) {
        const Tile now = next;
        if (tile + kScreenWarps < kScreenTiles) fetch(next, tile + kScreenWarps);
        int32_t d[4] = {};
#pragma unroll
        for (int p = 0; p < kPieces; ++p) {
            const uint32_t w[4] = {now.w[p].x, now.w[p].y, now.w[p].z, now.w[p].w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 x = S.x[4 * p + q][g][t];
                const uint32_t lo[4] = {w[q] & kOnes, (w[q] >> 1) & kOnes, (w[q] >> 2) & kOnes, (w[q] >> 3) & kOnes};
                const uint32_t hi[4] = {(w[q] >> 4) & kOnes, (w[q] >> 5) & kOnes, (w[q] >> 6) & kOnes, (w[q] >> 7) & kOnes};
                mma_u8(d, lo, x.x, x.y);
                mma_u8(d, hi, x.z, x.w);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // row 16 tile + g + 8 (i / 2), column 2 t + i % 2
            const int row = 16 * tile + g + 8 * (i >> 1);
            S.value[2 * t + (i & 1)][row] = row * gridDim.x + blockIdx.x < (uint32_t) a.rows ? (float) (2 * d[i] - all[i & 1]) * now.r[i >> 1] : -INFINITY;
        }
    }
    __syncthreads();
    // a warp a column: its best estimates, one after another, by 21 bits and the row
    const int c = warp;
    if (c >= a.cols) return;
    int32_t key[kScreenRows / 32], mine = INT_MIN, last = INT_MAX;
#pragma unroll
    for (int i = 0; i < kScreenRows / 32; ++i) key[i] = (ordered(S.value[c][lane + 32 * i]) & ~2047) | (lane + 32 * i);
#pragma unroll 1
    for (int p = 0; p < kBest; ++p) {
        int32_t m = INT_MIN;
#pragma unroll
        for (int i = 0; i < kScreenRows / 32; ++i) m = max(m, key[i] < last ? key[i] : INT_MIN);
#pragma unroll
        for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
        last = m;
        if (lane == p) mine = m;
    }
    if (lane >= kBest) return;
    const int row = mine & 2047;
    const float v = S.value[c][row];
    a.out[((size_t) c * gridDim.x + blockIdx.x) * kBest + lane] = {v > -INFINITY ? row * (int) gridDim.x + (int) blockIdx.x : -1, v};
}

// ---- the exact products ---------------------------------------------------------------------------------------------------
constexpr int kExactWarps = 8, kHeld = 3, kMostEstimates = 32 * kExactWarps * kHeld;   // kHeld: a thread's estimates
struct ExactSmem {
    int id[kPassed], count[kExactWarps];
    float2 range[kExactWarps];
    float part[kPartRows][kBlocks128];
};

/// Grid (kParts, columns). A block finds the column's estimates that pass, by halving the range of their threshold, and takes its
/// share of their rows: a warp eight of them by a quarter of the values, all on their way at once.
__global__ void __launch_bounds__(32 * kExactWarps) exact_kernel(const uint8_t* __restrict__ w, const I8Rows x, const Estimate* __restrict__ in,
                                                                 DraftPick* __restrict__ out, int n, int first) {
    __shared__ ExactSmem S;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, c = blockIdx.y;
    int id[kHeld];
    float v[kHeld], low = INFINITY, high = -INFINITY;
#pragma unroll
    for (int i = 0; i < kHeld; ++i) {
        const int e = tid + i * 32 * kExactWarps;
        const uint2 at = e < n ? __ldg(reinterpret_cast<const uint2*>(in) + (size_t) c * n + e) : make_uint2(~0u, 0u);
        id[i] = (int) at.x;
        v[i] = id[i] < 0 ? -INFINITY : __uint_as_float(at.y);
        high = fmaxf(high, v[i]);
        if (id[i] >= 0) low = fminf(low, v[i]);
    }
    if (tid < kPassed) S.id[tid] = -1;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        low = fminf(low, __shfl_xor_sync(0xffffffffu, low, o));
        high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, o));
    }
    if (lane == 0) S.range[warp] = make_float2(low, high);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kExactWarps; ++i) low = fminf(low, S.range[i].x), high = fmaxf(high, S.range[i].y);
    unsigned above[kHeld];
    // how many `take` takes, and in the warps before this one
    const auto count = [&](const auto& take, int& before) {
        int own = 0;
#pragma unroll
        for (int i = 0; i < kHeld; ++i) own += __popc(above[i] = __ballot_sync(0xffffffffu, take(v[i])));
        __syncthreads();
        if (lane == 0) S.count[warp] = own;
        __syncthreads();
        int all = 0;
        before = 0;
#pragma unroll
        for (int i = 0; i < kExactWarps; ++i) {
            const int m = S.count[i];
            all += m;
            before += i < warp ? m : 0;
        }
        return all;
    };
    int before;
    if (n <= kPassed) high = -INFINITY;
    else
#pragma unroll 1
        for (int step = 0; step < 12; ++step) {
            const float mid = 0.5f * (low + high);
            if (count([&](float e) { return e > mid; }, before) > kPassed) low = mid;
            else high = mid;
        }
    const auto place = [&] {
#pragma unroll
        for (int i = 0; i < kHeld; ++i) {
            const int at = before + __popc(above[i] & ((1u << lane) - 1u));
            if ((above[i] >> lane & 1u) && at < kPassed) S.id[at] = id[i];
            before += __popc(above[i]);
        }
    };
    const int passed = count([&](float e) { return e > high; }, before);
    place();
    count([&](float e) { return e >= low && e <= high; }, before);   // the rest of the places, by those next to the threshold
    before += passed;
    place();
    __syncthreads();
    constexpr int kAtOnce = kBlocks128 / (kExactWarps / 2);
    const int r = 8 * (warp >> 2) + g, b0 = (warp & 3) * kAtOnce, token = S.id[blockIdx.x * kPartRows + r];
    uint4 a[kAtOnce][3], y[kAtOnce][2];
    uint32_t scale[kAtOnce];
    float s[kAtOnce];
#pragma unroll
    for (int i = 0; i < kAtOnce; ++i) {
        const uint8_t* const p = w + ((size_t) (max(token, 0) >> 4) * kBlocks128 + b0 + i) * kTile;
        const uint4* const q = reinterpret_cast<const uint4*>(x.q + ((size_t) c * kBlocks128 + b0 + i) * 32 + 4 * t);
#pragma unroll
        for (int j = 0; j < 3; ++j) a[i][j] = __ldg(reinterpret_cast<const uint4*>(p + 512 * j) + 4 * (token & 7) + t);
        scale[i] = __ldg(reinterpret_cast<const uint32_t*>(p + 1536) + (token & 15));
        s[i] = __ldg(x.s + (size_t) c * kBlocks128 + b0 + i);
        y[i][0] = y[i][1] = make_uint4(0u, 0u, 0u, 0u);
        if (g == 0) y[i][0] = __ldg(q), y[i][1] = __ldg(q + 4);   // the product's first column; the others are zero
    }
#pragma unroll
    for (int i = 0; i < kAtOnce; ++i) {
        const uint32_t u[12] = {a[i][0].x, a[i][0].y, a[i][0].z, a[i][0].w, a[i][1].x, a[i][1].y, a[i][1].z, a[i][1].w, a[i][2].x, a[i][2].y, a[i][2].z, a[i][2].w};
        int32_t d[4] = {kBias, kBias, kBias, kBias};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 z = y[i][k >> 1];
            uint32_t o[4];
            operands(u + 3 * k, k, scale[i], scale[i], o);
            const uint32_t row[4] = {token & 8 ? o[1] : o[0], 0u, token & 8 ? o[3] : o[2], 0u};
            mma_s8(d, row, k & 1 ? z.z : z.x, k & 1 ? z.w : z.y, d);
        }
        if (t == 0) S.part[r][b0 + i] = part_of(d[0], s[i]) * scale_of(scale[i]);
    }
    __syncthreads();
    if (tid >= kPartRows) return;
    float sum = 0.f;
#pragma unroll
    for (int b = 0; b < kBlocks128; ++b) sum = __fadd_rn(sum, S.part[tid][b]);
    const int mine = S.id[blockIdx.x * kPartRows + tid];
    out[(size_t) c * kPassed + blockIdx.x * kPartRows + tid] = {mine < 0 ? -1 : first + mine, mine < 0 ? -INFINITY : sum};
}

// ---- the picks ------------------------------------------------------------------------------------------------------------
constexpr int kPickThreads = 128;
static_assert(kPassed + kDraftPicks <= 2 * kPickThreads);

/// A block a column: each candidate's place is the number of better ones, by 24 bits and then the later.
__global__ void __launch_bounds__(kPickThreads) pick_kernel(const DraftPick* __restrict__ own, const DraftPick* __restrict__ other, DraftPick* __restrict__ out, int64_t ld, int top) {
    __shared__ __align__(16) int32_t key[2 * kPickThreads];
    const int tid = threadIdx.x, c = blockIdx.x, n = kPassed + (other ? kDraftPicks : 0);
    uint2 v[2];
    int32_t mine[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = tid + i * kPickThreads;
        v[i] = make_uint2(~0u, 0xff800000u);
        if (e < kPassed) v[i] = __ldg(reinterpret_cast<const uint2*>(own) + (size_t) c * kPassed + e);
        else if (e < n) v[i] = __ldg(reinterpret_cast<const uint2*>(other) + (size_t) c * kDraftPicks + e - kPassed);
        key[e] = mine[i] = (ordered(__uint_as_float(v[i].y)) & ~255) | e;
    }
    __syncthreads();
    int place[2] = {};
#pragma unroll 8
    for (int j = 0; j < 2 * kPickThreads; j += 4) {
        const int4 k = *reinterpret_cast<const int4*>(key + j);
#pragma unroll
        for (int i = 0; i < 2; ++i) place[i] += (k.x > mine[i]) + (k.y > mine[i]) + (k.z > mine[i]) + (k.w > mine[i]);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if (place[i] < top) reinterpret_cast<uint2*>(out + c * ld)[place[i]] = v[i];
}

}  // namespace

bool draft_screen_takes(int64_t rows, int64_t width) {
    return width == kWide && rows > 0 && rows % 16 == 0 && grid_of((int) rows) * kBest <= kMostEstimates;
}
size_t draft_signs_bytes(int rows) { return (size_t) grid_of(rows) * kScreenRows * (kWide / 8 + sizeof(float)); }
size_t draft_screen_scratch_bytes(int rows) { return (size_t) 8 * grid_of(rows) * kBest * sizeof(Estimate); }

void draft_signs(const void* w, int rows, void* signs, void* stream) {
    const int grid = grid_of(rows);
    uint4* const s = static_cast<uint4*>(signs);
    signs_kernel<<<dim3(kScreenTiles, grid), 32 * kPieces, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(w), s, reinterpret_cast<float*>(s + (size_t) grid * kScreenTiles * kPieces * 32), rows);
    check("draft_signs");
}

void draft_screen(const DraftScreen& d, const I8Rows& x, int cols, DraftPick* out, void* scratch, void* stream) {
    if (!draft_screen_takes(d.rows, kWide)) throw std::invalid_argument("mistral5 draft_screen: the head's rows");
    const cudaStream_t st = (cudaStream_t) stream;
    const int grid = grid_of(d.rows);
    const uint4* const signs = static_cast<const uint4*>(d.signs);
    const float* const scales = reinterpret_cast<const float*>(signs + (size_t) grid * kScreenTiles * kPieces * 32);
    Estimate* const estimates = static_cast<Estimate*>(scratch);
    cudaFuncSetAttribute(screen_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(ScreenSmem));
    for (int c = 0; c < cols; c += 8) {
        const int some = cols - c < 8 ? cols - c : 8;
        const I8Rows at = x.from(c, kWide);
        screen_kernel<<<grid, 32 * kScreenWarps, sizeof(ScreenSmem), st>>>({signs, scales, at, estimates, d.rows, some});
        exact_kernel<<<dim3(kParts, some), 32 * kExactWarps, 0, st>>>(static_cast<const uint8_t*>(d.head), at, estimates, out + (size_t) c * kPassed, grid * kBest, d.first);
    }
    check("draft_screen");
}

void draft_pick(const DraftPick* passed, const DraftPick* other, int cols, int top, DraftPick* out, int64_t ld, void* stream) {
    if (cols < 1 || top < 1 || top > kDraftPicks) throw std::invalid_argument("mistral5 draft_pick: the picks");
    pick_kernel<<<cols, kPickThreads, 0, (cudaStream_t) stream>>>(passed, other, out, ld, top);
    check("draft_pick");
}

}  // namespace granite::models::mistral5
