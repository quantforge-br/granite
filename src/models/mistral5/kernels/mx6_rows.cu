// src/models/mistral5/kernels/mx6_rows.cu - dense MXFP6 and int8 rows against int8 activations on the integer tensor cores
// (see include/granite/models/mistral5/kernels.hpp).
//
// The arithmetic: a block of 128 weights is int8 under one scale, a power of two for MXFP6 (mx6_order, w8_order), a row's 128
// activations int8 under another (i8_rows), so a block's product is an exact int32 sum. An output adds its row's blocks in order,
// each as its sum times the activations' scale, rounded to fp32, and that times the weights' scale, rounded again if it is no power
// of two. Both kernels keep that order, so an output's bits depend neither on the other columns nor on how many there are.
#include "granite/models/mistral5/kernels.hpp"
#include "i8_group.cuh"
#include "mx6.cuh"
#include "share.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace granite::models::mistral5 {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

/// An E2M3 code's value in eighths.
__host__ __device__ constexpr int e2m3_int(uint32_t c) {
    const int a = c & 31, n = a < 16 ? a : ((a & 7) | 8) << ((a >> 3) - 1);
    return c & 32 ? -n : n;
}

__device__ __forceinline__ void cp16(void* d, const void* s) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t) __cvta_generic_to_shared(d)), "l"(s));
}
__device__ __forceinline__ void cp4(void* d, const void* s) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((uint32_t) __cvta_generic_to_shared(d)), "l"(s));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group 0;\n" ::); }
/// i | p << 4 of value v.
__host__ __device__ constexpr uint32_t reader_code(int v) {
    for (int p = 0; p < 8; ++p)
        for (int i = 0; i < 8; ++i)
            if (((((int) (kE >> (8 * i)) & (int) (kM >> (8 * p))) | (int) (kB >> (8 * p))) & 255) == (v & 255)) return (uint32_t) (i | p << 4);
    return 0;
}

// ---- the weights' forms -------------------------------------------------------------------------------------------------
/// What a lane reads of a tile's block of 128 values, 16-byte pieces 512 bytes apart and then a scale a row; a group's operands
/// of it; and a sum and a block's part times its row's scale. MXFP6 as mx6_order leaves it, whose products with a scale are exact:
struct Six {
    static constexpr int pieces = 3;
    __device__ __forceinline__ static void of(const uint4 (&w)[pieces], int k, uint32_t ra, uint32_t rb, uint32_t (&a)[4]) {
        const uint32_t v[12] = {w[0].x, w[0].y, w[0].z, w[0].w, w[1].x, w[1].y, w[1].z, w[1].w, w[2].x, w[2].y, w[2].z, w[2].w};
        operands(v + 3 * k, k, ra, rb, a);
    }
    __device__ __forceinline__ static float add(float sum, float part, float scale) { return __fmaf_rn(part, scale, sum); }
};
/// int8 as w8_order leaves it, a group's operands a piece:
struct Eight {
    static constexpr int pieces = 4;
    __device__ __forceinline__ static void of(const uint4 (&w)[pieces], int k, uint32_t, uint32_t, uint32_t (&a)[4]) {
        a[0] = w[k].x, a[1] = w[k].y, a[2] = w[k].z, a[3] = w[k].w;
    }
    __device__ __forceinline__ static float add(float sum, float part, float scale) { return __fadd_rn(sum, __fmul_rn(part, scale)); }
};
template <class F>
constexpr int tile_bytes = 512 * F::pieces + 64;
static_assert(tile_bytes<Six> == kTile);

// ---- the readers' layout ------------------------------------------------------------------------------------------------
/// The code nearest to code c's value over 2^d.
__device__ __forceinline__ uint32_t halved(uint32_t c, int d) {
    if (d == 0) return c & 31u ? c : 0u;
    const int v = d > 7 ? 0 : (int) rintf(ldexpf((float) e2m3_int(c & 31u), -d));
    const int e = v < 16 ? 0 : v < 32 ? 1 : 2;
    const uint32_t a = e ? (uint32_t) ((e + 1) * 8 + ((v >> e) & 7)) : (uint32_t) v;
    return a ? a | (c & 32u) : 0u;
}

__global__ void __launch_bounds__(512) order_kernel(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int nb) {
    const uint8_t* W = in + (size_t) blockIdx.x * nb * kTile;
    uint8_t* O = out + (size_t) blockIdx.x * nb * kTile;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    for (int b = threadIdx.x >> 5; b < nb; b += blockDim.x / 32) {
        const auto block = [&](int r) { return W + ((size_t) r * nb + b) * kBlock; };
        const auto top = [&](int r) {
            const uint8_t* s = block(r);
            return max(max(s[0], s[1]), max(s[2], s[3]));
        };
        uint32_t w[12];
        for (int k = 0; k < 4; ++k) {
            uint32_t e[4] = {}, p[4] = {};   // an operand's four i and four p, a nibble each
            for (int o = 0; o < 4; ++o) {
                const int r = g + 8 * (o & 1);
                const uint8_t* q = block(r) + 4 + 24 * k;
                const uint64_t codes = reinterpret_cast<const uint32_t*>(q)[t] | (uint64_t) reinterpret_cast<const uint16_t*>(q + 16)[t] << 32;
                const int d = max(top(r) - block(r)[k] - 1, 0);
                for (int i = 0; i < 4; ++i) {
                    const uint32_t c = reader_code(e2m3_int(halved((uint32_t) (codes >> (24 * (o >> 1) + 6 * i)) & 63u, d)));
                    e[o] |= (c & 7u) << (4 * i), p[o] |= (c >> 4) << (4 * i);
                }
            }
            const uint32_t last = p[2] | p[3] << 16;
            w[3 * k] = e[0] | e[1] << 16 | (last & 0x11111111u) << 3;
            w[3 * k + 1] = e[2] | e[3] << 16 | (last & 0x22222222u) << 2;
            w[3 * k + 2] = p[0] | p[1] << 16 | (last & 0x44444444u) << 1;
        }
        uint8_t* to = O + (size_t) b * kTile;
        for (int j = 0; j < 3; ++j)
            reinterpret_cast<uint4*>(to + 512 * j)[lane] = make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
        if (lane < 16) {
            const int m = top(lane);
            uint32_t twice = 0;
            for (int k = 0; k < 4; ++k) twice |= (uint32_t) (block(lane)[k] == m) << k;
            reinterpret_cast<uint32_t*>(to + 1536)[lane] = (uint32_t) max(m - 4, 1) << 23 | twice;   // 2^(m - 127) / 16
        }
    }
}

/// BF16 rows as int8 ones, rounded as activations are: a warp a block of 128 values of sixteen rows.
__global__ void __launch_bounds__(256) w8_order_kernel(const uint16_t* __restrict__ in, uint8_t* __restrict__ out, int nb) {
    __shared__ uint32_t s_words[8][16][32];
    const uint16_t* const W = in + (size_t) blockIdx.x * 16 * nb * 128;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    for (int b = warp; b < nb; b += blockDim.x / 32) {
        uint8_t* const to = out + ((size_t) blockIdx.x * nb + b) * tile_bytes<Eight>;
        for (int r = 0; r < 16; ++r) {
            const ushort4 f = reinterpret_cast<const ushort4*>(W + ((size_t) r * nb + b) * 128)[lane];
            const float v[4] = {__uint_as_float((uint32_t) f.x << 16), __uint_as_float((uint32_t) f.y << 16),
                                __uint_as_float((uint32_t) f.z << 16), __uint_as_float((uint32_t) f.w << 16)};
            float scale;
            s_words[warp][r][lane] = i8_word(v, scale);
            if (lane == 0) reinterpret_cast<float*>(to + 512 * Eight::pieces)[r] = scale;
        }
        __syncwarp();
        for (int k = 0; k < 4; ++k)
            reinterpret_cast<uint4*>(to + 512 * k)[lane] = make_uint4(s_words[warp][g][8 * k + t], s_words[warp][g + 8][8 * k + t],
                                                                    s_words[warp][g][8 * k + 4 + t], s_words[warp][g + 8][8 * k + 4 + t]);
        __syncwarp();
    }
}

/// Of four lanes that hold four bytes each, lane q's: the bytes q of the four, in their order.
__device__ __forceinline__ uint32_t transposed(uint32_t w, int q) {
    const uint32_t a = __shfl_xor_sync(0xffffffffu, w, 4);   // the lanes are four apart
    w = q & 1 ? (w & 0xff00ff00u) | (a >> 8 & 0x00ff00ffu) : (w & 0x00ff00ffu) | (a & 0x00ff00ffu) << 8;
    const uint32_t b = __shfl_xor_sync(0xffffffffu, w, 8);
    return q & 2 ? (w & 0xffff0000u) | b >> 16 : (w & 0x0000ffffu) | b << 16;
}

// ---- the products -------------------------------------------------------------------------------------------------------

struct Product {
    const uint8_t* w;
    I8Rows x;
    int blocks, tiles, cols;   // a row's blocks of 128 values, the matrix's tiles of 16 rows, the columns
};
struct Rows {
    RowsOut y;
    int64_t ld;
};
/// The outputs' squared ReLU as int8, for tiles in eights.
struct Hidden {
    I8Rows y;
    SquaredRelu relu2;
};

/// A few columns, 8 CT at most: the warps take a tile's blocks in turn, the next ones on their way while one computes.
constexpr int kFewBlocks = 82;
template <class F, int CT, int W>
__global__ void __launch_bounds__(32 * W) few_kernel(const Product a, const Rows to) {
    constexpr int T = 32 * W;
    static_assert(T >= 128 * CT, "a thread an output");
    __shared__ float s_part[2][128 * CT][W];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, nb = a.blocks;
    struct Turn {
        uint4 w[F::pieces], x[CT][2];
        uint2 r;
        float2 s[CT];
    };
    const auto fetch = [&](Turn& n, int tile, int b) {
        if (b >= nb) return;
        const uint8_t* p = a.w + ((size_t) tile * nb + b) * tile_bytes<F>;
#pragma unroll
        for (int j = 0; j < F::pieces; ++j) n.w[j] = __ldg(reinterpret_cast<const uint4*>(p + 512 * j) + lane);
        n.r.x = __ldg(reinterpret_cast<const uint32_t*>(p + 512 * F::pieces) + g);
        n.r.y = __ldg(reinterpret_cast<const uint32_t*>(p + 512 * F::pieces) + g + 8);
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            const int c = 8 * ct + g, e = 8 * ct + 2 * t;
            n.x[ct][0] = n.x[ct][1] = make_uint4(0u, 0u, 0u, 0u);
            if (c < a.cols) {
                const uint32_t* q = a.x.q + ((size_t) c * nb + b) * 32 + 4 * t;
                n.x[ct][0] = __ldg(reinterpret_cast<const uint4*>(q));
                n.x[ct][1] = __ldg(reinterpret_cast<const uint4*>(q + 16));
            }
            n.s[ct].x = e < a.cols ? __ldg(a.x.s + (size_t) e * nb + b) : 0.f;
            n.s[ct].y = e + 1 < a.cols ? __ldg(a.x.s + (size_t) (e + 1) * nb + b) : 0.f;
        }
    };
    int32_t zero[4] = {kBias, kBias, kBias, kBias};
    Turn next;
    fetch(next, blockIdx.x, warp);
    int turn = 0;
    for (int tile = blockIdx.x; tile < a.tiles; tile += gridDim.x) {
        float out = 0.f;
        for (int b0 = 0; b0 < nb; b0 += W, turn ^= 1) {
            const Turn now = next;
            const bool more = b0 + W < nb;
            if (more || tile + (int) gridDim.x < a.tiles) fetch(next, more ? tile : tile + gridDim.x, more ? b0 + W + warp : warp);
            if (b0 + warp < nb) {
                int32_t c[CT][4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t op[4];
                    F::of(now.w, k, now.r.x, now.r.y, op);
#pragma unroll
                    for (int ct = 0; ct < CT; ++ct) {
                        const uint4 x = now.x[ct][k >> 1];
                        mma_s8(c[ct], op, k & 1 ? x.z : x.x, k & 1 ? x.w : x.y, k ? c[ct] : zero);
                    }
                }
#pragma unroll
                for (int ct = 0; ct < CT; ++ct)
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        s_part[turn][(8 * ct + 2 * t + (i & 1)) * 16 + 8 * (i >> 1) + g][warp] =
                            __fmul_rn(part_of(c[ct][i], i & 1 ? now.s[ct].y : now.s[ct].x), scale_of(i & 2 ? now.r.y : now.r.x));
            }
            __syncthreads();
            if (tid < 128 * CT)
#pragma unroll
                for (int j = 0; j < W; ++j)
                    if (b0 + j < nb) out = __fadd_rn(out, s_part[turn][tid][j]);
        }
        if (tid < 128 * CT && (tid >> 4) < a.cols) put_row(to.y, (tid >> 4) * to.ld + 16 * tile + (tid & 15), out);
    }
}

/// Many columns: a block computes kRows128 rows by 32 NT columns, a warp 64 by 8 NT of them, 128 values a step. A step's weights
/// are made int8 once for all the columns; the next step's codes, activations and scales are on their way while one computes,
/// each thread's from places that move a block of values a step.
constexpr int kRows128 = 128, kManyThreads = 256;
template <int NT>
struct ManySmem {
    // what a warp reads at once lies together, a bank each: a tile's operands of a group, half a group of eight columns
    alignas(16) uint4 w[kRows128 / 16][4][32];
    alignas(16) uint4 x[2][4 * NT][2][8][4];
    alignas(16) uint32_t r[2][kRows128];
    alignas(16) float2 s[2][16 * NT];
    float largest[2][32 * NT];   // of a column's outputs in half of the rows
};
/// A warp's outputs, 64 rows (m, then i >> 1, then the lane's g) by 8 NT columns, as `to` holds them, the first column at `col`
/// and the first row at `row`, a multiple of 128 for the first four warps; the block's other rows of the same columns are the
/// warp four apart.
template <int NT, int MT>
__device__ __forceinline__ void put_hidden(float (&v)[MT][NT][4], const Hidden& to, float (&largest)[2][32 * NT], int col, int row, int cols, int rows) {
    static_assert(MT == 4);
    const int lane = threadIdx.x & 31, half = threadIdx.x >> 7, g = lane >> 2, t = lane & 3, at = (threadIdx.x >> 5) % 4 * 8 * NT + 2 * t;
    float inv[NT][2], scale[NT][2];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float top = 0.f;
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int i = c; i < 4; i += 2) v[m][n][i] = to.relu2(v[m][n][i]), top = fmaxf(top, v[m][n][i]);
#pragma unroll
            for (int o = 16; o > 2; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
            scale[n][c] = top;
            if (g == 0) largest[half][at + 8 * n + c] = top;
        }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const float top = fmaxf(scale[n][c], largest[half ^ 1][at + 8 * n + c]);
            scale[n][c] = i8_scale(top), inv[n][c] = top > 0.f ? 1.0f / scale[n][c] : 0.f;
            const int column = col + 8 * n + 2 * t + c;
            if (g == 0 && half == 0 && column < cols) to.y.s[(size_t) column * (rows / 128) + row / 128] = scale[n][c];
        }
    // a word holds the outputs of four lanes, and four words of the tiles lie together
    const int q = g & 3;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        uint32_t w[4];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            uint32_t b = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) b |= (uint32_t) (__float2int_rn(v[m][n][i] * inv[n][i & 1]) & 255) << (8 * i);
            w[m] = transposed(b, q);
        }
        const int column = col + 8 * n + 2 * t + (q & 1);
        if (column < cols)
            reinterpret_cast<uint4*>(to.y.q + ((size_t) column * (rows / 128) + row / 128) * 32)[4 * half + (q & 2) + (g >> 2)] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}
template <class F, int NT, class Out>
__global__ void __launch_bounds__(kManyThreads) many_kernel(const Product a, const Out to, bool columns_first) {
    constexpr int kCols = 32 * NT, TR = kRows128 / 16, MT = TR / 2;
    constexpr int kTurns = kCols * 8 / kManyThreads, kApart = kManyThreads / 8;   // a thread's pieces of the activations, the columns between them
    static_assert(kCols <= kManyThreads && kApart % 8 == 0);
    extern __shared__ __align__(16) char smem[];
    auto& S = *reinterpret_cast<ManySmem<NT>*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, nb = a.blocks;
    const int tile0 = (columns_first ? blockIdx.y : blockIdx.x) * TR, col0 = (columns_first ? blockIdx.x : blockIdx.y) * kCols;
    const int wm = warp / 4 * MT, wc = warp % 4 * 8 * NT;
    const bool active = col0 + wc < a.cols;
    const bool codes = tile0 + warp < a.tiles, rows = tid < 4 * TR && tile0 + (tid >> 2) < a.tiles, scales = tid < kCols && col0 + tid < a.cols;
    const int turns = min(kTurns, (a.cols - col0 - (tid >> 3) + kApart - 1) / kApart);
    const uint8_t* const tiles = a.w + (size_t) tile0 * nb * tile_bytes<F>;
    const uint8_t* wp = tiles + (size_t) warp * nb * tile_bytes<F> + 16 * lane;
    const uint8_t* rp = tiles + (size_t) (tid >> 2) * nb * tile_bytes<F> + 512 * F::pieces + 16 * (tid & 3);
    const uint32_t* xp = a.x.q + (size_t) (col0 + (tid >> 3)) * nb * 32 + 4 * (tid & 7);
    const float* sp = a.x.s + (size_t) (col0 + tid) * nb;
    const size_t apart = (size_t) kApart * nb * 32;
    // its places in shared memory, a buffer's apart
    constexpr int kX = sizeof S.x[0] / 16, kGroup = sizeof S.x[0][0] / 16;
    uint4* const place = &S.x[0][tid >> 6][(tid >> 2) & 1][(tid >> 3) & 7][tid & 3];
    const uint4* const from = &S.x[0][wc / 8][0][g][t];
    uint4 raw[F::pieces];
    const auto fetch = [&](int buf) {
        if (codes)
#pragma unroll
            for (int j = 0; j < F::pieces; ++j) raw[j] = __ldg(reinterpret_cast<const uint4*>(wp + 512 * j));
        if (rows) cp16(&S.r[buf][4 * tid], rp);
        if (scales) cp4(reinterpret_cast<float*>(S.s[buf]) + tid, sp);
#pragma unroll
        for (int j = 0; j < kTurns; ++j)
            if (j < turns) cp16(place + buf * kX + j * (kApart / 8 * kGroup), xp + j * apart);
        cp_commit();
        wp += tile_bytes<F>, rp += tile_bytes<F>, xp += 32, sp += 1;
    };
    int32_t zero[4] = {kBias, kBias, kBias, kBias};
    float acc[MT][NT][4] = {};
    fetch(0);
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const int buf = b & 1;
        cp_wait();
        __syncthreads();   // the step before is done with the weights
        if (codes) {
            const uint32_t ra = S.r[buf][warp * 16 + g], rb = S.r[buf][warp * 16 + 8 + g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t op[4];
                F::of(raw, k, ra, rb, op);
                S.w[warp][k][lane] = make_uint4(op[0], op[1], op[2], op[3]);
            }
        }
        __syncthreads();
        if (b + 1 < nb) fetch(buf ^ 1);
        if (!active) continue;
        const uint4* const at = from + buf * kX;
        float2 s[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) s[n] = S.s[buf][wc / 2 + 4 * n + t];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            int32_t c[NT][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {   // half of the groups' values, read again for each tile: held, they would leave no registers
                uint4 x[NT];
#pragma unroll
                for (int n = 0; n < NT; ++n) x[n] = at[n * kGroup + h * (kGroup / 2)];
#pragma unroll
                for (int k = 2 * h; k < 2 * h + 2; ++k) {
                    const uint4 v = S.w[wm + m][k][lane];
                    const uint32_t op[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int n = 0; n < NT; ++n) mma_s8(c[n], op, k & 1 ? x[n].z : x[n].x, k & 1 ? x[n].w : x[n].y, k ? c[n] : zero);
                }
            }
            const float wa = scale_of(S.r[buf][16 * (wm + m) + g]), wb = scale_of(S.r[buf][16 * (wm + m) + 8 + g]);
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][n][i] = F::add(acc[m][n][i], part_of(c[n][i], i & 1 ? s[n].y : s[n].x), i & 2 ? wb : wa);
        }
    }
    if constexpr (std::is_same_v<Out, Hidden>) put_hidden(acc, to, S.largest, col0 + wc, 16 * tile0, a.cols, 16 * a.tiles);
    else if (active)
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (tile0 + wm + m >= a.tiles) break;
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = col0 + wc + 8 * n + 2 * t + (i & 1);
                    if (c < a.cols) put_row(to.y, c * to.ld + 16 * (tile0 + wm + m) + 8 * (i >> 1) + g, acc[m][n][i]);
                }
        }
}
// Many columns' launch. Its blocks are 192 columns wide, or 160 where the card runs those in fewer turns for their size; and a
// matrix that the L2 does not hold is read by all the columns' blocks at once, a few of its tiles at a time.
template <class F, int NT, class Out>
void launch_blocks(const Product& a, const Out& to, cudaStream_t st) {
    constexpr auto kernel = many_kernel<F, NT, Out>;
    constexpr int bytes = sizeof(ManySmem<NT>);
    const unsigned rows = (unsigned) (a.tiles + 7) / 8, cols = (unsigned) (a.cols + 32 * NT - 1) / (32 * NT);
    const bool columns_first = (size_t) a.tiles * a.blocks * tile_bytes<F> > ((size_t) 6 << 20);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    kernel<<<columns_first ? dim3(cols, rows) : dim3(rows, cols), kManyThreads, bytes, st>>>(a, to, columns_first);
}
template <class F, class Out>
void launch_many(const Product& a, const Out& to, cudaStream_t st) {
    const auto turns = [&](int width) { return ((a.tiles + 7) / 8 * ((a.cols + width - 1) / width) + 81) / 82 * width; };
    if (turns(160) < turns(192)) launch_blocks<F, 5>(a, to, st);
    else launch_blocks<F, 6>(a, to, st);
}

// Whether few_kernel takes the columns, 16 a launch: a matrix of few rows gives many_kernel fewer blocks than the card has SMs.
bool takes_few(const Product& a) {
    const int launches = (a.cols + 15) / 16;
    return launches == 1 || (launches <= 8 && launches * a.tiles <= 512);
}
template <class F>
void products(const Product& a, const Rows& to, cudaStream_t st) {
    if (!takes_few(a)) return launch_many<F>(a, to, st);
    for (int c = 0; c < a.cols; c += 16) {
        const Product p{a.w, a.x.from(c, a.blocks * 128), a.blocks, a.tiles, std::min(a.cols - c, 16)};
        const Rows out{to.y.from(c * to.ld), to.ld};
        const auto few = [&]<int CT>() {
            const unsigned grid = (unsigned) std::min(a.tiles, kFewBlocks);
            if (a.blocks % 12 == 0) few_kernel<F, CT, 12><<<grid, 384, 0, st>>>(p, out);
            else if (CT > 1 || a.blocks % 8 == 0) few_kernel<F, CT, 8><<<grid, 256, 0, st>>>(p, out);
            else if constexpr (CT == 1) few_kernel<F, CT, 6><<<grid, 192, 0, st>>>(p, out);
        };
        if (p.cols <= 8) few.template operator()<1>();
        else few.template operator()<2>();
    }
}

/// A row's groups of 128 values, a warp each: x rounded to int8 under the group's largest magnitude.
__global__ void __launch_bounds__(256) i8_rows_kernel(const float* __restrict__ x, I8Rows y, int width) {
    const int r = blockIdx.x, lane = threadIdx.x & 31;
    for (int b = threadIdx.x >> 5; b < width / 128; b += blockDim.x / 32) {
        float v[4];
        load4(v, x + (size_t) r * width + b * 128 + 4 * lane);
        i8_group(v, lane, y.q + ((size_t) r * (width / 128) + b) * 32, y.s + (size_t) r * (width / 128) + b);
    }
}

__global__ void __launch_bounds__(256) i8_bf16_kernel(const uint16_t* __restrict__ x, I8Rows y, int width) {
    const int r = blockIdx.x, lane = threadIdx.x & 31;
    for (int b = threadIdx.x >> 5; b < width / 128; b += blockDim.x / 32) {
        const ushort4 f = reinterpret_cast<const ushort4*>(x + (size_t) r * width)[b * 32 + lane];
        const float v[4] = {__uint_as_float((uint32_t) f.x << 16), __uint_as_float((uint32_t) f.y << 16), __uint_as_float((uint32_t) f.z << 16), __uint_as_float((uint32_t) f.w << 16)};
        i8_group(v, lane, y.q + ((size_t) r * (width / 128) + b) * 32, y.s + (size_t) r * (width / 128) + b);
    }
}

}  // namespace

void i8_from_bf16(const uint16_t* x, const I8Rows& y, int rows, int width, void* stream) {
    if (rows <= 0) return;
    i8_bf16_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(x, y, width);
    check("i8_from_bf16");
}

void mx6_order(void* w, int k, int64_t n, void* scratch, void* stream) {
    if (n <= 0 || n % 16 || k <= 0 || k % 128) throw std::invalid_argument("mistral5 mx6_order: the matrix's shape");
    order_kernel<<<(unsigned) (n / 16), 512, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(w), static_cast<uint8_t*>(scratch), k / 128);
    check("mx6_order");
    if (cudaMemcpyAsync(w, scratch, (size_t) n * (k / 128) * kBlock, cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess)
        throw std::runtime_error("mistral5 mx6_order: copy");
}

void i8_rows(const float* x, const I8Rows& y, int rows, int width, void* stream) {
    if (rows <= 0) return;
    i8_rows_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(x, y, width);
    check("i8_rows");
}

void mx6_mmvq(const void* w, const I8Rows& x, RowsOut y, int k, int n, int cols, void* stream, int64_t ld) {
    if (k <= 0 || k % 128 || n <= 0 || n % 16 || cols <= 0 || (ld != 0 && ld < n)) throw std::invalid_argument("mx6_mmvq geometry");
    products<Six>({static_cast<const uint8_t*>(w), x, k / 128, n / 16, cols}, {y, ld ? ld : (int64_t) n}, (cudaStream_t) stream);
    check("mx6_mmvq");
}

size_t w8_bytes(int k, int64_t n) { return (size_t) (n / 16) * (k / 128) * tile_bytes<Eight>; }
// The products' code comes with their weights: loaded at a prompt's first launch of them, it leaves every later pause between two
// kernels of the card longer.
template <class... Kernel>
void load_code(Kernel... kernel) {
    cudaFuncAttributes at;
    if (!((cudaFuncGetAttributes(&at, kernel) == cudaSuccess) && ...)) throw std::runtime_error("mistral5 w8_order: the products' code");
}
void w8_order(const uint16_t* w, void* out, int k, int64_t n, void* stream) {
    if (n <= 0 || n % 16 || k <= 0 || k % 128) throw std::invalid_argument("mistral5 w8_order: the matrix's shape");
    load_code(few_kernel<Eight, 1, 6>, few_kernel<Eight, 1, 12>, few_kernel<Eight, 2, 8>, few_kernel<Eight, 2, 12>, many_kernel<Eight, 5, Rows>,
              many_kernel<Eight, 6, Rows>);
    w8_order_kernel<<<(unsigned) (n / 16), 256, 0, (cudaStream_t) stream>>>(w, static_cast<uint8_t*>(out), k / 128);
    check("w8_order");
}
void w8_mmvq(const void* w, const I8Rows& x, RowsOut y, int k, int n, int cols, void* stream) {
    if (k <= 0 || k % 128 || n <= 0 || n % 16 || cols <= 0) throw std::invalid_argument("w8_mmvq geometry");
    products<Eight>({static_cast<const uint8_t*>(w), x, k / 128, n / 16, cols}, {y, n}, (cudaStream_t) stream);
    check("w8_mmvq");
}

void mx6_relu2(const void* w, const I8Rows& x, const I8Rows& y, int k, int n, int cols, float cap, float* scratch, void* stream) {
    if (k <= 0 || k % 128 || n <= 0 || n % 128 || cols <= 0) throw std::invalid_argument("mx6_relu2 geometry");
    const Product a{static_cast<const uint8_t*>(w), x, k / 128, n / 16, cols};
    if (takes_few(a)) {
        products<Six>(a, {scratch, n}, (cudaStream_t) stream);
        return relu2(scratch, nullptr, nullptr, y, (int64_t) n * cols, cap, stream);
    }
    launch_many<Six>(a, Hidden{y, SquaredRelu(cap)}, (cudaStream_t) stream);
    check("mx6_relu2");
}

}  // namespace granite::models::mistral5
