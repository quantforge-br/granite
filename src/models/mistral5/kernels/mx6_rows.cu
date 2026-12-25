// src/models/mistral5/kernels/mx6_rows.cu - dense MXFP6 rows against int8 activations on the integer tensor cores (see
// include/granite/models/mistral5/kernels.hpp).
//
// The arithmetic: a block of 128 weights is int8 under one power of two (mx6_order), a row's 128 activations int8 under
// one scale (i8_rows), so a block's product is an exact int32 sum. An output adds its row's blocks in order, each as its
// sum times the activations' scale, rounded once to fp32. Both kernels keep that order, so an output's bits depend
// neither on the other columns nor on how many there are.
#include "granite/models/mistral5/kernels.hpp"
#include "i8_group.cuh"
#include "share.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

constexpr int kBlock = 100;           // a row's block of 128 values: 4 UE8M0 scales, then 24 bytes of codes for each 32
constexpr int kTile = 16 * kBlock;    // the same block of 16 rows
constexpr int32_t kBias = 0x4B400000;   // the bits of 1.5 * 2^23: an int32 sum below 2^22 on top of it reads as a float
constexpr float kBiasF = 12582912.0f;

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
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group 0;\n" ::); }
/// d = a b + c: 16 rows of 32 int8 against 8 columns of them.
__device__ __forceinline__ void mma_s8(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const int32_t (&c)[4]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

// ---- the readers' layout ------------------------------------------------------------------------------------------------
// A tile is 16 rows, its blocks one after another. In a block, lane l = 4 g + t of a warp reads 12 words, as three
// 16-byte pieces at 512 j + 16 l: words 3 k to 3 k + 2 hold group k's operands of the product, four of four codes, a byte's
// bits each: values 4 t.. of rows g and g + 8, then values 16 + 4 t.. of them. The first word has the low four bits of the codes
// of operands 0 and 1, the second those of 2 and 3, the third every operand o's bits 4 (at o) and 5 (at 4 + o). At 1536 comes a
// float a row, the block's power of two, whose low bit k says that group k's codes count twice.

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
            uint32_t p[4];
            for (int o = 0; o < 4; ++o) {
                const int r = g + 8 * (o & 1);
                const uint8_t* q = block(r) + 4 + 24 * k;
                const uint64_t codes = reinterpret_cast<const uint32_t*>(q)[t] | (uint64_t) reinterpret_cast<const uint16_t*>(q + 16)[t] << 32;
                const int d = max(top(r) - block(r)[k] - 1, 0);
                p[o] = 0;   // a code a byte
                for (int i = 0; i < 4; ++i) p[o] |= halved((uint32_t) (codes >> (24 * (o >> 1) + 6 * i)) & 63u, d) << (8 * i);
            }
            constexpr uint32_t low = 0x0F0F0F0Fu, bit = 0x01010101u;
            w[3 * k] = (p[0] & low) | (p[1] & low) << 4, w[3 * k + 1] = (p[2] & low) | (p[3] & low) << 4, w[3 * k + 2] = 0;
            for (int o = 0; o < 4; ++o) w[3 * k + 2] |= ((p[o] >> 4) & bit) << o | ((p[o] >> 5) & bit) << (4 + o);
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

// ---- the products -------------------------------------------------------------------------------------------------------

/// Every byte's bit 7 over the whole byte (__byte_perm drops the selector's bit that asks for it).
__device__ __forceinline__ uint32_t mask_of(uint32_t v) {
    uint32_t m;
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(m) : "r"(v));
    return m;
}
/// Group k's operands from its three words, as int8; ra, rb: the scales of rows g and g + 8, whose bit k doubles a row's.
__device__ __forceinline__ void operands(const uint32_t* w, int k, uint32_t ra, uint32_t rb, uint32_t (&a)[4]) {
#pragma unroll
    for (int o = 0; o < 4; ++o) {
        const uint32_t v = w[o >> 1];
        const uint32_t q = (o & 1 ? v >> 4 : v) & 0x0F0F0F0Fu, high = mask_of(o & 1 ? v : v << 4);
        const uint32_t wide = mask_of(w[2] << (7 - o)), minus = mask_of(w[2] << (3 - o));
        // a magnitude of 0 to 15 is q itself, those above are 16 + 2 q up to q = 7 and 4 q after it: 2 q + max(16, 2 q)
        const uint32_t twice = q + q, above = twice + (0x10101010u | (twice & high));
        const uint32_t n = ((q & ~wide) | (above & wide)) << (((o & 1 ? rb : ra) >> k) & 1u);
        a[o] = (n ^ minus) + (minus & 0x01010101u);   // no code is a negative zero, so that no byte carries
    }
}
__device__ __forceinline__ float scale_of(uint32_t r) { return __uint_as_float(r & ~15u); }
/// A block's part of an output, short of the weights' power of two: its sum n (on kBias) times s, of 16 significant bits.
__device__ __forceinline__ float part_of(int32_t n, float s) { return __fmaf_rn(__int_as_float(n), s, -kBiasF * s); }

struct Product {
    const uint8_t* w;
    I8Rows x;
    RowsOut y;
    int64_t ld;
    int blocks, tiles, cols;   // a row's blocks of 128 values, the matrix's tiles of 16 rows, the columns
};

/// A few columns, 8 CT at most: the warps take a tile's blocks in turn, the next ones on their way while one computes.
constexpr int kFewBlocks = 82;
template <int CT, int W>
__global__ void __launch_bounds__(32 * W) few_kernel(const Product a) {
    constexpr int T = 32 * W;
    static_assert(T >= 128 * CT, "a thread an output");
    __shared__ float s_part[2][128 * CT][W];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, nb = a.blocks;
    struct Turn {
        uint4 w[3], x[CT][2];
        uint2 r;
        float2 s[CT];
    };
    const auto fetch = [&](Turn& n, int tile, int b) {
        if (b >= nb) return;
        const uint8_t* p = a.w + ((size_t) tile * nb + b) * kTile;
#pragma unroll
        for (int j = 0; j < 3; ++j) n.w[j] = __ldg(reinterpret_cast<const uint4*>(p + 512 * j) + lane);
        n.r.x = __ldg(reinterpret_cast<const uint32_t*>(p + 1536) + g);
        n.r.y = __ldg(reinterpret_cast<const uint32_t*>(p + 1536) + g + 8);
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
                const uint32_t w[12] = {now.w[0].x, now.w[0].y, now.w[0].z, now.w[0].w, now.w[1].x, now.w[1].y,
                                        now.w[1].z, now.w[1].w, now.w[2].x, now.w[2].y, now.w[2].z, now.w[2].w};
                int32_t c[CT][4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t op[4];
                    operands(w + 3 * k, k, now.r.x, now.r.y, op);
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
                            part_of(c[ct][i], i & 1 ? now.s[ct].y : now.s[ct].x) * scale_of(i & 2 ? now.r.y : now.r.x);
            }
            __syncthreads();
            if (tid < 128 * CT)
#pragma unroll
                for (int j = 0; j < W; ++j)
                    if (b0 + j < nb) out = __fadd_rn(out, s_part[turn][tid][j]);
        }
        if (tid < 128 * CT && (tid >> 4) < a.cols) put_row(a.y, (tid >> 4) * a.ld + 16 * tile + (tid & 15), out);
    }
}

/// Many columns: a block computes kRows rows by kCols columns, a warp 64 by 32 of them, 128 values a step. A step's weights
/// are made int8 once for all the columns; the next step's codes and activations are on their way while one computes.
constexpr int kRows128 = 128, kCols = 192, kManyThreads = 384;
struct ManySmem {
    // what a warp reads at once lies together, a bank each: a tile's operands of a group, half a group of eight columns
    alignas(16) uint4 w[kRows128 / 16][4][32];
    alignas(16) uint4 x[2][kCols / 8][2][8][4];
    uint32_t r[kRows128];
};
__global__ void __launch_bounds__(kManyThreads) many_kernel(const Product a) {
    constexpr int MT = 4, NT = 4, WN = kCols / (8 * NT), TR = kRows128 / 16;
    extern __shared__ __align__(16) char smem[];
    ManySmem& S = *reinterpret_cast<ManySmem*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, nb = a.blocks;
    const int tile0 = blockIdx.x * TR, col0 = blockIdx.y * kCols, wm = warp / WN * MT, wc = warp % WN * 8 * NT;
    const bool active = col0 + wc < a.cols, reads = tid < TR * 32 && tile0 + warp < a.tiles;
    uint4 raw[3];
    uint2 rr;
    const auto fetch = [&](int b) {
        if (reads) {
            const uint8_t* p = a.w + ((size_t) (tile0 + warp) * nb + b) * kTile;
#pragma unroll
            for (int j = 0; j < 3; ++j) raw[j] = __ldg(reinterpret_cast<const uint4*>(p + 512 * j) + lane);
            rr.x = __ldg(reinterpret_cast<const uint32_t*>(p + 1536) + g), rr.y = __ldg(reinterpret_cast<const uint32_t*>(p + 1536) + g + 8);
        }
        for (int i = tid; i < kCols * 8; i += kManyThreads) {
            const int c = i >> 3;
            if (col0 + c < a.cols) cp16(&S.x[b & 1][c >> 3][(i >> 2) & 1][c & 7][i & 3], a.x.q + ((size_t) (col0 + c) * nb + b) * 32 + 4 * (i & 7));
        }
        cp_commit();
    };
    int32_t zero[4] = {kBias, kBias, kBias, kBias};
    float acc[MT][NT][4] = {};
    fetch(0);
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        float2 s[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int c = col0 + wc + 8 * n + 2 * t;
            s[n].x = c < a.cols ? __ldg(a.x.s + (size_t) c * nb + b) : 0.f, s[n].y = c + 1 < a.cols ? __ldg(a.x.s + (size_t) (c + 1) * nb + b) : 0.f;
        }
        cp_wait();
        __syncthreads();   // the step before is done with the weights
        if (reads) {
            const uint32_t w[12] = {raw[0].x, raw[0].y, raw[0].z, raw[0].w, raw[1].x, raw[1].y, raw[1].z, raw[1].w, raw[2].x, raw[2].y, raw[2].z, raw[2].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t op[4];
                operands(w + 3 * k, k, rr.x, rr.y, op);
                S.w[warp][k][lane] = make_uint4(op[0], op[1], op[2], op[3]);
            }
            if (t == 0) S.r[warp * 16 + g] = rr.x, S.r[warp * 16 + 8 + g] = rr.y;
        }
        __syncthreads();
        if (b + 1 < nb) fetch(b + 1);
        if (!active) continue;
        uint4 x[NT][2];
#pragma unroll
        for (int n = 0; n < NT; ++n) x[n][0] = S.x[b & 1][wc / 8 + n][0][g][t], x[n][1] = S.x[b & 1][wc / 8 + n][1][g][t];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            int32_t c[NT][4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint4 v = S.w[wm + m][k][lane];
                const uint32_t op[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int n = 0; n < NT; ++n) mma_s8(c[n], op, k & 1 ? x[n][k >> 1].z : x[n][k >> 1].x, k & 1 ? x[n][k >> 1].w : x[n][k >> 1].y, k ? c[n] : zero);
            }
            const float wa = scale_of(S.r[16 * (wm + m) + g]), wb = scale_of(S.r[16 * (wm + m) + 8 + g]);
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][n][i] = __fmaf_rn(part_of(c[n][i], i & 1 ? s[n].y : s[n].x), i & 2 ? wb : wa, acc[m][n][i]);
        }
    }
    if (!active) return;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (tile0 + wm + m >= a.tiles) break;
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = col0 + wc + 8 * n + 2 * t + (i & 1);
                if (c < a.cols) put_row(a.y, c * a.ld + 16 * (tile0 + wm + m) + 8 * (i >> 1) + g, acc[m][n][i]);
            }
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
    const Product a{static_cast<const uint8_t*>(w), x, y, ld ? ld : (int64_t) n, k / 128, n / 16, cols};
    const auto st = (cudaStream_t) stream;
    const auto few = [&]<int CT>() {
        const unsigned grid = (unsigned) std::min(a.tiles, kFewBlocks);
        if (a.blocks % 12 == 0) few_kernel<CT, 12><<<grid, 384, 0, st>>>(a);
        else if (CT > 1 || a.blocks % 8 == 0) few_kernel<CT, 8><<<grid, 256, 0, st>>>(a);
        else if constexpr (CT == 1) few_kernel<CT, 6><<<grid, 192, 0, st>>>(a);
    };
    if (cols <= 8) few.template operator()<1>();
    else if (cols <= 16) few.template operator()<2>();
    else {
        cudaFuncSetAttribute(many_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(ManySmem));
        many_kernel<<<dim3((a.tiles + 7) / 8, (cols + kCols - 1) / kCols), kManyThreads, sizeof(ManySmem), st>>>(a);
    }
    check("mx6_mmvq");
}

}  // namespace granite::models::mistral5
