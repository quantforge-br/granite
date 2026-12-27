// src/models/mistral5/kernels/bf16_mmv.cu - dense BF16 rows against BF16 activations on tensor cores (see
// include/granite/models/mistral5/kernels.hpp).
//
// The arithmetic: a block of 64 values is four k16 products accumulated in fp32 from zero, and an output adds its row's
// blocks in order. Both kernels keep that order and the products' operands, so an output's bits depend neither on the
// other columns nor on how many there are.
#include "granite/models/mistral5/kernels.hpp"

#include "granite/kernels/mx_mma.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {
using granite::kernels::mxmma::mma_bf16_k16;

constexpr int kValues = 64;                    // a block's
constexpr int kMostBlocks = 3072 / kValues;    // a row's
constexpr int kTile = 16 * kValues * 2;        // the bytes of the same block of 16 rows

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

struct Products {
    Bf16Part part[kBf16Parts];
    int64_t ld;   // of the outputs; 0: a part's rows
    int k, cols;
};

// The readers' layout: a tile is 16 rows, its blocks one after another. In a block, lane 4 g + t of a warp reads four pieces of
// 16 bytes at 512 j + 16 (4 g + t), product j's operands as the tensor core takes them: values 16 j + 4 t and the next one of
// row g, of row g + 8, then the two after them of each.
__global__ void __launch_bounds__(256) order_kernel(const uint16_t* __restrict__ in, uint8_t* __restrict__ out, int nb) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint16_t* row = in + ((size_t) blockIdx.x * 16 + g) * nb * kValues;
    for (int b = threadIdx.x >> 5; b < nb; b += blockDim.x / 32)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto four = [&](const uint16_t* from) { return *reinterpret_cast<const uint2*>(from + b * kValues + 16 * j + 4 * t); };
            const uint2 lo = four(row), hi = four(row + (size_t) 8 * nb * kValues);
            reinterpret_cast<uint4*>(out + ((size_t) blockIdx.x * nb + b) * kTile + 512 * j)[lane] = make_uint4(lo.x, hi.x, lo.y, hi.y);
        }
}

/// d += a b over 16 values: a piece of the weights', column g's at 4 t.
__device__ __forceinline__ void mma(float (&d)[4], const uint4& w, uint2 x) {
    const uint32_t a[4] = {w.x, w.y, w.z, w.w};
    mma_bf16_k16(d, a, x.x, x.y, d);
}
/// The part of `a` that holds tile `tile` when a tile is `rows` rows, a part's last one maybe fewer; the tile's first row in it.
__device__ __forceinline__ Bf16Part part_of(const Products& a, int rows, int64_t tile, int64_t& row) {
    Bf16Part p = a.part[0];
#pragma unroll
    for (int i = 1; i < kBf16Parts; ++i)
        if (const int64_t n = (p.rows + rows - 1) / rows; tile >= n) tile -= n, p = a.part[i];
    row = tile * rows;
    return p;
}

/// Up to 8 CT columns: a block takes tiles of 16 rows in turn, its warps a tile's blocks of values, the next ones on their way
/// while one computes.
constexpr int kFewWarps = 12;
constexpr int kFewBlocks = 42;   // half of the SMs: the router's and the latent's products run beside the mixer
template <int CT>
__global__ void __launch_bounds__(32 * kFewWarps) few_kernel(const Products a, int tiles) {
    constexpr int W = kFewWarps;
    static_assert(W >= 4 * CT, "a thread an output");
    __shared__ float s_part[2][128 * CT][W];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, nb = a.k / kValues;
    struct Turn {
        uint4 w[4];
        uint2 x[CT][4];
    };
    Bf16Part p, q;
    int64_t row, row_q = 0;
    const auto fetch = [&](Turn& n, const Bf16Part& p, int64_t row, int b) {
        if (b >= nb) return;
        const uint8_t* const at = reinterpret_cast<const uint8_t*>(p.w + row * a.k) + b * kTile;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            n.w[j] = __ldg(reinterpret_cast<const uint4*>(at + 512 * j) + lane);
#pragma unroll
            for (int ct = 0; ct < CT; ++ct)
                n.x[ct][j] = 8 * ct + g < a.cols
                                 ? __ldg(reinterpret_cast<const uint2*>(p.x + (size_t) (8 * ct + g) * a.k + b * kValues + 16 * j + 4 * t))
                                 : make_uint2(0u, 0u);
        }
    };
    Turn next;
    q = part_of(a, 16, blockIdx.x, row_q);
    fetch(next, q, row_q, warp);
    int turn = 0;
#pragma unroll 1
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        p = q, row = row_q;
        const bool another = tile + (int) gridDim.x < tiles;
        if (another) q = part_of(a, 16, tile + gridDim.x, row_q);
        float out = 0.f;
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += W, turn ^= 1) {
            const Turn now = next;
            if (b0 + W < nb) fetch(next, p, row, b0 + W + warp);
            else if (another) fetch(next, q, row_q, warp);
            if (b0 + warp < nb)
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    float c[4] = {};
#pragma unroll
                    for (int j = 0; j < 4; ++j) mma(c, now.w[j], now.x[ct][j]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) s_part[turn][(8 * ct + 2 * t + (i & 1)) * 16 + 8 * (i >> 1) + g][warp] = c[i];
                }
            __syncthreads();
            if (tid < 128 * CT)
#pragma unroll
                for (int k = 0; k < W; ++k)
                    if (b0 + k < nb) out = __fadd_rn(out, s_part[turn][tid][k]);
        }
        if (tid < 128 * CT && (tid >> 4) < a.cols) p.y[(tid >> 4) * (a.ld ? a.ld : p.rows) + row + (tid & 15)] = out;
    }
}

/// Many columns: a block 16 TR rows by kCols columns, a warp 64 rows by 8 NT columns, a block of values a step, the next one's
/// on their way while one computes.
constexpr int kCols = 192;
template <int TR>
struct ManySmem {
    alignas(16) uint4 w[2][TR][kTile / 16];
    alignas(16) uint4 x[2][kCols][kValues / 8];
};
template <int TR, int NT>
constexpr int kManyThreads = 32 * (TR / 4) * (kCols / (8 * NT));
__device__ __forceinline__ void cp16(void* d, const void* s) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t) __cvta_generic_to_shared(d)), "l"(s));
}
template <int TR, int NT>
__global__ void __launch_bounds__(kManyThreads<TR, NT>) many_kernel(const Products a) {
    constexpr int MT = 4, WN = kCols / (8 * NT), R = 16 * TR, T = kManyThreads<TR, NT>, Q = kValues / 8;
    extern __shared__ __align__(16) char smem[];
    ManySmem<TR>& S = *reinterpret_cast<ManySmem<TR>*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, nb = a.k / kValues;
    int64_t row;
    const Bf16Part p = part_of(a, R, blockIdx.x, row);
    const int rows = (int) min((int64_t) R, p.rows - row), col0 = blockIdx.y * kCols, cols = min(kCols, a.cols - col0);
    const int wm = warp / WN * MT, wc = warp % WN * 8 * NT;
    const bool active = wc < cols && 16 * wm < rows;
    // The thread's pieces, from places that move a block a step: of the tiles, and of the columns, whose pieces of 16 bytes turn
    // with the column, so that a warp's reads of eight spread over the banks.
    constexpr int kPieces = kTile / 16, kW = (TR * kPieces + T - 1) / T, kX = (kCols * Q + T - 1) / T;
    static_assert(T % kPieces == 0 && T / Q % 8 == 0);   // a thread's columns turn alike
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(p.w + (row + 16 * (tid / kPieces)) * a.k) + 16 * (tid % kPieces);
    const uint16_t* xp = p.x + (size_t) (col0 + tid / Q) * a.k + 8 * (tid % Q);
    const size_t w_apart = (size_t) 16 * (T / kPieces) * a.k * 2, x_apart = (size_t) (T / Q) * a.k;
    const int w_mine = rows / 16 * kPieces - tid, x_mine = cols * Q - tid;
    uint4 *const wt = &S.w[0][tid / kPieces][tid % kPieces], *const xt = &S.x[0][tid / Q][(tid % Q) ^ (tid / Q & 7)];
    const auto fetch = [&](int buf) {
#pragma unroll
        for (int j = 0; j < kW; ++j)
            if (j * T < w_mine) cp16(wt + (buf * TR + j * (T / kPieces)) * kPieces, wp + j * w_apart);
#pragma unroll
        for (int j = 0; j < kX; ++j)
            if (j * T < x_mine) cp16(xt + (buf * kCols + j * (T / Q)) * Q, xp + j * x_apart);
        asm volatile("cp.async.commit_group;\n" ::);
        wp += kTile, xp += kValues;
    };
    float acc[MT][NT][4] = {};
    fetch(0);
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();   // and the block before is done with
        if (b + 1 < nb) fetch(~b & 1);
        if (!active) continue;
        uint2 x[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                x[n][j] = reinterpret_cast<const uint2*>(S.x[b & 1][wc + 8 * n + g] + ((2 * j + (t >> 1)) ^ g))[t & 1];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float c[NT][4] = {};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 w = S.w[b & 1][wm + m][32 * j + lane];
#pragma unroll
                for (int n = 0; n < NT; ++n) mma(c[n], w, x[n][j]);
            }
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][n][i] = __fadd_rn(acc[m][n][i], c[n][i]);
        }
    }
    if (!active) return;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (16 * (wm + m) >= rows) break;
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = wc + 8 * n + 2 * t + (i & 1);
                if (c < cols) p.y[(size_t) (col0 + c) * (a.ld ? a.ld : p.rows) + row + 16 * (wm + m) + 8 * (i >> 1) + g] = acc[m][n][i];
            }
    }
}

void run(const Products& a, cudaStream_t st) {
    if (a.k <= 0 || a.k % kValues || a.k > kMostBlocks * kValues || a.cols <= 0) throw std::invalid_argument("mistral5 bf16_mmv: the rows' width");
    for (const Bf16Part& p : a.part)
        if (p.rows < 0 || p.rows % 16 || (a.ld && a.ld < p.rows)) throw std::invalid_argument("mistral5 bf16_mmv: a matrix's rows");
    const auto tiles = [&](int rows) {
        int64_t n = 0;
        for (const Bf16Part& p : a.part) n += (p.rows + rows - 1) / rows;
        return (unsigned) n;
    };
    if (!tiles(16)) return;
    const auto few = [&](const Products& p) {
        const int n = tiles(16), blocks = std::min(n, kFewBlocks);
        if (p.cols <= 8) few_kernel<1><<<blocks, 32 * kFewWarps, 0, st>>>(p, n);
        else few_kernel<2><<<blocks, 32 * kFewWarps, 0, st>>>(p, n);
    };
    const auto many = [&]<int TR, int NT>() {
        constexpr auto kernel = many_kernel<TR, NT>;
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(ManySmem<TR>));
        kernel<<<dim3(tiles(16 * TR), (a.cols + kCols - 1) / kCols), kManyThreads<TR, NT>, sizeof(ManySmem<TR>), st>>>(a);
    };
    // Matrices of few rows give many_kernel fewer blocks than the card has SMs: few_kernel takes more columns of them, 16 a launch.
    if (const unsigned launches = (a.cols + 15) / 16; launches == 1 || launches * tiles(16) <= 96) {
        for (int c = 0; c < a.cols; c += 16) {
            Products p = a;
            p.cols = std::min(a.cols - c, 16);
            for (Bf16Part& q : p.part) q.x += (size_t) c * a.k, q.y += c * (a.ld ? a.ld : q.rows);
            few(p);
        }
    } else many.template operator()<8, 4>();
    check("bf16_mmv");
}

}  // namespace

void bf16_order(uint16_t* w, int k, int64_t n, void* scratch, void* stream) {
    if (n <= 0 || n % 16 || k <= 0 || k % kValues) throw std::invalid_argument("mistral5 bf16_order: the matrix's shape");
    order_kernel<<<(unsigned) (n / 16), 256, 0, (cudaStream_t) stream>>>(w, static_cast<uint8_t*>(scratch), k / kValues);
    check("bf16_order");
    if (cudaMemcpyAsync(w, scratch, (size_t) n * k * 2, cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess)
        throw std::runtime_error("mistral5 bf16_order: copy");
}
void bf16_mmv(const uint16_t* w, const uint16_t* x, float* y, int k, int n, int cols, void* stream, int64_t ld) {
    run({{{w, x, y, n}}, ld, k, cols}, static_cast<cudaStream_t>(stream));
}
void bf16_mmv_parts(const Bf16Part (&parts)[kBf16Parts], int k, int cols, void* stream) {
    Products a{{}, 0, k, cols};
    std::copy(std::begin(parts), std::end(parts), a.part);
    run(a, static_cast<cudaStream_t>(stream));
}

}  // namespace granite::models::mistral5
