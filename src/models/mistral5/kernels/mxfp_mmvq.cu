// src/models/mistral5/kernels/mxfp_mmvq.cu - dense MXFP8 (type 46) rows against BF16 activations on tensor cores (see
// include/granite/models/mistral5/kernels.hpp).
//
// The arithmetic: a row tile of 16 weight rows and 16 warps, warp p taking the rows' 32-value blocks u = p + 16 m in
// turn; each block is two k16 MMAs on exact weights (E4M3 codes times their block's scale, as bf16) and the activations'
// bf16 values, accumulated in fp32 on one of two chains (m mod 2). An output adds its warp's chains, then warps p and
// p + 8, then those eight as ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7)). The column tiles a block takes share the
// weights it converts and nothing else, so every output is bitwise identical across column counts: a window's row and a
// prompt chunk's rows get the same bits.
#include "granite/models/mistral5/kernels.hpp"

#include "granite/kernels/mx_mma.cuh"
#include "granite/kernels/pdl.hpp"
#include "share.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace bk = granite::kernels;
namespace mxmma = bk::mxmma;
namespace {

constexpr int kMxBlock = 132;    // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes
constexpr int kRowsBlock = 16;

constexpr int kWarps = 16;
constexpr int kThreads = 32 * kWarps;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
/// A read-only weight word, with a 256-byte L2 prefetch hint: a block walks its rows' codes in order.
__device__ __forceinline__ uint32_t ld_mx_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
/// The thread's operands of block u of rows wra (the thread's row of the first eight) and wrb (of the last eight):
/// a0 for the block's first 16 values, a1 for its last.
__device__ __forceinline__ void mx_operands(const uint8_t* wra, const uint8_t* wrb, int u, int t, uint32_t (&a0)[4],
                                            uint32_t (&a1)[4]) {
    const uint8_t* ba = wra + (u >> 2) * kMxBlock;
    const uint8_t* bb = wrb + (u >> 2) * kMxBlock;
    const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
    const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
    const uint32_t wa0 = ld_mx_u32(qa), wa1 = ld_mx_u32(qa + 16);
    const uint32_t wb0 = ld_mx_u32(qb), wb1 = ld_mx_u32(qb + 16);
    const mxmma::MxScale sa = mxmma::mx_scale(__ldg(ba + (u & 3))), sb = mxmma::mx_scale(__ldg(bb + (u & 3)));
    a0[0] = mxmma::e4m3x2_bf16x2(wa0, sa);
    a0[2] = mxmma::e4m3x2_bf16x2(wa0 >> 16, sa);
    a1[0] = mxmma::e4m3x2_bf16x2(wa1, sa);
    a1[2] = mxmma::e4m3x2_bf16x2(wa1 >> 16, sa);
    a0[1] = mxmma::e4m3x2_bf16x2(wb0, sb);
    a0[3] = mxmma::e4m3x2_bf16x2(wb0 >> 16, sb);
    a1[1] = mxmma::e4m3x2_bf16x2(wb1, sb);
    a1[3] = mxmma::e4m3x2_bf16x2(wb1 >> 16, sb);
}
#endif

// Four 16-by-8 tiles give each thread one output to reduce. Keep the single tile for narrow calls.
template <int CT>
constexpr int kReductionTiles = CT >= 4 ? 4 : 1;

template <int CT>
__device__ __forceinline__ int partial_slot(int idx) {
    // Fold the column pair into the low bits so both the fragment stores and contiguous reads
    // visit distinct banks. The permutation stays within each 128-element tile.
    if constexpr (kReductionTiles<CT> > 1) return idx ^ ((idx >> 2) & 24);
    return idx;
}

/// Rows [16 blockIdx.x, + 16) of W (MXFP8 blocks) times columns [8 CT blockIdx.y, + 8 CT) of X (column c's n_in bf16
/// values at X + c * n_in), written to Y + column * ld + row.
template <int CT>
__global__ void __launch_bounds__(kThreads) mx_mmvq_kernel(const uint8_t* __restrict__ W, const uint16_t* __restrict__ X,
                                                           const RowsOut Y, int n_in, int64_t ld, int ncols) {
    __shared__ float s_part[kReductionTiles<CT> * 8 * kRowsBlock * (kWarps + 1)];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x, row0 = blockIdx.x * kRowsBlock, col0 = blockIdx.y * 8 * CT;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb = n_in / 32;
    const int64_t rb = (int64_t) n_in / 128 * kMxBlock;
    const uint8_t* wr = W + (int64_t) (row0 + g) * rb;
    // the thread's activation column of each tile (B fragment column g), at its values 4 t .. 4 t + 3 of a block's halves
    const uint16_t* xg[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g;
        xg[ct] = cg < ncols ? X + (int64_t) cg * n_in + 4 * t : nullptr;
    }
    float acc[CT][2][4] = {};
#pragma unroll 4
    for (int m = 0; m < (nb + kWarps - 1) / kWarps; ++m) {
        const int u = wp + kWarps * m;
        if (u >= nb) break;   // warp-uniform: the warps past the row's last block
        const int s = m & 1;
        uint32_t a0[4], a1[4];
        mx_operands(wr, wr + 8 * rb, u, t, a0, a1);
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform: the column tiles past the call's columns
            uint2 b0 = make_uint2(0u, 0u), b1 = b0;
            if (xg[ct]) {
                b0 = __ldg(reinterpret_cast<const uint2*>(xg[ct] + 32 * u));
                b1 = __ldg(reinterpret_cast<const uint2*>(xg[ct] + 32 * u + 16));
            }
            mxmma::mma_bf16_k16(acc[ct][s], a0, b0.x, b0.y, acc[ct][s]);
            mxmma::mma_bf16_k16(acc[ct][s], a1, b1.x, b1.y, acc[ct][s]);
        }
    }
    constexpr int tiles = kReductionTiles<CT>, tile = 8 * kRowsBlock;
    static_assert(CT % tiles == 0 && tiles * tile <= kThreads);
#pragma unroll
    for (int ct0 = 0; ct0 < CT; ct0 += tiles) {
        if (ct0 > 0 && col0 + 8 * ct0 >= ncols) break;   // block-uniform
        if (ct0 > 0) __syncthreads();
#pragma unroll
        for (int i = 0; i < tiles; ++i) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
                const int slot = partial_slot<CT>(i * tile + col * kRowsBlock + row);
                s_part[slot * (kWarps + 1) + wp] = __fadd_rn(acc[ct0 + i][0][q], acc[ct0 + i][1][q]);
            }
        }
        __syncthreads();
        if (tid < tiles * tile) {
            const int ct = ct0 + tid / tile;
            const int row = tid % kRowsBlock, col = (tid % tile) / kRowsBlock;
            if (col0 + 8 * ct + col >= ncols) continue;
            const float* p = s_part + partial_slot<CT>(tid) * (kWarps + 1);
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) wv[w] = __fadd_rn(p[w], p[8 + w]);
            const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
            const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
            put_row(Y, (int64_t) (col0 + 8 * ct + col) * ld + row0 + row, __fadd_rn(r0, r1));
        }
    }
#else
    (void) W; (void) X; (void) Y; (void) n_in; (void) ld; (void) ncols; (void) s_part;
    __trap();
#endif
}

__global__ void bf16_rows_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i]));
}

} // namespace

void bf16_rows(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(bf16_rows_kernel, dim3((unsigned) std::min<int64_t>((n + 255) / 256, 4096)), dim3(256), 0,
               static_cast<cudaStream_t>(stream), x, y, n);
    if (const auto e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// A block converts its rows' weights once for all its column tiles: more of them as the call has more columns.
void mxfp8_mmvq(const void* w, const uint16_t* x, RowsOut y, int k, int n, int cols, void* stream, int64_t ld) {
    if (k <= 0 || k % 128 || n <= 0 || n % kRowsBlock || cols <= 0 || (ld != 0 && ld < n))
        throw std::invalid_argument("mxfp8_mmvq geometry");
    const auto launch = [&]<int CT>() {
        bk::launch_pdl(mx_mmvq_kernel<CT>, dim3(n / kRowsBlock, (cols + 8 * CT - 1) / (8 * CT)), dim3(kThreads), 0,
                       static_cast<cudaStream_t>(stream), static_cast<const uint8_t*>(w), x, y, k, ld ? ld : (int64_t) n, cols);
    };
    if (cols <= 8) launch.template operator()<1>();
    else if (cols <= 16) launch.template operator()<2>();
    else launch.template operator()<8>();
    if (const auto e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
} // namespace granite::models::mistral5
