// src/models/mistral5/kernels/mxfp_mmvq.cu - dense MXFP8 (type 46), MXFP6 and BF16 rows against BF16 activations on tensor
// cores (see include/granite/models/mistral5/kernels.hpp).
//
// The arithmetic: a row tile of 16 weight rows and 16 warps, warp p taking the rows' 32-value blocks u = p + 16 m in
// turn; each block is two k16 MMAs on exact weights (BF16 as stored; E4M3 or E2M3 codes times their block's scale, as
// bf16) and the activations' bf16 values, accumulated in fp32 on one of two chains (m mod 2). An output adds its
// warp's chains, then warps p and p + 8, then those eight as ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7)). The
// column tiles a block takes share the weights it converts, its row tiles the activations it reads, and nothing else,
// so every output is bitwise identical across column counts: a window's row and a prompt chunk's rows get the same
// bits.
#include "granite/models/mistral5/kernels.hpp"

#include "granite/kernels/mx_mma.cuh"
#include "granite/kernels/pdl.hpp"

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
constexpr int kMx6Block = 100;   // MXFP6: 4 UE8M0 scales, then a 24-byte group of 32 E2M3 codes for each
constexpr int kRowsBlock = 16;
enum Rows { kBf16, kMxfp8, kMxfp6 };

constexpr int kWarps = 16;
constexpr int kThreads = 32 * kWarps;
constexpr int kTrunkWidth = 3072, kMlpHalf = 2048, kLatent = 768;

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
template <int F>
__device__ __forceinline__ void mx_operands(const uint8_t* wra, const uint8_t* wrb, int u, int t, const uint16_t* halves,
                                            uint32_t (&a0)[4], uint32_t (&a1)[4]) {
    if constexpr (F == kMxfp6) {
        // a group: four words, then four halves; word t and half t hold, from the low bits, the codes of the
        // group's values 4 t to 4 t + 3 and 16 + 4 t to 19 + 4 t
        const uint8_t* ba = wra + (u >> 2) * kMx6Block;
        const uint8_t* bb = wrb + (u >> 2) * kMx6Block;
        const uint8_t* qa = ba + 4 + 24 * (u & 3);
        const uint8_t* qb = bb + 4 + 24 * (u & 3);
        const uint32_t la = ld_mx_u32(qa + 4 * t), lb = ld_mx_u32(qb + 4 * t);
        const uint32_t ha = __ldg(reinterpret_cast<const uint16_t*>(qa + 16 + 2 * t));
        const uint32_t hb = __ldg(reinterpret_cast<const uint16_t*>(qb + 16 + 2 * t));
        const mxmma::MxScale sa = mxmma::mx6_scale(__ldg(ba + (u & 3))), sb = mxmma::mx6_scale(__ldg(bb + (u & 3)));
        a0[0] = mxmma::e2m3x2_bf16x2(la & 0xFFFu, sa, halves);
        a0[2] = mxmma::e2m3x2_bf16x2((la >> 12) & 0xFFFu, sa, halves);
        a1[0] = mxmma::e2m3x2_bf16x2(((la >> 24) | (ha << 8)) & 0xFFFu, sa, halves);
        a1[2] = mxmma::e2m3x2_bf16x2(ha >> 4, sa, halves);
        a0[1] = mxmma::e2m3x2_bf16x2(lb & 0xFFFu, sb, halves);
        a0[3] = mxmma::e2m3x2_bf16x2((lb >> 12) & 0xFFFu, sb, halves);
        a1[1] = mxmma::e2m3x2_bf16x2(((lb >> 24) | (hb << 8)) & 0xFFFu, sb, halves);
        a1[3] = mxmma::e2m3x2_bf16x2(hb >> 4, sb, halves);
    } else if constexpr (F == kMxfp8) {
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
    } else {
        const uint2* qa = reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 4 * t));
        const uint2* qb = reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 4 * t));
        const uint2 wa0 = __ldg(qa), wa1 = __ldg(qa + 4), wb0 = __ldg(qb), wb1 = __ldg(qb + 4);
        a0[0] = wa0.x, a0[2] = wa0.y, a1[0] = wa1.x, a1[2] = wa1.y;
        a0[1] = wb0.x, a0[3] = wb0.y, a1[1] = wb1.x, a1[3] = wb1.y;
    }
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

/// Rows [row0, row0 + 16 RT) of W (F: MXFP8 blocks, MXFP6 blocks or BF16 values) times columns [col0, col0 + 8 CT) of
/// X (column c's n_in bf16 values at X + c * n_in), written to Y + (col0 + col) * ld + row0 + row. `halves` is
/// mxmma::e2m3_halves() for MXFP6. K > 0: the rows are K values long (n_values is not read), so every warp's turns
/// are known when the kernel is built.
template <int CT, int F, int RT, int K = 0>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ W, const uint16_t* __restrict__ X,
                                              float* __restrict__ Y, int n_values, int ncols, int64_t ld, int row0,
                                              int col0, int tid, float* s_part, const uint16_t* halves) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int n_in = K > 0 ? K : n_values;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb = n_in / 32;
    const int64_t rb = F == kBf16 ? (int64_t) n_in * 2 : (int64_t) n_in / 128 * (F == kMxfp8 ? kMxBlock : kMx6Block);
    const uint8_t* wr[RT];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) wr[rt] = W + (int64_t) (row0 + 16 * rt + g) * rb;
    // the thread's activation column of each tile (B fragment column g), at its values 4 t .. 4 t + 3 of a block's halves
    const uint16_t* xg[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g;
        xg[ct] = cg < ncols ? X + (int64_t) cg * n_in + 4 * t : nullptr;
    }
    float acc[RT][CT][2][4] = {};
    constexpr int kTurns = K > 0 ? (K / 32 + kWarps - 1) / kWarps : 4;   // of a warp, when the row length is fixed
#pragma unroll kTurns
    for (int m = 0; m < (nb + kWarps - 1) / kWarps; ++m) {
        const int u = wp + kWarps * m;
        if (u >= nb) break;   // warp-uniform: the warps past the row's last block
        const int s = m & 1;
        uint32_t a0[RT][4], a1[RT][4];
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) mx_operands<F>(wr[rt], wr[rt] + 8 * rb, u, t, halves, a0[rt], a1[rt]);
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform: the column tiles past the call's columns
            uint2 b0 = make_uint2(0u, 0u), b1 = b0;
            if (xg[ct]) {
                b0 = __ldg(reinterpret_cast<const uint2*>(xg[ct] + 32 * u));
                b1 = __ldg(reinterpret_cast<const uint2*>(xg[ct] + 32 * u + 16));
            }
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                mxmma::mma_bf16_k16(acc[rt][ct][s], a0[rt], b0.x, b0.y, acc[rt][ct][s]);
                mxmma::mma_bf16_k16(acc[rt][ct][s], a1[rt], b1.x, b1.y, acc[rt][ct][s]);
            }
        }
    }
    constexpr int tiles = kReductionTiles<CT>, tile = 8 * kRowsBlock;
    static_assert(CT % tiles == 0 && tiles * tile <= kThreads);
#pragma unroll
    for (int first = 0; first < RT * CT; first += tiles) {
        const int rt = first / CT, ct0 = first % CT;
        if (ct0 > 0 && col0 + 8 * ct0 >= ncols) continue;   // block-uniform
        if (first > 0) __syncthreads();
#pragma unroll
        for (int i = 0; i < tiles; ++i) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
                const int slot = partial_slot<CT>(i * tile + col * kRowsBlock + row);
                s_part[slot * (kWarps + 1) + wp] = __fadd_rn(acc[rt][ct0 + i][0][q], acc[rt][ct0 + i][1][q]);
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
            Y[(int64_t) (col0 + 8 * ct + col) * ld + row0 + 16 * rt + row] = __fadd_rn(r0, r1);
        }
    }
#else
    (void) W; (void) X; (void) Y; (void) n_values; (void) ncols; (void) ld; (void) row0; (void) col0; (void) tid; (void) s_part;
    (void) halves;
    __trap();
#endif
}

/// Rows [16 RT blockIdx.x, + 16 RT) times columns [8 CT blockIdx.y, + 8 CT). K: mx_mmvq_stage's.
template <int CT, int F, int RT, int K = 0>
__global__ void __launch_bounds__(kThreads) mx_mmvq_kernel(const uint8_t* __restrict__ W, const uint16_t* __restrict__ X,
                                                           float* __restrict__ Y, int n_in, int64_t ld, int ncols) {
    __shared__ float s_part[kReductionTiles<CT> * 8 * kRowsBlock * (kWarps + 1)];
    __shared__ uint16_t s_halves[64];
    bk::pdl_launch_dependents();
    if constexpr (F == kMxfp6) {
        static constexpr mxmma::E2m3Halves kHalves = mxmma::e2m3_halves();
        if (threadIdx.x < 64) s_halves[threadIdx.x] = kHalves.v[threadIdx.x];
        __syncthreads();
    }
    bk::pdl_wait();
    int group = (int) blockIdx.x;
    if constexpr (F == kMxfp6 && CT == 4) group += gridDim.x * blockIdx.z;
    mx_mmvq_stage<CT, F, RT, K>(W, X, Y, n_in, ncols, ld, group * kRowsBlock * RT, (int) blockIdx.y * 8 * CT,
                             (int) threadIdx.x, s_part, s_halves);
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

namespace {
// A block converts its rows' weights once for all its column tiles and reads a tile's activations once for all its
// row tiles: more column tiles as the call has more columns, and of those 64 a block takes, half go to a second row
// tile where the weights are the cheaper to make ready (MXFP6 and BF16).
template <int F>
void rows_product(const void* w, const uint16_t* x, float* y, int k, int n, int cols, void* stream, int64_t ld) {
    if (k <= 0 || k % (F == kBf16 ? 32 : 128) || n <= 0 || n % kRowsBlock || cols <= 0 || (ld != 0 && ld < n))
        throw std::invalid_argument("tensor-core row product geometry");
    const auto launch = [&](auto kernel, int tiles, int rt = 1) {
        const int groups = n / (kRowsBlock * rt);
        // Reuse a stripe of weights across activation tiles before advancing to the next stripe.
        constexpr int stripe = 32;
        const bool split = F == kMxfp6 && tiles == 4 && k == 3072 && groups >= 192 &&
                           groups % stripe == 0 && groups / stripe <= 65535;
        const int grid_x = split ? stripe : groups;
        bk::launch_pdl(kernel, dim3(grid_x, (cols + 8 * tiles - 1) / (8 * tiles), groups / grid_x), dim3(kThreads), 0,
                   static_cast<cudaStream_t>(stream), static_cast<const uint8_t*>(w), x, y, k, ld ? ld : (int64_t) n, cols);
    };
    const auto shaped = [&]<int K>() {
        if (cols <= 8) launch(mx_mmvq_kernel<1, F, 1, K>, 1);
        else if (cols <= 16) launch(mx_mmvq_kernel<2, F, 1, K>, 2);
        else if (F != kMxfp8 && n % (2 * kRowsBlock) == 0) launch(mx_mmvq_kernel<4, F, 2, K>, 4, 2);
        else launch(mx_mmvq_kernel<8, F, 1, K>, 8);
    };
    // the trunk's MXFP6 row lengths (the model's width, a card's half of the MLP, the latent) have kernels of their own
    if constexpr (F == kMxfp6) {
        if (k == kTrunkWidth) return shaped.template operator()<kTrunkWidth>();
        if (k == kMlpHalf) return shaped.template operator()<kMlpHalf>();
        if (k == kLatent) return shaped.template operator()<kLatent>();
    }
    shaped.template operator()<0>();
    if (const auto e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
} // namespace

void mxfp8_mmvq(const void* w, const uint16_t* x, float* y, int k, int n, int cols, void* stream, int64_t ld) {
    rows_product<kMxfp8>(w, x, y, k, n, cols, stream, ld);
}
void mxfp6_mmvq(const void* w, const uint16_t* x, float* y, int k, int n, int cols, void* stream, int64_t ld) {
    rows_product<kMxfp6>(w, x, y, k, n, cols, stream, ld);
}
void bf16_mmv(const uint16_t* w, const uint16_t* x, float* y, int k, int n, int cols, void* stream, int64_t ld) {
    rows_product<kBf16>(w, x, y, k, n, cols, stream, ld);
}
} // namespace granite::models::mistral5
