// src/models/qwen4exp/kernels/bf16_gemm.cu - the prompt path's BF16 products (bf16_gemm.hpp): 64 x 64 output tiles, four
// warps of 32 x 32, K in steps of 32 through two shared-memory stages. x's tile is split into its BF16 hi and lo
// terms as it is staged; every k step runs both terms against the same weight fragment.
#include "granite/models/qwen4exp/kernels/bf16_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp::kernels {
namespace {

constexpr int kBM = 64, kBN = 64, kBK = 32;
constexpr int kStride = kBK + 8;   // bf16 a shared row: ldmatrix's eight rows in distinct banks
constexpr int kThreads = 128;

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
/// Two floats as their BF16 hi terms and lo terms (lo = bf16(x - hi)), each pair packed low half first.
__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat16 h0 = __float2bfloat16_rn(x0), h1 = __float2bfloat16_rn(x1);
    const __nv_bfloat16 l0 = __float2bfloat16_rn(x0 - __bfloat162float(h0)), l1 = __float2bfloat16_rn(x1 - __bfloat162float(h1));
    hi = (uint32_t) __bfloat16_as_ushort(h0) | ((uint32_t) __bfloat16_as_ushort(h1) << 16);
    lo = (uint32_t) __bfloat16_as_ushort(l0) | ((uint32_t) __bfloat16_as_ushort(l1) << 16);
}

__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 load4(const uint16_t* p) {   // FP16
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(reinterpret_cast<const __half2&>(v.x)), b = __half22float2(reinterpret_cast<const __half2&>(v.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

struct Product {
    const uint16_t* w;
    float* y;
    int64_t ldy;
    int n, tiles;
};

template <class X>
__global__ void __launch_bounds__(kThreads) bf16_gemm_kernel(const X* __restrict__ x, int64_t ldx, Product p0,
                                                             Product p1, int K, int T) {
    const bool second = (int) blockIdx.x >= p0.tiles;
    const uint16_t* __restrict__ w = second ? p1.w : p0.w;
    float* __restrict__ y = second ? p1.y : p0.y;
    const int64_t ldy = second ? p1.ldy : p0.ldy;
    const int n = second ? p1.n : p0.n;
    __shared__ __align__(16) uint16_t sHi[2][kBM * kStride];
    __shared__ __align__(16) uint16_t sLo[2][kBM * kStride];
    __shared__ __align__(16) uint16_t sW[2][kBN * kStride];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.y * kBM, j0 = ((int) blockIdx.x - (second ? p0.tiles : 0)) * kBN;
    const int KT = K / kBK;
    // x: 4 float4 a thread (row f / 8, float4 f % 8 of the step's 32 values)
    float4 xr[4];
    const auto load_x = [&](int kt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int f = tid + kThreads * r, row = f >> 3, c4 = f & 7, t = t0 + row;
            xr[r] = t < T ? load4(x + (size_t) t * ldx + (size_t) kt * kBK + 4 * c4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    const auto store_x = [&](int buf) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int f = tid + kThreads * r, row = f >> 3, c4 = f & 7;
            uint32_t h0, l0, h1, l1;
            split2(xr[r].x, xr[r].y, h0, l0);
            split2(xr[r].z, xr[r].w, h1, l1);
            *reinterpret_cast<uint2*>(&sHi[buf][row * kStride + 4 * c4]) = make_uint2(h0, h1);
            *reinterpret_cast<uint2*>(&sLo[buf][row * kStride + 4 * c4]) = make_uint2(l0, l1);
        }
    };
    const auto load_w = [&](int kt, int buf) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int c = tid + kThreads * r, row = c >> 2, part = c & 3, j = j0 + row;
            uint16_t* dst = &sW[buf][row * kStride + 8 * part];
            if (j < n) cp_async16(dst, w + (size_t) j * K + (size_t) kt * kBK + 8 * part);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
    load_w(0, 0);
    load_x(0);
    store_x(0);
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt & 1;
        const bool more = kt + 1 < KT;
        if (more) {
            load_w(kt + 1, buf ^ 1);
            load_x(kt + 1);
        }
#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
            uint32_t ah[2][4], al[2][4], b[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int row = 32 * wm + 16 * mi + (lane & 15), col = kk + 8 * (lane >> 4);
                ldmatrix_x4(ah[mi], &sHi[buf][row * kStride + col]);
                ldmatrix_x4(al[mi], &sLo[buf][row * kStride + col]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int row = 32 * wn + 16 * np + (lane & 7) + 8 * (lane >> 4), col = kk + 8 * ((lane >> 3) & 1);
                ldmatrix_x4(b[np], &sW[buf][row * kStride + col]);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const uint32_t b0 = b[nj >> 1][2 * (nj & 1)], b1 = b[nj >> 1][2 * (nj & 1) + 1];
                    mma_bf16(acc[mi][nj], al[mi], b0, b1);
                    mma_bf16(acc[mi][nj], ah[mi], b0, b1);
                }
        }
        if (more) store_x(buf ^ 1);
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
    }
    // c0, c1: row g, columns 2q, 2q + 1; c2, c3: row g + 8
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = t0 + 32 * wm + 16 * mi + g + 8 * h;
            if (t >= T) continue;
            float* yr = y + (size_t) t * ldy;
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int j = j0 + 32 * wn + 8 * nj + 2 * q;
                if (j < n) yr[j] = acc[mi][nj][2 * h];
                if (j + 1 < n) yr[j + 1] = acc[mi][nj][2 * h + 1];
            }
        }
}

}  // namespace

namespace {

bool bad(const uint16_t* w, const float* y, int64_t n, int64_t ldy) {
    return w == nullptr || y == nullptr || n < 1 || ldy < n || (reinterpret_cast<uintptr_t>(w) & 15) != 0;
}

template <class X>
void launch(const X* x, int64_t ldx, const Product& p0, const Product& p1, int64_t K, int64_t T, void* stream) {
    if (x == nullptr || T < 1 || K < kBK || K % kBK != 0 || ldx < K || ldx % 4 != 0 || (reinterpret_cast<uintptr_t>(x) & 15) != 0 ||
        T > 65535 * kBM)
        throw std::invalid_argument("qwen4exp bf16_gemm: bad arguments");
    const dim3 grid((unsigned) (p0.tiles + p1.tiles), (unsigned) ((T + kBM - 1) / kBM));
    bf16_gemm_kernel<X><<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, ldx, p0, p1, (int) K, (int) T);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("qwen4exp bf16_gemm: ") + cudaGetErrorString(e));
}

}  // namespace

void bf16_gemm(const float* x, int64_t ldx, const uint16_t* w, int64_t n, int64_t K, float* y, int64_t ldy, int64_t T,
               void* stream) {
    if (bad(w, y, n, ldy)) throw std::invalid_argument("qwen4exp bf16_gemm: bad arguments");
    launch(x, ldx, {w, y, ldy, (int) n, (int) ((n + kBN - 1) / kBN)}, {}, K, T, stream);
}

void bf16_gemm_pair(const uint16_t* x, int64_t ldx, const uint16_t* w0, int64_t n0, float* y0, int64_t ldy0, const uint16_t* w1,
                    int64_t n1, float* y1, int64_t ldy1, int64_t K, int64_t T, void* stream) {
    if (bad(w0, y0, n0, ldy0) || bad(w1, y1, n1, ldy1)) throw std::invalid_argument("qwen4exp bf16_gemm_pair: bad arguments");
    launch(x, ldx, {w0, y0, ldy0, (int) n0, (int) ((n0 + kBN - 1) / kBN)},
           {w1, y1, ldy1, (int) n1, (int) ((n1 + kBN - 1) / kBN)}, K, T, stream);
}

}  // namespace granite::models::qwen4exp::kernels
