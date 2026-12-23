// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "granite/kernels/native_mmvq.hpp"
#include "granite/kernels/dp4a.hpp"
#include "granite/kernels/pdl.hpp"
#include "granite/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::kernels {
namespace {

constexpr int Q8K = 32;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    }
    return x;
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_quantize_q8_1_kernel(const float* __restrict__ x,
                                           Q81Block* __restrict__ y, int n_in) {
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_swiglu_quantize_q8_1_kernel(const float* __restrict__ gate,
                                                   const float* __restrict__ up,
                                                   Q81Block* __restrict__ y, int n_in) {
    pdl_launch_dependents();
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float gi = gate[i];
    const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

// Q8_0's 34-byte stride gives alternate blocks only two-byte alignment: a pair of 16-bit loads, combined little-endian.
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

// Q8_0 1-warp-per-row kernel (WARPS = 4 rows per 128-thread block): each lane owns one full 32-element Q8_0 block
// per iteration (kbx = lane, lane + 32, ...) with 8 DP4As, one float scale, zero inner-loop shuffles, zero shared
// memory and zero __syncthreads(). First block's weights preload before pdl_wait; dependents launch immediately.
// Matches q80_mma_body (1x unmasked mma.sync.m16n8k32.s8) BITWISE across all NCOLS = 1..8 and all n_in.
template<int NCOLS>
__device__ __forceinline__ void small_q80_body(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                               float* __restrict__ y, float* __restrict__ y2, int n_in, int n_out, int ldy,
                                               int bx) {
    const int lane = int(threadIdx.x);
    const int row = WARPS * bx + int(threadIdx.y);
    const int blocks_per_row = n_in / 32;
    const int x_stride = blocks_per_row;
    const bool valid_row = row < n_out;
    const Q80Block* w_row = valid_row ? (w + std::size_t(row) * blocks_per_row) : nullptr;

    // Preload the first block per lane (kbx = lane) before pdl_wait (weights are constant)
    int a0[8];
    float d0 = 0.0f;
    const bool has0 = valid_row && lane < blocks_per_row;
    if (has0) {
        const Q80Block* b = w_row + lane;
#pragma unroll
        for (int q = 0; q < 8; ++q) a0[q] = load_int_b2(b->qs, q);
        d0 = b->d;
    }
    pdl_launch_dependents();
    pdl_wait();
    if (!valid_row) return;

    float tmp[NCOLS] = {};
    if (has0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* xj = x + std::size_t(j) * x_stride + lane;
            const int* u = reinterpret_cast<const int*>(xj->qs);
            int sumi = 0;
#pragma unroll
            for (int q = 0; q < 8; ++q) sumi = DP4A(a0[q], u[q], sumi);
            tmp[j] = fmaf(d0 * __low2float(xj->ds), float(sumi), tmp[j]);
        }
    }
    for (int kbx = lane + WARP; kbx < blocks_per_row; kbx += WARP) {
        const Q80Block* b = w_row + kbx;
        int a[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) a[q] = load_int_b2(b->qs, q);
        const float d = b->d;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* xj = x + std::size_t(j) * x_stride + kbx;
            const int* u = reinterpret_cast<const int*>(xj->qs);
            int sumi = 0;
#pragma unroll
            for (int q = 0; q < 8; ++q) sumi = DP4A(a[q], u[q], sumi);
            tmp[j] = fmaf(d * __low2float(xj->ds), float(sumi), tmp[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        tmp[j] = warp_sum(tmp[j]);
        if (lane == 0) {
            y[std::size_t(j) * ldy + row] = tmp[j];
            if (y2) y2[std::size_t(j) * ldy + row] = tmp[j];
        }
    }
}

template<int NCOLS>
__launch_bounds__(WARPS * WARP, NCOLS <= 4 ? 8 : 4)
__global__ void native_small_q80_kernel(const Q80Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    small_q80_body<NCOLS>(w, x, y, nullptr, n_in, n_out, n_out, int(blockIdx.x));
}

// A segmented launch: up to kQ80Segments row ranges of one matrix, each with its own input and output, the blocks of
// segment i after those of the segments before it. Each block runs as block (its index - the segment's first) of the
// segment's own launch, so every output is that launch's bits.
struct SegArgs {
    int end[kQ80Segments];                                   // a segment's last block + 1, cumulative
    int row0[kQ80Segments], n_out[kQ80Segments], ld[kQ80Segments];   // its first row in the matrix, its rows, its stride
    const Q81Block* x[kQ80Segments];
    float *y[kQ80Segments], *y2[kQ80Segments];   // y2: also there (null: not)
};
struct SegPick {
    int bx, row0, n_out, ld;
    const Q81Block* x;
    float *y, *y2;
};
// constant indices only, so the arguments stay in the parameter bank
__device__ __forceinline__ SegPick seg_pick(const SegArgs& a) {
    const int b = int(blockIdx.x);
    SegPick p{b, a.row0[0], a.n_out[0], a.ld[0], a.x[0], a.y[0], a.y2[0]};
#pragma unroll
    for (int i = 1; i < kQ80Segments; ++i)
        if (b >= a.end[i - 1]) p = {b - a.end[i - 1], a.row0[i], a.n_out[i], a.ld[i], a.x[i], a.y[i], a.y2[i]};
    return p;
}

template<int NCOLS>
__launch_bounds__(WARPS * WARP, NCOLS <= 4 ? 8 : 4)
__global__ void native_small_q80_seg_kernel(const Q80Block* __restrict__ w, SegArgs a, int n_in) {
    const SegPick p = seg_pick(a);
    small_q80_body<NCOLS>(w + std::size_t(p.row0) * (n_in / 32), p.x, p.y, p.y2, n_in, p.n_out, p.ld, p.bx);
}

// ---------------------------------------------------------------- Q8_0 columns on int8 tensor cores
// The one-row layout (native_small_q80_kernel) reduces the four 8-value
// integer dots of each 32-element block kbx across its four consecutive lanes (L = 4 w .. 4 w + 3) and adds
// d_w * d_x * float(sumi_32) only on lane 4 w (lanes 4 w + 1..3 hold 0), then warp 0 adds warps 1, 2, 3 in order,
// then warp_sum's butterfly.  Each 32-value integer dot is exact whichever instruction computes it, so one unmasked
// mma.sync m16n8k32 s8 computes the full block for 16 rows x 8 columns in a single MMA.  Here warp w takes the chains
// c = kbx % 32 with c % 8 == w (reference lanes L = 4 w of the four reference warps y = c / 8); it adds a chain's
// terms in ascending kbx exactly as the reference thread does, folds the four y in order, and the block replays the
// 8-way butterfly (steps 16, 8, 4; steps 2, 1 add +0.0f) for every (row, column).  So every column is BITWISE a
// one-column call's (mmvq_multi_parity checks it).
//
// A block owns 16 rows.  Blocks 8 G .. 8 G + 7 of those rows (272 bytes, 16-byte aligned when the rows are) and the
// columns' eight q8_1 blocks there are one ring slot, and warp w takes block 8 G + w of it: the slots go G = y, y + 4,
// ... for y = 0..3, which is every warp's chain y in order, cp.async'd kQmStages - 1 slots ahead.
constexpr int MAX_NCOLS = 8;
constexpr int kMvColWords = 76;       // a staged column: eight 9-word q8_1 blocks, padded so the B loads hit 32 banks
constexpr int kQmStages = 4;
constexpr int kQmRowBytes = 8 * 34;   // a staged row: 68 words, so rows g = 0..7 of an A load hit 32 banks
constexpr int kQmWBytes = 16 * kQmRowBytes;
constexpr int kQmSlot = kQmWBytes + MAX_NCOLS * kMvColWords * 4;
static_assert(sizeof(Q80Block) == 34 && kQmRowBytes % 16 == 0 && kQmSlot % 16 == 0, "the slots stay 16-byte aligned");
static_assert(MAX_NCOLS * 16 * 9 * 4 <= kQmStages * kQmSlot, "the partial sums reuse the ring");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template<int N> __device__ __forceinline__ void mv_cp(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src), "n"(N) : "memory");
}
__device__ __forceinline__ void qm_cp_cg(void* dst, const void* src) {   // 16 bytes, past L1
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src) : "memory");
}
__device__ __forceinline__ void mv_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void mv_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
// d = A (16 x 32 s8, row) * B (32 x 8 s8, col), C = 0: the exact int32 dots
__device__ __forceinline__ void mv_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
#endif

// The next slot in chain order: G + 4 in the same chains, else the next chains' first.
__device__ __forceinline__ int qm_next(int G, int ng) { return G + 4 < ng ? G + 4 : (G & 3) + 1; }

__device__ __forceinline__ void q80_mma_body(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                             float* __restrict__ y, float* __restrict__ y2, int n_in, int n_out, int ldy,
                                             int ncols, int bx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_qm[kQmStages * kQmSlot];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = bx * 16, nb = n_in / 32, ng = nb / 8;
    // this thread's 16-byte pieces of a slot, the same in every slot (slot G's are 272 G or 288 G bytes on): piece tid
    // of the weights (row tid / 17), pieces 256.. for the first 16 threads (row 15's 1..16), and of activation column
    // tid / 18 piece tid % 18.  Rows past n_out stage a valid row, never stored.
    static_assert(16 * 17 == 256 + 16 && 15 * 17 == 255, "the weight pieces past 256 are row 15's");
    const size_t row_bytes = (size_t) nb * 34, col_bytes = (size_t) nb * 36;
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(w);
    const int wr0 = tid / 17, wc0 = tid - 17 * wr0, wc1 = tid + 1;
    const bool w1 = tid < 16;
    const uint8_t* ws0 = wb + (size_t) min(row0 + wr0, n_out - 1) * row_bytes + 16 * wc0;
    const uint8_t* ws1 = wb + (size_t) min(row0 + 15, n_out - 1) * row_bytes + 16 * wc1;
    const int wo0 = wr0 * kQmRowBytes + 16 * wc0, wo1 = 15 * kQmRowBytes + 16 * wc1;
    const int xc = tid / 18, xp = tid - 18 * xc;
    const bool xm = xc < ncols;
    const uint8_t* xs = reinterpret_cast<const uint8_t*>(x) + (size_t) min(xc, ncols - 1) * col_bytes + 16 * xp;
    const int xo = kQmWBytes + xc * (kMvColWords * 4) + 16 * xp;
    auto issue_w = [&](int gs, int sl) {
        uint8_t* d = s_qm + sl * kQmSlot;
        qm_cp_cg(d + wo0, ws0 + gs * kQmRowBytes);
        if (w1) qm_cp_cg(d + wo1, ws1 + gs * kQmRowBytes);
    };
    auto issue_x = [&](int gs, int sl) {
        if (xm) mv_cp<16>(s_qm + sl * kQmSlot + xo, xs + gs * 8 * 36);
    };
    // weights (constant) before pdl_wait, activations after it; group 0 holds all of the first weights
    int G = 0;
#pragma unroll
    for (int p = 0; p < kQmStages - 1; ++p) {
        if (p < ng) issue_w(G, p);
        G = qm_next(G, ng);
    }
    pdl_launch_dependents();
    pdl_wait();
    G = 0;
#pragma unroll
    for (int p = 0; p < kQmStages - 1; ++p) {
        if (p < ng) issue_x(G, p);
        G = qm_next(G, ng);
        mv_commit();
    }
    int i = 0;   // slots consumed; G is the slot i + kQmStages - 1's
    auto block = [&](const uint8_t* slot, float (&acc)[4]) {
        const uint8_t* ra = slot + g * kQmRowBytes + 34 * wp;   // row g's block 8 G + wp, then row g + 8's
        const uint8_t* rb = ra + 8 * kQmRowBytes;
        const int a0 = load_int_b2(ra + 2, t), a2 = load_int_b2(ra + 2, 4 + t);
        const int a1 = load_int_b2(rb + 2, t), a3 = load_int_b2(rb + 2, 4 + t);
        const float da = __half2float(*reinterpret_cast<const half*>(ra));
        const float db = __half2float(*reinterpret_cast<const half*>(rb));
        const uint32_t* sx = reinterpret_cast<const uint32_t*>(slot + kQmWBytes);
        uint32_t b0 = 0, b1 = 0;
        if (g < ncols) {
            const uint32_t* xp = sx + g * kMvColWords + 9 * wp;
            b0 = xp[1 + t];
            b1 = xp[5 + t];
        }
        const float dx0 =
            2 * t < ncols ? __low2float(*reinterpret_cast<const half2*>(sx + (2 * t) * kMvColWords + 9 * wp)) : 0.0f;
        const float dx1 = 2 * t + 1 < ncols
                              ? __low2float(*reinterpret_cast<const half2*>(sx + (2 * t + 1) * kMvColWords + 9 * wp))
                              : 0.0f;
        const uint32_t m[4] = {(uint32_t) a0, (uint32_t) a1, (uint32_t) a2, (uint32_t) a3};
        int si[4];
        mv_mma(si, m, b0, b1);
        acc[0] = fmaf(da * dx0, float(si[0]), acc[0]);
        acc[1] = fmaf(da * dx1, float(si[1]), acc[1]);
        acc[2] = fmaf(db * dx0, float(si[2]), acc[2]);
        acc[3] = fmaf(db * dx1, float(si[3]), acc[3]);
    };
    float v0[4], v1[4];
#pragma unroll
    for (int yy = 0; yy < 4; ++yy) {   // chain c = 8 yy + wp: its blocks in slots G = yy, yy + 4, ...
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int gg = yy; gg < ng; gg += 4) {
            mv_wait<kQmStages - 2>();   // slot i is here (this thread's copies) ...
            __syncthreads();            // ... and everyone's; slot (i - 1) % kQmStages is free again
            if (i + kQmStages - 1 < ng) {
                const int sl = (i + kQmStages - 1) % kQmStages;
                issue_w(G, sl);
                issue_x(G, sl);
                G = qm_next(G, ng);
            }
            mv_commit();
            block(s_qm + (i % kQmStages) * kQmSlot, acc);
            ++i;
        }
        // Butterfly step 16 across c = 8 yy + wp: pair yy=0 with yy=2 (v0), and yy=1 with yy=3 (v1)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (yy == 0) v0[q] = acc[q];
            else if (yy == 1) v1[q] = acc[q];
            else if (yy == 2) v0[q] += acc[q];
            else v1[q] += acc[q];
        }
    }
    mv_wait<0>();
    __syncthreads();
    float* s_part = reinterpret_cast<float*>(s_qm);   // warp wp's sum at [column][row][wp] (stride 9: bank-conflict free)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int row = g + 8 * (q >> 1), col = 2 * t + (q & 1);
        // Butterfly step 8: combine (yy=0,2) and (yy=1,3)
        s_part[(col * 16 + row) * 9 + wp] = v0[q] + v1[q];
    }
    __syncthreads();
    if (tid < 16 * ncols) {   // warp_sum's butterfly steps 4, 2, 1 over wp = 0..7
        const int row = tid % 16, col = tid / 16;
        const float* p = s_part + (col * 16 + row) * 9;
        const float r4_0 = p[0] + p[4], r4_1 = p[1] + p[5], r4_2 = p[2] + p[6], r4_3 = p[3] + p[7];
        const float r2a = r4_0 + r4_2, r2b = r4_1 + r4_3;
        const float out = r2a + r2b;
        if (row0 + row < n_out) {
            y[(size_t) col * ldy + row0 + row] = out;
            if (y2) y2[(size_t) col * ldy + row0 + row] = out;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

__global__ void __launch_bounds__(256) native_q80_mma_kernel(const Q80Block* __restrict__ w,
                                                             const Q81Block* __restrict__ x, float* __restrict__ y,
                                                             int n_in, int n_out, int ncols) {
    q80_mma_body(w, x, y, nullptr, n_in, n_out, n_out, ncols, int(blockIdx.x));
}

__global__ void __launch_bounds__(256) native_q80_mma_seg_kernel(const Q80Block* __restrict__ w, SegArgs a, int n_in,
                                                                 int ncols) {
    const SegPick p = seg_pick(a);
    q80_mma_body(w + std::size_t(p.row0) * (n_in / 32), p.x, p.y, p.y2, n_in, p.n_out, p.ld, ncols, p.bx);
}

// The current device's SM count if it runs the tensor-core kernels (int8 MMA, with device code for them in this build),
// else 0; per device
int mmvq_mma_sms() {
    static int known[64] = {};   // 0 unknown, -1 no, else the SM count
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    if (known[dev] == 0) {
        int major = 0, sms = 0;
        cudaFuncAttributes f1{}, f2{};
        const bool q = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                       cudaFuncGetAttributes(&f1, native_q80_mma_kernel) == cudaSuccess &&
                       cudaFuncGetAttributes(&f2, native_q80_mma_seg_kernel) == cudaSuccess;
        if (!q) (void) cudaGetLastError();
        known[dev] = q && major >= 8 && f1.ptxVersion >= 80 && f2.ptxVersion >= 80 && sms > 0
                         ? sms : -1;
    }
    return known[dev] > 0 ? known[dev] : 0;
}

// The slots are 16-byte copies: rows of a multiple of 8 blocks, and weights and activations 16-byte aligned.
bool q80_mma_fits(const void* weights, const void* x_q8_1, int n_in) {
    return n_in % 256 == 0 && (reinterpret_cast<std::uintptr_t>(weights) & 15) == 0 &&
           (reinterpret_cast<std::uintptr_t>(x_q8_1) & 15) == 0;
}

// The columns and the 32-element blocks a row from which a Q8_0 product runs on the tensor cores (at 2-3 columns the
// one-row layout is as fast)
constexpr int kQ80MmaMinCols = 4;
constexpr int kQ80MmaMinBlocks = 32;

bool launch_q80_mma(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (ncols < kQ80MmaMinCols || n_in / 32 < kQ80MmaMinBlocks || mmvq_mma_sms() == 0 || !q80_mma_fits(weights, x_q8_1, n_in))
        return false;
    launch_pdl(native_q80_mma_kernel, dim3(unsigned((n_out + 15) / 16)), dim3(256), 0, s,
               static_cast<const Q80Block*>(weights), static_cast<const Q81Block*>(x_q8_1), y, n_in, n_out, ncols);
    return true;
}

void validate_shape(int n_in, int ncols) {
    if (n_in <= 0 || n_in % Q8K != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by 32");
    }
    if (ncols < 1 || ncols > MAX_NCOLS) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8 (ncols " + std::to_string(ncols) + ", n_in " + std::to_string(n_in) + ")");
}
// The q8_1 quantizers take as many columns as the int8-row products do: every 32-element block is its own.
constexpr int MAX_QUANT_NCOLS = 320;
void validate_quant_shape(int n_in, int ncols) {
    if (n_in <= 0 || n_in % Q8K != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by 32");
    }
    if (ncols < 1 || ncols > MAX_QUANT_NCOLS) {
        throw std::invalid_argument("native q8_1 quantize requires 1 <= ncols <= 320 (ncols " + std::to_string(ncols) + ", n_in " + std::to_string(n_in) + ")");
    }
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + cudaGetErrorString(error));
    }
}

} // namespace

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_quant_shape(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_quant_shape(n_in, ncols);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream), x,
               static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_quant_shape(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_swiglu_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream),
               gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    if (!launch_q80_mma(weights, x_q8_1, y, n_in, n_out, ncols, s)) {
        const auto* w = static_cast<const Q80Block*>(weights);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        const dim3 grid{unsigned((std::size_t(n_out) + WARPS - 1) / WARPS)}, threads(WARP, WARPS);
        switch (ncols) {
        case 1: launch_pdl(native_small_q80_kernel<1>, grid, threads, 0, s, w, x, y, n_in, n_out); break;
        case 2: launch_pdl(native_small_q80_kernel<2>, grid, threads, 0, s, w, x, y, n_in, n_out); break;
        case 3: launch_pdl(native_small_q80_kernel<3>, grid, threads, 0, s, w, x, y, n_in, n_out); break;
        case 4: launch_pdl(native_small_q80_kernel<4>, grid, threads, 0, s, w, x, y, n_in, n_out); break;
        case 5: launch_pdl(native_small_q80_kernel<5>, grid, threads, 0, s, w, x, y, n_in, n_out); break;
        case 6: launch_pdl(native_small_q80_kernel<6>, grid, threads, 0, s, w, x, y, n_in, n_out); break;
        case 7: launch_pdl(native_small_q80_kernel<7>, grid, threads, 0, s, w, x, y, n_in, n_out); break;
        default: launch_pdl(native_small_q80_kernel<8>, grid, threads, 0, s, w, x, y, n_in, n_out); break;
        }
    }
    launch_check();
}

void native_q8_0_mmvq_segments(const void* weights, const Q80Segments& seg, int n_in, int ncols, void* stream) {
    if (seg.n < 1 || seg.n > kQ80Segments) throw std::invalid_argument("native_q8_0_mmvq_segments takes 1 to 8 segments");
    validate_shape(n_in, ncols);
    validate_pointer(weights);
    validate_stream(stream);
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t row_bytes = std::size_t(n_in / 32) * sizeof(Q80Block);
    const auto ld_of = [&](int i) { return seg.ld[i] != 0 ? seg.ld[i] : seg.n_out[i]; };
    const auto separate = [&] {
        for (int i = 0; i < seg.n; ++i) {
            if (ncols > 1 && ld_of(i) != seg.n_out[i])
                throw std::invalid_argument("native_q8_0_mmvq_segments: a strided segment's shape runs on another kernel");
            if (seg.y2[i]) throw std::invalid_argument("native_q8_0_mmvq_segments: a second output's shape runs on another kernel");
            native_q8_0_mmvq(static_cast<const uint8_t*>(weights) + seg.row0[i] * row_bytes, seg.x[i], seg.y[i], n_in,
                             seg.n_out[i], ncols, stream);
        }
    };
    // the kernel each segment's own call takes (native_q8_0_mmvq): one launch only where they all take the
    // one-row layout of the same kernel. A second output takes the 16-row one at any column count (the same bits): its
    // stores are 16 rows' a column, where the one-row kernel's are a row's (another card's memory takes each as a write).
    bool mma = false;
    for (int i = 0; i < seg.n; ++i) {
        validate_pointer(seg.x[i]);
        validate_pointer(seg.y[i]);
        if (seg.y2[i]) validate_pointer(seg.y2[i]);
        if (seg.n_out[i] <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        if (ld_of(i) < seg.n_out[i]) throw std::invalid_argument("native_q8_0_mmvq_segments: a stride below the rows");
        const bool m = mmvq_mma_sms() != 0 && (ncols >= kQ80MmaMinCols || seg.y2[i]) &&
                       q80_mma_fits(static_cast<const uint8_t*>(weights) + seg.row0[i] * row_bytes, seg.x[i], n_in);
        if (i == 0) mma = m;
        else if (m != mma) return separate();
    }
    if (mma && n_in / 32 < kQ80MmaMinBlocks) return separate();
    const int rows_a_block = mma ? 16 : WARPS;
    SegArgs a{};
    int end = 0;
    for (int i = 0; i < kQ80Segments; ++i) {
        const int k = i < seg.n ? i : seg.n - 1;   // past the last segment: an empty copy of it
        if (i < seg.n) end += (seg.n_out[i] + rows_a_block - 1) / rows_a_block;
        a.end[i] = end;
        a.row0[i] = seg.row0[k];
        a.n_out[i] = seg.n_out[k];
        a.ld[i] = ld_of(k);
        a.x[i] = static_cast<const Q81Block*>(seg.x[k]);
        a.y[i] = seg.y[k];
        a.y2[i] = seg.y2[k];
    }
    const dim3 grid{unsigned(end)}, threads(WARP, WARPS);
    if (mma) {
        launch_pdl(native_q80_mma_seg_kernel, grid, dim3(256), 0, s, w, a, n_in, ncols);
    } else {
        switch (ncols) {
        case 1: launch_pdl(native_small_q80_seg_kernel<1>, grid, threads, 0, s, w, a, n_in); break;
        case 2: launch_pdl(native_small_q80_seg_kernel<2>, grid, threads, 0, s, w, a, n_in); break;
        case 3: launch_pdl(native_small_q80_seg_kernel<3>, grid, threads, 0, s, w, a, n_in); break;
        case 4: launch_pdl(native_small_q80_seg_kernel<4>, grid, threads, 0, s, w, a, n_in); break;
        case 5: launch_pdl(native_small_q80_seg_kernel<5>, grid, threads, 0, s, w, a, n_in); break;
        case 6: launch_pdl(native_small_q80_seg_kernel<6>, grid, threads, 0, s, w, a, n_in); break;
        case 7: launch_pdl(native_small_q80_seg_kernel<7>, grid, threads, 0, s, w, a, n_in); break;
        default: launch_pdl(native_small_q80_seg_kernel<8>, grid, threads, 0, s, w, a, n_in); break;
        }
    }
    launch_check();
}

} // namespace granite::kernels
