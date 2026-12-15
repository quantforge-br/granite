#include "granite/kernels/bf16_gemv.hpp"
#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace granite::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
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
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in) {
    pdl_wait();
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32) partials[t] = 0.0f;
        __syncthreads();
    }
    float acc = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// the same kernel for up to 8 activation rows - the weight row is read ONCE and every
// token keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same warp
// and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.
template <int BLOCK_SIZE, int NT>
__global__ void bf16_f32_mmvf_multi_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* __restrict__ y, int64_t ldy, int n_in, int n_tok) {
    pdl_wait();
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[NT][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
        __syncthreads();
    }
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (k < n_tok) {
                const float2 input = reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair];
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (k < n_tok) y[(size_t) k * ldy + blockIdx.x] = acc[k];
}

// P (a power of two, at most 32) items a lane, each summed over the warp by mmvf_warp_sum's xor tree: the tree's first
// steps run per item while the items outnumber the lanes' halves, then every step halves the items (each lane keeps one
// half, sends the other to its xor partner, and adds what comes back), a shuffle an item instead of five.  Every sum adds
// the same two partial values in the same tree, so each item is bit-identical to mmvf_warp_sum's.  Lane l ends with item
// (l & (P - 1)).
template <int P>
__device__ __forceinline__ float mmvf_warp_scatter(float (&a)[P]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 16; off >= P; off >>= 1)
#pragma unroll
        for (int i = 0; i < P; ++i) a[i] += __shfl_xor_sync(0xffffffffu, a[i], off, 32);
#pragma unroll
    for (int half = P / 2; half >= 1; half >>= 1) {
        const bool up = (lane & half) != 0;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float mine = up ? a[i + half] : a[i];
            const float other = up ? a[i] : a[i + half];
            a[i] = mine + __shfl_xor_sync(0xffffffffu, other, half, 32);
        }
    }
    return a[0];
}

// bf16_f32_mmvf_multi_kernel over two matrices of the same input width as one: rows [0, n0) are w0's into y0, rows
// [n0, n0 + n1) w1's into y1, R rows a block, NT tokens a block (grid.y the token tiles).  Each (row, token) keeps the
// single-row kernel's order exactly, so every output is bit-identical to its own bf16_f32_mmvf_kernel launch.
template <int BLOCK_SIZE, int NT, int R>
__global__ void bf16_f32_mmvf_pair_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w0,
                                         float* __restrict__ y0, int64_t ldy0, int n0, const uint16_t* __restrict__ w1,
                                         float* __restrict__ y1, int64_t ldy1, int n1, int n_in, int n_tok) {
    const int t = threadIdx.x;
    const int r0 = blockIdx.x * R, k0 = blockIdx.y * NT;
    x += (size_t) k0 * ldx;
    n_tok = min(n_tok - k0, NT);
    const int n_out = n0 + n1;
    const uint32_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int g = min(r0 + r, n_out - 1);
        wr[r] = reinterpret_cast<const uint32_t*>(g < n0 ? w0 + (size_t) g * n_in : w1 + (size_t) (g - n0) * n_in);
    }
    // the weights are constant data: each row's first pair is staged and the rest are pulled into L2 before pdl_wait, so
    // the rows' bytes arrive during the previous kernel's tail
    const int npairs = n_in / 2;
    uint32_t first_weight[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        first_weight[r] = t < npairs ? wr[r][t] : 0u;
        for (int pair = t + BLOCK_SIZE; pair < npairs; pair += BLOCK_SIZE)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(wr[r] + pair));
    }
    pdl_wait();
    __shared__ float partials[R][NT][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t] = 0.0f;
        __syncthreads();
    }
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    for (int pair = t; pair < npairs; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[k] = k < n_tok ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair] : make_float2(0.f, 0.f);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r0 + r >= n_out) break;
            const uint32_t weight = pair == t ? first_weight[r] : wr[r][pair];
            const float a = f32_from_bf16((uint16_t) weight), b = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r][k] = __fmaf_rn(a, in[k].x, acc[r][k]);
                acc[r][k] = __fmaf_rn(b, in[k].y, acc[r][k]);
            }
        }
    }
    constexpr int P = R * NT;
    static_assert(P <= 32 && (P & (P - 1)) == 0, "the items of a block reduce as one warp's scatter");
    float* flat = &acc[0][0];
    float sum = mmvf_warp_scatter<P>(*reinterpret_cast<float(*)[P]>(flat));
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) < P) (&partials[0][0][0])[((t & 31) * 32) + t / 32] = sum;
        __syncthreads();
        if (t < 32) {
            float p[P];
#pragma unroll
            for (int i = 0; i < P; ++i) p[i] = (&partials[0][0][0])[i * 32 + t];
            sum = mmvf_warp_scatter<P>(p);
        }
    }
    if (t < P) {
        const int r = t / NT, k = t % NT;
        const int g = r0 + r;
        if (g < n_out && k < n_tok) {
            if (g < n0) y0[(size_t) (k0 + k) * ldy0 + g] = sum;
            else y1[(size_t) (k0 + k) * ldy1 + (g - n0)] = sum;
        }
    }
}

// The four pairs of each thread are known at this width. Sum each warp's contribution in the usual order,
// then give a group of eight lanes the eight warp sums. Only the final three steps have two nonzero inputs.
template<int NT, int R>
__device__ __forceinline__ void mmvf_pair_tile(int row, const float* x, int64_t ldx, const uint16_t* w0, float* y0,
                                               int64_t ldy0, int n0, const uint16_t* w1, float* y1, int64_t ldy1,
                                               int n1, int n_tok) {
    constexpr int P = NT * R;
    const int t = threadIdx.x;
    const uint32_t* w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int g = min(row + r, n0 + n1 - 1);
        w[r] = reinterpret_cast<const uint32_t*>(g < n0 ? w0 + (size_t) g * 2048 : w1 + (size_t) (g - n0) * 2048);
    }
    float acc[P] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int pair = t + i * 256;
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[k] = reinterpret_cast<const float2*>(x + (size_t) min(k, n_tok - 1) * ldx)[pair];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t weight = w[r][pair];
            const float a = f32_from_bf16((uint16_t) weight), b = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                float& v = acc[r * NT + k];
                v = __fmaf_rn(a, in[k].x, v);
                v = __fmaf_rn(b, in[k].y, v);
            }
        }
    }
    __shared__ float partial[P][9];
    const float sum = mmvf_warp_scatter<P>(acc);
    if ((t & 31) < P) partial[t & 31][t >> 5] = sum;
    __syncthreads();
    if (t < ((P + 3) / 4) * 32) {
        const int j = t >> 3, r = j / NT, k = j % NT;
        float v = j < P ? __fadd_rn(partial[j][t & 7], 0.f) : 0.f;
#pragma unroll
        for (int off = 4; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 8);
        if ((t & 7) == 0 && j < P && k < n_tok) {
            const int g = row + r;
            if (g < n0) y0[k * ldy0 + g] = v;
            else if (g < n0 + n1) y1[k * ldy1 + g - n0] = v;
        }
    }
}

template<int NT, int R>
__global__ void mmvf_pair_tile_kernel(const float* x, int64_t ldx, const uint16_t* w0, float* y0, int64_t ldy0, int n0,
                                      const uint16_t* w1, float* y1, int64_t ldy1, int n1, int n_tok) {
    pdl_wait();
    mmvf_pair_tile<NT, R>((int) blockIdx.x * R, x, ldx, w0, y0, ldy0, n0, w1, y1, ldy1, n1, n_tok);
}

// The device's SM count, per device.
int mmvf_sm_count() {
    static int sms[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 1;
    }
    if (sms[dev] == 0) {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) (void) cudaGetLastError();
        sms[dev] = v > 0 ? v : 1;
    }
    return sms[dev];
}

int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

}  // namespace

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..8 rows, even n_in/ldx, aligned pointers");
    const cudaStream_t st = (cudaStream_t) stream;
#define MMVF_M(N) case N: \
    if (n_tok <= 4) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, \
                               ldy, (int) n_in, n_tok); \
    else launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, \
                    (int) n_in, n_tok); \
    break
    switch (mmvf_block_size(n_in)) {
        MMVF_M(32); MMVF_M(64); MMVF_M(96); MMVF_M(128);
        MMVF_M(160); MMVF_M(192); MMVF_M(224); MMVF_M(256);
    }
#undef MMVF_M
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    const cudaStream_t st = (cudaStream_t) stream;
#define MMVF_CASE(N) case N: \
    launch_pdl(bf16_f32_mmvf_kernel<N>, dim3((unsigned) n_out), dim3(N), 0, st, x, w, y, (int) n_in); break
    switch (mmvf_block_size(n_in)) {
        MMVF_CASE(32);
        MMVF_CASE(64);
        MMVF_CASE(96);
        MMVF_CASE(128);
        MMVF_CASE(160);
        MMVF_CASE(192);
        MMVF_CASE(224);
        MMVF_CASE(256);
    }
#undef MMVF_CASE
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + cudaGetErrorString(result));
}



void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
    // columns contiguous: the existing multi-row kernel (weight read once, each output bitwise its one-row call),
    // up to 8 rows per launch
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
        if (nc == 1) bf16_gemv_fp32_mmvf(x + (size_t) c0 * n_in, w, y + (size_t) c0 * n_out, n_in, n_out, stream);
        else bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * n_in, n_in, w, y + (size_t) c0 * n_out, n_out, n_in, n_out, nc,
                                       stream);
    }
}

void bf16_gemv_fp32_mmvf_pair(const float* x, int64_t ldx, const uint16_t* w0, float* y0, int64_t ldy0, int64_t n0,
                              const uint16_t* w1, float* y1, int64_t ldy1, int64_t n1, int64_t n_in, int n_tok,
                              void* stream) {
    if (n_tok < 1 || n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() || n0 < 1 || n1 < 1 ||
        n0 + n1 > std::numeric_limits<int>::max() || (ldx & 1) != 0 || !x || !w0 || !w1 || !y0 || !y1 ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w0) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w1) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_pair: even n_in/ldx, aligned pointers, rows in both");
    const cudaStream_t st = (cudaStream_t) stream;
    const int n_out = (int) (n0 + n1);
    if (n_in == 2048 && n_out <= 1024 && n_tok <= 8) {
        const auto run = [&]<int NT>() {
            launch_pdl(mmvf_pair_tile_kernel<NT, 2>, dim3((unsigned) ((n_out + 1) / 2)), dim3(256), 0, st,
                       x, ldx, w0, y0, ldy0, (int) n0, w1, y1, ldy1, (int) n1, n_tok);
        };
        if (n_tok == 1) run.template operator()<1>();
        else if (n_tok == 2) run.template operator()<2>();
        else if (n_tok <= 4) run.template operator()<4>();
        else run.template operator()<8>();
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_pair launch: ") + cudaGetErrorString(result));
        return;
    }
    const unsigned tiles = (unsigned) ((n_tok + 7) / 8);
    // one tile: as few rows a block as keep the launch to one wave; wider windows: more rows a block
    const int sms = mmvf_sm_count();
    const int rows = tiles >= 4 ? 4 : tiles > 1 ? 2 : n_out <= sms ? 1 : n_out <= 2 * sms ? 2 : 4;
    const dim3 grid((unsigned) ((n_out + rows - 1) / rows), tiles);
    const int ni = (int) n_in, n0i = (int) n0, n1i = (int) n1;
#define MMVF_P(N, NT, R) launch_pdl(bf16_f32_mmvf_pair_kernel<N, NT, R>, grid, dim3(N), 0, st, x, ldx, w0, y0, ldy0, n0i, \
                                    w1, y1, ldy1, n1i, ni, n_tok)
#define MMVF_PR(N, NT) \
    if (rows == 4) MMVF_P(N, NT, 4); \
    else if (rows == 2) MMVF_P(N, NT, 2); \
    else MMVF_P(N, NT, 1);
#define MMVF_PC(N) case N: \
    if (n_tok == 1) { MMVF_PR(N, 1) } \
    else if (n_tok <= 4) { MMVF_PR(N, 4) } \
    else { MMVF_PR(N, 8) } \
    break
    switch (mmvf_block_size(n_in)) {
        MMVF_PC(32); MMVF_PC(64); MMVF_PC(96); MMVF_PC(128);
        MMVF_PC(160); MMVF_PC(192); MMVF_PC(224); MMVF_PC(256);
    }
#undef MMVF_PC
#undef MMVF_PR
#undef MMVF_P
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_pair launch: ") + cudaGetErrorString(result));
}

}  // namespace granite::kernels
