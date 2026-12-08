// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// the qwen4exp graph and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// src/models/qwen4exp/kernels/native_ple_postops.cu - see include/granite/models/qwen4exp/kernels/native_ple_postops.hpp.
// The norms follow ggml's weighted RMS norm (1024 threads a row), the gate its SUM_ROWS of four rows (512 threads, eight
// partial lanes, the products rounded before the sum), the convolution its taps in order with the products rounded.
#include "granite/models/qwen4exp/kernels/native_ple_postops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp {
namespace {

constexpr int N = NG_N_EMBD, H = NG_HC, D = NG_HC_DIM, HISTORY = NG_HIST;
static_assert(N % 256 == 0 && N <= 3 * 1024 && N <= 8 * 512,
              "the row kernels hold a row as up to three 1024-thread slots, the gate as eight 512-thread ones");
static_assert(PLE_CONV_KERNEL == 4 && NGRAM_SIZE == 3, "the taps read 9, 6 and 3 rows back and the row itself");

__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
__device__ float norm_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
__device__ __forceinline__ float signed_sqrt_sigmoid(float s) {
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sign = float((s > 0.0f) - (s < 0.0f));
    return 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
}

// ---- the prompt chunk: T tokens, the same arithmetic per element as the window below

// One row's RMS norm factor, gamma repeating every H rows: at(i) is the row's value at column i
template <class F> __device__ float rms_scale(F&& at, float* sums) {
    constexpr int BlockSize = 1024;
    const int tid = threadIdx.x;
    float partial = 0.0f;
    for (int col = tid; col < N; col += BlockSize) {
        const float value = at(col);
        partial += value * value;
    }
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / N;
    return rsqrtf(mean + NG_RMS_EPS);
}
// the weighted RMS norms of key and hidden and the gate in one pass, row (token, stream); the normalized rows stay in
// shared memory
__device__ __forceinline__ void gate_norm_dev(const float* __restrict__ key, const float* __restrict__ hidden,
                                              const float* __restrict__ gamma_key,
                                              const float* __restrict__ gamma_query, float* __restrict__ gate,
                                              float scale_in, int row) {
    __shared__ float nk[N], nq[N], sums_k[32], sums_q[32], partials[32];
    const size_t row_offset = size_t(row) * N;
    const float* k = key + row_offset;
    const float* q = hidden + row_offset;
    const float* gk = gamma_key + size_t(row % H) * N;
    const float* gq = gamma_query + size_t(row % H) * N;
    const float sk = rms_scale([&](int c) { return k[c]; }, sums_k);
    const float sq = rms_scale([&](int c) { return q[c]; }, sums_q);
    for (int col = threadIdx.x; col < N; col += 1024) {
        nk[col] = sk * k[col] * gk[col];
        nq[col] = sq * q[col] * gq[col];
    }
    __syncthreads();
    float sum = 0;
    if (threadIdx.x < 512) {   // SUM_ROWS's 512 threads, eight partial lanes each
        float sums[8] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = threadIdx.x + j * 512;
            const float p = d < N ? __fmul_rn(nk[d], nq[d]) : 0.0f;
            sums[j] += p;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sum += sums[j];
    }
    sum = warp_sum(sum);
    const int lane = threadIdx.x % 32;
    if (!lane) partials[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = lane < 16 ? partials[lane] : 0.0f;
    sum = warp_sum(sum);
    if (threadIdx.x == 0) gate[row] = signed_sqrt_sigmoid(__fmaf_rn(scale_in, sum, 0.0f));   // ggml SCALE's zero bias
}
__global__ void __launch_bounds__(1024) gate_norm_kernel(const float* __restrict__ key, const float* __restrict__ hidden,
                                                         const float* __restrict__ gamma_key,
                                                         const float* __restrict__ gamma_query, float* __restrict__ gate,
                                                         float scale_in) {
    gate_norm_dev(key, hidden, gamma_key, gamma_query, gate, scale_in, (int) blockIdx.x);
}
// the gated row (value x the stream's gate) RMS-normalized, row (token, stream)
__device__ __forceinline__ void rms_gated_dev(const float* __restrict__ value, const float* __restrict__ gate,
                                              const float* __restrict__ gamma, float* __restrict__ output, int row) {
    __shared__ float sums[32];
    const size_t t = size_t(row) / H;
    const float* v = value + t * N;
    const float g = gate[row];
    const float* gm = gamma + size_t(row % H) * N;
    const float scale = rms_scale([&](int c) { return __fmul_rn(v[c], g); }, sums);
    for (int col = threadIdx.x; col < N; col += 1024) output[size_t(row) * N + col] = scale * __fmul_rn(v[col], g) * gm[col];
}
__global__ void __launch_bounds__(1024) rms_gated_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                                                         const float* __restrict__ gamma, float* __restrict__ output) {
    rms_gated_dev(value, gate, gamma, output, (int) blockIdx.x);
}
// the dilated convolution (taps 9, 6 and 3 tokens back and this one) and the residual, element i of the chunk; a tap
// before the chunk reads the history
__device__ __forceinline__ void conv_residual_batch_dev(const float* history, const float* normalized,
                                                        const uint16_t* weights, float* hidden, const float* value,
                                                        const float* gate, int T, size_t i) {
    if (i >= size_t(T) * D) return;
    const int t = int(i / D), c = int(i % D);
    const float gated = __fmul_rn(value[size_t(t) * N + c % N], gate[size_t(t) * H + c / N]);
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = t - 9 + 3 * k;             // the token this tap reads (k == 3: this one)
        const float x = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (9 + p)];
        const float wk = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, wk);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated, activation));
}
__global__ void conv_residual_batch_kernel(const float* history, const float* normalized, const uint16_t* weights,
                                           float* hidden, const float* value, const float* gate, int T) {
    conv_residual_batch_dev(history, normalized, weights, hidden, value, gate, T,
                            size_t(blockIdx.x) * blockDim.x + threadIdx.x);
}
// channel c's history after the chunk: the last nine normalized rows (older ones from the history when T < 9)
__device__ __forceinline__ void history_batch_dev(float* history, const float* normalized, int T, int c) {
    if (c >= D) return;
    float h[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = T - HISTORY + r;
        h[r] = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (T + r)];
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) history[size_t(c) * HISTORY + r] = h[r];
}
__global__ void history_batch_kernel(float* history, const float* normalized, int T) {
    history_batch_dev(history, normalized, T, (int) (blockIdx.x * blockDim.x + threadIdx.x));
}

// ---- the decode window: the pending residual write, the rows' norms and gate (a block per row), then the
// convolution, residual and history (a thread per channel); each expression as the prompt kernels write it
__device__ __forceinline__ float post_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
// rms_scale for a row of n_cols held as x[j] = column tid + 1024 j
__device__ __forceinline__ float win_rms_scale(const float (&x)[3], int n_cols, float epsilon, float* sums) {
    const int tid = threadIdx.x;
    float partial = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int col = tid + j * 1024;
        if (col < n_cols) {
            const float value = x[j];
            partial += value * value;
        }
    }
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    __syncthreads();   // sums of a previous call are read
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < 1024 / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / n_cols;
    return rsqrtf(mean + epsilon);
}
struct PleWinRows {
    float* R; const float* bo; const float* inject; const float* key; const float* value;
    const float *norm_key, *norm_query, *norm_conv;
    float *gated, *normalized;
    int n_cols; float epsilon, inv_hc, gate_scale;
};
// row (t, h): 1024 threads
__device__ __forceinline__ void ple_win_rows_dev(const PleWinRows& a, int h, int t) {
    __shared__ float sums[32];
    __shared__ float kq[2][N];
    __shared__ float s_gate;
    const int tid = threadIdx.x, n = a.n_cols;
    const size_t row = size_t(t) * D + size_t(h) * N;
    const float weight = __fmaf_rn(2.0f, post_sigmoid(__fmaf_rn(a.inject[t * H + h], a.inv_hc, 0.0f)), 0.0f);
    float hid[3], kx[3], x[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int col = tid + j * 1024;
        hid[j] = 0.0f; kx[j] = 0.0f;
        if (col < n) {
            hid[j] = __fmaf_rn(a.bo[size_t(t) * N + col], weight, a.R[row + col]);
            a.R[row + col] = hid[j];
            kx[j] = a.key[row + col];
        }
    }
    float scale = win_rms_scale(kx, n, a.epsilon, sums);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int col = tid + j * 1024;
        if (col < n) kq[0][col] = scale * kx[j] * a.norm_key[size_t(h) * N + col];
    }
    scale = win_rms_scale(hid, n, a.epsilon, sums);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int col = tid + j * 1024;
        if (col < n) kq[1][col] = scale * hid[j] * a.norm_query[size_t(h) * N + col];
    }
    __syncthreads();
    if (tid < 512) {   // SUM_ROWS's 512 threads
        float s8[8] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = tid + j * 512;
            const float p = d < N ? __fmul_rn(kq[0][d], kq[1][d]) : 0.0f;
            s8[j] += p;
        }
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sum += s8[j];
        sum = warp_sum(sum);
        if (tid % 32 == 0) sums[tid / 32] = sum;
    }
    __syncthreads();
    if (tid < 32) {
        float sum = tid < 16 ? sums[tid] : 0.0f;
        sum = warp_sum(sum);
        if (tid == 0) s_gate = signed_sqrt_sigmoid(__fmaf_rn(a.gate_scale, sum, 0.0f));
    }
    __syncthreads();
    const float gate = s_gate;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int col = tid + j * 1024;
        x[j] = 0.0f;
        if (col < n) {
            x[j] = __fmul_rn(a.value[size_t(t) * N + col], gate);
            a.gated[row + col] = x[j];
        }
    }
    scale = win_rms_scale(x, n, a.epsilon, sums);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int col = tid + j * 1024;
        if (col < n) a.normalized[row + col] = scale * x[j] * a.norm_conv[size_t(h) * N + col];
    }
}
__global__ void __launch_bounds__(1024) ple_win_rows_kernel(PleWinRows a) {
    ple_win_rows_dev(a, (int) blockIdx.x, (int) blockIdx.y);
}
// channel c: the T rows' convolution and residual in order, each row's advanced history copied out, the last kept
__device__ __forceinline__ void ple_win_conv_dev(float* R, const float* gated, const float* normalized,
                                                 const uint16_t* weights, float* history, float* snap, int T, int c) {
    if (c >= D) return;
    float hist[HISTORY], wk[4];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) hist[r] = history[size_t(c) * HISTORY + r];
#pragma unroll
    for (int k = 0; k < 4; ++k) wk[k] = __half2float(__ushort_as_half(weights[c * 4 + k]));
    float last[HISTORY];
    for (int t = 0; t < T; ++t) {
        float sum = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = t - 9 + 3 * k;
            const float x = p >= 0 ? normalized[size_t(p) * D + c] : hist[9 + p];
            const float term = __fmul_rn(x, wk[k]);
            sum = k == 0 ? term : __fadd_rn(sum, term);
        }
        const float activation = sum / (1.0f + expf(-sum));
        const size_t i = size_t(t) * D + c;
        R[i] = __fadd_rn(R[i], __fadd_rn(gated[i], activation));
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) {
            const int p = t - (HISTORY - 1) + r;
            last[r] = p >= 0 ? normalized[size_t(p) * D + c] : hist[t + 1 + r];
            snap[size_t(t) * HISTORY * D + size_t(c) * HISTORY + r] = last[r];
        }
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) history[size_t(c) * HISTORY + r] = last[r];
}
__global__ void __launch_bounds__(128) ple_win_conv_kernel(float* R, const float* gated, const float* normalized,
                                                          const uint16_t* weights, float* history, float* snap, int T) {
    ple_win_conv_dev(R, gated, normalized, weights, history, snap, T, (int) (blockIdx.x * blockDim.x + threadIdx.x));
}
// segment blockIdx.y: its rows' convolution in order over the history held at its first row
__global__ void __launch_bounds__(128) ple_win_conv_seg_kernel(float* R, const float* gated, const float* normalized,
                                                              const uint16_t* weights, float* history, float* snap,
                                                              granite::kernels::WindowSegs segs) {
    const int k = (int) blockIdx.y;
    const size_t t = (size_t) segs.row0[k];
    ple_win_conv_dev(R + t * D, gated + t * D, normalized + t * D, weights, history + t * HISTORY * D,
                     snap + t * HISTORY * D, segs.row0[k + 1] - segs.row0[k], (int) (blockIdx.x * blockDim.x + threadIdx.x));
}

void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("native PLE postops launch: ") + cudaGetErrorString(error));
}

}  // namespace

void native_ple_window(const PleWindowArgs& a, const PleWeights& w, void* stream) {
    if (!stream || a.T <= 0 || !a.R || !a.block_out || !a.inject || !a.key || !a.value || !a.history || !a.hist_snap ||
        !a.scratch || !w.norm_key || !w.norm_query || !w.norm_conv || !w.conv1d_f16)
        throw std::invalid_argument("native PLE window: null input or empty window");
    const granite::kernels::WindowSegs& s = a.segs;
    if (s.n > 0) {
        bool ok = s.n <= granite::kernels::kWindowSegsMax && s.row0[0] == 0 && s.row0[s.n] == a.T;
        for (int k = 0; ok && k < s.n; ++k) ok = s.row0[k] < s.row0[k + 1];
        if (!ok) throw std::invalid_argument("native PLE window: the segments do not cover the window's rows in order");
    }
    auto st = static_cast<cudaStream_t>(stream);
    PleWinRows r;
    r.R = a.R; r.bo = a.block_out; r.inject = a.inject; r.key = a.key; r.value = a.value;
    r.norm_key = w.norm_key; r.norm_query = w.norm_query; r.norm_conv = w.norm_conv;
    r.gated = a.scratch; r.normalized = a.scratch + size_t(a.T) * D;
    r.n_cols = N; r.epsilon = NG_RMS_EPS; r.inv_hc = 1.0f / float(H); r.gate_scale = 1.0f / std::sqrt(float(N));
    ple_win_rows_kernel<<<dim3(H, unsigned(a.T)), 1024, 0, st>>>(r);
    if (s.n > 0)
        ple_win_conv_seg_kernel<<<dim3(D / 128, unsigned(s.n)), 128, 0, st>>>(a.R, r.gated, r.normalized, w.conv1d_f16,
                                                                             a.history, a.hist_snap, s);
    else
        ple_win_conv_kernel<<<D / 128, 128, 0, st>>>(a.R, r.gated, r.normalized, w.conv1d_f16, a.history, a.hist_snap, a.T);
    launch_check();
}

void native_ple_postops_batch(const float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gate, int T, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gate || !w.norm_key ||
        !w.norm_query || !w.norm_conv || !w.conv1d_f16)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    gate_norm_kernel<<<rows, 1024, 0, st>>>(key, hidden, w.norm_key, w.norm_query, gate, 1.0f / std::sqrt(float(N)));
    rms_gated_kernel<<<rows, 1024, 0, st>>>(value, gate, w.norm_conv, query_norm);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, value, gate, T);
    history_batch_kernel<<<D / 256, 256, 0, st>>>(history, query_norm, T);
    launch_check();
}

}  // namespace granite::models::qwen4exp
