// src/models/qwen4exp/kernels/native_qsa_indexer.cu - the QSA indexer's key cache (native_qsa_indexer.hpp).
//
// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// the qwen4exp graph; ggml/src/ggml-cuda/{set-rows.cu,norm.cu,rope.cu}.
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

#include "granite/models/qwen4exp/kernels/native_qsa_indexer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp::kernels {
namespace {

using granite::kernels::RopeKernelArgs;
using granite::kernels::RopeScaling;
using granite::kernels::rope_scaled_angle;
using granite::kernels::rope_scaling_invalid;

constexpr int D = kA3b.idx_dim, R = 4, ROT = 64, THREADS = 256;

__device__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

__device__ __forceinline__ void append_one(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                                           int pos_base, const float* __restrict__ gamma, float epsilon,
                                           float* __restrict__ tail, float* __restrict__ dead,
                                           float* __restrict__ pooled, int ps, int32_t* __restrict__ block_pos,
                                           int max_cells, float theta_scale, float freq_scale, float corr_low,
                                           float corr_high, float ext_factor, float mscale, int rope_off = 0) {
    const int pos = *pos_dev, d = threadIdx.x;
    if (pos < 0 || pos >= max_cells) return;
    const int slot = pos % R;
    float incoming = 0.0f;
    if (d < D) {
        // the cache stores fp16; reads expand those exact values to f32
        incoming = __half2float(__float2half_rn(raw[d]));
        if (slot < R - 1) tail[slot * D + d] = incoming;
    }
    if (pos != 0 && slot != R - 1) return;
    __shared__ float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) {
        // the spare's four gather indices all name cell zero; a completed block sums its cells in order, each add
        // an f32 result
        float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
        for (int j = 1; j < R; ++j)
            sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * D + d]);
        mean = __fmaf_rn(0.25f, sum, 0.0f);   // the graph's scale with a zero bias
    }
    float square_sum = 0.0f;
    if (d < D) square_sum += mean * mean;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    if (d >= D) return;
    const int b = pos / R;
    const int rope_pos = pos == 0 ? 0 : pos_base + R * b;
    float y = values[d];
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        // the spare (pos == 0) keeps its zero angle; under YaRN the mscale magnitude still rides in through cos(0),
        // as it does on the queries, so the top-k is unmoved
        float c, s;
        const float theta_extrap = (pos == 0 ? 0 : rope_pos + rope_off) * powf(theta_scale, float(pair));
        rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
        const float a = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
    }
    pooled[std::size_t(b) * ps + d] = y;
    if (pos == 0) dead[d] = y;
    else pooled[std::size_t(b + 1) * ps + d] = dead[d];
    if (d == 0 && pos != 0) *block_pos = rope_pos;
}

__global__ void append(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev, int pos_base,
                       const float* __restrict__ gamma, float epsilon, float* __restrict__ tail,
                       float* __restrict__ dead, float* __restrict__ pooled, int ps, int32_t* __restrict__ block_pos,
                       int max_cells, float theta_scale, float freq_scale, float corr_low, float corr_high,
                       float ext_factor, float mscale, const int32_t* __restrict__ rope_pos) {
    append_one(raw, pos_dev, pos_base, gamma, epsilon, tail, dead, pooled, ps, block_pos, max_cells, theta_scale,
               freq_scale, corr_low, corr_high, ext_factor, mscale, rope_pos != nullptr ? *rope_pos - *pos_dev : 0);
}

// block l restores layer l's tail from its snapshot, then appends its n_tok rows in order
__global__ void __launch_bounds__(THREADS) commit_layers(QsaCommitLayers a, float theta_scale, float freq_scale,
                                                         float corr_low, float corr_high, float ext_factor,
                                                         float mscale) {
    const QsaCommitLayer& L = a.layer[blockIdx.x];
    for (int i = threadIdx.x; i < (R - 1) * D; i += THREADS) L.tail[i] = ((const volatile float*) L.tail_snap)[i];
    __syncthreads();
    for (int t = 0; t < a.n_tok; ++t) {
        const int rope_off = a.rope_pos != nullptr ? __ldg(a.rope_pos + (size_t) t * a.rope_stride) - a.pos[t] : 0;
        append_one(L.raw + (size_t) t * D, a.pos + t, 0, L.gamma, a.epsilon, L.tail, L.dead, L.pooled,
                   L.pooled_stride, L.block_pos, L.max_cells, theta_scale, freq_scale, corr_low, corr_high, ext_factor,
                   mscale, rope_off);
        __syncthreads();
    }
}

// ---- the batched append. The pooled key of a completed block b (its last cell pos = 4b+3), with the single
// append's arithmetic: keys rounded through fp16, summed tail[0]+tail[1]+tail[2]+incoming in that order, the RMS
// norm, gamma, the rotation at pos_base + 4b. `key(j)` is the key of the block's cell j: a row of this batch
// (cell >= p0) or the tail the previous batch left (cell < p0). Only the batch's last completed block writes the
// spare after it (every earlier one's is overwritten by the next block).
__device__ __forceinline__ float pooled_value(const float* values, int d, int rope_pos, float theta_scale,
                                              float freq_scale, float corr_low, float corr_high, float ext_factor,
                                              float mscale, bool zero_pos) {
    float y = values[d];
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        float c, s;
        const float theta_extrap = (zero_pos ? 0 : rope_pos) * powf(theta_scale, float(pair));
        rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
        const float a = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
    }
    return y;
}

__device__ __forceinline__ float norm_scale(float mean, float* partials, int d) {
    float square_sum = d < D ? mean * mean : 0.0f;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    return square_sum;
}

// cell 0 of a sequence: the spare (every gather index names cell 0), written to pooled[0] and dead
__global__ void append_first(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon,
                             float* __restrict__ dead, float* __restrict__ pooled, float theta_scale,
                             float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale) {
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) {
        const float incoming = __half2float(__float2half_rn(raw[d]));
        float sum = incoming;
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, incoming);
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    if (d >= D) return;
    const float y = pooled_value(values, d, 0, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, true);
    pooled[d] = y;
    dead[d] = y;
}

__global__ void append_blocks(const float* __restrict__ raw, int64_t n, int64_t p0, int pos_base,
                              const float* __restrict__ gamma, float epsilon, const float* __restrict__ tail,
                              const float* __restrict__ dead, float* __restrict__ pooled, int ps,
                              int32_t* __restrict__ block_pos, int64_t first_block, int64_t last_block,
                              float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor,
                              float mscale, const int32_t* grid) {
    const int64_t b = first_block + blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) {
        auto key = [&](int j) -> float {
            const int64_t cell = b * R + j;
            return cell >= p0 ? __half2float(__float2half_rn(raw[(cell - p0) * D + d])) : tail[j * D + d];
        };
        float sum = key(0);
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, key(j));
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    if (d >= D) return;
    const int rope_pos = pos_base + R * (int) b;
    // A block crossing the chunk boundary uses its first token's saved coordinates.
    const int angle_pos = grid ? grid[3 * (R * b - p0) + (d % (ROT / 2)) % 3] : rope_pos;
    pooled[std::size_t(b) * ps + d] = pooled_value(values, d, angle_pos, theta_scale, freq_scale, corr_low, corr_high,
                                                   ext_factor, mscale, false);
    if (b == last_block) {
        pooled[std::size_t(b + 1) * ps + d] = dead[d];
        if (d == 0) *block_pos = rope_pos;
    }
}

// the tail after the batch: slot s holds the key of the batch's last cell with cell % 4 == s (s < 3), if any
__global__ void append_tail(const float* __restrict__ raw, int64_t n, int64_t p0, float* __restrict__ tail) {
    const int s = blockIdx.x, d = threadIdx.x;
    if (d >= D) return;
    const int64_t last = p0 + n - 1;
    int64_t cell = last - ((last % R) - s + R) % R;       // the last cell <= last with cell % 4 == s
    if (cell < p0) return;
    tail[s * D + d] = __half2float(__float2half_rn(raw[(cell - p0) * D + d]));
}

struct Span { const void* p; std::size_t n; };
void validate(Span s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.p);
    if (!p || p % 4 || s.n > UINTPTR_MAX - p)
        throw std::invalid_argument("native QSA indexer requires aligned bounded spans");
}
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.p), y = reinterpret_cast<std::uintptr_t>(b.p);
    return x < y + b.n && y < x + a.n;
}

// The batch append's contract, one condition at a time, named with the values that broke it: its capacity arrives
// from a session's carve, so the message has to say which limit a state broke.
std::string batch_reject(int64_t n, int64_t p0, int32_t pos_base, float epsilon, const QsaShapes& s,
                         int64_t pooled_stride, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    auto pair = [](const char* what, long long got, long long limit) {
        return std::string(what) + " (" + std::to_string(got) + ", limit " + std::to_string(limit) + ")";
    };
    if (!stream) return "no stream";
    if (s.idx_dim != D) return pair("indexer key width is not the model's", s.idx_dim, D);
    if (pooled_stride < D || pooled_stride > INT32_MAX) return pair("pooled row stride outside [key width, int32]", pooled_stride, D);
    if (s.idx_block != R) return pair("indexer block is not the model's", s.idx_block, R);
    if (s.n_rot != ROT) return pair("rotated dims are not the model's", s.n_rot, ROT);
    if (p0 < 0) return pair("negative batch start", p0, 0);
    if (p0 + n > max_cells) return pair("the batch ends past the capacity", p0 + n, max_cells);
    if (max_cells < 1) return pair("the capacity is not positive", max_cells, 1);
    if (max_cells > INT32_MAX) return pair("capacity past the kernel's int32 range", max_cells, INT32_MAX);
    if (pos_base < 0) return pair("negative position base", pos_base, 0);
    if (pos_base % R) return pair("position base is not a whole number of blocks", pos_base, R);
    if (int64_t(pos_base) + max_cells > INT32_MAX)
        return pair("position base plus capacity past the kernel's int32 range", int64_t(pos_base) + max_cells,
                    INT32_MAX);
    if (!std::isfinite(epsilon)) return "epsilon is not finite";
    if (epsilon <= 0.0f) return "epsilon is not positive";
    if (const char* why = rope_scaling_invalid(scaling)) return why;
    return {};
}

void check_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

}  // namespace

void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base,
                               const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                               const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream,
                               const int32_t* rope_pos_device) {
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT || b.pooled_stride < D ||
        b.pooled_stride > INT32_MAX || max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, aligned position base, positive capacity/epsilon, valid frequency/scaling and explicit stream");
    const Span spans[] = {{raw, D * 4}, {relative_pos_device, 4}, {gamma, D * 4}, {b.tail, (R - 1) * D * 4},
        {b.dead, D * 4}, {b.pooled, (std::size_t(max_cells / R) * std::size_t(b.pooled_stride) + D) * 4},
        {b.block_pos, 4}};
    for (const auto& span : spans) validate(span);
    for (int i = 0; i < 7; ++i)
        for (int j = i + 1; j < 7; ++j)
            if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    append<<<1, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(raw, relative_pos_device, pos_base, gamma, epsilon,
        b.tail, b.dead, b.pooled, int(b.pooled_stride), b.block_pos, int(max_cells), theta_scale, k.freq_scale,
        k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, rope_pos_device);
    check_launch();
}

void native_qsa_indexer_commit_layers(const QsaCommitLayers& a, const QsaShapes& s, const RopeScaling& scaling,
                                      void* stream) {
    if (a.n_layers <= 0) return;
    if (!stream || a.n_layers > kQsaCommitMaxLayers || a.n_tok < 1 || s.idx_dim != D || s.idx_block != R ||
        s.n_rot != ROT || !std::isfinite(a.epsilon) || a.epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer commit: bad geometry, layer count or parameters");
    for (int l = 0; l < a.n_layers; ++l)
        if (a.layer[l].pooled_stride < D)
            throw std::invalid_argument("native QSA indexer commit: a layer's pooled row stride is below the key width");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    commit_layers<<<(unsigned) a.n_layers, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        a, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor);
    check_launch();
}

void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream, const int32_t* grid) {
    if (n <= 0) return;
    const std::string why = batch_reject(n, p0, pos_base, epsilon, s, b.pooled_stride, max_cells, scaling, stream);
    if (!why.empty()) throw std::invalid_argument("native QSA indexer (batch): " + why);
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const float fsf = k.freq_scale, cl = k.corr_low, ch = k.corr_high, ef = k.ext_factor, ms = k.attn_factor;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (p0 == 0)
        append_first<<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale, fsf, cl, ch, ef, ms);
    // completed blocks: those whose last cell (4b+3) lies in [p0, p0 + n)
    const int64_t first = p0 <= R - 1 ? 0 : (p0 - (R - 1) + R - 1) / R;       // the smallest b with 4b+3 >= p0
    const int64_t hi = p0 + n - 1 >= R - 1 ? (p0 + n - 1 - (R - 1)) / R : -1;   // the largest b with 4b+3 <= p0+n-1
    if (hi >= first)
        append_blocks<<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon, b.tail,
            b.dead, b.pooled, int(b.pooled_stride), b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, grid);
    append_tail<<<R - 1, D, 0, st>>>(raw, n, p0, b.tail);
    check_launch();
}

void native_qsa_indexer_warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, append_tail);
    (void) cudaGetLastError();
}

}  // namespace granite::models::qwen4exp::kernels
