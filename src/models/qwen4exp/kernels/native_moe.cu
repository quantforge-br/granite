// src/models/qwen4exp/kernels/native_moe.cu - the routed experts' weighted sum plus the shared expert
// (native_moe.hpp).
//
// Arithmetic adapted from moe-weighted-reduction.cu in llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d. The
// translation unit uses --use_fast_math, as the pinned CUDA oracle does; the sum relies on FMA contraction.
//
// MIT License
//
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
#include "granite/models/qwen4exp/kernels/native_moe.hpp"

#include "granite/kernels/peer_exchange.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace granite::models::qwen4exp::kernels {
namespace {

// a * b rounded to F32 with denormals kept, as a translation unit without fast math multiplies (never contracted)
__device__ __forceinline__ float mul_rn(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// blockIdx.y = the token
__global__ void combine(const float* __restrict__ parts, const float* __restrict__ weights,
                        const float* __restrict__ shared, float* __restrict__ output, int64_t n_embd, int k,
                        CombineMore more) {
    const int64_t tk = blockIdx.y;
    parts += tk * k * n_embd;
    weights += tk * k;
    if (shared) shared += tk * n_embd;
    output += tk * n_embd;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    float sum = parts[col] * weights[0];
    for (int expert = 1; expert < k; ++expert) sum += parts[int64_t(expert) * n_embd + col] * weights[expert];
    if (shared) {
        float x = shared[col];
        if (more.shared_gate) x = mul_rn(x, __fdividef(1.0f, 1.0f + __expf(-more.shared_gate[tk])));
        sum += x;
    }
    output[col] = sum;
    if (more.peer_ll[0]) {
        const uint32_t flag = *(volatile const uint32_t*) more.seq + 1;
        granite::kernels::ll_store(more.peer_ll[flag & 1] + tk * n_embd + col, sum, flag);
    }
}

}  // namespace

void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream, const CombineMore& more) {
    if (!stream || !parts || !weights || !output || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (multi) requires a stream, width, 1..15 experts, tokens");
    if ((more.shared_gate && !shared) || (more.peer_ll[0] == nullptr) != (more.seq == nullptr) ||
        (more.peer_ll[0] == nullptr) != (more.peer_ll[1] == nullptr))
        throw std::invalid_argument("native MoE combine (multi): a gate needs the shared row, the LL buffers their count");
    combine<<<dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        parts, weights, shared, output, n_embd, int(k), more);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

}  // namespace granite::models::qwen4exp::kernels
