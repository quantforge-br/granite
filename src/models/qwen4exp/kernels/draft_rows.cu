// src/models/qwen4exp/kernels/draft_rows.cu - the drafter's convolutions and norms (see draft_block.hpp).
#include "granite/models/qwen4exp/kernels/draft_block.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp::kernels {
namespace {

constexpr int kThreads = kDraftEmbd / 4, kWarps = kThreads / 32;

__device__ __forceinline__ float4 four(const float* p) { return *reinterpret_cast<const float4*>(p); }

/// The convolution at columns [c, c + 4) of row t.
__device__ __forceinline__ float4 conv4(const DraftConv& a, int t, int c) {
    const float* const k = a.k + t * 4 * kDraftGroups + c / kDraftGroup;
    const float4 x = four(a.in + t * kDraftEmbd + c), b = four(a.base + c);
    float4 y = {(b.x + k[0]) * x.x, (b.y + k[0]) * x.y, (b.z + k[0]) * x.z, (b.w + k[0]) * x.w};
    if (t > 0) {
        const float4 p = four(a.in + (t - 1) * kDraftEmbd + c), d = four(a.base + kDraftEmbd + c);
        const float e = k[kDraftGroups];
        y.x += (d.x + e) * p.x;
        y.y += (d.y + e) * p.y;
        y.z += (d.z + e) * p.z;
        y.w += (d.w + e) * p.w;
    }
    return y;
}
__device__ __forceinline__ void store4(uint16_t* to, float4 v) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2*>(to) = {*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi)};
}

/// Grid (4, rows): a quarter of a row a block.
__global__ void __launch_bounds__(kThreads / 4) conv_kernel(const DraftConv a, uint16_t* act) {
    const int t = blockIdx.y, c = 4 * (blockIdx.x * (kThreads / 4) + threadIdx.x);
    store4(act + t * kDraftEmbd + c, conv4(a, t, c));
}

/// Grid (rows): a row a block, four columns a thread.
template <bool Add>
__global__ void __launch_bounds__(kThreads) step_kernel(const DraftConv a, const float* __restrict__ norm, float eps, float* x, float* xn, uint16_t* act) {
    __shared__ float part[kWarps];
    const int t = blockIdx.x, c = 4 * threadIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float4 v = four(x + t * kDraftEmbd + c);
    const float4 w = four(norm + c);
    if constexpr (Add) {
        const float4 y = conv4(a, t, c);
        v = {__fadd_rn(v.x, y.x), __fadd_rn(v.y, y.y), __fadd_rn(v.z, y.z), __fadd_rn(v.w, y.w)};
        *reinterpret_cast<float4*>(x + t * kDraftEmbd + c) = v;
    }
    float sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) part[warp] = sum;
    __syncthreads();
    sum = 0.f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) sum += part[i];
    const float inv = rsqrtf(sum / (float) kDraftEmbd + eps);
    const float4 n = {v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w};
    *reinterpret_cast<float4*>(xn + t * kDraftEmbd + c) = n;
    store4(act + t * kDraftEmbd + c, n);
}

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("qwen4exp ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

void draft_conv(const DraftConv& c, uint16_t* act, void* stream) {
    conv_kernel<<<dim3(4, kDraftRows), kThreads / 4, 0, (cudaStream_t) stream>>>(c, act);
    launched("draft_conv");
}

void draft_step(const DraftConv& c, const float* norm, float eps, float* x, float* xn, uint16_t* act, void* stream) {
    const auto run = c.in ? step_kernel<true> : step_kernel<false>;
    run<<<kDraftRows, kThreads, 0, (cudaStream_t) stream>>>(c, norm, eps, x, xn, act);
    launched("draft_step");
}

}  // namespace granite::models::qwen4exp::kernels
