// src/models/mistral5/kernels/draft_ops.cu - the DFlash 2 drafter's steps between its products, a launch each (see
// include/granite/models/mistral5/kernels.hpp). A block's few rows make every launch short, so that what counts is how many
// there are.
#include "granite/models/mistral5/kernels.hpp"

#include "draft_rows.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

constexpr int kGroups = 32;   // of 128 values in half a row at most, a warp each

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

/// A lane's four values, from `at` of a row of `width`, of the convolution of `row`: over this row and the three before it in the
/// block.
__device__ __forceinline__ void conv(float (&v)[4], const DraftConv& c, const float* x, int row, int at, int width) {
    const int group = 4 * threadIdx.x / c.group, groups = width / 2 / c.group;
    v[0] = v[1] = v[2] = v[3] = 0.f;
    float in[4][4], base[4][4], dyn[4];
#pragma unroll
    for (int o = 0; o < 4; ++o) {   // all on their way before the first is used
        if (row < o) break;
        load4(in[o], x + (size_t) (row - o) * width + at);
        load4(base[o], c.base + (size_t) o * width + at);
        dyn[o] = c.dyn[(size_t) row * c.ld + o * groups + group];
    }
#pragma unroll
    for (int o = 0; o < 4; ++o) {
        if (row < o) break;
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] += (base[o][k] + dyn[o]) * in[o][k];
    }
}

// A block a row, a warp a group of the card's half.
__global__ void __launch_bounds__(32 * kGroups) conv_in_kernel(const DraftConv c, const float* __restrict__ x, const DraftRows out) {
    float v[4];
    conv(v, c, x, blockIdx.x, out.card * out.width / 2 + 4 * threadIdx.x, out.width);
    put_shared(out, v, blockIdx.x, threadIdx.x >> 5);
}

__global__ void __launch_bounds__(32 * kGroups) conv_out_kernel(const DraftConv c, const float* __restrict__ y, float* __restrict__ resid,
                                                                 const float* __restrict__ norm, float eps, float* __restrict__ x, const DraftRows out) {
    __shared__ float part[2 * kGroups];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, half = out.width / 256;
    const int i = out.card * out.width / 2 + 4 * tid;
    const size_t at = (size_t) row * out.width + i;
    float v[4], r[4], w[4];
    load4(r, resid + at);
    load4(w, norm + i);
    if (y) {
        conv(v, c, y, row, i, out.width);
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] += v[k];
        *reinterpret_cast<float4*>(resid + at) = make_float4(r[0], r[1], r[2], r[3]);
    }
    float ss = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) part[out.card * half + warp] = ss;
    __syncthreads();
    if (tid < 4) share_sums(out, part, row);
    __syncthreads();
    float sum = 0.f;   // in the same order on both cards
    for (int g = 0; g < 2 * half; ++g) sum += part[g];
    const float inv = rsqrtf(sum / (float) out.width + eps);
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] *= inv * w[k];
    if (x) *reinterpret_cast<float4*>(x + at) = make_float4(r[0], r[1], r[2], r[3]);
    put_shared(out, r, row, warp);
}

__global__ void __launch_bounds__(32 * kGroups) swiglu_kernel(const float* __restrict__ gu, const DraftRows out) {
    const int row = blockIdx.x;
    const float* const at = gu + (size_t) row * out.width + 4 * threadIdx.x;
    float g[4], u[4];
    load4(g, at);
    load4(u, at + out.width / 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) u[k] *= g[k] / (1.f + __expf(-g[k]));
    put_shared(out, u, row, threadIdx.x >> 5);
}

int threads_of(const DraftRows& out, int rows, int most, int group = 4) {   // of a card's half of a row
    if (rows <= 0 || out.width <= 0 || out.width % 256 || out.width > 256 * most || group <= 0 || group % 4 || out.width / 2 % group)
        throw std::invalid_argument("mistral5 drafter step: the rows' shape");
    return out.width / 8;
}

}  // namespace

void draft_conv_in(const DraftConv& c, const float* x, const DraftRows& out, int rows, void* stream) {
    const int threads = threads_of(out, rows, kGroups, c.group);
    conv_in_kernel<<<rows, threads, 0, (cudaStream_t) stream>>>(c, x, out);
    check("draft_conv_in");
}

void draft_conv_out(const DraftConv& c, const float* y, float* resid, const float* norm, float eps, float* x, const DraftRows& out, int rows, void* stream) {
    const int threads = threads_of(out, rows, kSumWords, y ? c.group : 4);
    conv_out_kernel<<<rows, threads, 0, (cudaStream_t) stream>>>(c, y, resid, norm, eps, x, out);
    check("draft_conv_out");
}

void draft_swiglu(const float* gu, const DraftRows& out, int rows, void* stream) {
    const int threads = threads_of(out, rows, kGroups);
    swiglu_kernel<<<rows, threads, 0, (cudaStream_t) stream>>>(gu, out);
    check("draft_swiglu");
}

}  // namespace granite::models::mistral5
