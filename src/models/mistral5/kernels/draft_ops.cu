// src/models/mistral5/kernels/draft_ops.cu - the DFlash 2 drafter's steps between its products, a launch each (see
// include/granite/models/mistral5/kernels.hpp). A block's few rows make every launch short, so that what counts is how many
// there are.
#include "granite/models/mistral5/kernels.hpp"

#include "i8_group.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

constexpr int kGroups = 32;   // a row's groups of 128 values at most, a warp each

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ uint16_t to_bf16(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

struct Rounded {
    uint16_t* half;
    I8Rows ints;
};
/// A lane's four values of a row, as a product takes them.
__device__ __forceinline__ void put(const Rounded& y, const float (&v)[4], int row, int width) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (y.half) *reinterpret_cast<ushort4*>(y.half + (size_t) row * width + 4 * threadIdx.x) = make_ushort4(to_bf16(v[0]), to_bf16(v[1]), to_bf16(v[2]), to_bf16(v[3]));
    if (y.ints.q) i8_group(v, lane, y.ints.q + ((size_t) row * (width / 128) + warp) * 32, y.ints.s + (size_t) row * (width / 128) + warp);
}

/// A lane's four values of the convolution of `row`: over this row and the three before it in the block, x plus x2 if given.
__device__ __forceinline__ void conv(float (&v)[4], const DraftConv& c, const float* x, const float* x2, int row, int width) {
    const int i = 4 * threadIdx.x, groups = width / c.group;
    v[0] = v[1] = v[2] = v[3] = 0.f;
    float in[4][4], more[4][4], base[4][4], dyn[4];
#pragma unroll
    for (int o = 0; o < 4; ++o) {   // all on their way before the first is used
        if (row < o) break;
        const size_t at = (size_t) (row - o) * width + i;
        load4(in[o], x + at);
        if (x2) load4(more[o], x2 + at);
        load4(base[o], c.base + (size_t) o * width + i);
        dyn[o] = c.dyn[(size_t) row * c.ld + o * groups + i / c.group];
    }
#pragma unroll
    for (int o = 0; o < 4; ++o) {
        if (row < o) break;
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] += (base[o][k] + dyn[o]) * (x2 ? in[o][k] + more[o][k] : in[o][k]);
    }
}

__global__ void __launch_bounds__(32 * kGroups) conv_in_kernel(const DraftConv c, const float* __restrict__ x, const Rounded y, int width) {
    float v[4];
    conv(v, c, x, nullptr, blockIdx.x, width);
    put(y, v, blockIdx.x, width);
}

__global__ void __launch_bounds__(32 * kGroups) conv_out_kernel(const DraftConv c, const float* __restrict__ y, const float* __restrict__ y2,
                                                                 float* __restrict__ resid, const float* __restrict__ norm, float eps,
                                                                 float* __restrict__ x, uint16_t* __restrict__ xb, int width) {
    __shared__ float part[kGroups];
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, groups = width / 128;
    const size_t at = (size_t) row * width + 4 * threadIdx.x;
    float v[4] = {}, r[4], w[4];
    load4(r, resid + at);
    load4(w, norm + 4 * threadIdx.x);
    if (y) {
        conv(v, c, y, y2, row, width);
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] += v[k];
        *reinterpret_cast<float4*>(resid + at) = make_float4(r[0], r[1], r[2], r[3]);
    }
    float ss = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    float sum = 0.f;
    for (int g = 0; g < groups; ++g) sum += part[g];
    const float inv = rsqrtf(sum / (float) width + eps);
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] *= inv * w[k];
    *reinterpret_cast<float4*>(x + at) = make_float4(r[0], r[1], r[2], r[3]);
    *reinterpret_cast<ushort4*>(xb + at) = make_ushort4(to_bf16(r[0]), to_bf16(r[1]), to_bf16(r[2]), to_bf16(r[3]));
}

__global__ void __launch_bounds__(32 * kGroups) swiglu_kernel(const float* __restrict__ gu, const Rounded y, int width) {
    const int row = blockIdx.x;
    const float* const at = gu + (size_t) 2 * row * width + 4 * threadIdx.x;
    float g[4], u[4];
    load4(g, at);
    load4(u, at + width);
#pragma unroll
    for (int k = 0; k < 4; ++k) u[k] *= g[k] / (1.f + __expf(-g[k]));
    put(y, u, row, width);
}

void shape(int rows, int width, int group = 4) {
    if (rows <= 0 || width <= 0 || width % 128 || width > 128 * kGroups || group <= 0 || group % 4 || width % group) throw std::invalid_argument("mistral5 drafter step: the rows' shape");
}

}  // namespace

void draft_conv_in(const DraftConv& c, const float* x, uint16_t* half, const I8Rows& ints, int rows, int width, void* stream) {
    shape(rows, width, c.group);
    conv_in_kernel<<<rows, width / 4, 0, (cudaStream_t) stream>>>(c, x, {half, ints}, width);
    check("draft_conv_in");
}

void draft_conv_out(const DraftConv& c, const float* y, const float* y2, float* resid, const float* norm, float eps, float* x, uint16_t* xb, int rows,
                    int width, void* stream) {
    if (y) shape(rows, width, c.group);
    else shape(rows, width);
    conv_out_kernel<<<rows, width / 4, 0, (cudaStream_t) stream>>>(c, y, y2, resid, norm, eps, x, xb, width);
    check("draft_conv_out");
}

void draft_swiglu(const float* gu, uint16_t* half, const I8Rows& ints, int rows, int width, void* stream) {
    shape(rows, width);
    swiglu_kernel<<<rows, width / 4, 0, (cudaStream_t) stream>>>(gu, {half, ints}, width);
    check("draft_swiglu");
}

}  // namespace granite::models::mistral5
