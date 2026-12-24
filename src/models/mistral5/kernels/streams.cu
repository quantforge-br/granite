// src/models/mistral5/kernels/streams.cu - the wide residual's step: a sublayer's write into the streams and the next
// reads through their norms, one launch.
// One block per row adds its warps' sums in a fixed order, independent of batch size.
#include "granite/models/mistral5/kernels.hpp"

#include "granite/kernels/pdl.hpp"
#include "i8_group.cuh"
#include "share.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

namespace bk = granite::kernels;

constexpr int kGroups = 32;   // a row's groups of 128 values at most, a warp each: rows of up to 4,096

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

struct StepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    const float* edit;
    StreamRead read[2];
    LlShare share;
    HalfShare halves;
};

// The warps' parts in shared memory, added in their order.
__device__ __forceinline__ float ordered_sum(const float* part, int groups) {
    float t = 0.f;
    for (int g = 0; g < groups; ++g) t += part[g];
    return t;
}

// A block a row, a warp a group of 128 values, a lane four of them. What the row needs is asked for at once, before any of
// it is used: a row is a chain of short steps, and each load it waited for in turn would lengthen it by a memory latency. What
// all its threads need alike is computed once: they share an SM, whose instructions are what a row alone waits for.
__global__ void __launch_bounds__(32 * kGroups) step_rows_kernel(const StepArgs a) {
    __shared__ float part[2][kGroups], inv[2];
    enum { kTo, kLeft, kRead };   // what a stream's write, its retained part and its share of each read are multiplied by
    __shared__ __align__(16) float by[kRead + 2][kStreams];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, groups = W / 128, i = 4 * threadIdx.x;
    float* x = a.streams + (size_t) r * kStreams * W + i;
    const size_t at = (size_t) r * W + i;
    float v[kStreams][4], u[2][4] = {}, e[3][4], strength[3], norm[2][4];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) load4(v[s], x + (size_t) s * W);
    if (a.write) {
        if (a.halves.own) load_share(u[0], a.halves, at);
        else load4(u[0], a.update + at);
        if (a.update2) load4(u[1], a.update2 + at);
        if (a.edit)
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                strength[j] = a.edit[(size_t) 3 * W + j];
#pragma unroll
                for (int k = 0; k < 4; ++k) e[j][k] = a.edit[(size_t) j * W + i + k];
            }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        load4(norm[j], a.read[j].norm + i);
    }
    if (threadIdx.x < (kRead + 2) * kStreams) {   // the block's few factors, a thread each
        const int which = threadIdx.x / kStreams, s = threadIdx.x % kStreams;
        const float* const from = which == kTo ? a.write : which == kLeft ? a.retain : which - kRead < a.reads ? a.read[which - kRead].logit : nullptr;
        const float g = from ? sigmoidf(which == kLeft ? -from[s] : from[s]) : 0.f;
        by[which][s] = which == kTo ? 2.0f * g : which == kLeft ? 1.0f - a.max_forget * g : g;
    }
    __syncthreads();
    if (a.write) {
        if (a.share.out) add_share(u[0], a.share, at);
        if (a.edit) {   // each update less its part along three directions, the dots summed a warp at a time and the warps in order
            __shared__ float dots[2][3][kGroups], along[2][3];
#pragma unroll
            for (int w = 0; w < 2; ++w)
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    float t = 0.f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) t += u[w][k] * e[j][k];
                    t = warp_sum(t);
                    if (lane == 0) dots[w][j][warp] = t;
                }
            __syncthreads();
            if (threadIdx.x < 6) along[threadIdx.x / 3][threadIdx.x % 3] = ordered_sum(dots[threadIdx.x / 3][threadIdx.x % 3], groups);
            __syncthreads();
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                float less[4] = {};
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const float t = along[w][j] * strength[j];
#pragma unroll
                    for (int k = 0; k < 4; ++k) less[k] += e[j][k] * t;
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) u[w][k] -= less[k];
            }
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float to = by[kTo][s], left = by[kLeft][s];
#pragma unroll
            for (int k = 0; k < 4; ++k) v[s][k] = v[s][k] * left + (u[0][k] + u[1][k]) * to;
            *reinterpret_cast<float4*>(x + (size_t) s * W) = make_float4(v[s][0], v[s][1], v[s][2], v[s][3]);
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float o[2][4] = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        float ss = 0.f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float g = by[kRead + j][s];
#pragma unroll
            for (int k = 0; k < 4; ++k) o[j][k] += g * v[s][k];
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) ss += o[j][k] * o[j][k];
        ss = warp_sum(ss);
        if (lane == 0) part[j][warp] = ss;
    }
    __syncthreads();
    if (threadIdx.x < a.reads) inv[threadIdx.x] = 1.0f / sqrtf(ordered_sum(part[threadIdx.x], groups) / (float) W + a.eps);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
        const float scale = inv[j];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            o[j][k] = o[j][k] * scale * norm[j][k];
            if (rd.out) rd.out[at + k] = o[j][k];
            if (rd.out_b) rd.out_b[at + k] = __bfloat16_as_ushort(__float2bfloat16_rn(o[j][k]));
        }
        if (rd.out_i.q) i8_group(o[j], lane, rd.out_i.q + ((size_t) r * groups + warp) * 32, rd.out_i.s + (size_t) r * groups + warp);
    }
}

}  // namespace

void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream, const float* edit,
                 const LlShare& share, const HalfShare& halves) {
    if (rows <= 0) return;
    if (width <= 0 || width % 128 != 0 || width > 128 * kGroups || n_reads < 0 || n_reads > 2 ||
        (write && !update == !halves.own))
        throw std::runtime_error("mistral5 stream_step: width, reads or update");
    StepArgs a{streams, update, update2, write, retain, max_forget, eps, width, n_reads, edit, {}, share, halves};
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
    bk::launch_pdl(step_rows_kernel, dim3((unsigned) rows), dim3(width / 4), 0, (cudaStream_t) stream, a);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 stream_step: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::mistral5
