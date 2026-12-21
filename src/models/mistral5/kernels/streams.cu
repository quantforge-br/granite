// src/models/mistral5/kernels/streams.cu - the wide residual's step: a sublayer's write into the streams and the next
// reads through their norms, one launch.
// One block per row reduces the slices in a fixed order, independent of batch size.
#include "granite/models/mistral5/kernels.hpp"

#include "granite/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

namespace bk = granite::kernels;

constexpr int kSplit = 8;      // slices per row
constexpr int kThreads = 128;
constexpr int kPer = 4;        // values a thread at most: rows of up to kSplit * kThreads * kPer = 4,096

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

struct StepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    const float* edit;
    StreamRead read[2];
};

__global__ void __launch_bounds__(kSplit * kThreads) step_rows_kernel(const StepArgs a) {
    __shared__ float2 part[kSplit][kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, n = W / kSplit, sl = threadIdx.x / kThreads, tt = threadIdx.x % kThreads;
    const int base = sl * n;
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][kPer];
    float wr[kStreams], ret[kStreams];
    // the edit: each update less its part along three directions, the dots summed a warp at a time and the warps in order
    __shared__ float dots[2][3][kSplit * kThreads / 32];
    __shared__ float proj[2][3];
    if (a.edit && a.update) {
        float local[2][3] = {};
        for (int k = 0; k < kPer; ++k) {
            const int i = base + tt + k * kThreads;
            if (tt + k * kThreads >= n) break;
            for (int j = 0; j < 3; ++j) {
                local[0][j] += a.update[(size_t) r * W + i] * a.edit[(size_t) j * W + i];
                if (a.update2) local[1][j] += a.update2[(size_t) r * W + i] * a.edit[(size_t) j * W + i];
            }
        }
        for (int j = 0; j < 3; ++j)
            for (int q = 16; q; q >>= 1) {
                local[0][j] += __shfl_xor_sync(0xffffffffu, local[0][j], q);
                local[1][j] += __shfl_xor_sync(0xffffffffu, local[1][j], q);
            }
        if ((threadIdx.x & 31) == 0)
            for (int j = 0; j < 3; ++j) {
                dots[0][j][threadIdx.x >> 5] = local[0][j];
                dots[1][j][threadIdx.x >> 5] = local[1][j];
            }
        __syncthreads();
        if (threadIdx.x < 6) {
            const int u = threadIdx.x / 3, j = threadIdx.x % 3;
            float t = 0.f;
            for (int w = 0; w < kSplit * kThreads / 32; ++w) t += dots[u][j][w];
            proj[u][j] = t * a.edit[(size_t) (3 * W) + j];
        }
        __syncthreads();
    }
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = base + tt + k * kThreads;
        if (tt + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.edit)
                for (int j = 0; j < 3; ++j) u -= a.edit[(size_t) j * W + i] * proj[0][j];
            if (a.update2) {
                float u2 = a.update2[(size_t) r * W + i];
                if (a.edit)
                    for (int j = 0; j < 3; ++j) u2 -= a.edit[(size_t) j * W + i] * proj[1][j];
                u += u2;
            }

        }
        for (int ss = 0; ss < kStreams; ++ss) {
            if (a.write) x[(size_t) ss * W + i] = x[(size_t) ss * W + i] * ret[ss] + u * wr[ss];
            v[ss][k] = x[(size_t) ss * W + i];
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
    float o[2][kPer], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const bool in = tt + k * kThreads < n;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((tt & 31) == 0) part[sl][tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[sl][w].x, t.y += part[sl][w].y;
        slice_sum[sl] = t;
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            if (tt + k * kThreads >= n) break;
            const int i = base + tt + k * kThreads;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            if (rd.out) rd.out[(size_t) r * W + i] = y;
            if (rd.out_b) rd.out_b[(size_t) r * W + i] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        }
    }
}

}  // namespace

void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream, const float* edit) {
    if (rows <= 0) return;
    if (width % (kSplit * 32) != 0 || width > kSplit * kThreads * kPer || n_reads < 0 || n_reads > 2 ||
        (write && !update))
        throw std::runtime_error("mistral5 stream_step: width, reads or update");
    StepArgs a{streams, update, update2, write, retain, max_forget, eps, width, n_reads, edit, {}};
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
        bk::launch_pdl(step_rows_kernel, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 stream_step: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::mistral5
