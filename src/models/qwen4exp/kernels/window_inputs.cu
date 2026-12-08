// src/models/qwen4exp/kernels/window_inputs.cu - see include/granite/models/qwen4exp/kernels/window_inputs.hpp.
#include "granite/models/qwen4exp/kernels/window_inputs.hpp"
#include "granite/log.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace granite::models::qwen4exp {
namespace {

// element i of token t's streams
__device__ __forceinline__ void broadcast_streams_dev(const float* __restrict__ x, float* __restrict__ R, int64_t n,
                                                      int hc, int t, int64_t i) {
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = x[(size_t) t * n + i % n];
}
__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) {
    broadcast_streams_dev(x, R, n, hc, (int) blockIdx.y, (int64_t) blockIdx.x * blockDim.x + threadIdx.x);
}

}  // namespace

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    if (n_tok <= 0) return;
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        granite::log::error("granite", "broadcast_streams: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace granite::models::qwen4exp
