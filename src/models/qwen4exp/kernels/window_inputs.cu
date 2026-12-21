// src/models/qwen4exp/kernels/window_inputs.cu - see include/granite/models/qwen4exp/kernels/window_inputs.hpp.
#include "granite/models/qwen4exp/kernels/window_inputs.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace granite::models::qwen4exp {
namespace {

constexpr int kQ8Block = 34;   // a Q8_0 block's bytes: the f16 scale and 32 codes

// blockIdx.x = a run of 256 values (eight blocks), blockIdx.y = the token; a thread writes eight values of one block
__global__ void __launch_bounds__(32) embed_rows_kernel(const uint8_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                        int64_t n_embd, float* __restrict__ x) {
    const int t = blockIdx.y, ib = threadIdx.x % 8, il = threadIdx.x / 8;
    const uint8_t* blk = table + (size_t) tokens[t] * (size_t) (n_embd / 32 * kQ8Block) +
                         ((size_t) blockIdx.x * 8 + ib) * kQ8Block;
    const float d = granite::kernels::f32_from_f16(*(const uint16_t*) blk);
    const int8_t* q = (const int8_t*) blk + 2 + 8 * il;
    float* y = x + (size_t) t * n_embd + (size_t) blockIdx.x * 256 + 32 * ib + 8 * il;
    for (int j = 0; j < 8; ++j) y[j] = __fmul_rn((float) q[j], d);
}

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

void embed_rows(const void* table, const int32_t* tokens, int n_tok, int64_t n_embd, float* x, void* stream) {
    if (n_tok <= 0) return;
    if (!table || !tokens || !x || n_embd <= 0 || n_embd % 256 != 0) {
        granite::log::error("granite", "embed_rows: bad arguments");
        std::exit(1);
    }
    embed_rows_kernel<<<dim3((unsigned) (n_embd / 256), (unsigned) n_tok), 32, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) table, tokens, n_embd, x);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        granite::log::error("granite", "embed_rows: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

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
