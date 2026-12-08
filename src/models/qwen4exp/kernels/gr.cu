// src/models/qwen4exp/kernels/gr.cu - the hyper-connection's write (gr.hpp), with the read's gate (hc_read.cuh).
#include "granite/models/qwen4exp/kernels/gr.hpp"

#include "hc_read.cuh"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp {
namespace {

using namespace hc;

// One thread per four values of one stream.
__global__ void gr_write_kernel(const float* __restrict__ R, const float* __restrict__ bo,
                                const float* __restrict__ inj, int T, float* R_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // float4 index over [T][4][2048]
    if (i >= T * kD / 4) return;
    const int t = i / (kD / 4), c = (i / (kH / 4)) % kS, d4 = i % (kH / 4);
    const float gate = hc_gate(inj[t * kS + c]);
    const float4 r = reinterpret_cast<const float4*>(R)[i];
    const float4 b = reinterpret_cast<const float4*>(bo + (size_t) t * kH)[d4];
    reinterpret_cast<float4*>(R_out)[i] =
        make_float4(fmaf(b.x, gate, r.x), fmaf(b.y, gate, r.y), fmaf(b.z, gate, r.z), fmaf(b.w, gate, r.w));
}

bool aligned(const void* p) { return (reinterpret_cast<uintptr_t>(p) % 16) == 0; }

}  // namespace

void gr_write(const float* R, const float* block_out, const float* inject, int T, float* R_out, void* stream) {
    if (T < 1 || !R || !block_out || !inject || !R_out || !aligned(R) || !aligned(block_out) || !aligned(R_out))
        throw std::invalid_argument("qwen4exp gr_write: arguments");
    const int n = T * kD / 4;
    gr_write_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(R, block_out, inject, T, R_out);
    const cudaError_t e = stream ? cudaGetLastError() : cudaDeviceSynchronize();
    if (e != cudaSuccess) throw std::runtime_error(std::string("qwen4exp gr_write: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::qwen4exp
