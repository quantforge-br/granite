// src/models/qwen4exp/kernels/shared_expert.cu - the shared expert of a decode window (shared_expert.hpp).
//
// The projections are native MMVQ (q8_1 activations), the SwiGLU is the pinned CUDA op_silu times up, quantized again
// for the down projection; the scalar gate is the BF16 MMVF of the unrounded input, then an FP32 sigmoid that scales
// the down output.
#include "granite/models/qwen4exp/kernels/shared_expert.hpp"
#include "granite/models/qwen4exp/kernels/dense_i8row.hpp"
#include "granite/kernels/bf16_gemv.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp::kernels {
namespace {

namespace gk = granite::kernels;

constexpr int THREADS = 128;
// rows a call runs at once (the int8-row products' column cap); a chunk takes its own rows of the q8_1 scratch
constexpr int kSharedMultiRows = 320;

// out[t] *= sigmoid(g[t]), the pinned CUDA sigmoid (explicit intrinsics, so the bits do not follow the build flags)
__global__ void sigmoid_scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    gk::pdl_launch_dependents();
    gk::pdl_wait();
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-g[t]));
        out[(size_t) t * n + i] *= gt;
    }
}

// A projection of either form: the int8 rows here, any other type on the shared kernels.
void mmvq(int type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (type == kI8RowType) return i8row_mmvq(w, x_q8_1, y, n_in, n_out, ncols, stream);
    gk::native_mmvq(type, w, x_q8_1, y, n_in, n_out, ncols, stream);
}

// silu(gate) * up into the down projection: one launch where the down rows are int8 (each block quantizes the input
// itself, the same bits), else the q8_1 kernel and the projection
void swiglu_down(const NativeSharedWeights& nw, const float* gate, const float* up, float* out, int64_t n_ff,
                 int64_t n_embd, int n_tok, void* stream) {
    if (nw.down_type == kI8RowType && i8row_swiglu_down_supported((int) n_ff, n_tok, nw.down_data)) {
        i8row_swiglu_down(gate, up, nw.down_data, out, (int) n_ff, (int) n_embd, n_tok, stream);
        return;
    }
    gk::native_swiglu_quantize_q8_1(gate, up, nw.q8_1, (int) n_ff, n_tok, stream);
    mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
}

// gate and up of the q8_1 rows in nw.q8_1: one launch where both are int8 rows
void gate_up(const NativeSharedWeights& nw, float* gate, float* up, int64_t n_embd, int64_t n_ff, int n_tok, void* stream,
             void* stream2, void* join) {
    if (nw.gate_type == kI8RowType && nw.up_type == kI8RowType) {
        const I8RowMat m[2] = {{nw.gate_data, gate, (int) n_ff}, {nw.up_data, up, (int) n_ff}};
        i8row_mmvq_multi(m, 2, nw.q8_1, (int) n_embd, n_tok, stream);
        return;
    }
    mmvq(nw.gate_type, nw.gate_data, nw.q8_1, gate, (int) n_embd, (int) n_ff, n_tok, stream);
    if (stream2 != nullptr) {
        mmvq(nw.up_type, nw.up_data, nw.q8_1, up, (int) n_embd, (int) n_ff, n_tok, stream2);
        cudaEventRecord((cudaEvent_t) join, (cudaStream_t) stream2);
        cudaStreamWaitEvent((cudaStream_t) stream, (cudaEvent_t) join, 0);
    } else {
        mmvq(nw.up_type, nw.up_data, nw.q8_1, up, (int) n_embd, (int) n_ff, n_tok, stream);
    }
}

NativeSharedWeights rows_from(const NativeSharedWeights& nw, int t0, int64_t n_embd) {
    NativeSharedWeights c = nw;
    c.q8_1 = static_cast<uint8_t*>(nw.q8_1) + gk::native_q8_1_bytes((int) n_embd, 1) * (size_t) t0;
    return c;
}

}  // namespace

void shared_expert_multi(int n_tok, const float* x, const NativeSharedWeights& nw, const uint16_t* gate_inp_bf16,
                         float* gate, float* up, float* g, float* out, int64_t n_embd, int64_t n_ff, void* stream,
                         void* g_ready) {
    if (n_tok > kSharedMultiRows) {   // a wider window by calls of kSharedMultiRows rows: every row's arithmetic is its own
        for (int t0 = 0; t0 < n_tok; t0 += kSharedMultiRows)
            shared_expert_multi(std::min(kSharedMultiRows, n_tok - t0), x + (size_t) t0 * n_embd, rows_from(nw, t0, n_embd),
                                gate_inp_bf16, gate + (size_t) t0 * n_ff, up + (size_t) t0 * n_ff, g + t0,
                                out + (size_t) t0 * n_embd, n_embd, n_ff, stream, g_ready);
        return;
    }
    if (n_tok < 1 || n_ff > n_embd || !x || !g || !out || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data ||
        !stream)
        throw std::invalid_argument("shared_expert_multi: needs tokens, native weights, scratch and a stream");
    const cudaStream_t cs = (cudaStream_t) stream;
    gk::native_quantize_q8_1(x, nw.q8_1, (int) n_embd, n_tok, stream);
    gate_up(nw, gate, up, n_embd, n_ff, n_tok, stream, nullptr, nullptr);
    swiglu_down(nw, gate, up, out, n_ff, n_embd, n_tok, stream);
    if (gate_inp_bf16 == nullptr && g_ready != nullptr) cudaStreamWaitEvent(cs, (cudaEvent_t) g_ready, 0);
    const dim3 grid((unsigned) ((n_embd + THREADS - 1) / THREADS), (unsigned) n_tok);
    if (n_tok > 1) {   // one gemv for all rows (each row's output its single-row call's), then the sigmoid and scale
        if (gate_inp_bf16 != nullptr)
            for (int t0 = 0; t0 < n_tok; t0 += 8)
                gk::bf16_gemv_fp32_mmvf_multi(x + (size_t) t0 * n_embd, n_embd, gate_inp_bf16, g + t0, 1, n_embd, 1,
                                              std::min(8, n_tok - t0), stream);
        gk::launch_pdl(sigmoid_scale_rows_kernel, grid, dim3(THREADS), 0, cs, out, (const float*) g, (int) n_embd);
    } else {
        if (gate_inp_bf16 != nullptr) gk::bf16_gemv_fp32_mmvf(x, gate_inp_bf16, g, n_embd, 1, stream);
        sigmoid_scale_rows_kernel<<<grid, THREADS, 0, cs>>>(out, g, (int) n_embd);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
}

void shared_expert_multi_rows(int n_tok, const NativeSharedWeights& nw, float* gate, float* up, float* out,
                              int64_t n_embd, int64_t n_ff, void* stream, void* stream2, void* join) {
    if (n_tok > kSharedMultiRows) {   // by calls of kSharedMultiRows rows, each chunk's rows of nw.q8_1 its own
        for (int t0 = 0; t0 < n_tok; t0 += kSharedMultiRows)
            shared_expert_multi_rows(std::min(kSharedMultiRows, n_tok - t0), rows_from(nw, t0, n_embd),
                                     gate + (size_t) t0 * n_ff, up + (size_t) t0 * n_ff, out + (size_t) t0 * n_embd, n_embd,
                                     n_ff, stream, stream2, join);
        return;
    }
    if (n_tok < 1 || n_ff > n_embd || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data || !stream ||
        (stream2 != nullptr && join == nullptr))
        throw std::invalid_argument("shared_expert_multi_rows: needs tokens, native weights, rows and a stream");
    gate_up(nw, gate, up, n_embd, n_ff, n_tok, stream, stream2, join);
    swiglu_down(nw, gate, up, out, n_ff, n_embd, n_tok, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi_rows: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::qwen4exp::kernels
