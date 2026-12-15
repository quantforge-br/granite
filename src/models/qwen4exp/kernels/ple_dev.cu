// src/models/qwen4exp/kernels/ple_dev.cu - see include/granite/models/qwen4exp/kernels/ple_dev.hpp.
#include "granite/models/qwen4exp/kernels/ple_dev.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp {
namespace {

static_assert(NGRAM_SIZE == 3, "a token's context is itself and two predecessors");

__constant__ int8_t kIq4NlDev[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// head h of token t: thread 0 hashes the token's context (ngram_rows), then a thread per value decodes the row
// (PleTable::read_row)
__device__ __forceinline__ void ple_dev_gather_dev(const PleDev& d, const int32_t* __restrict__ tokens,
                                                   const int32_t* __restrict__ prev2, float* __restrict__ out, int h,
                                                   int t) {
    __shared__ uint32_t s_row;
    __shared__ uint16_t s_w[PLE_Q8_ROW_BYTES / 2];
    if (threadIdx.x == 0) {
        // the token's predecessors, oldest first: prev2, then the window's earlier tokens
        int32_t p[NGRAM_SIZE - 1];
        for (int s = 0; s < NGRAM_SIZE - 1; ++s) {
            const int j = t - (NGRAM_SIZE - 1) + s;   // index into the window; negative reads prev2
            p[s] = j >= 0 ? tokens[j] : *(const volatile int32_t*) (prev2 + (NGRAM_SIZE - 1) + j);
        }
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[t];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            const int32_t v = cut ? TOKEN_NULL : p[(NGRAM_SIZE - 1) - s];
            cut = cut || v < 0 || v == d.consts.eos;
            ctx[s] = cut ? d.consts.eos : v;
        }
        const int n = h / HEADS_PER_NGRAM + 2;
        uint64_t mixed = (uint64_t) ctx[0] * d.consts.mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * d.consts.mult[j];
        s_row = (uint32_t) (mixed % d.consts.vocab[h] + d.consts.offset[h]);
    }
    __syncthreads();
    const uint32_t row = s_row;
    float* const o = out + ((size_t) t * PLE_N_HEADS + h) * PLE_HEAD_DIM;
    const int i = threadIdx.x;
    if (row >= d.n_rows) {   // an out-of-range row reads as zeros
        o[i] = 0.0f;
        return;
    }
    // One block reads one row. Every lane chooses the same source and uses the original packed bytes.
    const uint64_t n = d.per_card;
    const uint8_t* base = row < n ? d.card[0] : row < 2 * n ? d.card[1] : d.rows;
    const uint64_t local = row < n ? row : row < 2 * n ? row - n : row - 2 * n;
    const uint16_t* src = (const uint16_t*) (base + local * d.row_bytes);
    if (i < d.row_bytes / 2) s_w[i] = src[i];
    __syncthreads();
    if (d.row_bytes == PLE_Q8_ROW_BYTES) {
        const uint16_t* blk = s_w + (i / 32) * 17;
        const float sc = granite::kernels::f32_from_f16(blk[0]);
        o[i] = __fmul_rn(sc, (float) reinterpret_cast<const int8_t*>(blk + 1)[i % 32]);
        return;
    }
    // IQ4_NL: 18-byte blocks, an f16 scale then split halves (byte j holds values j and j + 16)
    const uint8_t* blk = (const uint8_t*) s_w + (size_t) (i / 32) * 18;
    const int j = i % 32;
    const float sc = granite::kernels::f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
    const uint8_t q = blk[2 + (j & 15)];
    o[i] = __fmul_rn(sc, (float) kIq4NlDev[j < 16 ? (q & 15) : (q >> 4)]);
}

__global__ void __launch_bounds__(PLE_HEAD_DIM) ple_dev_gather_kernel(PleDev d, const int32_t* __restrict__ tokens,
                                                                      const int32_t* __restrict__ prev2,
                                                                      float* __restrict__ out) {
    ple_dev_gather_dev(d, tokens, prev2, out, (int) blockIdx.x, (int) blockIdx.y);
}

static_assert(PLE_Q8_ROW_BYTES / 2 <= PLE_HEAD_DIM, "a thread per value loads the row");

}  // namespace

bool ple_dev_get(const PleHostView& v, const PleConsts& consts, PleDev& out, std::string& why) {
    if (v.device == nullptr) {
        why = "the n-gram table has no mapped registration (not pinned in RAM, or the driver refused it)";
        return false;
    }
    if (((uintptr_t) v.device & 1) != 0) {
        why = "the n-gram table's rows are not 2-byte aligned";
        return false;
    }
    if (v.row_bytes != PLE_ROW_BYTES && v.row_bytes != PLE_Q8_ROW_BYTES) {
        why = "unsupported n-gram row width";
        return false;
    }
    out = {};
    out.row_bytes = v.row_bytes;
    out.rows = v.device;
    out.n_rows = v.n_rows;
    out.consts = consts;
    granite::log::info("granite qwen4exp", "PLE gathers read %.2f GiB of mapped host rows",
                       (double) v.n_rows * v.row_bytes / (1u << 30));
    return true;
}

void ple_dev_gather(const PleDev& d, const int32_t* tokens, const int32_t* prev2, int T, float* out, void* stream) {
    if (!d.n_rows || d.per_card > d.n_rows / 2 || (d.per_card && (!d.card[0] || !d.card[1])) ||
        (d.n_rows > 2 * d.per_card && !d.rows) || T < 1 || !tokens || !prev2 || !out)
        throw std::invalid_argument("ple_dev_gather: incomplete table, no tokens or a null buffer");
    ple_dev_gather_kernel<<<dim3(PLE_N_HEADS, (unsigned) T), PLE_HEAD_DIM, 0, (cudaStream_t) stream>>>(d, tokens, prev2,
                                                                                                       out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ple_dev_gather: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::qwen4exp
