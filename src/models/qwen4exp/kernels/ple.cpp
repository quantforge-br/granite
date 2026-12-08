// src/models/qwen4exp/kernels/ple.cpp - see include/granite/models/qwen4exp/kernels/ple.hpp.
#include "granite/models/qwen4exp/kernels/ple.hpp"
#include "granite/kernels/bf16_gemv.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace granite::models::qwen4exp {

void ple_key_rows(const float* emb, int T, const PleWeights& w, float* key, void* stream) {
    if (emb == nullptr || key == nullptr || w.key_bf16 == nullptr || stream == nullptr || T < 1)
        throw std::invalid_argument("ple_key_rows: null input, key weight or stream, or no rows");
    // the multi-row MMVF takes up to eight rows; each row's arithmetic is its own, so a wider call goes eight at a time
    for (int t0 = 0; t0 < T; t0 += 8)
        granite::kernels::bf16_gemv_fp32_mmvf_multi(emb + (size_t) t0 * NG_N_EMBD, NG_N_EMBD, w.key_bf16,
                                           key + (size_t) t0 * NG_HC_DIM, NG_HC_DIM, NG_N_EMBD, NG_HC_DIM,
                                           std::min(8, T - t0), stream);
}

}  // namespace granite::models::qwen4exp
