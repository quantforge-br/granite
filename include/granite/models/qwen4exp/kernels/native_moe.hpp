// include/granite/models/qwen4exp/kernels/native_moe.hpp - the routed experts' weighted sum plus the shared expert.
#pragma once

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

// Pinned CUDA weighted-reduction contract, k in [1, 15]: parts are k contiguous F32 rows of n_embd and weights k F32
// values a token. The first product rounds to F32, the following products accumulate with FMA in expert order, and the
// optional shared row is added once afterwards (it is not router weighted). n_tok rows (parts [n,k,N], weights [n,k],
// shared/output [n,N]) in one launch, each row's arithmetic its own. Explicit stream, disjoint output, no allocation
// or synchronization.
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream);

}  // namespace granite::models::qwen4exp::kernels
