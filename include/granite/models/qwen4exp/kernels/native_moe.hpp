// include/granite/models/qwen4exp/kernels/native_moe.hpp - the routed experts' weighted sum plus the shared expert.
#pragma once

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

// Pinned CUDA weighted-reduction contract, k in [1, 15]: parts are k contiguous F32 rows of n_embd and weights k F32
// values a token. The first product rounds to F32, the following products accumulate with FMA in expert order, and the
// optional shared row is added once afterwards (it is not router weighted). n_tok rows (parts [n,k,N], weights [n,k],
// shared/output [n,N]) in one launch, each row's arithmetic its own. Explicit stream, disjoint output, no allocation
// or synchronization.
//
// CombineMore folds the two steps around the sum into its launch, each the same bits as its own kernel:
//   - shared_gate: the shared row times sigmoid(g) of its token first (shared_expert_multi's gate: the pinned
//     sigmoid, the product rounded to F32 with denormals kept), then added;
//   - peer and sent: the sum also written to the other card's receive buffer and the card's send counted
//     (granite::kernels::pair_send's copy and count); the next kernel on the stream must receive it.
struct CombineMore {
    const float* shared_gate = nullptr;   ///< [n_tok] raw gate dots, or null (the shared row added as it is)
    float* peer = nullptr;                ///< [n_tok][n_embd] the other card's receive buffer, or null
    uint32_t* sent = nullptr;             ///< with peer: the card's send count
};
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream, const CombineMore& more = {});

}  // namespace granite::models::qwen4exp::kernels
