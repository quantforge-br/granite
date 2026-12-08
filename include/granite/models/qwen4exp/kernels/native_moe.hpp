// include/granite/models/qwen4exp/kernels/native_moe.hpp - the routed experts' weighted sum plus the shared expert.
#pragma once

#include <cstdint>

#include <vector_types.h>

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
//   - peer_ll and seq: the sum also written to the other card as LL words flagged with *seq + 1
//     (granite::kernels::pair_send's words); the kernel on the other card that reads them counts the exchange.
struct CombineMore {
    const float* shared_gate = nullptr;   ///< [n_tok] raw gate dots, or null (the shared row added as it is)
    uint2* peer_ll[2] = {};               ///< [n_tok][n_embd] the other card's LL buffers by the flag's parity, or null
    const uint32_t* seq = nullptr;        ///< with peer_ll: the card's count of exchanges
};
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream, const CombineMore& more = {});

}  // namespace granite::models::qwen4exp::kernels
