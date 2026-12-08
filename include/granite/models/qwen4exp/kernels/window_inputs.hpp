// include/granite/models/qwen4exp/kernels/window_inputs.hpp - a decode window's residual streams from its token rows.
//
// The rows themselves come from the Q8_0 token embedding through kernels::iq_embed_rows (type 8, device token ids);
// every hyper-connection stream starts as a copy of its token's row.
#pragma once

#include <cstdint>

namespace granite::models::qwen4exp {

/// R[t][c][:] = x[t][:] for the hc streams: x (n_tok, n_embd) -> R (n_tok, hc, n_embd).
void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream);

}  // namespace granite::models::qwen4exp
