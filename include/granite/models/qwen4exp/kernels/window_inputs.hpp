// include/granite/models/qwen4exp/kernels/window_inputs.hpp - a decode window's residual streams from its token rows.
//
// The rows come from the Q8_0 token embedding (embed_rows, device token ids); every hyper-connection stream starts as
// a copy of its token's row.
#pragma once

#include <cstdint>

namespace granite::models::qwen4exp {

/// x[t][:] = row tokens[t] of the Q8_0 table (34-byte blocks: an f16 scale, then 32 int8 codes), each value the scale
/// times its code in fp32. n_embd is a multiple of 256; the ids are on the device.
void embed_rows(const void* table, const int32_t* tokens, int n_tok, int64_t n_embd, float* x, void* stream);

/// R[t][c][:] = x[t][:] for the hc streams: x (n_tok, n_embd) -> R (n_tok, hc, n_embd).
void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream);

}  // namespace granite::models::qwen4exp
