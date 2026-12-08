// include/granite/models/qwen4exp/kernels/gr.hpp - the hyper-connection's write: a block's output added to every stream
// of the residual, weighted per stream.
//
//   R_out[t][c][d] = R[t][c][d] + block_out[t][d] * 2 sigmoid(inject[t][c] / 4)
//
// The 2 sigmoid centres the weight on 1, so a zero injection is a plain residual add. The weight is the one the read
// takes when it folds a write (hc_read.hpp, apply), so a write done here and the same write folded into the next read
// give the same bits. The read itself is hc_read.hpp. All pointers are device memory, 16-byte aligned; R_out may be R.
#pragma once

namespace granite::models::qwen4exp {

/// `T` rows of [4][2048] streams; block_out is [T][2048], inject [T][4]. `stream` may be null (the call then
/// synchronises). Throws std::invalid_argument on bad arguments.
void gr_write(const float* R, const float* block_out, const float* inject, int T, float* R_out, void* stream);

}  // namespace granite::models::qwen4exp
