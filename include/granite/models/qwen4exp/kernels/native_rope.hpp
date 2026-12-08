// include/granite/models/qwen4exp/kernels/native_rope.hpp - the QSA layers' text rotary embedding.
#pragma once

#include "granite/kernels/rope_scaling.hpp"

namespace granite::models::qwen4exp::kernels {

// Text-only interleaved M-RoPE: F32 rows, 64 rotated channels (NEOX pairs i, i + 32), one position per row (a text
// token has the same position in every section, so the sections reduce to it). Positions are device int32, one per
// row, nonnegative, and stay live through graph replay. head_dim 128 or 256, exact x==out supported (otherwise the
// non-rotated channels are copied); partial overlap is rejected. Explicit stream, no allocation or synchronization.
//
// The scaling is the run's resolved configuration: none is the trained rotation exactly, linear/YaRN apply ggml's
// rope_yarn (interpolation mix, correction ramp along the pairs, mscale folded into cos and sin).
void native_rope_apply(const float* x, float* out, int rows, int head_dim,
                       int n_rot, const granite::kernels::RopeScaling& scaling, const int* positions, void* stream);

}  // namespace granite::models::qwen4exp::kernels
