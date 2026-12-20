// include/granite/kernels/row_norm.hpp - RMS norms of fp32 rows of up to 8192 values, alone and fused with the hyper-connection
// collapse that feeds them.
//
// A call takes T tokens (any T >= 1) and the result for a token does not depend on T. `stream` may be null (the call then
// synchronises).
#pragma once

#include <cstdint>

namespace granite::kernels {

/// out[t][i] = x[t][i] * rsqrt(mean(x[t]^2) + eps) * w[i], one fp32 row of n (multiple of 4, at most 8192) per token.
void rms_norm_rows(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream);

/// The bits of rms_norm_rows rounded to BF16, without materialising the intermediate FP32 row.
void rms_norm_bf16(const float* x, const float* w, int n_tokens, int n, float eps, uint16_t* out, void* stream);

/// hc_pre followed by rms_norm_rows in one launch: cur = hc_pre(x, pre) is stored, out = rms_norm(cur) * w.
void hc_pre_rms_norm(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n, float eps,
                     float* cur, float* out, void* stream);

void layernorm_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                    void* stream);
}  // namespace granite::kernels
