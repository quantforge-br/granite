// include/granite/models/qwen4exp/kernels/expert_blob.hpp - where a routed expert's matrices are in its blob.
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::models::qwen4exp::kernels {

/// An expert's blob: n_ff gate rows and n_ff up rows of 2048 values, then 2048 down rows of n_ff values.
struct ExpertBlob {
    int gu_type = -1, d_type = -1;      ///< ggml type ids of the gate and up rows, and of the down rows
    int64_t n_ff = 0;
    size_t gu_row = 0, d_row = 0;       ///< bytes of a gate or up row, and of a down row
    size_t up_off = 0, down_off = 0;    ///< byte offsets of the up rows and of the down rows
    size_t bytes = 0;                   ///< the whole blob
};

}  // namespace granite::models::qwen4exp::kernels
