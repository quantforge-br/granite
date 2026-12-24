#pragma once
// src/models/mistral5/kernels/ll_share.cuh - a window row's exchange with the other card inside the kernel that reads it
// (LlShare in include/granite/models/mistral5/kernels.hpp).
#include "granite/kernels/peer_exchange.cuh"
#include "granite/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

namespace granite::models::mistral5 {

/// v, a lane's four values from `at` on (a warp's lanes side by side), as FP16 plus the other card's as FP16: the bits of
/// pair_sum_half. Two lanes send and take their eight values together, and leave the words they took empty.
__device__ __forceinline__ void add_share(float (&v)[4], const LlShare& s, size_t at) {
    namespace bk = granite::kernels;
    const uint32_t w0 = bk::ll_word(v[0], v[1]), w1 = bk::ll_word(v[2], v[3]);
    const uint32_t n0 = __shfl_xor_sync(0xffffffffu, w0, 1), n1 = __shfl_xor_sync(0xffffffffu, w1, 1);
    float x[8] = {};
    if (!(threadIdx.x & 1)) {
        bk::ll_send(s.out + at / 2, make_uint4(w0, w1, n0, n1));
        bk::ll_take(s.in + at / 2, x, s.abort);
        *reinterpret_cast<uint4*>(s.in + at / 2) = make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float other = __shfl_xor_sync(0xffffffffu, x[4 + k], 1);
        v[k] = bk::half_value(bk::half_bits(v[k])) + (threadIdx.x & 1 ? other : x[k]);
    }
}

}  // namespace granite::models::mistral5
