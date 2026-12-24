#pragma once
// src/models/mistral5/kernels/share.cuh - the rows whose sum both cards hold: a window's, exchanged inside the kernel that
// reads them (LlShare in include/granite/models/mistral5/kernels.hpp), and a chunk's, whose parts both cards hold by then
// (HalfShare). Each part enters the sum as FP16, so both cards get the same bits.
#include "granite/kernels/half_bits.cuh"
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

/// v, a lane's four values from `at` on, of a chunk's rows.
__device__ __forceinline__ void load_share(float (&v)[4], const HalfShare& s, size_t at) {
    namespace bk = granite::kernels;
    const float4 a = bk::half_values(*reinterpret_cast<const uint2*>(s.own + at)), b = bk::half_values(__ldcg(reinterpret_cast<const uint2*>(s.other + at)));
    v[0] = a.x + b.x, v[1] = a.y + b.y, v[2] = a.z + b.z, v[3] = a.w + b.w;
}
__device__ __forceinline__ void put_row(const RowsOut& out, int64_t i, float v) {
    if (out.half) out.half[i] = (uint16_t) granite::kernels::half_bits(v);
    else out.y[i] = v;
}

}  // namespace granite::models::mistral5
