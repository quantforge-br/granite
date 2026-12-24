// include/granite/kernels/half_bits.cuh - how a value that both cards must hold alike becomes FP16: a share of the residual's
// write, in an exchange and wherever one is kept. Device code only: include from a .cu.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace granite::kernels {

/// x as FP16 bits: the nearest, the finite range's ends for what lies past them.
__device__ __forceinline__ uint32_t half_bits(float x) {
    return __half_as_ushort(__float2half(x != x ? x : fminf(fmaxf(x, -65504.0f), 65504.0f)));
}
__device__ __forceinline__ float half_value(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
/// Four values, two a word.
__device__ __forceinline__ float4 half_values(uint2 w) {
    return make_float4(half_value(w.x & 0xffffu), half_value(w.x >> 16), half_value(w.y & 0xffffu), half_value(w.y >> 16));
}
__device__ __forceinline__ uint2 half_words(float4 v) {
    return make_uint2(half_bits(v.x) | half_bits(v.y) << 16, half_bits(v.z) | half_bits(v.w) << 16);
}

}  // namespace granite::kernels
