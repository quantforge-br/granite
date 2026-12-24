#pragma once
// src/models/mistral5/kernels/i8_group.cuh - a group of 128 activations as int8 (I8Rows in
// include/granite/models/mistral5/kernels.hpp), written by the warp that holds it.

#include <cuda_runtime.h>

#include <cstdint>

namespace granite::models::mistral5 {

/// Four values at a 16-byte boundary.
__device__ __forceinline__ void load4(float (&v)[4], const float* p) {
    const float4 f = *reinterpret_cast<const float4*>(p);
    v[0] = f.x, v[1] = f.y, v[2] = f.z, v[3] = f.w;
}

/// The warp's 128 values, a lane l the values 4 l to 4 l + 3: each over a 127th of the largest magnitude, rounded, into
/// the group's words q and its scale s. The scale keeps 16 significant bits, rounded up, so that its product with a sum of the
/// products' int32 range is exact in fp32 arithmetic's intermediate.
__device__ __forceinline__ void i8_group(const float (&v)[4], int lane, uint32_t* q, float* s) {
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float scale = __uint_as_float((__float_as_uint(m * (1.0f / 127.0f)) + 0x1FFu) & ~0xFFu), inv = m > 0.f ? 1.0f / scale : 0.f;
    if (lane == 0) *s = scale;
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) w |= (uint32_t) (__float2int_rn(v[i] * inv) & 255) << (8 * i);
    // value 4 l belongs to thread l & 3 of an operand column: its words of the group's halves of 64 lie together
    q[(lane & 16) + 4 * (lane & 3) + 2 * ((lane >> 3) & 1) + ((lane >> 2) & 1)] = w;
}

}  // namespace granite::models::mistral5
