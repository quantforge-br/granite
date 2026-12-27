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

/// The squared ReLU relu(cap tanh(v / cap))^2 with tanh(x) as 1 - 2 / (exp(2 x) + 1), one path for all values: within 3e-7 of the
/// cap before the square, far under a step of the int8 it is rounded to.
struct SquaredRelu {
    float cap, rate;   // rate: 2 log2(e) / cap
    __host__ __device__ explicit SquaredRelu(float c) : cap(c), rate(2.8853900817779268f / c) {}
    __device__ __forceinline__ float operator()(float v) const {
        float e, y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v * rate));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(e + 1.0f));
        const float r = fmaxf(__fmaf_rn(-2.0f * cap, y, cap), 0.0f);
        return __fmul_rn(r, r);
    }
};

/// Where a lane's word lies in its group: value 4 l belongs to thread l & 3 of an operand column, whose words of the group's halves
/// of 64 lie together.
__device__ __forceinline__ int i8_place(int lane) { return (lane & 16) + 4 * (lane & 3) + 2 * ((lane >> 3) & 1) + ((lane >> 2) & 1); }
/// The scale of a group whose largest magnitude is m: a 127th of it, of 16 significant bits, rounded up, so that its product with a sum
/// of the products' int32 range is exact in fp32 arithmetic's intermediate.
__device__ __forceinline__ float i8_scale(float m) { return __uint_as_float((__float_as_uint(m * (1.0f / 127.0f)) + 0x1FFu) & ~0xFFu); }
/// The warp's 128 values, a lane l the values 4 l to 4 l + 3, over the group's scale and rounded: the lane's word and the scale.
__device__ __forceinline__ uint32_t i8_word(const float (&v)[4], float& scale) {
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    scale = i8_scale(m);
    const float inv = m > 0.f ? 1.0f / scale : 0.f;
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) w |= (uint32_t) (__float2int_rn(v[i] * inv) & 255) << (8 * i);
    return w;
}
/// The same into the group's words q and its scale s.
__device__ __forceinline__ void i8_group(const float (&v)[4], int lane, uint32_t* q, float* s) {
    float scale;
    const uint32_t w = i8_word(v, scale);
    if (lane == 0) *s = scale;
    q[i8_place(lane)] = w;
}

}  // namespace granite::models::mistral5
