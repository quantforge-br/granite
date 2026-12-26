// src/models/nemotron_h/kernels/residual.cu - the residual between two blocks (granite/models/nemotron_h/kernels.hpp): the last
// block's update, the norm and the roundings the next block's products read, in one launch. A block a row, a thread four of its
// values, the sums in a fixed order.
#include "units.cuh"

#include "granite/kernels/peer_exchange.cuh"

#include <cuda_bf16.h>

namespace granite::models::nemotron_h {
namespace {

namespace bk = granite::kernels;

constexpr int kThreads = kEmbd / 4, kWarps = kThreads / 32;
static_assert(kThreads == 32 * kWarps && kWarps == 21);

__device__ __forceinline__ float4 plus(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

/// The card's part of a row's four values from `col` on, as FP16: its slots' sum, in their order.
__device__ __forceinline__ uint2 slots_words(const uint16_t* row, int col) {
    float4 s[kSlots];
#pragma unroll
    for (int k = 0; k < kSlots; ++k) s[k] = bk::half_values(*reinterpret_cast<const uint2*>(row + (size_t) k * kEmbd + col));
    float4 d = s[0];
#pragma unroll
    for (int k = 1; k < kSlots; ++k) d = plus(d, s[k]);
    return bk::half_words(d);
}

__global__ void __launch_bounds__(kThreads) residual_kernel(float* __restrict__ h, const Update u, const Read r) {
    __shared__ float part[kWarps], inv;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = blockIdx.x, col = 4 * tid;
    const size_t at = (size_t) t * kEmbd + col;
    float4 v;
    if (u.tokens != nullptr) {
        const uint2 e = *reinterpret_cast<const uint2*>(u.embd + (size_t) u.tokens[t] * kEmbd + col);
        v = make_float4(__uint_as_float(e.x << 16), __uint_as_float(e.x & 0xffff0000u), __uint_as_float(e.y << 16), __uint_as_float(e.y & 0xffff0000u));
        *reinterpret_cast<float4*>(h + at) = v;
    } else {
        v = *reinterpret_cast<const float4*>(h + at);
        if (u.slots != nullptr || u.own != nullptr) {
            float4 d;
            if (u.slots != nullptr) {   // the card's part leaves for the other card first
                const uint2 w = slots_words(u.slots + (size_t) t * kSlots * kEmbd, col);
                d = bk::half_values(w);
                if (u.link.to != nullptr) {
                    const uint32_t w0 = w.x != 0xffffffffu ? ~w.x : 1u, w1 = w.y != 0xffffffffu ? ~w.y : 1u;   // peer_exchange.cuh's ll_word
                    const uint32_t n0 = __shfl_xor_sync(0xffffffffu, w0, 1), n1 = __shfl_xor_sync(0xffffffffu, w1, 1);
                    if (!(tid & 1)) bk::ll_send(u.link.to + at / 2, make_uint4(w0, w1, n0, n1));
                }
            } else {
                d = bk::half_values(*reinterpret_cast<const uint2*>(u.own + at));
            }
            float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (u.other != nullptr) {
                o = bk::half_values(*reinterpret_cast<const uint2*>(u.other + at));
            } else if (u.link.from != nullptr) {   // two lanes take their eight values together, and leave the words empty
                float x[8] = {};
                if (!(tid & 1)) {
                    bk::ll_take(u.link.from + at / 2, x, u.link.abort);
                    *reinterpret_cast<uint4*>(u.link.from + at / 2) = make_uint4(0u, 0u, 0u, 0u);
                }
                float e[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float next = __shfl_xor_sync(0xffffffffu, x[4 + k], 1);
                    e[k] = tid & 1 ? next : x[k];
                }
                o = make_float4(e[0], e[1], e[2], e[3]);
            }
            v = plus(v, plus(d, o));
            *reinterpret_cast<float4*>(h + at) = v;
        }
    }
    if (r.norm == nullptr) return;
    float ss = __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, __fmul_rn(v.x, v.x))));
#pragma unroll
    for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = part[0];
#pragma unroll
        for (int i = 1; i < kWarps; ++i) s = __fadd_rn(s, part[i]);
        inv = rsqrtf(__fmaf_rn(s, 1.0f / kEmbd, kNormEps));
    }
    __syncthreads();
    const float4 g = __ldg(reinterpret_cast<const float4*>(r.norm + col));
    const float x[4] = {v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w};
    if (r.x != nullptr) *reinterpret_cast<float4*>(r.x + at) = make_float4(x[0], x[1], x[2], x[3]);
    if (r.b != nullptr) {
        const __nv_bfloat162 p = __floats2bfloat162_rn(x[0], x[1]), q = __floats2bfloat162_rn(x[2], x[3]);
        *reinterpret_cast<uint2*>(r.b + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&p), *reinterpret_cast<const uint32_t*>(&q));
    }
    if (r.q.q != nullptr) {   // eight lanes a group of 32
        float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
        for (int o = 4; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const Scale s(amax, 127.0f);
        uint32_t w = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) w |= (s.s8(x[k]) & 255u) << (8 * k);
        *reinterpret_cast<uint32_t*>(r.q.q + at) = w;
        if ((lane & 7) == 0) r.q.s[at / kUnit] = s.s;
    }
}

__global__ void __launch_bounds__(kThreads) slots_kernel(const uint16_t* __restrict__ slots, uint16_t* __restrict__ own) {
    const int col = 4 * threadIdx.x;
    *reinterpret_cast<uint2*>(own + (size_t) blockIdx.x * kEmbd + col) = slots_words(slots + (size_t) blockIdx.x * kSlots * kEmbd, col);
}

}  // namespace

void slots_sum(const uint16_t* slots, int T, uint16_t* own, void* stream) {
    slots_kernel<<<T, kThreads, 0, (cudaStream_t) stream>>>(slots, own);
    check_launch("slots");
}
void residual(float* h, const Update& u, const Read& r, int T, void* stream) {
    residual_kernel<<<T, kThreads, 0, (cudaStream_t) stream>>>(h, u, r);
    check_launch("residual");
}

}  // namespace granite::models::nemotron_h
