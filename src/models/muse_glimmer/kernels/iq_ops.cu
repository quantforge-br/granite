// src/models/muse_glimmer/kernels/iq_ops.cu - the steps between the products of a model in GGUF blocks
// (granite/models/muse_glimmer/kernels.hpp): the embedding's BF16 rows, and the residual's norm, the attention's gate
// and the SwiGLU with their values rounded for iq_rows (IqAct).
//
// A warp takes a group of 256 columns and a thread eight columns side by side, the two words of an operand's lane: a
// group's largest values and sums are a few shuffles of one warp, and its words need none.
#include "granite/models/muse_glimmer/kernels.hpp"

#include "granite/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <type_traits>

namespace granite::models::muse_glimmer {
namespace {

namespace bk = granite::kernels;

constexpr int kSpan = 8;         // groups a block takes where a group needs no other: the card shares a window's rows
constexpr int kRowGroups = 32;   // groups a row has at most where one block takes it whole

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " + cudaGetErrorString(e));
}
void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("muse_glimmer ") + what + ": invalid arguments");
}

template <class V, class F>
__device__ __forceinline__ V over_lanes(V v, int from, F&& f) {
#pragma unroll
    for (int o = from; o; o >>= 1) v = f(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float add(float a, float b) { return a + b; }
__device__ __forceinline__ float larger(float a, float b) { return fmaxf(a, b); }

// The sum of v over the block's warps (at most 32; every thread gets it), in a fixed order.
__device__ __forceinline__ float block_sum(float v, float* part) {
    const int lane = threadIdx.x & 31;
    v = over_lanes(v, 16, add);
    if (lane == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    v = over_lanes(lane < (int) blockDim.x / 32 ? part[lane] : 0.0f, 16, add);
    __syncthreads();
    return v;
}

// Eight values from column 8 i of a row whose address is a multiple of 16 bytes.
__device__ __forceinline__ void eight(const float* p, float (&v)[8]) {
    const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// Group g of token t's m rounded in two levels, v the lane's columns of it (8 lane ..): a step of max / (127 * 15), and
// for each 32 the least multiple of it, 1 to 15, that holds their largest.
__device__ __forceinline__ void quant_group(const float (&v)[8], int64_t t, int g, int m, const IqAct& a) {
    const int lane = threadIdx.x & 31, s = lane >> 2, q = lane & 3, tok = (int) (t & 7);
    const size_t tile = (size_t) (t >> 3) * (size_t) m + (size_t) g, at = tile * 8 + tok;
    float x = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) x = fmaxf(x, fabsf(v[i]));
    const float m32 = over_lanes(x, 2, larger);
    x = m32;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    const float s256 = fmaxf(x / (127.0f * 15.0f), 0x1p-24f);
    const int k = (int) fminf(fmaxf(ceilf(m32 / (127.0f * s256) - 1e-4f), 1.0f), 15.0f);
    const float r = 1.0f / (s256 * (float) k);
    uint32_t w[2] = {0, 0};
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = (int) fminf(fmaxf(rintf(v[i] * r), -127.0f), 127.0f);
        sum += c;
        w[i >> 2] |= (uint32_t) (c & 255) << (8 * (i & 3));
    }
    reinterpret_cast<uint2*>(a.frag)[((tile * 4 + (s >> 1)) * 32 + 4 * tok + q) * 2 + (s & 1)] = make_uint2(w[0], w[1]);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    if ((lane & 1) == 0) a.sums[at * 16 + (lane >> 1)] = (int16_t) (sum * k);
    uint32_t mult = (uint32_t) k << (4 * s);   // the eight multiples in one word
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) mult |= __shfl_xor_sync(0xffffffffu, mult, o);
    if (lane == 0) reinterpret_cast<uint2*>(a.rec)[at] = make_uint2(__float_as_uint(s256), mult);
}

// Token y in a block of m warps.
__global__ void __launch_bounds__(32 * kRowGroups) residual_kernel(float* __restrict__ h, const float* __restrict__ upd,
                                                                   const float* __restrict__ post_gain, float post_eps,
                                                                   const float* __restrict__ gain, float eps, int64_t T, int m, IqAct a,
                                                                   const float* __restrict__ edit, float edit_s) {
    __shared__ float part[kRowGroups];
    const int64_t t = blockIdx.x;
    const int i0 = 8 * threadIdx.x, E = m * kWGroup;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (t < T) {
        float* hr = h + (size_t) t * E + i0;
        eight(hr, v);
        float g[8], ss = 0.0f;
        eight(gain + i0, g);
        if (upd) {
            float z[8], p[8], su = 0.0f;
            eight(upd + (size_t) t * E + i0, z);
            eight(post_gain + i0, p);
            if (edit) {
                float e[8], dot = 0.0f;
                eight(edit + i0, e);
#pragma unroll
                for (int i = 0; i < 8; ++i) dot += z[i] * e[i];
                dot = block_sum(dot, part);
#pragma unroll
                for (int i = 0; i < 8; ++i) z[i] -= edit_s * e[i] * dot;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) su += z[i] * z[i];
            const float ru = 1.0f / sqrtf(block_sum(su, part) / (float) E + post_eps);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] += z[i] * ru * p[i];
            reinterpret_cast<float4*>(hr)[0] = make_float4(v[0], v[1], v[2], v[3]);
            reinterpret_cast<float4*>(hr)[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
        const float r = 1.0f / sqrtf(block_sum(ss, part) / (float) E + eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = v[i] * r * g[i];
    }
    quant_group(v, t, (int) (threadIdx.x >> 5), m, a);
}

// Token y's groups kSpan x .. of a value a column: x, x * sigmoid(y) or silu(x) * y.
enum class Of { kPlain, kGate, kSwiglu };
template <Of OF>
__global__ void __launch_bounds__(32 * kSpan) columns_kernel(const float* __restrict__ x, int64_t ldx, const float* __restrict__ y,
                                                             int64_t ldy, int64_t T, int m, IqAct a) {
    const int64_t t = blockIdx.y;
    const int g = (int) blockIdx.x * kSpan + (int) (threadIdx.x >> 5), i0 = g * kWGroup + 8 * (int) (threadIdx.x & 31);
    if (g >= m) return;
    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (t < T) {
        eight(x + (size_t) t * ldx + i0, v);
        if (OF != Of::kPlain) {
            float w[8];
            eight(y + (size_t) t * ldy + i0, w);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                v[i] = OF == Of::kGate ? v[i] * (1.0f / (1.0f + expf(-w[i]))) : v[i] * (1.0f / (1.0f + expf(-v[i]))) * w[i];
        }
    }
    quant_group(v, t, g, m, a);
}

constexpr int kThreads = 256;
__global__ void __launch_bounds__(kThreads) embed_bf16_kernel(const uint16_t* __restrict__ rows, const int32_t* __restrict__ tokens,
                                                              int E, float eps, bool norm, float* __restrict__ h) {
    __shared__ float part[kRowGroups];
    const int64_t t = blockIdx.x;
    const uint16_t* r = rows + (size_t) tokens[t] * E;
    float* o = h + (size_t) t * E;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < E; i += kThreads) {
        const float v = bk::f32_from_bf16(r[i]);
        o[i] = v;
        ss += v * v;
    }
    if (!norm) return;
    const float k = 1.0f / sqrtf(block_sum(ss, part) / (float) E + eps);
    for (int i = threadIdx.x; i < E; i += kThreads) o[i] *= k;
}

template <Of OF>
void columns(const char* what, const float* x, int64_t ldx, const float* y, int64_t ldy, int64_t T, int64_t n, const IqAct& a, void* stream) {
    if (T <= 0) return;
    // the rows are read four values at a time
    need(n > 0 && n % kWGroup == 0 && n / kWGroup <= kIqGroups && ldx >= n && ldx % 4 == 0 && ldy % 4 == 0, what);
    const int m = (int) (n / kWGroup);
    columns_kernel<OF><<<dim3((unsigned) ((m + kSpan - 1) / kSpan), (unsigned) iq_act_tokens(T)), 32 * kSpan, 0, (cudaStream_t) stream>>>(
        x, ldx, y, ldy, T, m, a);
    check(what);
}

}  // namespace

void embed_bf16(const uint16_t* rows, const int32_t* tokens, int64_t T, int64_t E, float eps, float* h, void* stream, bool norm) {
    if (T <= 0) return;
    embed_bf16_kernel<<<(unsigned) T, kThreads, 0, (cudaStream_t) stream>>>(rows, tokens, (int) E, eps, norm, h);
    check("embed_bf16");
}

void iq_act(const float* x, int64_t ld, int64_t T, int64_t K, const IqAct& a, void* stream) {
    columns<Of::kPlain>("iq_act", x, ld, x, ld, T, K, a, stream);
}

void iq_residual(float* h, const float* upd, const float* post_gain, float post_eps, const float* gain, float eps, int64_t T,
                 int64_t E, const IqAct& a, void* stream, const float* edit, float edit_s) {
    if (T <= 0) return;
    need((!upd || post_gain) && E > 0 && E % kWGroup == 0 && E / kWGroup <= kRowGroups, "iq_residual");
    const int m = (int) (E / kWGroup);
    residual_kernel<<<(unsigned) iq_act_tokens(T), 32 * m, 0, (cudaStream_t) stream>>>(h, upd, post_gain, post_eps, gain, eps, T, m, a, edit,
                                                                                       edit_s);
    check("iq_residual");
}

void iq_gate(const float* att, const float* gate, int64_t ld, int64_t T, int64_t n, const IqAct& a, void* stream) {
    columns<Of::kGate>("iq_gate", att, n, gate, ld, T, n, a, stream);
}

void iq_swiglu(const float* gu, int64_t ld, int64_t T, int64_t n, const IqAct& a, void* stream) {
    columns<Of::kSwiglu>("iq_swiglu", gu, ld, gu + n, ld, T, n, a, stream);
}

}  // namespace granite::models::muse_glimmer
