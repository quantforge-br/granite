// src/models/nemotron_h/kernels/draft.cu - the DFlash 2 drafter's steps between its products (granite/models/nemotron_h/kernels.hpp).
#include "units.cuh"

#include "granite/kernels/half_bits.cuh"
#include "granite/kernels/peer_exchange.cuh"

#include <cuda_bf16.h>

#include <cmath>

namespace granite::models::nemotron_h {
namespace {

namespace bk = granite::kernels;

constexpr int kThreads = kEmbd / 4, kWarps = kThreads / 32;   // a thread has four columns
constexpr int kOutput = 2 * kConvGroups;                      // where the output convolution's values of a row start

__device__ __forceinline__ float4 widened(uint2 e) {
    return make_float4(__uint_as_float(e.x << 16), __uint_as_float(e.x & 0xffff0000u), __uint_as_float(e.y << 16), __uint_as_float(e.y & 0xffff0000u));
}
/// a z + b y + v
__device__ __forceinline__ float4 mixed(float4 a, float4 z, float4 b, float4 y, float4 v) {
    return make_float4(a.x * z.x + b.x * y.x + v.x, a.y * z.y + b.y * y.y + v.y, a.z * z.z + b.z * y.z + v.z, a.w * z.w + b.w * y.w + v.w);
}
__device__ __forceinline__ float4 plus(float4 a, float b) { return make_float4(a.x + b, a.y + b, a.z + b, a.w + b); }

/// One block for the whole draft block: the output convolution needs a row and the one before it, whose parts arrive once.
__global__ void __launch_bounds__(kThreads) step_kernel(float* __restrict__ h, const DraftStep s, int T) {
    __shared__ float part[kBlock][kWarps], inv[kBlock];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, col = 4 * tid, group = col / kConvGroup;
    const float4 none = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v[kBlock], last = none, b0 = none, b1 = none;
    if (s.base != nullptr) b0 = *reinterpret_cast<const float4*>(s.base + col), b1 = *reinterpret_cast<const float4*>(s.base + kEmbd + col);
#pragma unroll
    for (int t = 0; t < kBlock; ++t) {
        if (t >= T) break;
        const size_t at = (size_t) t * kEmbd + col;
        if (s.tokens != nullptr) {
            v[t] = widened(*reinterpret_cast<const uint2*>(s.embd + (size_t) s.tokens[t] * kEmbd + col));
        } else {
            float4 z = bk::half_values(*reinterpret_cast<const uint2*>(s.own + at));
            if (s.link.from != nullptr) {   // two lanes take their eight values together, and leave the words empty
                float x[8] = {};
                if (!(tid & 1)) {
                    bk::ll_take(s.link.from + at / 2, x, s.link.abort);
                    *reinterpret_cast<uint4*>(s.link.from + at / 2) = make_uint4(0u, 0u, 0u, 0u);
                }
                float e[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float next = __shfl_xor_sync(0xffffffffu, x[4 + k], 1);
                    e[k] = tid & 1 ? next : x[k];
                }
                z = make_float4(z.x + e[0], z.y + e[1], z.z + e[2], z.w + e[3]);
            }
            const float* const e = s.e + (size_t) t * kConvRows + kOutput + group;
            v[t] = mixed(plus(b0, e[0]), z, plus(b1, e[kConvGroups]), last, *reinterpret_cast<const float4*>(h + at));
            last = z;
        }
        *reinterpret_cast<float4*>(h + at) = v[t];
        float ss = v[t].x * v[t].x + v[t].y * v[t].y + v[t].z * v[t].z + v[t].w * v[t].w;
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) part[t][warp] = ss;
    }
    __syncthreads();
    if (tid < T) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) ss += part[tid][i];
        inv[tid] = rsqrtf(ss * (1.0f / kEmbd) + s.eps);
    }
    __syncthreads();
    const float4 g = *reinterpret_cast<const float4*>(s.norm + col);
#pragma unroll
    for (int t = 0; t < kBlock; ++t) {
        if (t >= T) break;
        const size_t at = (size_t) t * kEmbd + col;
        const float x[4] = {v[t].x * inv[t] * g.x, v[t].y * inv[t] * g.y, v[t].z * inv[t] * g.z, v[t].w * inv[t] * g.w};
        if (s.x != nullptr) *reinterpret_cast<float4*>(s.x + at) = make_float4(x[0], x[1], x[2], x[3]);
        if (s.b != nullptr) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(x[0], x[1]), q = __floats2bfloat162_rn(x[2], x[3]);
            *reinterpret_cast<uint2*>(s.b + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&p), *reinterpret_cast<const uint32_t*>(&q));
        }
        if (s.q.q != nullptr) put8(x, s.q, at);
    }
}

/// A block a row.
__global__ void __launch_bounds__(kThreads) conv_kernel(const float* __restrict__ x, const float* __restrict__ e, const float* __restrict__ base, const Act8 out) {
    const int col = 4 * threadIdx.x, t = blockIdx.x;
    const size_t at = (size_t) t * kEmbd + col;
    const float* const mine = e + (size_t) t * kConvRows + col / kConvGroup;
    const float4 none = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 z = *reinterpret_cast<const float4*>(x + at), y = t ? *reinterpret_cast<const float4*>(x + at - kEmbd) : none;
    const float4 u = mixed(plus(*reinterpret_cast<const float4*>(base + col), mine[0]), z, plus(*reinterpret_cast<const float4*>(base + kEmbd + col), mine[kConvGroups]), y, none);
    const float v[4] = {u.x, u.y, u.z, u.w};
    put8(v, out, at);
}

/// A block a row of `width` / 4 threads.
__global__ void swiglu_kernel(const float* __restrict__ y, int width, const Act8 out) {
    const size_t at = (size_t) blockIdx.x * width + 4 * threadIdx.x;
    const float4 g = *reinterpret_cast<const float4*>(y + (size_t) blockIdx.x * width + at), u = *reinterpret_cast<const float4*>(y + (size_t) (blockIdx.x + 1) * width + at);
    const auto of = [](float a, float b) { return __fdividef(a, 1.0f + expf(-a)) * b; };
    const float v[4] = {of(g.x, u.x), of(g.y, u.y), of(g.z, u.z), of(g.w, u.w)};
    put8(v, out, at);
}

/// A head of a block's kHeadDim threads normed to a mean square of 1, times its gain, then rotated by its position: value i with
/// value i + 64, by pos * inv_freq[i].
__device__ __forceinline__ float turned(float x, float gain, float eps, int pos, const DraftRope& rope) {
    __shared__ float v[kHeadDim], part[kHeadDim / 32];
    constexpr int kHalf = kHeadDim / 2;
    const int d = threadIdx.x, i = d % kHalf;
    float ss = x * x;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) part[d >> 5] = ss;
    __syncthreads();
    v[d] = x * rsqrtf((part[0] + part[1] + part[2] + part[3]) * (1.0f / kHeadDim) + eps) * gain;
    __syncthreads();
    float sn, cs;
    sincosf((float) pos * rope.inv_freq[i], &sn, &cs);
    return d < kHalf ? v[i] * cs - v[i + kHalf] * sn : v[i + kHalf] * cs + v[i] * sn;
}

/// Block (row, layer), a thread a value of the key and of the value.
__global__ void __launch_bounds__(kHeadDim) context_kernel(const float* __restrict__ kv, const float* __restrict__ k_norm, float eps, const DraftRope rope,
                                                           const Place* __restrict__ at, const DraftRings R) {
    const int d = threadIdx.x, t = blockIdx.x, l = blockIdx.y, pos = at->pos + t;
    const float* const row = kv + ((size_t) t * R.layers + l) * 2 * kHeadDim;
    const float k = turned(row[d], k_norm[l * kHeadDim + d], eps, pos, rope);
    const size_t cell = (size_t) (pos % R.cells[l]) * kHeadDim + d;
    R.ring[l].k[cell] = (uint16_t) bk::half_bits(k);
    R.ring[l].v[cell] = (uint16_t) bk::half_bits(row[kHeadDim + d]);
}

/// Block (row, head): a query head, or the last: the key and the value, into the ring.
__global__ void __launch_bounds__(kHeadDim) heads_kernel(const float* __restrict__ y, const float* __restrict__ q_norm, const float* __restrict__ k_norm, float eps,
                                                         const DraftRope rope, const Place* __restrict__ at, const Cells ring, int cells, float* __restrict__ q) {
    const int d = threadIdx.x, t = blockIdx.x, head = blockIdx.y, pos = at->pos + t;
    const bool key = head == kHeadsShare;
    const float* const row = y + (size_t) t * kAttnRows + head * kHeadDim;
    const float v = turned(row[d], (key ? k_norm : q_norm)[d], eps, pos, rope);
    if (!key) {
        q[(size_t) t * kQShare + head * kHeadDim + d] = v;
        return;
    }
    const size_t cell = (size_t) (pos % cells) * kHeadDim + d;
    ring.k[cell] = (uint16_t) bk::half_bits(v);
    ring.v[cell] = (uint16_t) bk::half_bits(row[kHeadDim + d]);
}

/// A warp a row, a lane a list: the best of the lists' heads, kDraftTop times.
__global__ void __launch_bounds__(32) pick_kernel(const int2* __restrict__ lists, int per_row, float* __restrict__ rows) {
    const int lane = threadIdx.x;
    const int2* const mine = lists + ((size_t) blockIdx.x * per_row + (lane < per_row ? lane : 0)) * kDraftTop;
    float2* const out = reinterpret_cast<float2*>(rows + (size_t) blockIdx.x * kDraftStride);
    const auto entry = [&](int i) { return lane < per_row && i < kDraftTop ? mine[i] : make_int2(kVocab, (int) 0xff800000u); };
    int next = 0;
    int2 head = entry(0);
    if (lane == 0) out[0] = make_float2(0.0f, 0.0f);
#pragma unroll 1
    for (int n = 0; n < kDraftTop; ++n) {
        float v = __int_as_float(head.y);
        int id = head.x;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float w = __shfl_xor_sync(0xffffffffu, v, o);
            const int j = __shfl_xor_sync(0xffffffffu, id, o);
            if (w > v || (w == v && j < id)) v = w, id = j;
        }
        if (lane == 0) out[1 + n] = make_float2(__int_as_float(id < kVocab ? id : -1), v);
        if (id == head.x && id < kVocab) head = entry(++next);
    }
}

}  // namespace

void draft_step(float* h, const DraftStep& s, int T, void* stream) {
    if (T < 1 || T > kBlock) throw std::runtime_error("nemotron_h draft_step: rows");
    step_kernel<<<1, kThreads, 0, (cudaStream_t) stream>>>(h, s, T);
    check_launch("draft_step");
}
void draft_conv(const float* x, const float* e, const float* base, int T, const Act8& out, void* stream) {
    conv_kernel<<<T, kThreads, 0, (cudaStream_t) stream>>>(x, e, base, out);
    check_launch("draft_conv");
}
void draft_swiglu(const float* y, int width, int T, const Act8& out, void* stream) {
    if (width % 128 || width > 4096) throw std::runtime_error("nemotron_h draft_swiglu: width");
    swiglu_kernel<<<T, width / 4, 0, (cudaStream_t) stream>>>(y, width, out);
    check_launch("draft_swiglu");
}
DraftRope::DraftRope(double theta) {
    for (int i = 0; i < kHeadDim / 2; ++i) inv_freq[i] = (float) std::pow(theta, -2.0 * i / kHeadDim);
}
void draft_heads(const float* y, const float* q_norm, const float* k_norm, float eps, const DraftRope& rope, const Place* at, int T, const Cells& ring, int cells,
                 float* q, void* stream) {
    heads_kernel<<<dim3(T, kHeadsShare + 1), kHeadDim, 0, (cudaStream_t) stream>>>(y, q_norm, k_norm, eps, rope, at, ring, cells, q);
    check_launch("draft_heads");
}
void draft_context(const float* kv, const float* k_norm, float eps, const DraftRope& rope, const Place* at, int T, const DraftRings& rings, void* stream) {
    if (T < 1 || rings.layers < 1 || rings.layers > DraftRings::kMost) throw std::runtime_error("nemotron_h draft_context: rows or layers");
    context_kernel<<<dim3(T, rings.layers), kHeadDim, 0, (cudaStream_t) stream>>>(kv, k_norm, eps, rope, at, rings);
    check_launch("draft_context");
}
void draft_pick(const int32_t* lists, int per_row, int T, float* rows, void* stream) {
    if (per_row < 1 || per_row > 32) throw std::runtime_error("nemotron_h draft_pick: lists");
    pick_kernel<<<T, 32, 0, (cudaStream_t) stream>>>(reinterpret_cast<const int2*>(lists), per_row, rows);
    check_launch("draft_pick");
}

}  // namespace granite::models::nemotron_h
