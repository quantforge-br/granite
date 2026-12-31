// src/models/muse_glimmer/kernels/window.cuh - what the kernels over a decode window's rows share: how a row's blocks meet, the
// int8 rounding of eight columns a thread, and the norm between two sublayers. Device code: include from a .cu.
#pragma once

#include "granite/models/muse_glimmer/kernels.hpp"

#include "granite/kernels/peer_exchange.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>

namespace granite::models::muse_glimmer {
namespace {

namespace bk = granite::kernels;

constexpr int kThreads = 256;
constexpr int kOwn = 26;      // a thread's elements of a row of the model's width: kOwn x kThreads = 6,656

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// A card's part of a sum as the other card has it: FP16, the finite range's ends for what lies past them.
__device__ __forceinline__ float half_part(float x) {
    return __half2float(__float2half(x != x ? x : fminf(fmaxf(x, -65504.0f), 65504.0f)));
}

// A token's int8 scale: its largest magnitude over 127 as FP16, 2^-24 at least.
__device__ __forceinline__ float act_scale(float amax) {
    return __half2float(__float2half_rn(fmaxf(amax / 127.0f, 0x1p-24f)));
}

// ---- a window's row dealt to several blocks -----------------------------------------------------------------------------
// A window has few rows and a processor takes one of these blocks at a time, so with a block a row most of the card stands
// by while each row waits for its own reads and barriers. Here a row's `parts` blocks take a share of its columns each and
// meet where the row needs one value of them all.
//
// A meeting goes over the card's memory: a slot of 16 bytes a block, {round, two values}, stored and loaded as one value
// (a vector's elements would be four accesses, in any order), so a block that reads this round's number has its values,
// and sees what the thread that stored them wrote before a fence. A block has two slots and takes them by turns: one that
// has met may be at the next meeting before a slower one has read its slot of this one, and never at the meeting after,
// which waits for the slower one too. A row's first word holds the rounds it has met so far, which the first block moves
// on as it ends. The blocks spin for each other, so they have to be on the card together: a launch is kMeetBlocks at
// most, on a card that holds as many (together()), and one stream alone makes such launches (kernels.hpp meet_bytes).
// What other streams run beside them ends by itself. A launch that asks the driver for the same promise
// (cudaLaunchAttributeCooperative) starts later by more than half of what the blocks save.
constexpr int kMeetParts = 8;     // the most blocks of a row
constexpr int kMeetSlots = 32;    // uint4 of a row: its count, then from kMeetParts on a slot a block, twice
constexpr int kMeetBlocks = 80;
constexpr unsigned kMeetPolls = 1u << 26;   // a block that has waited this long is alone: it stops the program, not the card
constexpr size_t kMeetGate = (size_t) kRows * kMeetSlots * 16;   // after the rows' slots: norm_rows' two counts
static_assert(kMeetGate + 16 == meet_bytes());

struct Meet {
    uint4* row;
    uint32_t round;
    int part, parts;
};
__device__ __forceinline__ Meet meet_row(uint4* box, int64_t t, int part, int parts) {
    uint4* const row = box + (size_t) t * kMeetSlots;
    return {row, *reinterpret_cast<volatile uint32_t*>(row), part, parts};
}
// Thread 0 brings its block's two values; threads 0 .. parts - 1 return those of block tid.
__device__ __forceinline__ float2 meet(Meet& m, float a, float b) {
    const int tid = (int) threadIdx.x;
    ++m.round;
    const uint4* const slots = m.row + kMeetParts * (1 + (m.round & 1u));
    if (tid == 0)
        asm volatile("{ .reg .b64 lo, hi; .reg .b128 v; mov.b64 lo, {%1,%2}; mov.b64 hi, {%3,%4}; mov.b128 v, {lo,hi};"
                     " st.relaxed.gpu.global.b128 [%0], v; }" ::"l"(slots + m.part), "r"(m.round), "r"(__float_as_uint(a)),
                     "r"(__float_as_uint(b)), "r"(0u) : "memory");
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (tid < m.parts)
        for (unsigned polls = 0;; ++polls) {
            asm volatile("{ .reg .b64 lo, hi; .reg .b128 v; ld.acquire.gpu.global.b128 v, [%4]; mov.b128 {lo,hi}, v;"
                         " mov.b64 {%0,%1}, lo; mov.b64 {%2,%3}, hi; }" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(slots + tid) : "memory");
            if (v.x == m.round) break;
            if (polls == kMeetPolls) __trap();
        }
    return make_float2(__uint_as_float(v.y), __uint_as_float(v.z));
}
// The largest `am` of the row's threads, to every thread. peak: a shared float a warp.
__device__ __forceinline__ float meet_max(Meet& m, float am, float* peak) {
    const int tid = (int) threadIdx.x;
    am = warp_max(am);
    if ((tid & 31) == 0) peak[tid >> 5] = am;
    __syncthreads();
    if (tid < 32) {
        am = warp_max(tid < (int) blockDim.x / 32 ? peak[tid] : 0.0f);
        am = warp_max(meet(m, am, 0.0f).x);
        if (tid == 0) peak[0] = am;
    } else {
        ++m.round;
    }
    __syncthreads();
    return peak[0];
}
// The row is done: its scale, and its rounds for the next launch.
__device__ __forceinline__ void meet_end(const Meet& m, int64_t t, float scale, float* scales) {
    if (m.part || threadIdx.x) return;
    scales[t] = scale;
    *reinterpret_cast<volatile uint32_t*>(m.row) = m.round;
}

// A thread of these blocks has eight columns of a row, read at once, and writes the words of a product's operand that hold
// them: the columns c .. c + 7, c = 64 step + 32 half + 8 j, of token t.
__device__ __forceinline__ void load8(const float* p, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}
__device__ __forceinline__ void store8(float* p, const float (&v)[8]) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}
__device__ __forceinline__ size_t word_index(int64_t t, int KS, int c) {
    return (((size_t) (t >> 3) * KS + (c >> 6)) * 32 + (size_t) (t & 7) * 4 + ((c >> 3) & 3)) * 4 + ((c >> 5) & 1);
}
__device__ __forceinline__ uint32_t low_nibbles(uint32_t b) {   // of four bytes, side by side in 16 bits
    b &= 0x0f0f0f0fu;
    b |= b >> 4;
    return (b & 0xffu) | ((b >> 8) & 0xff00u);
}
// quant_item's rounding of eight values, whose words go to `to`; their sum. The quotient is the division's: a product by
// the reciprocal, corrected by its remainder.
__device__ __forceinline__ int round8(const float (&x)[8], float scale, uint32_t* to) {
    const float inv = 1.0f / scale;
    uint32_t b[2] = {0u, 0u};
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q = x[i] * inv;
        q = __fmaf_rn(__fmaf_rn(-q, scale, x[i]), inv, q);
        const int k = (int) fminf(fmaxf(rintf(q), -127.0f), 127.0f);
        s += k;
        b[i >> 2] |= ((uint32_t) k & 255u) << (8 * (i & 3));
    }
    to[0] = low_nibbles(b[0] >> 4) | low_nibbles(b[1] >> 4) << 16;
    to[2] = low_nibbles(b[0]) | low_nibbles(b[1]) << 16;
    return s;
}

// residual_norm_quant_own_kernel<true> of a window. The sums keep that kernel's order: its 8 warps' columns are 32 of
// every 256 each, and a block here has those of 8 / PARTS of them, eight columns a thread. A group's int8 sum is then of
// all the blocks, whole numbers added over the zeros that the first block left there before its first meeting.
// A launch that has other work for these blocks calls between(stage) on its way: -1 for a token past the window's last, 0 as
// the block starts to wait for the other card, 1 when it has the part, 2 after the residual's new row, 3 and 4 before and after
// the scale.
template <int PARTS, bool EDIT = false, class Between>
__device__ __forceinline__ void norm_quant_split(int block, const Between& between, float* __restrict__ h, const float* __restrict__ upd,
                                                 const float* __restrict__ post_gain, float post_eps, const float* __restrict__ gain,
                                                 float eps, int64_t T, uint32_t* __restrict__ frag, float* __restrict__ sum,
                                                 float* __restrict__ scales, PeerPart link, uint4* __restrict__ box,
                                                 const float* __restrict__ edit = nullptr, float edit_s = 0.0f) {
    constexpr int E = kOwn * kThreads, G = kOwn, R = 8 / PARTS;
    __shared__ __align__(16) float sq[G][32 * R];
    __shared__ __align__(16) float basis[G][32 * R];
    __shared__ float part_of[16];
    __shared__ int gsum[G];
    const int tid = (int) threadIdx.x, part = block % PARTS;
    const int64_t t = block / PARTS;
    const int k = tid / (4 * R), j = tid % (4 * R), c = kWGroup * k + 32 * R * part + 8 * j;
    const bool own = k < G;
    const size_t to = word_index(t, E / 64, c);
    const size_t group = ((size_t) (t >> 3) * G + tid) * 8 + (t & 7);
    if (t >= T) {
        between(-1);
        if (part == 0 && tid < G) sum[group] = 0.0f;
        if (own) frag[to] = frag[to + 2] = 0u;
        if (part == 0 && tid == 0) scales[t] = 0.0f;
        return;
    }
    if (tid == 0 && link.base) link.count += *link.base;
    if (block == 0 && tid == 0) {
        *link.sent = link.count;
        bk::st_release_sys(link.x.peer_box, link.count);
    }
    if (part == 0 && tid == 0) {   // the zeros, before the blocks that add to them have met this thread
        for (int i = 0; i < G; ++i) sum[group + 8 * i] = 0.0f;
        __threadfence();
    }
    Meet m = meet_row(box, t, part, PARTS);
    if (tid < G) gsum[tid] = 0;
    float a[8], u[8], pg[8], g[8], direction[8];
    const size_t at = (size_t) t * E + c;
    if (own) {
        load8(h + at, a);
        load8(upd + at, u);
        load8(post_gain + c, pg);
        load8(gain + c, g);
        if constexpr (EDIT) {
            load8(edit + c, direction);
            store8(&basis[k][8 * j], direction);
        }
    }
    between(0);
    if (tid == 0) bk::exchange_wait(link.x, link.count);
    __syncthreads();
    between(1);
    if (own) {   // the other card's part, in the order fq4_rows sent it (residual_norm_quant_own_kernel)
        const uint32_t* const words = static_cast<const uint32_t*>(link.recv);
        const int first = 64 * ((T > 8 ? 2 : 1) * (c >> 4) + (int) (t >> 3)) + 16 * (((int) t & 7) >> 1) + ((c >> 3) & 1);
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = __ldcg(words + first + 2 * i);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            u[i] = half_part(u[i]) + __half2float(__ushort_as_half((unsigned short) (w[i] >> (16 * ((int) t & 1)))));
    }
    // The dot and both sums of squares use the same columns, then the same eight warp totals in order.
    const auto reduce = [&](const float (&v)[8], bool dot) -> float {
        if (own) store8(&sq[k][8 * j], v);
        __syncthreads();
        if (tid < 32 * R) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < G; ++i) s = __fmaf_rn(sq[i][tid], EDIT && dot ? basis[i][tid] : sq[i][tid], s);
            s = warp_sum(s);
            if ((tid & 31) == 0) part_of[tid >> 5] = s;
        }
        __syncthreads();
        const float2 v2 = meet(m, part_of[0], R > 1 ? part_of[1] : 0.0f);
        __syncthreads();
        if (tid < PARTS) {
            part_of[tid * R] = v2.x;
            if (R > 1) part_of[tid * R + 1] = v2.y;
        }
        __syncthreads();
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += part_of[i];
        return s;
    };
    if constexpr (EDIT) {
        const float dot = reduce(u, true);
        if (own)
#pragma unroll
            for (int i = 0; i < 8; ++i) u[i] -= edit_s * direction[i] * dot;
        __syncthreads();
    }
    const float ru = 1.0f / sqrtf(reduce(u, false) / (float) E + post_eps);
    if (own) {
#pragma unroll
        for (int i = 0; i < 8; ++i) a[i] = a[i] + u[i] * ru * pg[i];
        store8(h + at, a);
    }
    between(2);
    __syncthreads();
    const float r = 1.0f / sqrtf(reduce(a, false) / (float) E + eps);
    float am = 0.0f;
    if (own)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = a[i] * r * g[i];
            am = fmaxf(am, fabsf(a[i]));
        }
    between(3);
    __syncthreads();
    const float scale = act_scale(meet_max(m, am, part_of));
    between(4);
    if (own) atomicAdd(&gsum[k], round8(a, scale, frag + to));
    __syncthreads();
    if (tid < G) atomicAdd(sum + group, (float) gsum[tid]);
    meet_end(m, t, scale, scales);
}

// Whether the current card holds kMeetBlocks blocks (or `blocks`) of each kernel at once, for kernels whose blocks wait for each other:
// a kernel and its threads in turn. `known` keeps each card's answer.
constexpr int kCards = 64;
template <class Kernel>
inline bool together(int processors, Kernel kernel, int threads, int blocks = kMeetBlocks) {
    int each = 0;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&each, kernel, threads, 0) == cudaSuccess && processors * each >= blocks;
}
template <class First, class Second>
inline bool together(std::atomic<signed char> (&known)[kCards], First first, int first_threads, Second second, int second_threads) {
    int device = 0, processors = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device >= kCards) return false;
    if (known[device] == 0)
        known[device] = cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
                                together(processors, first, first_threads) && together(processors, second, second_threads)
                            ? 1
                            : -1;
    return known[device] > 0;
}

}  // namespace
}  // namespace granite::models::muse_glimmer
