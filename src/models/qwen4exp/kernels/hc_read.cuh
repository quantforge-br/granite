// src/models/qwen4exp/kernels/hc_read.cuh - the device stages of the hyper-connection read (hc_read.hpp) and the E4M3
// helpers they share. No kernel here: hc_read.cu wraps the stages, gr.cu takes the write's gate from here.
//
// The read is one launch of 2T + 64 blocks of 512 threads. Each block takes the next item from a ticket counter, in
// dependency order: 2T encode items (a row's two streams each: R', the norms, xn, its E4M3 codes and segment scales, the
// injection partials; on two cards they wait for the other card's share of the write first, and an edit takes the whole
// write), 32 down items (8 rank rows each, all 16 segments: lo), 32 up items (64 features of all four
// streams each: the gates, mixed and its q8_1 blocks). An item issues its weight loads first and then waits on the
// counter of the items it reads; it only waits on items with smaller tickets, already taken by running blocks, so the
// read finishes whatever else holds the SMs. The last up item to report completion resets the counters for the next read.
//
// The arithmetic is the E4M3 gated-residual mix's: activations rounded to E4M3 against amax / 448 (xn per 512 values,
// lo per row), exact E4M3 products summed in FP32 per segment, the segments' partials times their scales summed in
// segment order, the BF16 row scales applied to the sums. The products run on f16 tensor cores: an E4M3 byte becomes an
// f16 holding its value times 2^-8 with two bit operations, exact for every finite code, and the 2^16 the product
// carries is folded into the FP32 activation scale.
#pragma once

#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/peer_exchange.cuh"
#include "granite/kernels/q8_1_finite.hpp"
#include "granite/models/qwen4exp/kernels/hc_read.hpp"
#include "granite/models/qwen4exp/shape.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace granite::models::qwen4exp::hc {
namespace {

constexpr int kH = kA3b.embd;            // one stream's width
constexpr int kS = kHcStreams;           // streams
constexpr int kD = kH * kS;              // the four streams of a row
constexpr int kLr = kA3b.lr;             // the low rank
constexpr int kThreads = 512;
constexpr int kSeg = 512;                // xn values per E4M3 scale
constexpr int kSegs = kD / kSeg;
constexpr int kDownRows = 8;             // rank rows a down item
constexpr int kDownItems = kLr / kDownRows;
constexpr int kUpFeat = 64;              // features an up item (of every stream)
constexpr int kUpItems = kH / kUpFeat;
constexpr int kLoStride = kLr + 64;      // shared row stride of the lo codes: the B loads' two rows take all 32 banks
constexpr float kProdScale = 65536.f;    // 2^16: the f16 operands carry 2^-8 each
static_assert(kH == 2048 && kS == 4 && kLr == 256, "the read's tiling is built for kA3b");
static_assert(kThreads / 32 == kSegs && kSeg == 8 * 64, "a down item's warp takes one segment, 64 bytes a step");
static_assert(kThreads / 32 == kS * (kUpFeat / 16), "an up item's warp takes 16 features of one stream");
static_assert(kThreads / 32 == 2 * kHcReadRows, "an up item's warp takes one q8_1 block of one row");

// The scratch: counters, then the encode items' outputs, then the down items'.
struct Ctr {
    unsigned ticket, enc, down, exit;
};
constexpr size_t kOffSegScale = 256;                                               // f32 [8][16]
constexpr size_t kOffInj = kOffSegScale + sizeof(float) * kHcReadRows * kSegs;     // f32 [8][16][4]
constexpr size_t kOffLo = 4096;                                                    // f32 [8][256]
constexpr size_t kOffCodes = kOffLo + sizeof(float) * kHcReadRows * kLr;           // E4M3 [8][8192]
constexpr size_t kOffXn = kOffCodes + (size_t) kHcReadRows * kD;                   // bf16 [8][8192]
constexpr size_t kScratchBytes = kOffXn + sizeof(uint16_t) * kHcReadRows * kD;
static_assert(kOffInj + sizeof(float) * kHcReadRows * kSegs * 4 <= kOffLo, "scratch regions overlap");

struct Scratch {
    Ctr* ctr;
    float* seg_scale;
    float* inj;
    float* lo;
    uint8_t* codes;
    uint16_t* xn;
};
__device__ __forceinline__ Scratch scratch_of(void* p) {
    char* b = static_cast<char*>(p);
    return {reinterpret_cast<Ctr*>(b), reinterpret_cast<float*>(b + kOffSegScale), reinterpret_cast<float*>(b + kOffInj),
            reinterpret_cast<float*>(b + kOffLo), reinterpret_cast<uint8_t*>(b + kOffCodes),
            reinterpret_cast<uint16_t*>(b + kOffXn)};
}

// ---- math ------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ float hc_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float hc_silu(float x) { return x / (1.0f + expf(-x)); }
/// The weight of a block output added to a stream: 2 sigmoid(inject / 4), 1 at a zero injection.
__device__ __forceinline__ float hc_gate(float inj) { return 2.f * hc_sigmoid(inj * .25f); }

/// The E4M3 code (bias 7, 448 the largest finite) of a finite v: rounded to nearest, ties to even, clamped to +-448.
__device__ __forceinline__ uint32_t e4m3_code(float v) {
    const uint32_t sign = (__float_as_uint(v) >> 24) & 0x80u;
    const float a = fabsf(v);
    uint32_t code;
    if (a < 0x1p-6f) {
        code = (uint32_t) __float2int_rn(a * 512.f);   // subnormal steps of 2^-9; 8 is the smallest normal
    } else {
        uint32_t b = __float_as_uint(a);
        b += 0x7FFFFu + ((b >> 20) & 1u);              // the mantissa to 3 bits, ties to even
        code = min((b >> 20) - 960u, 0x7Eu);
    }
    return sign | code;
}

/// Bytes 1 and 3 of w (E4M3 codes) as an f16 pair holding their values times 2^-8: the sign stays, exponent and mantissa
/// move down one bit, which puts E4M3 normals and subnormals exactly on f16 values.
__device__ __forceinline__ uint32_t e4m3_odd(uint32_t w) { return (w & 0x80008000u) | ((w >> 1) & 0x3F803F80u); }
/// Bytes 0 and 2 of w, the same way.
__device__ __forceinline__ uint32_t e4m3_even(uint32_t w) { return e4m3_odd(w << 8); }

// D += A * B, m16n8k16, f16 operands, f32 accumulators.
__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// A thread's 4 bytes of an A row (or B column) feed logical k {2q, 2q+1} with bytes 0 and 2 and {2q+8, 2q+9} with bytes 1
// and 3; A and B take the same bytes the same way, so every product pairs the right two codes.
__device__ __forceinline__ uint32_t word(const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }

template <int Width = 32>
__device__ __forceinline__ float sum_down(float x) {
#pragma unroll
    for (int o = Width / 2; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffffu, x, o, Width);
    return x;
}
__device__ __forceinline__ float sum_xor(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
// Magnitudes have the order of their bits. As in fmaxf, any number
// beats NaN and an all-NaN warp returns a NaN.
__device__ __forceinline__ float warp_amax(float x) {
    const int bits = __float_as_int(x);
    const int v = bits > 0x7f800000 ? -1 : bits;
    return __int_as_float(__reduce_max_sync(0xffffffffu, v) & 0x7fffffff);
}

// ---- memory and ordering -----------------------------------------------------------------------------------------------

// Weights: read once a read, kept out of L1.
__device__ __forceinline__ uint4 ld_weights(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ void load8(const float* p, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
__device__ __forceinline__ void store8(float* p, const float (&v)[8]) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
/// The block's writes are done: count it on `ctr`.
__device__ __forceinline__ void arrive(unsigned* ctr) {
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" : : "l"(ctr) : "memory");
    }
}
/// Wait until `ctr` reaches `target`; the scratch the counted items wrote is then read through L2 (ld.cg).
__device__ __forceinline__ void wait_for(const unsigned* ctr, unsigned target) {
    if (threadIdx.x == 0)
        while (ld_acquire(ctr) < target) {}
    __syncthreads();
}

// ---- stages ----------------------------------------------------------------------------------------------------------

// The write's edit on one row's b, a half block of 8 warps over its 2048 values, 8 from d a thread: b - scale (b . E) E^T.
// The dots are summed per warp, then over the half's warps in warp order, so both halves and both cards hold the same
// bits.
__device__ __forceinline__ void edit_stage(float (&b)[8], const float* __restrict__ basis, float scale, int d, int half,
                                           int hw, int lane) {
    static_assert(kEditRank == 2, "the edit takes two dots");
    __shared__ float s_dot[2][8][kEditRank];
    float e[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 x = reinterpret_cast<const float4*>(basis + (size_t) d * kEditRank)[j];
        e[4 * j] = x.x; e[4 * j + 1] = x.y; e[4 * j + 2] = x.z; e[4 * j + 3] = x.w;
    }
    float p0 = 0.f, p1 = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        p0 = fmaf(b[k], e[2 * k], p0);
        p1 = fmaf(b[k], e[2 * k + 1], p1);
    }
    p0 = sum_xor(p0);
    p1 = sum_xor(p1);
    if (lane == 0) {
        s_dot[half][hw][0] = p0;
        s_dot[half][hw][1] = p1;
    }
    __syncthreads();
    p0 = 0.f;
    p1 = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        p0 += s_dot[half][w][0];
        p1 += s_dot[half][w][1];
    }
    p0 *= scale;
    p1 *= scale;
#pragma unroll
    for (int k = 0; k < 8; ++k) b[k] = fmaf(-p1, e[2 * k + 1], fmaf(-p0, e[2 * k], b[k]));
}

// Encode item e: row e / 2, streams 2 (e % 2) and 2 (e % 2) + 1, one per half block, 8 features a thread.
__device__ __forceinline__ void encode_stage(const HcReadArgs& a, const Scratch& sc, int item, bool signal = true) {
    __shared__ float s_sums[2][8], s_max[16], s_dots[4][16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, half = tid >> 8, hw = warp & 7, i = tid & 255;
    const int t = item >> 1, s = 2 * (item & 1) + half, row = t * kS + s, d = i * 8;
    float v[8];
    load8(a.R + (size_t) row * kH + d, v);
    // what does not depend on the write, in flight before any wait on it
    float wn[8];
    load8(a.w_norm + (size_t) s * kH + d, wn);
    uint4 wi[4];
    if (a.w_inject != nullptr)
#pragma unroll
        for (int j = 0; j < 4; ++j) wi[j] = *reinterpret_cast<const uint4*>(a.w_inject + (size_t) (j * kS + s) * kH + d);
    const float inj_prev = a.apply ? a.inj_prev[row] : 0.f;
    if (a.apply) {
        float b[8];
        if (a.c_parts != nullptr) {   // the routed experts' combine: w0 p0, then fma over the other picks, then shared
            const float* p = a.c_parts + (size_t) t * a.c_k * kH + d;
            const float* w = a.c_w + (size_t) t * a.c_k;
            float x[8];
            load8(p, x);
            const float w0 = w[0];
#pragma unroll
            for (int k = 0; k < 8; ++k) b[k] = x[k] * w0;
            for (int j = 1; j < a.c_k; ++j) {
                load8(p + (size_t) j * kH, x);
                const float wj = w[j];
#pragma unroll
                for (int k = 0; k < 8; ++k) b[k] = fmaf(x[k], wj, b[k]);
            }
            if (a.c_shared != nullptr) {
                load8(a.c_shared + (size_t) t * kH + d, x);
#pragma unroll
                for (int k = 0; k < 8; ++k) b[k] += x[k];
            }
        } else {
            load8(a.bo_prev + (size_t) t * kH + d, b);
            if (a.bo_peer != nullptr) {
                float p[8];
                load8(a.bo_peer + (size_t) t * kH + d, p);
#pragma unroll
                for (int k = 0; k < 8; ++k) b[k] += p[k];
            }
            if (a.peer_ll[0] != nullptr) {   // one nonzero slot per value of the other card's share
                const uint32_t flag = *(volatile const uint32_t*) a.seq + 1;
                float p[8];
                const auto slot = granite::kernels::ll_slot(a.peer_ll[flag & 1] + (size_t) t * kH, d, kH);
                granite::kernels::ll_receive<4>(slot, p, a.abort);
#pragma unroll
                for (int k = 0; k < 8; ++k) b[k] += p[k];
            }
        }
        if (a.edit != nullptr) edit_stage(b, a.edit, a.edit_scale, d, half, hw, lane);
        const float gate = hc_gate(inj_prev);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = fmaf(b[k], gate, v[k]);
    }
    if (a.R_out != nullptr && (a.apply || a.R_out != a.R)) store8(a.R_out + (size_t) row * kH + d, v);
    // the stream's RMS: thread sums, warps (shfl down), the half's 8 warps
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum += v[k] * v[k];
    sum = sum_down(sum);
    if (lane == 0) s_sums[half][hw] = sum;
    __syncthreads();
    const float partial = lane < 8 ? s_sums[half][lane] : 0.f;
    const float rms = sum_down<8>(partial);
    const float inverse = rsqrtf(__shfl_sync(0xffffffffu, rms, 0) * (1.f / kH) + a.eps);
    float x[8];
    uint32_t xb[4];
    float maximum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k += 2) {
        const uint16_t h0 = granite::kernels::bf16_from_f32(v[k] * inverse * wn[k]);
        const uint16_t h1 = granite::kernels::bf16_from_f32(v[k + 1] * inverse * wn[k + 1]);
        xb[k / 2] = (uint32_t) h0 | ((uint32_t) h1 << 16);
        x[k] = granite::kernels::f32_from_bf16(h0);
        x[k + 1] = granite::kernels::f32_from_bf16(h1);
        maximum = fmaxf(maximum, fmaxf(fabsf(x[k]), fabsf(x[k + 1])));
    }
    *reinterpret_cast<uint4*>(sc.xn + (size_t) t * kD + (size_t) s * kH + d) = make_uint4(xb[0], xb[1], xb[2], xb[3]);
    if (a.w_inject != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t ww[4] = {wi[j].x, wi[j].y, wi[j].z, wi[j].w};
            float acc = 0.f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                acc = fmaf(x[2 * p], granite::kernels::f32_from_bf16((uint16_t) (ww[p] & 0xFFFFu)), acc);
                acc = fmaf(x[2 * p + 1], granite::kernels::f32_from_bf16((uint16_t) (ww[p] >> 16)), acc);
            }
            acc = sum_down(acc);
            if (lane == 0) s_dots[j][warp] = acc;
        }
    }
    maximum = warp_amax(maximum);
    if (lane == 0) s_max[warp] = maximum;
    __syncthreads();
    // a segment is two warps
    const int seg = s * 4 + (hw >> 1);
    const float scale = fmaxf(maximum, s_max[warp ^ 1]) / 448.f;
    if ((hw & 1) == 0) {
        if (lane == 0) sc.seg_scale[t * kSegs + seg] = scale;
        if (a.w_inject != nullptr && lane < 4)
            sc.inj[(t * kSegs + seg) * 4 + lane] = s_dots[lane][warp] + s_dots[lane][warp + 1];
    }
    const float inv = scale > 0.f ? 1.f / scale : 0.f;
    uint32_t c[2] = {0u, 0u};
#pragma unroll
    for (int k = 0; k < 8; ++k) c[k >> 2] |= e4m3_code(x[k] * inv) << (8 * (k & 3));
    *reinterpret_cast<uint2*>(sc.codes + (size_t) t * kD + (size_t) s * kH + d) = make_uint2(c[0], c[1]);
    if (signal) arrive(&sc.ctr->enc);
}

// Down item n: rank rows 8n .. 8n + 7 over all 16 segments, warp w on segment w. A = the rows (8 real, 8 zero), B = the
// rows' xn codes (column = row of the window). The segments' partials go through shared memory to one fma chain per
// (rank row, window row) in segment order.
__device__ __forceinline__ void down_stage(const HcReadArgs& a, const Scratch& sc, int item) {
    __shared__ float s_part[kSegs][kDownRows][8];
    __shared__ float scales[8][kSegs];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, q = lane & 3;
    const int r0 = item * kDownRows;
    const uint8_t* wr = a.down_codes + (size_t) (r0 + g) * kD + (size_t) w * kSeg + 16 * q;
    uint4 wa[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) wa[m] = ld_weights(wr + 64 * m);
    const float sd = granite::kernels::f32_from_bf16(a.down_scales[r0 + ((tid >> 3) & 7)]);
    wait_for(&sc.ctr->enc, 2u * (unsigned) a.T);
    if (tid < a.T * kSegs) scales[tid / kSegs][tid % kSegs] = __ldcg(sc.seg_scale + tid) * kProdScale;
    uint4 xb[8];
#pragma unroll
    for (int m = 0; m < 8; ++m)
        xb[m] = g < a.T ? __ldcg(reinterpret_cast<const uint4*>(sc.codes + (size_t) g * kD + (size_t) w * kSeg + 16 * q + 64 * m))
                        : make_uint4(0u, 0u, 0u, 0u);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t aw = word(wa[m], j), bw = word(xb[m], j);
            mma16816(c, e4m3_even(aw), 0u, e4m3_odd(aw), 0u, e4m3_even(bw), e4m3_odd(bw));
        }
    s_part[w][g][2 * q] = c[0];
    s_part[w][g][2 * q + 1] = c[1];
    __syncthreads();
    if (tid < kDownRows * 8) {
        const int r = tid >> 3, tt = tid & 7;
        if (tt < a.T) {
            float sum = 0.f;
#pragma unroll
            for (int p = 0; p < kSegs; ++p) sum = fmaf(s_part[p][r][tt], scales[tt][p], sum);
            sc.lo[tt * kLr + r0 + r] = hc_silu(sum * sd * .25f);
        }
    }
    arrive(&sc.ctr->down);
}

// Up item n: features 64n .. 64n + 63 of the four streams; warp w on stream w / 4, features 16 (w % 4) on. The window's lo
// rows are rounded to E4M3 here (each up item the same way), A = the up rows, B = the lo codes. The gates meet in shared
// memory, where warp w then takes q8_1 block w % 2 of row w / 2.
__device__ __forceinline__ void up_stage(const HcReadArgs& a, const Scratch& sc, int item) {
    __shared__ __align__(16) uint8_t s_lo[kHcReadRows][kLoStride];
    __shared__ __align__(16) uint16_t s_xn[kHcReadRows][kS][kUpFeat];
    __shared__ float s_g[kHcReadRows][kS][kUpFeat];
    __shared__ float s_lmax[kThreads / 32], s_lscale[kHcReadRows];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, q = lane & 3;
    const int T = a.T, d0 = item * kUpFeat, s = w >> 2, f0 = 16 * (w & 3);
    const size_t row = (size_t) s * kH + d0 + f0 + g;
    uint4 w0[4], w8[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        w0[m] = ld_weights(a.up_codes + row * kLr + 64 * m + 16 * q);
        w8[m] = ld_weights(a.up_codes + (row + 8) * kLr + 64 * m + 16 * q);
    }
    const float su0 = granite::kernels::f32_from_bf16(a.up_scales[row]);
    const float su8 = granite::kernels::f32_from_bf16(a.up_scales[row + 8]);
    // xn of the item's features: ready once the encode items are
    wait_for(&sc.ctr->enc, 2u * (unsigned) T);
    if (tid < 32 * T) {
        const int tt = tid >> 5, ss = (tid >> 3) & 3, c8 = (tid & 7) * 8;
        *reinterpret_cast<uint4*>(&s_xn[tt][ss][c8]) =
            __ldcg(reinterpret_cast<const uint4*>(sc.xn + (size_t) tt * kD + (size_t) ss * kH + d0 + c8));
    }
    // All four streams have consumed the peer words. Clear each slot once before its buffer is reused.
    if (a.peer_ll[0] && tid < kUpFeat * T / 2) {
        const uint32_t flag = *(volatile const uint32_t*) a.seq + 1;
        reinterpret_cast<uint4*>(a.peer_ll[flag & 1])[item * kUpFeat * T / 2 + tid] = make_uint4(0, 0, 0, 0);
    }
    // The up items reduce the injection dots in segment order while the down items compute lo.
    static_assert(kSegs == 16 && kUpItems >= 4 * kHcReadRows);
    if (a.w_inject != nullptr && item < 4 * T && tid < kSegs) {
        const int t = item / 4, j = item & 3;
        const float part = __ldcg(sc.inj + (t * kSegs + tid) * 4 + j);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < kSegs; ++i) dot += __shfl_sync(0xffffu, part, i);
        if (tid == 0) a.inject_out[item] = dot;
    }
    wait_for(&sc.ctr->down, (unsigned) kDownItems);
    // lo to E4M3: row tt = tid / 64, values tid % 64 + 64 k; its amax over two warps
    {
        const int tt = tid >> 6, l = tid & 63;
        float lv[4] = {0.f, 0.f, 0.f, 0.f}, mx = 0.f;
        if (tt < T) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                lv[k] = __ldcg(sc.lo + tt * kLr + l + 64 * k);
                mx = fmaxf(mx, fabsf(lv[k]));
            }
        }
        mx = warp_amax(mx);
        if (lane == 0) s_lmax[w] = mx;
        __syncthreads();
        if (tt < T) {
            const float scale = fmaxf(s_lmax[2 * tt], s_lmax[2 * tt + 1]) / 448.f;
            const float inv = scale > 0.f ? 1.f / scale : 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) s_lo[tt][l + 64 * k] = (uint8_t) e4m3_code(lv[k] * inv);
            if (l == 0) s_lscale[tt] = scale * kProdScale;
        }
        __syncthreads();
    }
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint4 b = g < T ? *reinterpret_cast<const uint4*>(&s_lo[g][64 * m + 16 * q]) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t x0 = word(w0[m], j), x8 = word(w8[m], j), bw = word(b, j);
            mma16816(c, e4m3_even(x0), e4m3_even(x8), e4m3_odd(x0), e4m3_odd(x8), e4m3_even(bw), e4m3_odd(bw));
        }
    }
    // c0, c1: feature f0 + g, rows 2q, 2q + 1; c2, c3: feature f0 + g + 8
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int tt = 2 * q + k;
        if (tt < T) {
            const float ls = s_lscale[tt];
            const float x0 = granite::kernels::f32_from_bf16(s_xn[tt][s][f0 + g]);
            const float x8 = granite::kernels::f32_from_bf16(s_xn[tt][s][f0 + g + 8]);
            s_g[tt][s][f0 + g] = hc_sigmoid(c[k] * ls * su0) * x0;
            s_g[tt][s][f0 + g + 8] = hc_sigmoid(c[2 + k] * ls * su8) * x8;
        }
    }
    __syncthreads();
    const int tt = w >> 1, f = 32 * (w & 1) + lane;
    if (tt >= T) return;
    float acc = 0.f;
#pragma unroll
    for (int ss = 0; ss < kS; ++ss) acc += s_g[tt][ss][f];
    const float y = acc * .25f;
    a.mixed[(size_t) tt * kH + d0 + f] = y;
    if (a.xq != nullptr) {
        const float amax = warp_amax(fabsf(y)), sum = sum_xor(y);
        const float dq = granite::kernels::q8_1_finite(amax / 127.0f);
        uint8_t* blk = static_cast<uint8_t*>(a.xq) + ((size_t) tt * (kH / 32) + (d0 + 32 * (w & 1)) / 32) * 36;
        blk[4 + lane] = (uint8_t) granite::kernels::q8_1_quant(y, dq, amax);
        if (lane == 0) *reinterpret_cast<half2*>(blk) = granite::kernels::q8_1_ds(dq, sum);
    }
}

}  // namespace
}  // namespace granite::models::qwen4exp::hc
