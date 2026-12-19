// src/models/muse_glimmer/kernels/products.cu - the products over 4-bit weights and int8 activations
// (granite/models/muse_glimmer/kernels.hpp fq4_rows).
//
// An int8 activation is two nibbles, a = 16 * (a >> 4) + (a & 15), so a group's dot of 256 codes is two 4-bit tensor
// core products per 64 columns (codes x the signed high nibbles, codes x the unsigned low ones), exact in int32. A
// group's scale and offset then take it to fp32:
//
//     y += scale * (16 * hi + lo + offset * sum(a))
//
// One warp takes a tile of 16 rows through every group for a block of tokens: a group's four weight loads go out
// together and stay in registers for all the block's token tiles. The weights are read once a block of tokens, in the
// pack's order (a lane's 16 bytes are its operand); the row tiles of one block of tokens run side by side and share the
// tokens' operands in the cache. Each output sums its groups in order, so it does not depend on the tokens beside it.
#include "granite/models/muse_glimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::muse_glimmer {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " + cudaGetErrorString(e));
}

// A weight operand, read past L1: a card's share is read once a block of tokens.
__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void mma_u4s4(int (&c)[4], const uint4& a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_u4u4(int (&c)[4], const uint4& a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float h2f(unsigned bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }

// Block (x, y): row tile x for tokens 8 NT y .. 8 NT (y + 1), so the blocks that follow one another share their
// tokens' operands and walk the weights. Lane 4 g + t holds rows g and g + 8 of the tile for the tokens 2 t and 2 t + 1
// of each token tile.
template <int NT>
__global__ void __launch_bounds__(32) fq4_rows_kernel(const uint4* __restrict__ wfrag, const uint2* __restrict__ sfrag,
                                                       const uint4* __restrict__ afrag, const float2* __restrict__ asum,
                                                       const float* __restrict__ sa, float* __restrict__ y, int64_t ld,
                                                       int K, int64_t T, float mult, float cap) {
    const int lane = threadIdx.x, gid = lane >> 2, tg = lane & 3;
    const int G = K / kWGroup, KS = K / 64;
    const int64_t rt = blockIdx.x, tile0 = (int64_t) blockIdx.y * NT;
    float f[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t) f[t][0] = f[t][1] = f[t][2] = f[t][3] = 0.0f;
    const uint4* wp = wfrag + (size_t) rt * KS * 32 + lane;
    const uint2* sp = sfrag + (size_t) rt * G * 8 + gid;
    const uint4* ap = afrag + (size_t) tile0 * KS * 32 + lane;
    const float2* as = asum + (size_t) tile0 * G * 4 + tg;
    for (int g = 0; g < G; ++g) {
        uint4 w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = ld_stream(wp + (size_t) (4 * g + j) * 32);
        const uint2 so = sp[(size_t) g * 8];
        const float s0 = h2f(so.x & 0xffffu), o0 = h2f(so.x >> 16), s1 = h2f(so.y & 0xffffu), o1 = h2f(so.y >> 16);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 a = ap[((size_t) t * KS + 4 * g + j) * 32];
                mma_u4s4(ch, w[j], a.x, a.y);
                mma_u4u4(cl, w[j], a.z, a.w);
            }
            const float2 sum = as[((size_t) t * G + g) * 4];
            f[t][0] = __fmaf_rn(s0, __fmaf_rn(o0, sum.x, (float) (16 * ch[0] + cl[0])), f[t][0]);
            f[t][1] = __fmaf_rn(s0, __fmaf_rn(o0, sum.y, (float) (16 * ch[1] + cl[1])), f[t][1]);
            f[t][2] = __fmaf_rn(s1, __fmaf_rn(o1, sum.x, (float) (16 * ch[2] + cl[2])), f[t][2]);
            f[t][3] = __fmaf_rn(s1, __fmaf_rn(o1, sum.y, (float) (16 * ch[3] + cl[3])), f[t][3]);
        }
    }
    const int64_t r0 = rt * 16 + gid;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int64_t t0 = (tile0 + t) * 8 + 2 * tg;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (t0 + e >= T) continue;
            const float a = sa[t0 + e];
            float v0 = f[t][e] * a, v1 = f[t][2 + e] * a;
            if (cap > 0.0f) {
                v0 = cap * tanhf(v0 * mult / cap);
                v1 = cap * tanhf(v1 * mult / cap);
            }
            y[(size_t) (t0 + e) * ld + r0] = v0;
            y[(size_t) (t0 + e) * ld + r0 + 8] = v1;
        }
    }
}

}  // namespace

void fq4_rows(const Fq4& w, const Act& a, int64_t T, float* y, int64_t ld, void* stream, float mult, float cap) {
    if (T <= 0) return;
    if (!w.w || !w.s || w.rows <= 0 || w.rows % 16 || w.K <= 0 || w.K % kWGroup)
        throw std::runtime_error("muse_glimmer fq4_rows: a share that is not whole 16-row tiles and 256-column groups");
    const int64_t pad = act_tokens(T);
    const int nt = pad <= 32 ? (int) (pad / 8) : 8;
    const dim3 grid((unsigned) (w.rows / 16), (unsigned) (pad / (8 * nt)));
    const cudaStream_t st = (cudaStream_t) stream;
    const uint4* wf = reinterpret_cast<const uint4*>(w.w);
    const uint2* sf = reinterpret_cast<const uint2*>(w.s);
    const uint4* af = reinterpret_cast<const uint4*>(a.frag);
    const float2* as = reinterpret_cast<const float2*>(a.sum);
    const int64_t stride = ld > 0 ? ld : w.rows;
    switch (nt) {
        case 1: fq4_rows_kernel<1><<<grid, 32, 0, st>>>(wf, sf, af, as, a.scale, y, stride, (int) w.K, T, mult, cap); break;
        case 2: fq4_rows_kernel<2><<<grid, 32, 0, st>>>(wf, sf, af, as, a.scale, y, stride, (int) w.K, T, mult, cap); break;
        case 4: fq4_rows_kernel<4><<<grid, 32, 0, st>>>(wf, sf, af, as, a.scale, y, stride, (int) w.K, T, mult, cap); break;
        default: fq4_rows_kernel<8><<<grid, 32, 0, st>>>(wf, sf, af, as, a.scale, y, stride, (int) w.K, T, mult, cap); break;
    }
    check("fq4_rows");
}

}  // namespace granite::models::muse_glimmer
