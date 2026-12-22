// src/models/inkling2/kernels/iq_experts.cuh - what the tiled experts' kernels share: the products' instructions, the
// down types' units of 64 columns and the activation (iq_experts.hpp).
#pragma once

#include "granite/kernels/iq_tile.cuh"
#include "granite/kernels/iq_tile_pack.hpp"
#include "granite/models/inkling2/iq_experts.hpp"
#include "granite/models/inkling2/kernels.hpp"

#include <cstdlib>

namespace granite::models::inkling2::iqx {

namespace iq = granite::kernels::iq;
constexpr int kIq4Nl = 20, kNvfp4 = 40;
constexpr size_t kNvfp4Tail = 16;   // an NVFP4 blob ends in {s_gate, s_up, s_down, 0}: fp32, on each matrix's sums
constexpr int kGroups = kWidth / 256;   // blocks of 256 columns of a gate or up row

void check(const char* what);

// c += a b on the int8 tensor cores: rows g and g + 8 by tokens 2 t and 2 t + 1 (lane 4 g + t), 32 columns
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// the same on the fp16 ones, 16 columns, summed in fp32
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The caller synchronizes before it reads the grid.
template <int TY>
__device__ __forceinline__ void stage_grid(uint32_t* grid, int threads) {
    if constexpr (iq::Grid<TY>::kWords > 0) {
        for (int i = threadIdx.x; i < iq::Grid<TY>::kWords; i += threads) grid[i] = iq::Grid<TY>::at(i);
    }
}

struct Q81 {   // ggml's block_q8_1
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36);

// The entries' activations for the lanes: x[e][k / 2][t] holds token e's columns 8 t .. + 7 of steps k and k + 1, s[e][k]
// step k's scale. kPairs: pairs of steps of a row.
// kSums: also m[e][k], the step's sum of the values themselves (what a type with an offset takes).
template <int MT, int kPairs, bool kSums = false>
struct Acts {
    uint4 x[MT][kPairs][4];
    float s[MT][2 * kPairs];
    float m[kSums ? MT : 1][kSums ? 2 * kPairs : 1];
    // entry e is row `row(e)` of `q`, `blocks` q8_1 blocks a row
    template <class Row>
    __device__ __forceinline__ void stage(const Q81* q, int blocks, int n, Row row) {
        for (int i = threadIdx.x; i < n * blocks * 4; i += blockDim.x) {
            const int t = i & 3, k = (i >> 2) % blocks, e = (i >> 2) / blocks;
            const Q81& b = q[(size_t) row(e) * blocks + k];
            const uint32_t* w = reinterpret_cast<const uint32_t*>(b.qs) + 2 * t;
            reinterpret_cast<uint2*>(&x[e][k >> 1][t])[k & 1] = make_uint2(w[0], w[1]);
            if (t == 0) {
                s[e][k] = __low2float(b.ds);
                if constexpr (kSums) m[e][k] = __high2float(b.ds);
            }
        }
    }
};

// A lane's words of a unit of 64 columns of a down tile: two steps of 32, each with the rows' scales.
template <int TY> struct Unit;
template <> struct Unit<kIq4Nl> {
    static constexpr int kBytes = 576;
    uint4 q; uint2 sc;
    __device__ __forceinline__ void load(const uint8_t* p, int lane) { q = iq::ld4(p + lane * 16); sc = iq::ld2(p + 512 + (lane >> 2) * 8); }
    template <int S> __device__ __forceinline__ void step(uint32_t (&a)[4]) const {
        const uint32_t w0 = S ? q.z : q.x, w1 = S ? q.w : q.y;
        using V = iq::Iq<iq::IQ4_XS>;   // the same sixteen values
        a[0] = V::val(w0); a[2] = V::val(w0 >> 16); a[1] = V::val(w1); a[3] = V::val(w1 >> 16);
    }
    template <int S> __device__ __forceinline__ uint32_t scales() const { return S ? sc.y : sc.x; }   // fp16 of rows g, g + 8
};
template <> struct Unit<iq::Q2_0> {
    static constexpr int kBytes = 288;
    uint2 q; uint32_t sc;
    __device__ __forceinline__ void load(const uint8_t* p, int lane) { q = iq::ld2(p + lane * 8); sc = iq::ld1(p + 256 + (lane >> 2) * 4); }
    template <int S> __device__ __forceinline__ void step(uint32_t (&a)[4]) const {
        const uint32_t w = S ? q.y : q.x;
        using V = iq::Iq<iq::Q2_0>;
        a[0] = V::val(w); a[2] = V::val(w >> 2); a[1] = V::val(w >> 4); a[3] = V::val(w >> 6);
    }
    template <int S> __device__ __forceinline__ uint32_t scales() const { return sc; }
};

// Two scales a step, one per 16 columns: lanes t = 0, 1 hold the first ones' values, t = 2, 3 the second's.
template <> struct Unit<kNvfp4> {
    static constexpr int kBytes = 576;
    uint4 q; uint2 sc;
    __device__ __forceinline__ void load(const uint8_t* p, int lane) { q = iq::ld4(p + lane * 16); sc = iq::ld2(p + 512 + (lane >> 2) * 8); }
    template <int S> __device__ __forceinline__ uint32_t word(int r) const { return S ? (r ? q.w : q.z) : (r ? q.y : q.x); }
    // four values {0, 1, 2, 3, 4, 6, 8, 12} by their numbers in `mag`, negated where a byte of `neg` has its top bit
    __device__ __forceinline__ static uint32_t val(uint32_t mag, uint32_t neg) {
        const uint32_t m = mag & 0x7777u, s = iq::prmt(neg, neg, 0xba98u);
        return (iq::prmt(0x03020100u, 0x0c080604u, m) & ~s) | (iq::prmt(0xfdfeff00u, 0xf4f8fafcu, m) & s);
    }
    template <int S> __device__ __forceinline__ void step(uint32_t (&a)[4]) const {
        const uint32_t w0 = word<S>(0), w1 = word<S>(1);
        a[0] = val(w0, w0); a[2] = val(w0 >> 16, w0 << 4); a[1] = val(w1, w1); a[3] = val(w1 >> 16, w1 << 4);
    }
    __device__ __forceinline__ uint32_t code(int j, int r) const { return ((r ? sc.y : sc.x) >> (8 * j)) & 255u; }
    // of row g + 8 r's values in the j-th 16 columns: half of the E4M3 number, as the values are twice theirs
    __device__ __forceinline__ float scale(int j, int r) const {
        const uint32_t e = code(j, r) << 20;   // with fp32's exponent bias in place of its own; exact, subnormals too
        return __fmul_rn(*reinterpret_cast<const float*>(&e), 0x1p119f);
    }
};

__device__ __forceinline__ float softcap_glu(float g, float u, float cg, float cu) {
    return __fmul_rn(__fmul_rn(cg * tanhf(g / cg), 1.0f / (1.0f + expf(-g))), cu * tanhf(u / cu));
}

namespace {
// Tile x of blob y at `at` + x * tile bytes, in place: its rows are the same run of bytes in both orders.
template <int TY>
__global__ void tile_kernel(uint8_t* experts, size_t stride, size_t at, int units) {
    extern __shared__ uint32_t src[];
    constexpr iq::TileUnit U = iq::tile_unit(TY);
    const size_t bytes = (size_t) 16 * units * U.bytes;
    uint32_t* p = reinterpret_cast<uint32_t*>(experts + (size_t) blockIdx.y * stride + at + (size_t) blockIdx.x * bytes);
    for (size_t i = threadIdx.x; i < bytes / 4; i += blockDim.x) src[i] = p[i];
    __syncthreads();
    for (int u = threadIdx.x; u < units; u += blockDim.x)
        iq::pack_tile<TY>(reinterpret_cast<const uint8_t*>(src) + u * U.bytes, (size_t) units * U.bytes, p + (size_t) u * U.bytes * 4);
}

template <int TY>
void tile_rows(uint8_t* experts, size_t stride, size_t at, int rows, int cols, int n, cudaStream_t s) {
    constexpr iq::TileUnit U = iq::tile_unit(TY);
    const int units = cols / U.cols;
    tile_kernel<TY><<<dim3((unsigned) (rows / 16), (unsigned) n), 32, (size_t) 16 * units * U.bytes, s>>>(experts, stride, at, units);
    check("tiles");
}

}  // namespace

}  // namespace granite::models::inkling2::iqx
