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
constexpr int kIq4Nl = 20;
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

__device__ __forceinline__ float softcap_glu(float g, float u, float cg, float cu) {
    return __fmul_rn(__fmul_rn(cg * tanhf(g / cg), 1.0f / (1.0f + expf(-g))), cu * tanhf(u / cu));
}

}  // namespace granite::models::inkling2::iqx
