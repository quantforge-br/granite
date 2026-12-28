// src/models/hy_v4_flash/kernels/rope.cuh - the angles of the rotary positions. Device code only.
//
// Pair i of a row at position p turns by p base^(-i / 32). The tables have base^(-i / 32) / (2 pi), the turns a position, in units of
// 2^-64: an integer product drops the whole turns exactly, so a far position's angle is as good as a near one's.
#pragma once

#include "granite/models/hy_v4_flash/geometry.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace granite::models::hy_v4_flash {
namespace {

__constant__ uint64_t kTurnsWindow[kRope / 2] = {   // base 1e4
    0x28be60db9391054aull, 0x1e8dae29db02bb88ull, 0x16e96ecaebf83f44ull, 0x112e743e936615eeull, 0x0ce2601005b0277cull,
    0x09a96eb80f7efaf3ull, 0x073ed00d7f5d2561ull, 0x056ee9ce86c0d77bull, 0x041309af8ec1b3bbull, 0x030e2b042f8045f4ull,
    0x024a8b144acc0654ull, 0x01b7d86ca8570231ull, 0x0149d66800919d8cull, 0x00f757df34bfe5e5ull, 0x00b97b348cbc83bdull,
    0x008b176173e0158cull, 0x00684dc4c179c52cull, 0x004e37806b266d65ull, 0x003aa782077acd6full, 0x002bfc0adda24d05ull,
    0x0020fbd73341c2f4ull, 0x0018bbfcb87996fdull, 0x00128c520e12d9f9ull, 0x000de8bcf1fccef4ull, 0x000a6e2d468c2d51ull,
    0x0007d259a450a48aull, 0x0005dd8d00bf7af1ull, 0x000466011629d480ull, 0x00034c6251ecf9e5ull, 0x00027932df3f5be6ull,
    0x0001dad5016848ffull, 0x00016412e4ffae4cull};
__constant__ uint64_t kTurnsSparse[kRope / 2] = {   // base 1e7
    0x28be60db9391054aull, 0x189f0a3c85e17ff7ull, 0x0ee0e780ee2a8099ull, 0x08fdb50634ad64e9ull, 0x056ee9ce86c0d77bull,
    0x0348861db6ff0ba2ull, 0x01fbecf10dbdd0deull, 0x0132f00521ab21dbull, 0x00b97b348cbc83bdull, 0x007015edf6892b10ull,
    0x0043bba356e4aa55ull, 0x0028ee47da8a4b27ull, 0x0018bbfcb87996fdull, 0x000ef265a1ea1cbfull, 0x00090847242ea910ull,
    0x0005754d1a81587full, 0x00034c6251ecf9e5ull, 0x0001fe421c14f77cull, 0x00013458e2f59024ull, 0x0000ba55468e04e5ull,
    0x00007099b56a9540ull, 0x0000440b458d556aull, 0x0000291e672b1bc5ull, 0x000018d9113ceeedull, 0x00000f03f853d5b6ull,
    0x00000912e5afbd9cull, 0x0000057bb7e91a43ull, 0x00000350430ff7cbull, 0x000002009a05335dull, 0x00000135c3690ec6ull,
    0x000000bb3058f1f0ull, 0x000000711e17cd67ull};

struct Angle {
    float c, s;
    __device__ __forceinline__ Angle(const uint64_t* turns, int position, int pair) {
        const int32_t part = (int32_t) (((uint64_t) (uint32_t) position * turns[pair]) >> 32);   // of a turn, -1/2 .. 1/2
        sincospif((float) part * 4.6566128730773926e-10f, &s, &c);                              // 2^-31: half turns
    }
    __device__ __forceinline__ Angle(const uint64_t* turns, const RopePos& p, int pair)
        : Angle(turns, pair >= 3 * kPairsOfAxis || pair % 3 == 0 ? p.t : pair % 3 == 1 ? p.h : p.w, pair) {}
    __device__ __forceinline__ explicit Angle(const float2& cosine_and_sine) : c(cosine_and_sine.x), s(cosine_and_sine.y) {}
    /// The pair (a, b) turned.
    __device__ __forceinline__ float first(float a, float b) const { return __fmaf_rn(a, c, -__fmul_rn(b, s)); }
    __device__ __forceinline__ float second(float a, float b) const { return __fmaf_rn(a, s, __fmul_rn(b, c)); }
};

}  // namespace
}  // namespace granite::models::hy_v4_flash
