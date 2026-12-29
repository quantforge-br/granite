// src/models/hy_v4_flash/kernels/nibbles.cu - a matrix's tiles from the pack's order into the one of nibbles.cuh, where they are.
#include "units.cuh"

#include <algorithm>

namespace granite::models::hy_v4_flash {
namespace {

/// The t of a group: `s` its first seven signs, `last` the bit it is to have in the last nibble. t(i) = s(0) ^ .. ^ s(i) ^ last.
__device__ __forceinline__ uint32_t even_word(uint32_t s, uint32_t last) {
    s ^= s << 1, s ^= s << 2, s ^= s << 4;
    return ((s ^ (0u - last)) & 127u) | last << 7;
}

// A warp a tile. A lane's words stay its own; what it has to know of another lane's comes over a shuffle, before anything is written.
template <int TY>
__global__ void __launch_bounds__(256) order_kernel(uint8_t* __restrict__ w, int tiles) {
    constexpr int kPlanes = TY == iq::IQ4_XS ? 4 : TY == iq::Q1_0 ? 1 : 2;
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int tile = blockIdx.x * 8 + (threadIdx.x >> 5); tile < tiles; tile += gridDim.x * 8) {
        uint4* const at = reinterpret_cast<uint4*>(w + (size_t) tile * kTileBytes<TY>) + lane;
        uint32_t o[4 * kPlanes], n[4 * kPlanes];
#pragma unroll
        for (int p = 0; p < kPlanes; ++p) {
            const uint4 v = at[32 * p];
            o[4 * p] = v.x, o[4 * p + 1] = v.y, o[4 * p + 2] = v.z, o[4 * p + 3] = v.w;
        }
        if constexpr (TY == iq::IQ4_XS) {
#pragma unroll
            for (int i = 0; i < 4 * kPlanes; ++i) n[i] = (o[i] & 0x33333333u) | (o[i] & 0x44444444u) << 1 | (o[i] & 0x88888888u) >> 1;
        } else if constexpr (TY == iq::Q1_0) {
#pragma unroll
            for (int S = 0; S < 8; ++S) {
                const uint32_t v = o[S >> 1] >> (16 * (S & 1));
                uint32_t t = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j)   // word j's four values have been bits 0 .. 3, 8 .. 11, 4 .. 7, 12 .. 15
#pragma unroll
                    for (int i = 0; i < 4; ++i) t |= (v >> (8 * (j & 1) + 4 * (j >> 1) + i) & 1u) << (4 * i + j);
                n[S >> 1] = S & 1 ? n[S >> 1] | t << 16 : t;
            }
        } else {
            uint32_t low = 0, high = 0;   // IQ2_XXS: two bits a step of the scales of the lane's row, from lanes 4 g + 2 r and the next
            if constexpr (TY == iq::IQ2_XXS) {
#pragma unroll
                for (int S = 0; S < 8; ++S) low |= ((o[S] >> 15 & 1u) | (o[S] >> 31) << 1) << (2 * S);
                const uint32_t other = __shfl_xor_sync(0xffffffffu, low, 1);
                high = lane & 1 ? low : other, low = lane & 1 ? other : low;
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t index = 0, t = 0;
                const int S = 4 * (lane & 1) + p;     // whose scale a pair of IQ2_XXS has
                const uint32_t nibble = (low >> (2 * S) & 3u) | (high >> (2 * S) & 3u) << 2;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t group = o[2 * p + (j >> 1)] >> (16 * (j & 1)) & 0xffffu;
                    const uint32_t bits = TY == iq::IQ2_S ? group >> 8 : TY == iq::IQ2_XS ? even_word(group >> 9, group >> 8 & 1u) : even_word(group >> 8 & 127u, nibble >> j & 1u);
                    index |= (group & 255u) << (8 * j);
#pragma unroll
                    for (int i = 0; i < 8; ++i) t |= (bits >> i & 1u) << (4 * i + j);
                }
                n[2 * p] = index, n[2 * p + 1] = t;
            }
        }
#pragma unroll
        for (int p = 0; p < kPlanes; ++p) at[32 * p] = make_uint4(n[4 * p], n[4 * p + 1], n[4 * p + 2], n[4 * p + 3]);
    }
}

}  // namespace

void nibble_order(Tiles& w, int64_t rows, int64_t cols, void* stream) {
    const int64_t tiles = rows / kTileRows * (cols / kTileCols);
    require(tiles > 0 && tiles < (1 << 30), "nibble_order: rows");
    if (nibble_type(w.type) == w.type) return;
    switch (w.type) {
#define GRANITE_HY_CASE(TY) \
    case iq::TY: order_kernel<iq::TY><<<(int) std::min<int64_t>((tiles + 7) / 8, 82 * 8), 256, 0, (cudaStream_t) stream>>>(const_cast<uint8_t*>(w.w), (int) tiles); break;
        GRANITE_HY_CASE(Q1_0) GRANITE_HY_CASE(IQ2_XXS) GRANITE_HY_CASE(IQ2_XS) GRANITE_HY_CASE(IQ2_S) GRANITE_HY_CASE(IQ4_XS)
#undef GRANITE_HY_CASE
        default: throw std::runtime_error("hy_v4_flash nibble_order: no kernel for the type");
    }
    check_launch("nibble_order");
    w.type = nibble_type(w.type);
}

}  // namespace granite::models::hy_v4_flash
