#pragma once
// src/models/mistral5/kernels/draft_rows.cuh - the half of a drafter row that a card makes, left on both cards, and the other
// card's half, taken from it (DraftRows in include/granite/models/mistral5/kernels.hpp).
//
// A row's words in the other card's memory: the values' sums of squares, then a group of 128 values after another. An empty word
// is 0, so that each kind goes in a form that is never 0.
#include "granite/kernels/peer_exchange.cuh"
#include "granite/models/mistral5/kernels.hpp"
#include "i8_group.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace granite::models::mistral5 {

constexpr int kSumWords = 16, kGroupWords = 64;
constexpr uint32_t kSigns = 0x80808080u;   // int8 values of -127 to 127 as bytes of 1 to 255
constexpr uint32_t kNans = 0x7fff7fffu;    // BF16 pairs: 0 only for two NaNs
constexpr uint32_t kMinus = 0x80000000u;   // fp32 of no sign
/// Where a row's words begin.
__device__ __forceinline__ size_t words_at(int row, int width) { return (size_t) row * (kSumWords + width / 256 * kGroupWords); }
static_assert(draft_share_words(256) == kSumWords + kGroupWords && draft_share_words(512) == kSumWords + 2 * kGroupWords);

__device__ __forceinline__ uint4 flipped(const uint4& w, uint32_t by) { return make_uint4(w.x ^ by, w.y ^ by, w.z ^ by, w.w ^ by); }
/// Sends four words and takes the other card's four of the same place, which it leaves empty.
__device__ __forceinline__ uint4 swap_words(const LlShare& s, size_t at, const uint4& mine) {
    granite::kernels::ll_send(s.out + at, mine);
    const uint4 other = granite::kernels::ll_words(s.in + at, s.abort);
    *reinterpret_cast<uint4*>(s.in + at) = make_uint4(0u, 0u, 0u, 0u);
    return other;
}
__device__ __forceinline__ uint32_t bf16_pair(float a, float b) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(a)) | (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(b)) << 16;
}

/// Group g of the card's half of row `row`, by the warp that holds it (a lane l the values 4 l to 4 l + 3), and the other card's
/// group g.
__device__ __forceinline__ void put_shared(const DraftRows& y, const float (&v)[4], int row, int g) {
    const int lane = threadIdx.x & 31, half = y.width / 256;   // the groups a card makes
    const size_t own = ((size_t) 2 * row + y.card) * half + g, other = ((size_t) 2 * row + !y.card) * half + g;
    const size_t words = words_at(row, y.width) + kSumWords + (size_t) g * kGroupWords;
    if (y.half) {
        const uint32_t a = bf16_pair(v[0], v[1]), b = bf16_pair(v[2], v[3]);
        const uint4 w = make_uint4(a, b, __shfl_xor_sync(0xffffffffu, a, 1), __shfl_xor_sync(0xffffffffu, b, 1));
        if (lane & 1) return;
        *reinterpret_cast<uint4*>(y.half + own * 128 + 4 * lane) = w;
        *reinterpret_cast<uint4*>(y.half + other * 128 + 4 * lane) = flipped(swap_words(y.share, words + 2 * lane, flipped(w, kNans)), kNans);
        return;
    }
    float scale;
    const uint32_t a = i8_word(v, scale);
    const uint4 w = make_uint4(a, __shfl_xor_sync(0xffffffffu, a, 4), __shfl_xor_sync(0xffffffffu, a, 8), __shfl_xor_sync(0xffffffffu, a, 12));
    if (lane == 4) {
        y.ints.s[own] = scale;
        y.ints.s[other] = __uint_as_float(swap_words(y.share, words + 32, make_uint4(__float_as_uint(scale) | kMinus, 1u, 1u, 1u)).x & ~kMinus);
    }
    if (lane & 12) return;
    *reinterpret_cast<uint4*>(y.ints.q + own * 32 + i8_place(lane)) = w;   // i8_place puts these four lanes' words side by side
    *reinterpret_cast<uint4*>(y.ints.q + other * 32 + i8_place(lane)) = flipped(swap_words(y.share, words + i8_place(lane), flipped(w, kSigns)), kSigns);
}

/// The sums of squares of a row's groups, each card with its own half of `part`, to all of them: by the first four threads.
__device__ __forceinline__ void share_sums(const DraftRows& y, float* part, int row) {
    const int half = y.width / 256, i = 4 * threadIdx.x;
    uint32_t w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = (i + k < half ? __float_as_uint(part[y.card * half + i + k]) : 0u) | kMinus;
    const uint4 o = swap_words(y.share, words_at(row, y.width) + i, make_uint4(w[0], w[1], w[2], w[3]));
    const uint32_t from[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
    for (int k = 0; k < 4; ++k)
        if (i + k < half) part[!y.card * half + i + k] = __uint_as_float(from[k] & ~kMinus);
}

}  // namespace granite::models::mistral5
