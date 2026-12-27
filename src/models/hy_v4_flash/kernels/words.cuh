// src/models/hy_v4_flash/kernels/words.cuh - the low-latency words of a window (granite/kernels/peer_exchange.hpp) and the values in
// them. Device code only.
#pragma once

#include "units.cuh"

#include "granite/kernels/peer_exchange.cuh"

namespace granite::models::hy_v4_flash {
namespace {

namespace bk = granite::kernels;

__device__ __forceinline__ uint32_t filled(uint32_t bits) { return bits != 0xffffffffu ? ~bits : 1u; }   // peer_exchange.cuh's ll_word, of its bits
__device__ __forceinline__ bool complete(uint4 w) { return min(min(w.x, w.y), min(w.z, w.w)) != 0u; }
__device__ __forceinline__ uint4 peek(const uint32_t* from) {
    uint4 w;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "l"(from) : "memory");
    return w;
}
/// Whether a wait goes on: not once the abort word is set, which a wait past its bound sets.
struct Patience {
    uint32_t* abort;
    uint64_t since = 0;
    unsigned polls = 0;
    __device__ __forceinline__ explicit Patience(uint32_t* abort) : abort(abort) {}
    __device__ __forceinline__ bool more() {
        if ((++polls & 15u) != 0) return true;   // the clock and the abort word less often
        const uint64_t now = bk::global_ns();
        if (since == 0) since = now;
        if (now - since < bk::kXchPollNs) return true;
        volatile uint32_t* const word = abort;
        if (*word != 0) return false;
        if (now - since <= bk::kXchBoundNs) return true;
        *word = 1;
        __threadfence_system();
        return false;
    }
};
/// Four words as they are, once all are there.
__device__ __forceinline__ uint4 take_words(const uint32_t* from, uint32_t* abort) {
    uint4 w = peek(from);
    for (Patience wait(abort); !complete(w) && wait.more();) w = peek(from);
    return w;
}

/// Two FP16 values, rounded.
__device__ __forceinline__ uint32_t half2_bits(float x, float y) { return bk::half_bits(x) | bk::half_bits(y) << 16; }
__device__ __forceinline__ float half_low(uint32_t w) { return bk::half_value(w & 0xffffu); }
__device__ __forceinline__ float half_high(uint32_t w) { return bk::half_value(w >> 16); }

/// The card's part of a sublayer's output: FP16 here and on the other card.
struct ToBoth {
    uint16_t* own;
    Link link;
    /// Eight values from column `col` of row t on, col a multiple of 8.
    __device__ __forceinline__ void put(int t, int col, const float (&v)[8]) const {
        uint32_t w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = half2_bits(v[2 * k], v[2 * k + 1]);
        const size_t at = (size_t) t * kEmbd + col;
        *reinterpret_cast<uint4*>(own + at) = make_uint4(w[0], w[1], w[2], w[3]);
        if (link.to != nullptr) bk::ll_send(link.to + at / 2, make_uint4(filled(w[0]), filled(w[1]), filled(w[2]), filled(w[3])));
    }
};

}  // namespace
}  // namespace granite::models::hy_v4_flash
