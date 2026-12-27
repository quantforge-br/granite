// include/granite/kernels/peer_exchange.cuh - the device side of a tensor-parallel exchange (peer_exchange.hpp). Device
// code only: include from a .cu.
#pragma once

#include "granite/kernels/half_bits.cuh"
#include "granite/kernels/peer_exchange.hpp"

#include <cstdint>

namespace granite::kernels {

__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t global_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// The exchange's wait: until the box reaches `want` (counts wrap). It reads the abort word only once it has waited
// kXchPollNs, and gives up past kXchBoundNs, setting the word.
constexpr uint64_t kXchPollNs = 1000000ull, kXchBoundNs = 2000000000ull;
static __device__ __noinline__ void exchange_wait(Exchange x, uint32_t want) {
    const uint64_t t0 = global_ns();
    while ((int32_t) (ld_acquire_sys(x.box) - want) < 0) {
        const uint64_t waited = global_ns() - t0;
        if (waited < kXchPollNs) continue;
        volatile uint32_t* const word = x.abort;
        if (*word != 0) return;
        if (waited > kXchBoundNs) {
            *word = 1;
            __threadfence_system();
            return;
        }
    }
}

/// A low-latency word (peer_exchange.hpp): two values as FP16.
__device__ __forceinline__ uint32_t ll_word(float x0, float x1) {
    const uint32_t v = half_bits(x0) | half_bits(x1) << 16;
    return v != 0xffffffffu ? ~v : 1u;   // two NaNs stay two NaNs
}
__device__ __forceinline__ void ll_send(uint32_t* to, uint4 words) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(to), "r"(words.x), "r"(words.y), "r"(words.z),
                 "r"(words.w) : "memory");
}
/// Four words, once all four are there. With `abort`, exchange_wait's bound on the wait.
__device__ __forceinline__ uint4 ll_words(const uint32_t* from, uint32_t* abort) {
    uint4 w;
    uint64_t t0 = 0;
    unsigned polls = 0;
    for (;;) {
        asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                     : "l"(from) : "memory");
        if (min(min(w.x, w.y), min(w.z, w.w)) != 0) break;
        if (abort == nullptr || (++polls & 15u) != 0) continue;   // the clock and the abort word less often
        const uint64_t now = global_ns();
        if (t0 == 0) t0 = now;
        const uint64_t waited = now - t0;
        if (waited < kXchPollNs) continue;
        volatile uint32_t* const word = abort;
        if (*word != 0) break;
        if (waited > kXchBoundNs) {
            *word = 1;
            __threadfence_system();
            break;
        }
    }
    return w;
}
/// The eight values of four of ll_word's.
__device__ __forceinline__ void ll_take(const uint32_t* from, float (&x)[8], uint32_t* abort) {
    const uint4 w = ll_words(from, abort);
    const uint32_t v[4] = {~w.x, ~w.y, ~w.z, ~w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = half_value(v[i] & 0xffffu);
        x[2 * i + 1] = half_value(v[i] >> 16);
    }
}

}  // namespace granite::kernels
