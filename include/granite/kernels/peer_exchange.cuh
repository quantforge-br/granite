// include/granite/kernels/peer_exchange.cuh - the device side of a tensor-parallel exchange (peer_exchange.hpp). Device
// code only: include from a .cu.
#pragma once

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

// The receiving side of a share the kernel before sent (pair_send): with `tell` (one thread of the grid), the other card
// learns this card's count; the calling thread then waits until the other card's share of the same exchange is in.
static __device__ __forceinline__ void exchange_receive(Exchange x, bool tell) {
    const uint32_t want = *(volatile const uint32_t*) x.sent;
    if (tell) st_release_sys(x.peer_box, want);
    exchange_wait(x, want);
}

}  // namespace granite::kernels
