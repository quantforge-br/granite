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

// A zero is an empty slot. Map one NaN to zero and send that one pattern in its companion slot instead.
// A sender writes one nonzero word per value. The receiver clears both slots after all readers have finished.
// A second buffer takes the next transfer until the stream ordering makes this buffer available again.
struct LlSlot {
    uint32_t* data;
    int extra;
};

__device__ __forceinline__ LlSlot ll_slot(uint2* base, int64_t i, int64_t n) {
    static_assert((kLlTile & (kLlTile - 1)) == 0);
    const int64_t tile = i & ~(int64_t) (kLlTile - 1);
    return {reinterpret_cast<uint32_t*>(base + tile) + (i - tile), (int) min((long long) kLlTile, (long long) (n - tile))};
}

__device__ __forceinline__ void ll_store(LlSlot slot, float v) {
    const uint32_t u = __float_as_uint(v) ^ kLlEscape;
    volatile uint32_t* to = slot.data;
    to[u ? 0 : slot.extra] = u ? u : 1u;
}

__device__ __forceinline__ void ll_store4(LlSlot slot, float4 v) {
    const uint4 u = make_uint4(__float_as_uint(v.x) ^ kLlEscape, __float_as_uint(v.y) ^ kLlEscape,
                               __float_as_uint(v.z) ^ kLlEscape, __float_as_uint(v.w) ^ kLlEscape);
    if (min(min(u.x, u.y), min(u.z, u.w)) != 0) {
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(slot.data), "r"(u.x), "r"(u.y),
                     "r"(u.z), "r"(u.w) : "memory");
    } else {
        ll_store(slot, v.x);
        ll_store({slot.data + 1, slot.extra}, v.y);
        ll_store({slot.data + 2, slot.extra}, v.z);
        ll_store({slot.data + 3, slot.extra}, v.w);
    }
}

// A thread reads P consecutive pairs in one tile. No ordering between different words is assumed.
template<int P>
__device__ __forceinline__ void ll_receive(LlSlot slot, float* out, uint32_t* abort) {
    static_assert(P == 1 || P == 4);
    uint32_t v[P * 2];
    uint64_t t0 = 0;
    unsigned polls = 0;
    for (;;) {
        uint32_t low = ~0u;
        if constexpr (P == 1) {
            asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(v[0]), "=r"(v[1]) : "l"(slot.data) : "memory");
            low = min(v[0], v[1]);
        } else {
#pragma unroll
            for (int p = 0; p < 2 * P; p += 4) {
                asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(v[p]), "=r"(v[p + 1]), "=r"(v[p + 2]), "=r"(v[p + 3])
                             : "l"(slot.data + p) : "memory");
                low = min(low, min(min(v[p], v[p + 1]), min(v[p + 2], v[p + 3])));
            }
        }
        if (low) break;
        // Normal values arrive in the first plane. Check the exceptional slots and timeout less often.
        if ((++polls & 15u) != 0) continue;
        bool in = true;
        const volatile uint32_t* aux = slot.data + slot.extra;
#pragma unroll
        for (int p = 0; p < 2 * P; ++p)
            if (v[p] == 0 && aux[p] == 0) in = false;
        if (in) break;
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
#pragma unroll
    for (int p = 0; p < 2 * P; ++p) out[p] = __uint_as_float(v[p] ^ kLlEscape);
}

}  // namespace granite::kernels
