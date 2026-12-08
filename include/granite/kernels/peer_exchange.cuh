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

// LL words (low latency): each 8-byte word holds one float's bits and the exchange's flag, and is stored and loaded
// whole, so a word that holds the flag holds the value sent with it. A share sent as LL words needs no fence and no
// count told: the receiving threads poll the words themselves.
__device__ __forceinline__ void ll_store(uint2* to, float v, uint32_t flag) {
    asm volatile("st.volatile.global.v2.u32 [%0], {%1, %2};" ::"l"(to), "r"(__float_as_uint(v)), "r"(flag) : "memory");
}
__device__ __forceinline__ void ll_store2(uint2* to, float a, float b, uint32_t flag) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(to), "r"(__float_as_uint(a)), "r"(flag),
                 "r"(__float_as_uint(b)), "r"(flag)
                 : "memory");
}

// The 2P floats of the LL words at `from` (16-byte aligned) once every word holds `flag`. Waits as exchange_wait does:
// the abort word is read only past kXchPollNs, and set past kXchBoundNs.
template <int P>
__device__ __forceinline__ void ll_receive(const uint2* from, uint32_t flag, float* out, uint32_t* abort) {
    const uint4* const at = reinterpret_cast<const uint4*>(from);
    uint4 v[P];
    uint64_t t0 = 0;
    for (;;) {
        bool in = true;
#pragma unroll
        for (int p = 0; p < P; ++p) {
            asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v[p].x), "=r"(v[p].y), "=r"(v[p].z), "=r"(v[p].w)
                         : "l"(at + p)
                         : "memory");
            in = in && v[p].y == flag && v[p].w == flag;
        }
        if (in) break;
        const uint64_t now = global_ns();
        if (t0 == 0) {
            t0 = now;
            continue;
        }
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
    for (int p = 0; p < P; ++p) {
        out[2 * p] = __uint_as_float(v[p].x);
        out[2 * p + 1] = __uint_as_float(v[p].z);
    }
}

}  // namespace granite::kernels
