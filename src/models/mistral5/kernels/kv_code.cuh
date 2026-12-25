#pragma once
// src/models/mistral5/kernels/kv_code.cuh - the codes of the sparse attention's caches as BF16 operands.
//
// An E4M3 code's fields in BF16's places, exponent bias and all, are 2^-120 of its value (a subnormal code's too), so a code
// widens by moving bits.
#include "bf16_mma.cuh"
#include "granite/models/mistral5/kernels.hpp"

namespace granite::models::mistral5 {

/// Two codes as BF16: bytes I of a and J of b.
template <KvFmt F, int I, int J>
__device__ __forceinline__ uint32_t widen(uint32_t a, uint32_t b) {
    if constexpr (F == KvFmt::Fp8) {   // a byte under its sign's copies, moved to its place, the copies cleared
        uint32_t h;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(a), "r"(b), "n"((I | (8 + I) << 4 | (4 + J) << 8 | (12 + J) << 12)));
        return (h << 4) & 0x87F087F0u;
    } else {
        return pack_bf16((float) (int8_t) (a >> 8 * I), (float) (int8_t) (b >> 8 * J));
    }
}

}  // namespace granite::models::mistral5
