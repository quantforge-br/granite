// include/granite/models/qwen4exp/kernels/expert_plan.hpp - which experts a window runs, on which of its rows.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define GRANITE_PLAN_FN __host__ __device__ inline
#else
#define GRANITE_PLAN_FN inline
#endif

namespace granite::models::qwen4exp::kernels {

/// One group: the device address of an expert's blob and its entries [first, first + n). A kernel's block needs all of it
/// before it can ask for a weight, so it is one 16-byte word: as arrays of their own the parts took up to 20% of the
/// window's experts, with the distance between the arrays.
struct alignas(16) ExpertGroup {
    unsigned long long blob;
    int32_t first, n;
};

/// A plan of at most `cap` entries, in one buffer of 4-byte words that starts on 16 bytes:
///   counts[4] = {groups, entries, 0, 0} | groups[cap] | dst[cap] | tok[cap]
/// Entry e reads row tok[e] of the window's activations and writes row dst[e] of the experts' output. The groups past the
/// window's, up to its number of entries, have n = 0.
struct ExpertPlan {
    int32_t* counts;
    ExpertGroup* groups;
    int32_t *dst, *tok;
};
GRANITE_PLAN_FN ExpertPlan expert_plan(int32_t* words, long long cap) {
    int32_t* dst = words + 4 + 4 * cap;
    return {words, reinterpret_cast<ExpertGroup*>(words + 4), dst, dst + cap};
}
GRANITE_PLAN_FN long long expert_plan_words(long long cap) { return 4 + 6 * cap; }

#if defined(__CUDACC__)
/// Group g, in one load.
__device__ __forceinline__ ExpertGroup load_group(const ExpertPlan& p, int g) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p.groups + g));
    return {(unsigned long long) v.y << 32 | v.x, (int32_t) v.z, (int32_t) v.w};
}
#endif

}  // namespace granite::models::qwen4exp::kernels

#undef GRANITE_PLAN_FN
