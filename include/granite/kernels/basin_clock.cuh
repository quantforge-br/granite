// include/granite/kernels/basin_clock.cuh - the CLOCK cache of BasinKV (https://github.com/zellige-ai/basinkv) on the
// device: which pages of a key/value history kept in pinned host memory hold a slot of a pool on the card. Each model's
// kernels give the pages their meaning (a block of tokens, a position, a tile) and copy them; these are the bookkeeping
// steps a call takes, in order:
//
//   clock_drop     a page is written: its slot, if it has one, is free again
//   clock_want     a page is about to be read: a resident one is protected, a missing one is queued once
//   clock_assign   every queued page takes a slot of its bank that is free or whose page this call does not read
//
// Then queue[bank][0 .. state.filled) are the pages to copy and map[] says where. A bank must have a slot for every
// page of it that one call wants. Everything stays on the card: no step reads the size of a union back.
#pragma once

#include <cstdint>

/// Ahead of a member the host and a kernel both call.
#ifdef __CUDACC__
#define GRANITE_BASIN_BOTH __host__ __device__
#else
#define GRANITE_BASIN_BOTH
#endif

namespace granite::kernels {

/// The arrays of a cache, device memory. A page is one number over every layer.
struct BasinClock {
    int32_t* map = nullptr;       ///< [pages], -1 absent, -2 queued, else its slot
    int32_t* owner = nullptr;     ///< [slots], page + 1, or 0 for a free slot
    int32_t* queue = nullptr;     ///< [slots], a bank's missing pages from its first slot on
    uint32_t* used = nullptr;     ///< [slots / 32], CLOCK reference bits
    uint32_t* protect = nullptr;  ///< [slots / 32], the slots this call reads
    int32_t* state = nullptr;     ///< [banks][kBasinState]: queued, filled, the hand's word
};
constexpr int kBasinState = 3;

#ifdef __CUDACC__

__device__ __forceinline__ void clock_drop(const BasinClock& c, int page) {
    const int slot = c.map[page];
    if (slot < 0) return;
    c.owner[slot] = 0;
    c.map[page] = -1;
    atomicAnd(c.used + slot / 32, ~(1u << (slot % 32)));
}

/// `first_slot`: the bank's. Many threads may want the same page.
__device__ __forceinline__ void clock_want(const BasinClock& c, int page, int bank, int first_slot) {
    int slot = *const_cast<volatile int32_t*>(c.map + page);
    if (slot == -1) {
        slot = atomicCAS(c.map + page, -1, -2);
        if (slot == -1) {
            c.queue[first_slot + atomicAdd(c.state + kBasinState * bank, 1)] = page;
            return;
        }
    }
    if (slot < 0) return;
    // a page many rows read is marked by the first of them
    const uint32_t bit = 1u << (slot % 32);
    if (!(*const_cast<volatile uint32_t*>(c.protect + slot / 32) & bit)) atomicOr(c.protect + slot / 32, bit);
}

/// The sum of `v` over the block's threads before this one; the block's sum stays in sums[last warp].
template <int THREADS>
__device__ __forceinline__ unsigned clock_before(unsigned v, unsigned* sums) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned sum = v;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const unsigned x = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += x;
    }
    if (lane == 31) sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        unsigned x = lane < THREADS / 32 ? sums[lane] : 0u;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const unsigned y = __shfl_up_sync(0xffffffffu, x, d);
            if (lane >= d) x += y;
        }
        if (lane < THREADS / 32) sums[lane] = x;
    }
    __syncthreads();
    return sum - v + (warp ? sums[warp - 1] : 0);
}

/// One block of WORDS threads (32 to 1,024) for a bank of 32 WORDS slots. The slots nothing referenced since the hand
/// last passed go first, then the others this call does not read.
template <int WORDS>
__device__ __forceinline__ void clock_assign(const BasinClock& c, int bank) {
    static_assert(WORDS >= 32 && WORDS <= 1024 && WORDS % 32 == 0, "a warp's threads and at most a block's");
    __shared__ unsigned sums[WORDS / 32];
    __shared__ int misses, hand;
    int32_t* state = c.state + kBasinState * bank;
    const int32_t* queue = c.queue + bank * 32 * WORDS;
    if (threadIdx.x == 0) {
        misses = state[0];
        hand = state[2];
        state[1] = misses;
        state[0] = 0;
    }
    __syncthreads();
    const int word = bank * WORDS + (hand + threadIdx.x) % WORDS;
    const unsigned hits = c.protect[word], old = c.used[word];
    c.protect[word] = 0;
    const unsigned cold = ~(old | hits), warm = old & ~hits;
    // both sweeps' counts in one number: each is at most 32,768
    const unsigned before = clock_before<WORDS>(__popc(cold) + (__popc(warm) << 16), sums);
    const int total_cold = sums[WORDS / 32 - 1] & 65535;
    unsigned keep = hits;
    if (misses <= total_cold && (int) (before & 65535) >= misses) keep |= old;
    for (int sweep = 0; sweep < 2; ++sweep) {
        int rank = sweep ? total_cold + (int) (before >> 16) : (int) (before & 65535);
        unsigned mask = sweep ? warm : cold;
        while (mask && rank < misses) {
            const int bit = __ffs(mask) - 1;
            mask &= mask - 1;
            const int slot = word * 32 + bit;
            const int victim = c.owner[slot], page = queue[rank++];
            if (victim) c.map[victim - 1] = -1;
            c.owner[slot] = page + 1;
            c.map[page] = slot;
            keep |= 1u << bit;
            if (rank == misses) state[2] = (word + 1) % WORDS;
        }
    }
    c.used[word] = keep;
}

#endif  // __CUDACC__

}  // namespace granite::kernels
