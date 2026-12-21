// Native BasinKV for Qwen4. Logical pages contain one four-token QSA block.
// Each session/card keeps the leading pages resident, then backs the rest with
// mapped host memory. Each CLOCK bank serves one residue of the page number.
#pragma once

#include "granite/kernels/basin_clock.cuh"
#include "granite/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"

namespace granite::models::qwen4exp::kernels {

constexpr int kBasinBank = 32768;
constexpr int kBasinBanks = 4;
constexpr int kBasinSlots = kBasinBanks * kBasinBank;
// One query selects at most 512 whole blocks, a truncated block and the tail.
// Even disjoint selections must fit, and a batch ends on an eight-query tile.
constexpr int kBasinBatch = 56;
static_assert(kBasinBatch * (kIdxTopK / 4 + 2) <= kBasinBank);
static_assert(kBasinBatch % 8 == 0);

// A whole layer through kBasinSlots pages fits, even if every page is
// selected: at most kBasinBank share a residue. Beyond that bound (or with
// unknown replay positions), allow even all disjoint pages in a single bank.
inline int basin_batch(int rows, int prefix_cells) {
    return rows <= kBasinBatch || (prefix_cells > 0 && prefix_cells <= 4 * kBasinSlots) ? rows : kBasinBatch;
}

struct BasinKV {
    int32_t* map = nullptr;       // [layers * pages], -1 absent, -2 queued, else physical slot
    int32_t* owner = nullptr;     // [slots], logical page + 1 or zero
    int32_t* queue = nullptr;     // [slots], unique misses
    uint32_t* used = nullptr;     // [slots / 32], CLOCK reference bits
    uint32_t* protect = nullptr;  // [slots / 32], selected hits for this call
    int32_t* state = nullptr;     // per bank: queued count, fill count, clock word (basin_clock.cuh)
    int8_t *k = nullptr, *v = nullptr;
    uint16_t *ks = nullptr, *vs = nullptr;
    int layers = 0;
    int pages = 0;               // per layer
    int heads = 0;               // on this card
    int hot = 0;                 // leading pages per layer kept outside CLOCK

    GRANITE_BASIN_BOTH granite::kernels::BasinClock clock() const { return {map, owner, queue, used, protect, state}; }
    int hot_cells() const { return 4 * hot; }
    int slots() const { return kBasinSlots + layers * hot; }
    bool paged(int64_t end) const { return map && end > hot_cells(); }
};
bool basin_init(BasinKV cache, void* stream);

// Invalidate every page touched by an append, including a rewritten speculative tail.
// Also called for the last prompt layer, where there is no attention read.
void basin_written(BasinKV cache, int layer, const int32_t* steps, int rows, void* stream);

// host starts at the current layer's first nonresident page. Returns pools for unchanged QSA attention.
// The next call on this stream may recycle any slot in the returned view.
QsaAttnPools basin_gather(BasinKV cache, int layer, const QsaAttnPools& host, const int32_t* ids,
                          const int32_t* steps, int cap, int rows, void* stream, int prefix_cells = 0);

}  // namespace granite::models::qwen4exp::kernels
