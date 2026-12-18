// Native BasinKV for Qwen4. Logical pages contain one four-token QSA block.
// Each session/card owns one CLOCK working set shared across the ten QSA layers.
// The full INT8 history is mapped host memory. All work stays on the session stream.
#pragma once

#include "granite/models/qwen4exp/kernels/qsa_dec_attn.hpp"

namespace granite::models::qwen4exp::kernels {

constexpr int kBasinSlots = 32768;
// One query selects at most 512 whole blocks, a truncated block and the tail.
// Even disjoint selections must fit, and a batch ends on an eight-query tile.
constexpr int kBasinBatch = 56;
static_assert(kBasinBatch * (kIdxTopK / 4 + 2) <= kBasinSlots);

// A prompt's known prefix can give a tighter bound than disjoint selections.
// Decode uses only the row bound because graph replay changes the positions.
inline int basin_batch(int rows, int prefix_cells) {
    return rows <= kBasinBatch || (prefix_cells > 0 && prefix_cells <= 4 * kBasinSlots) ? rows : kBasinBatch;
}

struct BasinKV {
    int32_t* map = nullptr;       // [layers * pages], -1 absent, -2 queued, else physical slot
    int32_t* owner = nullptr;     // [slots], logical page + 1 or zero
    int32_t* queue = nullptr;     // [slots], unique misses
    uint32_t* used = nullptr;     // [slots / 32], CLOCK reference bits
    uint32_t* protect = nullptr;  // [slots / 32], selected hits for this call
    int32_t* state = nullptr;     // queued count, fill count, clock word
    int8_t *k = nullptr, *v = nullptr;
    uint16_t *ks = nullptr, *vs = nullptr;
    int pages = 0;               // per layer
    int heads = 0;               // on this card
};

// Invalidate every page touched by an append, including a rewritten speculative tail.
// Also called for the last prompt layer, where there is no attention read.
void basin_written(BasinKV cache, int layer, const int32_t* steps, int rows, void* stream);

// host addresses the current layer. Returns pools for unchanged QSA attention.
// The next call on this stream may recycle any slot in the returned view.
QsaAttnPools basin_gather(BasinKV cache, int layer, const QsaAttnPools& host, const int32_t* ids,
                          const int32_t* steps, int cap, int rows, void* stream, int prefix_cells = 0);

}  // namespace granite::models::qwen4exp::kernels
