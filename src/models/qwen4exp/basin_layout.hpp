#pragma once

#include "granite/models/qwen4exp/kernels/basinkv.hpp"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"
#include "models/qwen4exp/carve.hpp"

namespace granite::models::qwen4exp {

// Arena starts zeroed except for the logical map, which starts at -1.
inline kernels::BasinKV basin_layout(Carve& c, int layers, int pages, int heads) {
    constexpr int slots = kernels::kBasinSlots;
    const uint64_t elements = (uint64_t) slots * 4 * heads * kHeadDim;
    kernels::BasinKV b;
    b.pages = pages;
    b.heads = heads;
    b.map = c.take<int32_t>((uint64_t) layers * pages);
    b.owner = c.take<int32_t>(slots);
    b.queue = c.take<int32_t>(slots);
    b.used = c.take<uint32_t>(slots / 32);
    b.protect = c.take<uint32_t>(slots / 32);
    b.state = c.take<int32_t>(3);
    b.k = c.take<int8_t>(elements);
    b.v = c.take<int8_t>(elements);
    b.ks = c.take<uint16_t>(elements / kernels::KV_Q8_GROUP);
    b.vs = c.take<uint16_t>(elements / kernels::KV_Q8_GROUP);
    return b;
}

}  // namespace granite::models::qwen4exp
