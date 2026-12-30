// src/models/hy_v4_flash/cells.hpp - where the rows of a parked cache lie in a sparse layer's, on the card and behind it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace granite::models::hy_v4_flash {

/// copy(host, cell, n) over the first `cells` rows of one field, `bytes` each: a layer has the rows before `near` at `card`, the others,
/// from row `near` on, at `cold`. `host` runs through `rows`, a core::ConversationBuffer.
template <class Rows, class Copy>
void copy_rows(Rows& rows, int64_t cells, size_t bytes, int64_t near, uint8_t* card, uint8_t* cold, Copy&& copy) {
    const size_t split = (size_t) std::min(cells, near) * bytes, end = (size_t) cells * bytes;
    const auto part = [&](size_t from, size_t to, uint8_t* cell) {   // `cell`: where the byte `from` of the field lies
        rows.visit(from, to - from, [&](auto* host, size_t n, size_t at) {
            copy(host, cell + (at - from), n);
            return true;
        });
    };
    part(0, split, card);
    if (split < end) part(split, end, cold);
}

}  // namespace granite::models::hy_v4_flash
