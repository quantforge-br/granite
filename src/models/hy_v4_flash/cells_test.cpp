// src/models/hy_v4_flash/cells_test.cpp - a parked cache's rows go to the card and to the block behind it, and come back from there.
#include "cells.hpp"
#include "granite/core/conversation_buffer.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using granite::core::ConversationBuffer;
using granite::models::hy_v4_flash::copy_rows;

namespace {

int failures = 0;
void check(bool ok, const char* what, long long cells) {
    if (!ok) ++failures, std::printf("FAIL %s (%lld rows)\n", what, cells);
}

uint8_t value(size_t i) { return (uint8_t) (i * 131 + (i >> 11) + 1); }

// A layer of `total` rows, the first `near` on the card: `cells` of them saved, then restored into an empty layer.
void round_trip(int64_t total, int64_t near, int64_t cells, size_t bytes) {
    std::vector<uint8_t> card((size_t) near * bytes), cold((size_t) (total - near) * bytes);
    for (size_t i = 0; i < card.size(); ++i) card[i] = value(i);
    for (size_t i = 0; i < cold.size(); ++i) cold[i] = value(card.size() + i);
    const auto inside = [](const std::vector<uint8_t>& v, const uint8_t* p, size_t n) {
        return p >= v.data() && p + n <= v.data() + v.size();
    };
    ConversationBuffer rows;
    rows.resize_for_overwrite((size_t) cells * bytes);
    bool in = true;
    copy_rows(rows, cells, bytes, near, card.data(), cold.data(), [&](uint8_t* host, const uint8_t* cell, size_t n) {
        if (!inside(card, cell, n) && !inside(cold, cell, n)) in = false;
        else std::memcpy(host, cell, n);
    });
    check(in, "every row saved lies in the layer", cells);
    bool same = in;
    rows.visit(0, rows.size(), [&](const uint8_t* p, size_t n, size_t at) {
        for (size_t i = 0; i < n; ++i) same = same && p[i] == value(at + i);
        return true;
    });
    check(same, "the rows saved are the layer's", cells);

    std::vector<uint8_t> card2(card.size()), cold2(cold.size());
    const ConversationBuffer& saved = rows;
    copy_rows(saved, cells, bytes, near, card2.data(), cold2.data(), [&](const uint8_t* host, uint8_t* cell, size_t n) {
        if (inside(card2, cell, n) || inside(cold2, cell, n)) std::memcpy(cell, host, n);
    });
    std::vector<uint8_t> all(card2);
    all.insert(all.end(), cold2.begin(), cold2.end());
    bool back = true;
    for (size_t i = 0; i < all.size(); ++i) back = back && all[i] == (i < (size_t) cells * bytes ? value(i) : 0);
    check(back, "the rows restored are the layer's, and no other is written", cells);
}

}  // namespace

int main() {
    for (const int64_t cells : {1, 4096, 8192, 8193, 12288, 16384}) round_trip(16384, 8192, cells, 576);
    round_trip(65536, 32768, 33792, 144);
    round_trip(8192, 8192, 5000, 576);   // no block behind the card
    if (failures == 0) std::printf("hy_v4_flash cells: ok\n");
    return failures == 0 ? 0 : 1;
}
