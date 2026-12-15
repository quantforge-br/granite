// include/granite/kernels/peer_exchange.hpp - the words of a tensor-parallel exchange between two cards.
//
// Each card counts the shares it sends (the kernel that writes its share into the other card's receive buffer adds one
// to `sent`) and tells the other card its count in that card's box. A card's wait passes once its own box holds its own
// count, so the other card's share of the same exchange is in. A wait that passes its bound sets `abort` (mapped host
// memory, read by the host after each call) and falls through, as does every wait that has waited a moment once the word
// is set: the call ends with garbage rows and the host fails it. The device side is peer_exchange.cuh.
//
// The low-latency (LL) path sends each value as one nonzero word to one of two zeroed slots. In a tile the
// primary slots come first and the companion slots follow, including in the shorter last tile. The reader polls
// until one of each pair is nonzero, clears both slots after all reads, then counts the exchange. Each card
// alternates two buffers by the parity of the next count. A sender can reuse a buffer only after receiving
// the intervening transfer, which the other stream issues after clearing that buffer.
#pragma once

#include <cstdint>

namespace granite::kernels {

constexpr uint32_t kLlEscape = 0x7f800002u;
constexpr int kLlTile = 128;

struct Exchange {
    const uint32_t* sent = nullptr;   ///< the card's count of shares sent
    const uint32_t* box = nullptr;    ///< the other card's count, written by it
    uint32_t* peer_box = nullptr;     ///< the other card's box (a peer address)
    uint32_t* abort = nullptr;
};

}  // namespace granite::kernels
