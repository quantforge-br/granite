// include/granite/kernels/peer_exchange.hpp - the words of a tensor-parallel exchange between two cards.
//
// Each card counts the shares it sends (the kernel that writes its share into the other card's receive buffer adds one
// to `sent`) and tells the other card its count in that card's box. A card's wait passes once its own box holds its own
// count, so the other card's share of the same exchange is in. A wait that passes its bound sets `abort` (mapped host
// memory, read by the host after each call) and falls through, as does every wait that has waited a moment once the word
// is set: the call ends with garbage rows and the host fails it. The device side is peer_exchange.cuh.
//
// A share can instead go as LL words (peer_exchange.cuh): each float with the exchange's flag beside it, the count of
// exchanges before it plus one. The receiving kernel polls the words for the flag, then counts the exchange in `sent`;
// the next send reads its flag there. A card's two LL receive buffers alternate by the flag's parity, so a buffer is
// written again two exchanges later, after the other card's own send in between, which its stream queues after the
// reads of that buffer.
#pragma once

#include <cstdint>

namespace granite::kernels {

struct Exchange {
    const uint32_t* sent = nullptr;   ///< the card's count of shares sent
    const uint32_t* box = nullptr;    ///< the other card's count, written by it
    uint32_t* peer_box = nullptr;     ///< the other card's box (a peer address)
    uint32_t* abort = nullptr;
};

}  // namespace granite::kernels
