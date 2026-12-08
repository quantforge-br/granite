// include/granite/kernels/pair_sum.hpp - the sum of two cards' shares of the same rows (tensor parallelism), in one
// launch on each card, or its send alone with the add left to the kernel that reads the sum.
//
// pair_sum: each block copies its part of the card's share into the other card's receive buffer; the last block to
// arrive counts the share sent and tells the other card (peer_exchange.hpp); every block then waits for the other card's
// share of the same exchange and adds it. Both cards end with the same bits: each adds the two shares once, and
// a + b = b + a. A card alternates two receive buffers by the exchange's parity: it writes one while the other card may
// still read the other.
//
// pair_send: the copy and the count only. The next kernel on the stream tells the other card the count and waits for its
// share (exchange_receive, peer_exchange.cuh), then adds the receive buffer to the card's own share as it reads it.
// Every send needs that receive: a card writes a receive buffer again two exchanges later, once the other card's
// receive in between has told it the count, which that card queues after the reads of the buffer's last share.
#pragma once

#include "granite/kernels/peer_exchange.hpp"

#include <cstdint>

namespace granite::kernels {

struct PairSum {
    float* y = nullptr;              ///< the card's share in, the sum out [n]
    const float* recv = nullptr;     ///< the card's receive buffer of this exchange's parity [n]
    float* peer_recv = nullptr;      ///< the other card's of the same parity (a peer address) [n]
    int64_t n = 0;                   ///< a multiple of 4
    Exchange x;                      ///< the card's words
    uint32_t* sent = nullptr;        ///< x.sent, written by the last block
    uint32_t* arrivals = nullptr;    ///< the count of this send's blocks that have arrived, 0 between sends (pair_sum)
};

/// The sum on the card that owns `stream`; the other card runs the same exchange with its own words and buffers.
void pair_sum(const PairSum& a, void* stream);
/// The card's share out to the other card and counted; `y` keeps the share (recv and arrivals unused).
void pair_send(const PairSum& a, void* stream);

}  // namespace granite::kernels
