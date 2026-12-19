// include/granite/kernels/pair_sum.hpp - the sum of two cards' shares of the same rows (tensor parallelism), in one
// launch on each card, or its send alone with the add left to the kernel that reads the sum.
//
// pair_sum: each block copies its part of the card's share into the other card's receive buffer; the last block to
// arrive counts the share sent and tells the other card (peer_exchange.hpp); every block then waits for the other card's
// share of the same exchange and adds it. Both cards end with the same bits: each adds the two shares once, and
// a + b = b + a. A card alternates two receive buffers by the exchange's parity: it writes one while the other card may
// still read the other.
//
// pair_sum_half: the same exchange with each share rounded to FP16 before the sum, so half the bytes cross the link.
// Each card adds its own rounded share to the other's, the same two values on both.
//
// pair_sum_half_local: pair_sum_half's sum of two shares that one card holds, the same bits.
//
// pair_send: the card's share out to the other card as LL words (peer_exchange.hpp) and nothing else. The receiver
// clears the consumed slots and counts the exchange. Both buffers must start at zero.
#pragma once

#include "granite/kernels/peer_exchange.hpp"

#include <cstdint>

#include <vector_types.h>

namespace granite::kernels {

struct PairSum {
    float* y = nullptr;              ///< the card's share in, the sum out [n]
    const float* recv = nullptr;     ///< the card's receive buffer of this exchange's parity [n]
    float* peer_recv = nullptr;      ///< the other card's of the same parity (a peer address) [n]
    int64_t n = 0;                   ///< a multiple of 4
    Exchange x;                      ///< the card's words
    uint32_t* sent = nullptr;        ///< x.sent, written by the last block
    uint32_t* arrivals = nullptr;    ///< the count of this send's blocks that have arrived, 0 between sends (pair_sum)
    uint2* peer_ll[2] = {};          ///< pair_send: the other card's LL receive buffers [n], by the next count's parity
};

/// The sum on the card that owns `stream`; the other card runs the same exchange with its own words and buffers.
void pair_sum(const PairSum& a, void* stream);
/// pair_sum of the shares rounded to FP16 (the nearest; the finite range's ends for what lies past them): y the card's
/// share in fp32 and the sum out, recv and peer_recv [n] FP16 values.
void pair_sum_half(const PairSum& a, void* stream);
/// y[i] = FP16(y[i]) + FP16(other[i]) for i < n (a multiple of 4), rounded as pair_sum_half rounds a share: what
/// pair_sum_half leaves on both cards, of two shares on one.
void pair_sum_half_local(float* y, const float* other, int64_t n, void* stream);
/// The card's share out to the other card as LL words; `y` keeps the share (reads y, n, sent and peer_ll).
void pair_send(const PairSum& a, void* stream);

}  // namespace granite::kernels
