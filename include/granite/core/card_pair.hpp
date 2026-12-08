// include/granite/core/card_pair.hpp - the two cards of tensor parallelism: whether a pair can run one model's layers
// together, and the words their exchanges count on (granite/kernels/peer_exchange.hpp).
#pragma once

#include "granite/kernels/peer_exchange.hpp"

#include <cstdint>
#include <string>

namespace granite::core {

/// Enables peer access from `a` to `b` and from `b` to `a` (the program's own enable may have been refused or skipped)
/// and checks that both cards reach the same bits: the same SM count and shared memory, which kernels split their work
/// by. Empty when the pair can run tensor parallel, else why not. Leaves `a` the current device.
std::string pair_cards(int a, int b);

/// The link between a pair's cards as copies over it measure it, each way: [0] from `a` to `b`, [1] back.
struct PairLink {
    double gbps[2] = {};   ///< a 64 MiB copy, GB/s (the median of five)
    double us[2] = {};     ///< an 8 KiB copy, microseconds (the median of 50)
};

/// Times copies between `a` and `b` once pair_cards has paired them. Leaves `a` the current device.
bool measure_pair_link(int a, int b, PairLink& link, std::string& err);

/// The words of a card pair's exchanges: each card's count of shares sent, its box (the other card's count, written by
/// it) and the count of a send's blocks that have arrived (pair_sum), in the card's own memory, zero at the start; and
/// the abort word both cards read, in mapped host memory.
class PairWords {
public:
    PairWords() = default;
    PairWords(const PairWords&) = delete;
    PairWords& operator=(const PairWords&) = delete;
    ~PairWords();
    /// Allocates the words on `devices[0]` and `devices[1]`; leaves `devices[0]` the current device.
    bool init(const int devices[2], std::string& err);
    /// Card `card`'s side of the exchanges.
    kernels::Exchange of(int card) const;
    /// Card `card`'s count of shares sent, for the kernel that sends one.
    uint32_t* sent(int card) const { return words_[card]; }
    /// Card `card`'s count of a send's blocks that have arrived.
    uint32_t* arrivals(int card) const { return words_[card] + 2; }
    /// Whether a wait passed its bound: every later exchange fails too.
    bool aborted() const { return abort_ != nullptr && *(volatile const uint32_t*) abort_ != 0; }

private:
    uint32_t* words_[2] = {};   // [sent, box, arrivals]
    int dev_[2] = {};
    uint32_t* abort_ = nullptr;
};

}  // namespace granite::core
