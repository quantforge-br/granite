// include/granite/core/stage_clock.hpp - --profile: a model's windows timed stage by stage on each card. Between stages
// the window's own stream queues a one-thread kernel that writes %globaltimer, so a captured graph replays the stamps
// with the window; after the window the host reads them back and adds them up (stage_totals.hpp). A card's stamps are
// read against its own clock only.
#pragma once

#include "granite/core/stage_totals.hpp"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace granite::core {

class StageClock {
public:
    StageClock() = default;
    ~StageClock();
    StageClock(const StageClock&) = delete;
    StageClock& operator=(const StageClock&) = delete;

    /// Room for `max_stamps` stamps a window on each card of `devices`; `names` and `waits` as StageTotals takes them.
    bool init(const std::vector<int>& devices, const std::vector<std::string>& names, const std::vector<bool>& waits,
              int max_stamps, std::string& err);
    bool on() const { return !cards_.empty(); }

    /// The window of shape `key` is queued from here on: the stamps that follow lay it out (a replay of its graph
    /// stamps the same slots).
    void record(int key);
    /// Card c's `stream` stamps the end of stage `stage` (-1 opens the window); card c's device is current.
    void stamp(int c, int stage, void* stream);
    /// The window of shape `key` has run on every card: its stamps are added up, and every `every` windows reported.
    void collect(int key, int rows, const char* who, int every);
    /// Each card's line since the last report, then a fresh count.
    void report(const char* who);

private:
    struct Card {
        int device = 0;
        unsigned long long* dev = nullptr;
        std::vector<uint64_t> host;
        std::unique_ptr<StageTotals> totals;
    };
    void release();
    std::vector<Card> cards_;
    std::map<int, std::vector<std::vector<int>>> layouts_;   // a shape's stage by stamp, per card
    int recording_ = -1;
    int max_ = 0;
};

}  // namespace granite::core
