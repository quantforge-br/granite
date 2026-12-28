// src/models/hy_v4_flash/prompt.hpp - a prompt's rows through Hy4.1-flash on both cards.
//
// The rows go in waves of up to kChunk, two on the cards at a time. No kernel waits for the other card: what the halves of a sublayer
// give each other crosses in copies between them. The waves take turns, a sublayer each, the later one half a layer behind, so
// that a card computes one while the other's copies run. The later wave reads what the earlier one left in the layer's cache.
//
// The n-gram rows come from the drive a wave ahead of the cards. The last layer's rows end in its cache: nobody reads on from there.
#pragma once

#include "models/hy_v4_flash/model.hpp"
#include "models/hy_v4_flash/vision.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace granite::models::hy_v4_flash {

/// What a pass shares with the session's windows on a card.
struct PromptSide {
    HyModel::Card* card = nullptr;
    float* sums = nullptr;                     ///< streams(): its own memory
    uint32_t* arrived = nullptr;
    const std::vector<WindowTile*>* rings = nullptr;
    const std::vector<SparseCache>* caches = nullptr;
};
struct PromptRead {
    const int32_t* tokens = nullptr;
    int n = 0;
    int64_t pos = 0;
    int32_t before[kNgram - 1] = {};           ///< the tokens before the first, the last one first; -1: none
    const float* picture = nullptr;            ///< the rows are a picture's: [n][kEmbd] in place of the tokens' embeddings
    const Pictures* pictures = nullptr;        ///< the conversation's
    std::function<void(int)> progress;
    std::function<bool()> stop;
};

class PromptPass {
public:
    /// The fewest rows of text that are worth a pass: a window's kernels read fewer sooner. A picture's come here however few.
    static constexpr int kFewest = 2 * kRows;
    /// `positions`: of the sparse layers' caches. `dump`: null, or what takes the first card's streams of n rows at `pos` by name and layer.
    using Dump = std::function<void(const char* name, int layer, const float* h, int n, int64_t pos)>;
    PromptPass(HyModel& m, const PromptSide (&sides)[kCards], int64_t positions, uint32_t* abort, Dump dump);
    ~PromptPass();
    /// Reads the rows; returns how many: fewer when `stop` ended it.
    int run(const PromptRead& r);
    /// --profile: the stages' times so far.
    void report();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace granite::models::hy_v4_flash
