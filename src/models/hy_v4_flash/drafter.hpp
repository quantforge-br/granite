// src/models/hy_v4_flash/drafter.hpp - the drafter of a Hy4.1-flash pack at work: five layers that read what the model's own sparse
// layers have in their caches, at the rows that the last row before the block chose, and one token of a block after the other.
#pragma once

#include "granite/core/stage_clock.hpp"
#include "models/hy_v4_flash/model.hpp"

#include <vector>

namespace granite::models::hy_v4_flash {

/// What the drafter uses of a card's window: the work memory and the words, idle between two windows, and the model's caches.
struct DraftSide {
    HyModel::Card* c = nullptr;
    Opened opened;
    SparseWork sparse;
    Act8 q, heads;
    uint16_t *b = nullptr, *own = nullptr;
    uint32_t *embd_words = nullptr, *attn_words = nullptr, *ffn_words = nullptr;
    const std::vector<SparseCache>* caches = nullptr;
};

class Drafter {
public:
    Drafter(HyModel& m, const DraftSide (&sides)[kCards], uint32_t* abort);
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;

    /// Where a window leaves what a block starts from: the rows that go into the head, BF16 [kRows][kEmbd], and the lists of the model's
    /// layer `layer`, with the rest of its work memory as `k` has it.
    uint16_t* states(int card) const { return lanes_[card].states; }
    SparseWork work(int card, int layer, SparseWork k) const;
    /// The last window: `rows` rows from position `pos` on. None: there is nothing to draft from.
    void window(int64_t pos, int rows) { from_ = pos, rows_ = rows; }

    /// Tells the cards where a block after `anchor`, the token at `pos`, stands, `shift` ahead in rotary position. The rows to launch, 0 when the last window does not hold
    /// the row before it.
    int begin(int32_t anchor, int64_t pos, int32_t shift, int n);
    void launch(int n);
    /// After the launches, then their drafts: how many.
    void launched(int n);
    int end(int32_t* ids, float* conf, int most);
    void report() { if (clock_.on()) clock_.report("granite hy_v4_flash drafts"); }
    bool timed() const { return clock_.on(); }

private:
    struct Lane {
        DraftSide s;
        cudaStream_t st = nullptr;
        cudaEvent_t done = nullptr;
        uint16_t* states = nullptr;
        int32_t* picked[kDraftLayers] = {};
        DraftPlace* at = nullptr;
        Act8 state;
        DraftWork k;
    };
    template <class Fn>
    void each(Fn&& f) {
        for (int i : {1, 0}) {
            check(cudaSetDevice(lanes_[i].s.c->id));
            f(lanes_[i]);
        }
    }
    void mark(Lane& l, int stage) {
        if (clock_.on()) clock_.stamp(l.s.c->index, stage, l.st);
    }

    HyModel& m_;
    Lane lanes_[kCards];
    uint32_t* abort_;
    core::StageClock clock_;
    int64_t from_ = 0;
    int rows_ = 0, made_ = 0;
};

}  // namespace granite::models::hy_v4_flash
