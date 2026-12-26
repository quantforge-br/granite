// src/models/nemotron_h/dflash2.hpp - what a conversation holds of a DFlash 2 drafter of Nemotron Cascade 3 (--drafter): its
// layers read a block of the anchor (the model's pick, not run yet) and mask rows, over a context of keys and values made from
// the model's residual after some of its blocks; then the model's own head, and a selector that walks one path through each
// row's likeliest tokens. A draft changes only the speed: the model verifies every row.
//
//   context   a position's features: c = rms(fc [h_1 | h_2 | ...]) * hidden_norm; in layer l, key = rope(rms_head(K c) * k_norm),
//             value = V c, into the layer's ring
//   block     each half of a layer: y = rms(x) * norm; e = conv y; u = the input convolution of y; the attention's or the MLP's
//             products of u; x += the output convolution of what they make (kernels.hpp). Row t of an attention reads the last
//             `window` positions up to its own, then the rest of the block unless the drafter is causal
//   drafts    the rows after the anchor's: logits by the model's head; score = logit + pred[previous] . (selector h) * succ[candidate]
//
// Both cards run it in tensor parallel as they run the model: a card has a key and value head with its 16 query heads, half of an
// MLP's hidden rows, half of the vocabulary. The first card has the selector and walks the path.
#pragma once

#include "models/nemotron_h/model.hpp"

#include "granite/core/checkpoint_regions.hpp"
#include "granite/kernels/sampler.hpp"

#include <array>

namespace granite::models::nemotron_h {

class Drafter {
public:
    /// A card's memory that a forward leaves free after it: kChunk rows of kEmbd floats, of int8 and of keys and values, and the
    /// attention's scratch. `abort`: Link's.
    struct Lend {
        float* wide = nullptr;
        Act8 in;
        float *kv = nullptr, *parts = nullptr;
        uint32_t* abort = nullptr;
    };
    Drafter(NemotronModel& m, const std::array<Lend, kCards>& lent);
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;

    /// The positions before a block that its layers read at most.
    int64_t reach() const { return reach_; }
    /// The residual before this block of the model is the last one it reads.
    int last_tap() const { return d_.targets.back() + 1; }
    /// Has `r`, the read of residual `k` in wave `wave` of a forward, leave the drafter's rows, from row `first` on.
    void tap(int card, int wave, int k, int first, Read& r) const;
    /// Launches a card's keys and values of a wave's `rows` tapped rows, the first at at->pos.
    void commit(int card, int wave, int rows, const Place* at);
    /// The rings hold the rows pos .. pos + rows - 1 now.
    void note(int64_t pos, int rows);
    /// The conversation goes on at `pos`; `forget`: with none of what the rings hold.
    void rewind(int64_t pos);
    void forget(int64_t pos) { held_ = {pos, pos, pos}, pending_ = 0; }

    /// Sends the cards a block of `n` drafts after `anchor` at `pos`: the rows it has, 0 when the rings do not hold the context
    /// for one. Then block(), its launches on both cards, the same for the same number of rows; then walk().
    int begin(int32_t anchor, int64_t pos, int n);
    void block(int rows);
    void walk();
    /// Waits for the block's drafts and their chances, `max_n` at most.
    int end(int32_t* ids, float* conf, int max_n);

    /// The next drafts are draws at this temperature, or at 0 the best candidates.
    void set_draw(float temperature, uint64_t seed) { temperature_ = temperature, seed_ = seed; }
    bool drawn() const { return drawn_; }
    /// The last block's drafts, and what they were drawn from (sampler.hpp, SamplerParams::drafts): on the first card.
    const int32_t* ids() const { return ids_; }
    const int32_t* proposal_ids() const { return q_ids_; }
    const float* proposal() const { return q_p_; }

    /// The rings, for a checkpoint: a card's memory, and the record of what they hold.
    core::DeviceRegion rings(int card) const { return {sides_[(size_t) card].memory, ring_bytes_}; }
    static constexpr size_t kRecord = 3 * sizeof(int64_t);
    void record(uint8_t* to) const;
    void restored(int64_t pos, const uint8_t* from);

private:
    struct Meta {
        Place at;
        int32_t floor[DraftRings::kMost];   ///< the first position each ring holds
        int32_t tokens[kBlock];
    };
    // A card's part of a block, and its rings
    struct Side {
        NemotronModel::Card* c = nullptr;
        const DraftWeights* w = nullptr;
        Lend lent;
        void* memory = nullptr;
        DraftRings rings;
        Meta* meta = nullptr;
        Act8 taps[2];                        // [kChunk][targets][kEmbd]
        float *h, *x, *e, *y, *q;
        uint16_t *b, *own;
        Act8 in, mid;
        uint32_t* words[2];
        float* logits;
        int32_t* lists;
    };
    template <class Fn>
    void each(Fn&& f) {
        for (int i : {1, 0}) {
            check(cudaSetDevice(m_.cards[i].id));
            f(sides_[(size_t) i]);
        }
    }
    void step(Side& s, int i, int rows);
    void half(Side& s, int i, int rows);
    int64_t floor_of(int l) const { return std::max<int64_t>({held_.lo, held_.peak - sides_[0].rings.cells[l], 0}); }

    NemotronModel& m_;
    const DraftGeometry& d_;
    const DraftRope rope_;
    std::array<Side, kCards> sides_;
    size_t ring_bytes_ = 0;
    int64_t reach_ = 0;
    // the rings hold the positions lo .. hi - 1; cells up to `peak` were written, over those a ring's length before them
    struct Held {
        int64_t lo = 0, hi = 0, peak = 0;
    } held_;
    int pending_ = 0, made_ = 0;             // the drafts asked for, and those the block makes
    float temperature_ = 0.0f;
    uint64_t seed_ = 0, draws_ = 0;
    bool drawn_ = false;
    // the first card's
    float *scores_ = nullptr, *rows_ = nullptr, *conf_ = nullptr, *q_p_ = nullptr;
    int32_t *ids_ = nullptr, *q_ids_ = nullptr;
    int32_t* ids_h_ = nullptr;               // in host memory: the drafts, then their chances
    float* conf_h_ = nullptr;
    cudaEvent_t done_ = nullptr;
};

}  // namespace granite::models::nemotron_h
