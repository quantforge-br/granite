// src/models/hy_v4_flash/drafter.cpp - the launches of a block of drafts on both cards (kernels.hpp, "the drafter").
//
// As in a window, both cards make a launch that waits for the other card before either makes the next one.
#include "models/hy_v4_flash/drafter.hpp"

#include "granite/core/diag.hpp"

#include <algorithm>
#include <cstring>

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kHalf = kEmbd / kCards, kTokens = kVocab / kCards, kHeads = kHeadsSparse / kCards, kHidden = kDraftFf / kCards;

enum Stage { sFuse, sStep, sOpen, sQueries, sRead, sValues, sOut, sIn, sHead, sCorrect, sPick, sStages };
const std::vector<std::string> kStageNames{"fuse", "rows", "attn-open", "queries", "read", "values", "out", "in", "head", "correct", "pick"};
constexpr int kStamps = 96, kEvery = 200;

Act8 without_sums(Act8 q) {
    q.sum = nullptr;
    return q;
}

}  // namespace

Drafter::Drafter(HyModel& m, const DraftSide (&sides)[kCards], uint32_t* abort) : m_(m), abort_(abort) {
    for (int i : {0, 1}) lanes_[i].s = sides[i], lanes_[i].st = sides[i].c->stream;
    each([&](Lane& l) {
        HyModel::Card& c = *l.s.c;
        l.done = c.event();
        l.states = c.take<uint16_t>((size_t) kRows * kEmbd);
        for (int32_t*& p : l.picked) p = c.take<int32_t>((size_t) kRows * (kPools + 1));
        l.at = c.take<DraftPlace>(1);
        l.state = {c.take<int8_t>((size_t) kDrafts * kEmbd), c.take<float>((size_t) kDrafts * (kEmbd / kUnit)), nullptr};
        DraftWork& k = l.k;
        k.x = c.take<float>((size_t) kDrafts * kEmbd);
        k.token = c.take<uint16_t>(kEmbd);
        k.fused = c.take<float>(kHalf);
        k.own = {c.take<int8_t>((size_t) kDrafts * kLatent), c.take<uint16_t>((size_t) kDrafts * kKeyGroups), c.take<uint16_t>((size_t) kDrafts * kRope), {}};
        k.lead = c.take<float>((size_t) kDrafts * 2 * kHalf);
        k.chance = c.take<float>(kDrafts);
        k.logits = c.take<float>((size_t) kDrafts * kTokens);
        k.parts = c.take<float>((size_t) kHalf / kTileRows * kDraftRank);
        k.delta = c.take<float>(kDraftRank);
        k.best = c.take<uint64_t>(2);
        k.count = c.take<uint32_t>(4);
        check(cudaMemset(k.best, 0, 16)), check(cudaMemset(k.count, 0, 16));
        check(cudaHostAlloc(&k.found, kDrafts * sizeof *k.found, cudaHostAllocMapped));
        check(cudaHostAlloc(&k.sure, kDrafts * sizeof *k.sure, cudaHostAllocMapped));
    });
    // a block's own exchanges go over the words of a window's embeddings
    static_assert(kRows * kEmbd / 2 >= kEmbd / 2 + kHalf + kDraftRank + 4);
    for (int i : {0, 1}) {
        uint32_t *to = lanes_[1 - i].s.embd_words, *mine = lanes_[i].s.embd_words;
        for (const auto& [link, words] : {std::pair{&DraftWork::token_link, kEmbd / 2}, {&DraftWork::fused_link, kHalf}, {&DraftWork::delta_link, kDraftRank}, {&DraftWork::best_link, 4}}) {
            lanes_[i].k.*link = {to, mine};
            to += words, mine += words;
        }
    }
    if (core::diagnostics().profile) {
        std::string err;
        if (!clock_.init({lanes_[0].s.c->id, lanes_[1].s.c->id}, kStageNames, std::vector<bool>(sStages, false), kStamps, err)) throw std::runtime_error(err);
    }
}
Drafter::~Drafter() {
    for (Lane& l : lanes_) {
        if (l.st) cudaStreamSynchronize(l.st);
        for (void* p : {(void*) l.k.found, (void*) l.k.sure})
            if (p) cudaFreeHost(p);
    }
}

SparseWork Drafter::work(int card, int layer, SparseWork k) const {
    for (int i = 0; i < kDraftLayers; ++i)
        if (m_.geo.draft.reads[(size_t) i] == layer) k.picked = lanes_[card].picked[i];
    return k;
}

int Drafter::begin(int32_t anchor, int64_t pos, int32_t shift, int n) {
    made_ = 0;
    if (anchor < 0 || anchor >= kVocab || pos <= from_ || pos > from_ + rows_) return 0;
    const DraftPlace place{{(int32_t) pos, 0, shift, {}}, anchor, (int32_t) (pos - 1 - from_)};
    each([&](Lane& l) { check(cudaMemcpyAsync(l.at, &place, sizeof place, cudaMemcpyHostToDevice, l.st)); });
    n = std::clamp(n, 1, kDrafts);
    if (clock_.on()) {
        clock_.record(n);
        each([&](Lane& l) { mark(l, -1); });
    }
    return n;
}

void Drafter::launch(int n) {
    const auto weights = [](Lane& l) -> const DraftWeights& { return l.s.c->draft; };
    const auto link = [&](Lane& l, uint32_t* DraftSide::*of) { return Link{lanes_[1 - l.s.c->index].s.*of, l.s.*of}; };
    const auto step = [&](Lane& l, const DraftAdd& a, const DraftRead& r) {
        draft_step(weights(l), l.s.c->index, a, r, n, l.k, abort_, l.st);
        mark(l, sStep);
    };
    each([&](Lane& l) {
        draft_fuse(weights(l), l.s.c->index, l.s.c->embd, l.at, l.states, l.k, abort_, l.st);
        mark(l, sFuse);
    });
    each([&](Lane& l) { step(l, {}, {l.s.c->draft_layers[0].attn_norm, l.s.b, without_sums(l.s.q)}); });
    for (int i = 0; i < kDraftLayers; ++i) {
        each([&](Lane& l) {
            const DraftLayer& w = l.s.c->draft_layers[(size_t) i];
            const SparseCache& c = (*l.s.caches)[(size_t) l.s.c->layers[(size_t) m_.geo.draft.reads[(size_t) i]].cache];
            const Act8 heads = without_sums(l.s.heads);
            Opened o = l.s.opened;
            o.key = nullptr;
            attention_open(w.latent, nullptr, w.head.gate, kHeads, l.s.b, without_sums(l.s.q), n, o, l.st);
            mark(l, sOpen);
            draft_queries(w.latent, w.head, kHeads, o, l.picked[i], l.at, n, l.k.own, l.s.sparse, l.st);
            mark(l, sQueries);
            draft_heads(kHeads, l.at, n, c, l.s.sparse, l.st);
            mark(l, sRead);
            draft_values(w.head, kHeads, o.gate, n, l.k.own, l.s.sparse, heads, l.st);
            mark(l, sValues);
            attention_out(w.head.out, kHeads, heads, n, l.s.own, link(l, &DraftSide::attn_words), l.st);
            mark(l, sOut);
        });
        each([&](Lane& l) {
            const DraftLayer& w = l.s.c->draft_layers[(size_t) i];
            const Act8 hidden = without_sums(l.s.heads);
            step(l, {l.s.own, {nullptr, l.s.attn_words}, w.attn_post_norm}, {w.ffn_norm, nullptr, without_sums(l.s.q)});
            draft_in(w.in, l.s.q, n, hidden, l.st);
            mark(l, sIn);
            attention_out(w.out, kHidden / kHeadDim, hidden, n, l.s.own, link(l, &DraftSide::ffn_words), l.st);
            mark(l, sOut);
        });
        const bool last = i + 1 == kDraftLayers;
        each([&](Lane& l) {
            const float* const norm = last ? weights(l).output_norm : l.s.c->draft_layers[(size_t) i + 1].attn_norm;
            step(l, {l.s.own, {nullptr, l.s.ffn_words}, nullptr}, {norm, last ? nullptr : l.s.b, without_sums(l.s.q), last, l.state});
        });
    }
    each([&](Lane& l) {
        head_rows(l.s.c->output, without_sums(l.s.q), n, l.k.logits, kTokens, l.st);
        mark(l, sHead);
        draft_lead(weights(l).correct_state, l.state, n, l.k.lead, l.st);
        mark(l, sIn);
    });
    for (int j = 0; j < n; ++j) {
        each([&](Lane& l) {
            draft_correct(weights(l), l.s.c->index, l.s.c->embd, j, l.k, abort_, l.st);
            mark(l, sCorrect);
        });
        each([&](Lane& l) {
            draft_pick(weights(l), l.s.c->index, l.s.c->embd, j, j + 1 < n, l.k, abort_, l.st);
            mark(l, sPick);
        });
    }
}

void Drafter::launched(int n) {
    each([&](Lane& l) { check(cudaEventRecord(l.done, l.st)); });
    made_ = n;
}

int Drafter::end(int32_t* ids, float* conf, int most) {
    if (!made_) return 0;
    for (Lane& l : lanes_) check(cudaEventSynchronize(l.done));
    if (clock_.on()) {
        each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
        clock_.collect(made_, made_, "granite hy_v4_flash drafts", kEvery);
    }
    const int n = std::min(made_, most);
    for (int j = 0; j < n; ++j) {
        ids[j] = draft_token(std::max(lanes_[0].k.found[j], lanes_[1].k.found[j]));   // as the cards choose it for the next row
        conf[j] = lanes_[0].k.sure[j];
    }
    made_ = 0;
    return n;
}

}  // namespace granite::models::hy_v4_flash
