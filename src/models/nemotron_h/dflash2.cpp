// src/models/nemotron_h/dflash2.cpp - see dflash2.hpp.
#include "models/nemotron_h/dflash2.hpp"

#include "granite/kernels/dense_ops.hpp"

#include <algorithm>
#include <cstring>

namespace granite::models::nemotron_h {
namespace bk = granite::kernels;
namespace {

constexpr int kHalf = kVocab / kCards;

// A ring's cells: the window, and before it what a window of the model or a block may write past the position it goes on from.
int ring_cells(int window) { return (window + kRows + 63) / 64 * 64; }

Act8 act8(NemotronModel::Card& c, size_t rows, size_t width) {
    Act8 a;
    a.q = c.take<uint8_t>(rows * width);
    a.s = c.take<float>(rows * (width / kUnit));
    return a;
}

}  // namespace

Drafter::Drafter(NemotronModel& m, const std::array<Lend, kCards>& lent) : m_(m), d_(m.draft), rope_(m.draft.theta) {
    const size_t taps = d_.targets.size(), ff = (size_t) d_.ff;
    size_t cells = 0;
    for (const int w : d_.windows) cells += (size_t) ring_cells(w), reach_ = std::max<int64_t>(reach_, w);
    ring_bytes_ = cells * 2 * kHeadDim * sizeof(uint16_t);
    each([&](Side& s) {
        s.c = &m.cards[&s - sides_.data()];
        NemotronModel::Card& c = *s.c;
        s.w = &m.drafter[c.index];
        s.lent = lent[(size_t) c.index];
        s.memory = c.alloc(ring_bytes_);
        check(cudaMemsetAsync(s.memory, 0, ring_bytes_, c.stream));   // a cell nothing wrote is read, and weighs nothing
        uint16_t* at = static_cast<uint16_t*>(s.memory);
        s.rings.layers = d_.layers;
        for (int l = 0; l < d_.layers; ++l) {
            const int n = s.rings.cells[l] = ring_cells(d_.windows[(size_t) l]);
            s.rings.ring[l] = {at, at + (size_t) n * kHeadDim};
            at += (size_t) n * 2 * kHeadDim;
        }
        s.meta = c.take<Meta>(1);
        for (Act8& t : s.taps) t = act8(c, kChunk * taps, kEmbd);
        s.h = c.take<float>(kBlock * kEmbd);
        s.x = c.take<float>(kBlock * kEmbd);
        s.b = c.take<uint16_t>(kBlock * kEmbd);
        s.own = c.take<uint16_t>(kBlock * kEmbd);
        s.e = c.take<float>(kBlock * kConvRows);
        s.y = c.take<float>(kBlock * std::max<size_t>(kAttnRows, ff));
        s.q = c.take<float>(kBlock * kQShare);
        s.in = act8(c, kBlock, kEmbd);
        s.mid = act8(c, kBlock, std::max<size_t>(kQShare, ff / kCards));
        for (uint32_t*& w : s.words) {
            w = c.take<uint32_t>(kBlock * kEmbd / 2);
            check(cudaMemsetAsync(w, 0, kBlock * kEmbd * 2, c.stream));
        }
        s.logits = c.take<float>((size_t) kBlock * kHalf);
        s.lists = c.take<int32_t>((size_t) kBlock * kCards * bk::sampler_part_lists(kHalf) * kDraftTop * 2);
        check(cudaStreamSynchronize(c.stream));   // the other card writes the words on its own stream
    });
    NemotronModel::Card& c = m.cards[0];
    scores_ = c.take<float>(kBlock * kSelector);
    rows_ = c.take<float>(kBlock * kDraftStride);
    conf_ = c.take<float>(kBlock);
    ids_ = c.take<int32_t>(kBlock);
    q_ids_ = c.take<int32_t>(kBlock * kDraftTop);
    q_p_ = c.take<float>(kBlock * kDraftTop);
    void* pinned = nullptr;
    check(cudaHostAlloc(&pinned, kBlock * 8, cudaHostAllocDefault));
    ids_h_ = static_cast<int32_t*>(pinned);
    conf_h_ = reinterpret_cast<float*>(ids_h_ + kBlock);
    check(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
}

Drafter::~Drafter() {
    if (done_) cudaEventDestroy(done_);
    cudaFreeHost(ids_h_);
}

void Drafter::tap(int card, int wave, int k, int first, Read& r) const {
    const auto slot = std::find(d_.targets.begin(), d_.targets.end(), k - 1);
    if (slot == d_.targets.end()) return;
    const size_t i = (size_t) (slot - d_.targets.begin());
    const Act8& to = sides_[(size_t) card].taps[wave];
    r.tap.q = to.q + i * kEmbd;
    r.tap.s = to.s + i * (kEmbd / kUnit);
    r.tap_first = first;
    r.tap_ld = (int) d_.targets.size() * kEmbd;
}

void Drafter::commit(int card, int wave, int rows, const Place* at) {
    Side& s = sides_[(size_t) card];
    const cudaStream_t st = s.c->stream;
    draft_rows(s.w->fc, kEmbd, (int) d_.targets.size() * kEmbd, s.taps[wave], rows, s.lent.wide, kEmbd, st);
    Read r;
    r.norm = s.w->hidden_norm;
    r.eps = d_.eps;
    r.q = s.lent.in;
    residual(s.lent.wide, {}, r, rows, st);
    const int width = d_.layers * 2 * kHeadDim;
    draft_rows(s.w->context, width, kEmbd, s.lent.in, rows, s.lent.kv, width, st);
    draft_context(s.lent.kv, s.w->k_norm, d_.eps, rope_, at, rows, s.rings, st);
}

void Drafter::note(int64_t pos, int rows) {
    if (pos > held_.hi || pos < held_.lo) held_ = {pos, pos, pos};   // a gap, or a jump back: the record starts at this run
    held_.hi = pos + rows;
    held_.peak = std::max(held_.peak, held_.hi);
}
void Drafter::rewind(int64_t pos) {
    pending_ = 0;
    held_.hi = std::min(held_.hi, pos);
    bool kept = held_.lo < held_.hi;
    for (int l = 0; l < d_.layers; ++l) kept = kept && floor_of(l) < pos;
    if (!kept) forget(pos);   // a ring has lost the context before `pos`
}
void Drafter::record(uint8_t* to) const {
    static_assert(sizeof(Held) == kRecord);
    std::memcpy(to, &held_, kRecord);
}
void Drafter::restored(int64_t pos, const uint8_t* from) {
    pending_ = 0;
    std::memcpy(&held_, from, kRecord);
    if (held_.lo < 0 || held_.lo > held_.hi || held_.hi != pos || held_.peak < pos) forget(pos);
}

int Drafter::begin(int32_t anchor, int64_t pos, int n) {
    pending_ = 0;
    n = std::min(n, d_.block - 1);
    const int rows = d_.causal ? n + 1 : d_.block;
    // the context goes up to the position before the anchor's
    if (n < 1 || pos < 1 || pos > held_.hi || pos <= held_.lo || pos + rows > INT32_MAX || anchor < 0 || anchor >= kVocab) return 0;
    held_.peak = std::max(held_.peak, pos + rows);   // the block's own keys and values take the cells from its anchor on
    Meta meta;
    meta.at = {(int32_t) pos, (int32_t) pos};
    for (int l = 0; l < d_.layers; ++l) {
        meta.floor[l] = (int32_t) floor_of(l);
        if (meta.floor[l] >= pos) return 0;
    }
    std::fill_n(meta.tokens, kBlock, d_.mask);
    meta.tokens[0] = anchor;
    each([&](Side& s) { check(cudaMemcpyAsync(s.meta, &meta, sizeof meta, cudaMemcpyHostToDevice, s.c->stream)); });
    pending_ = n;
    made_ = rows - 1;
    return rows;
}

// The residual with half i - 1's output (i = 0: the embeddings), read for half i, or for the head and the selector after the last.
void Drafter::step(Side& s, int i, int rows) {
    const auto of = [&](int k) -> const DraftWeights::Half& {
        const DraftWeights::Layer& l = s.w->layers[(size_t) k / 2];
        return k % 2 ? l.ffn : l.attn;
    };
    const bool last = i == 2 * d_.layers;
    DraftStep t;
    if (i == 0) {
        t.tokens = s.meta->tokens;
        t.embd = s.c->embd;
    } else {
        t.own = s.own;
        t.link = {nullptr, s.words[(i - 1) % 2], s.lent.abort};
        t.e = s.e;
        t.base = of(i - 1).base + kConvTaps * kEmbd;
    }
    t.norm = last ? s.w->norm : of(i).norm;
    t.eps = d_.eps;
    t.b = s.b;
    if (last) t.q = s.in;
    else t.x = s.x;
    draft_step(s.h, t, rows, s.c->stream);
}

// Half i of the layers, up to the card's part of its output, which leaves for the other card.
void Drafter::half(Side& s, int i, int rows) {
    const cudaStream_t st = s.c->stream;
    const int l = i / 2;
    const DraftWeights::Layer& w = s.w->layers[(size_t) l];
    const DraftWeights::Half& h = i % 2 ? w.ffn : w.attn;
    draft_bf16(h.conv, kConvRows, s.b, rows, s.e, kConvRows, st);
    draft_conv(s.x, s.e, h.base, rows, s.in, st);
    const Link link{sides_[(size_t) (1 - s.c->index)].words[i % 2], nullptr, s.lent.abort};
    if (i % 2) {
        const int hidden = d_.ff / kCards;
        draft_rows(h.in, 2 * hidden, kEmbd, s.in, rows, s.y, 2 * hidden, st);
        draft_swiglu(s.y, hidden, rows, s.mid, st);
        draft_part(h.out, hidden, s.mid, rows, s.own, link, st);
        return;
    }
    draft_rows(h.in, kAttnRows, kEmbd, s.in, rows, s.y, kAttnRows, st);
    const Cells& ring = s.rings.ring[l];
    const int cells = s.rings.cells[l];
    draft_heads(s.y, w.q_norm, s.w->k_norm + l * kHeadDim, d_.eps, rope_, &s.meta->at, rows, ring, cells, s.q, st);
    draft_attention(s.q, ring, cells, &s.meta->at, s.meta->floor + l, d_.windows[(size_t) l], d_.causal, rows, s.lent.parts, s.mid, st);
    draft_part(h.out, kQShare, s.mid, rows, s.own, link, st);
}

// A step waits for the other card's part, so both cards' launches of a half come before either card's step after it, and a step's
// two launches follow one another.
void Drafter::block(int rows) {
    for (int i = 0; i < 2 * d_.layers; ++i) {
        each([&](Side& s) { step(s, i, rows); });
        each([&](Side& s) { half(s, i, rows); });
    }
    each([&](Side& s) { step(s, 2 * d_.layers, rows); });
    // the rows after the anchor's
    const int n = rows - 1, own = bk::sampler_part_lists(kHalf);
    bk::SamplerParams top;
    top.temperature = 1.0f;
    top.top_k = kDraftTop;
    each([&](Side& s) {
        const cudaStream_t st = s.c->stream;
        const Act8 from{s.in.q + kEmbd, s.in.s + kEmbd / kUnit, nullptr};
        q8_rows(s.c->head, kHalf, from, n, s.logits, kHalf, st);
        const int id0 = s.c->index * kHalf;
        // the first card's lists have room for both cards'
        bk::sample_part(s.logits, kHalf, n, kHalf, id0, kVocab, top, s.lists, s.c->index ? own : kCards * own, 0, st);
        if (s.c->index == 0) draft_bf16(s.w->selector, kSelector, s.b + kEmbd, n, scores_, kSelector, st);
    });
}

void Drafter::walk() {
    const int n = made_, own = bk::sampler_part_lists(kHalf);
    const size_t part = (size_t) own * kDraftTop * 8;
    Side &a = sides_[0], &b = sides_[1];
    check(cudaSetDevice(b.c->id));
    check(cudaMemcpy2DAsync(a.lists + own * kDraftTop * 2, kCards * part, b.lists, part, part, (size_t) n, cudaMemcpyDefault, b.c->stream));
    check(cudaEventRecord(b.c->ready, b.c->stream));
    check(cudaSetDevice(a.c->id));
    const cudaStream_t st = a.c->stream;
    check(cudaStreamWaitEvent(st, b.c->ready));
    draft_pick(a.lists, kCards * own, n, rows_, st);
    bk::CandidateDraw draw;
    drawn_ = temperature_ > 0.0f;
    if (drawn_) {   // each block draws at its own places of the draft stream
        draw.temperature = temperature_;
        draw.seed = seed_;
        draw.pos0 = (int64_t) draws_;
        draw.q_ids = q_ids_;
        draw.q_p = q_p_;
        draws_ += (uint64_t) n;
    }
    bk::candidate_path(rows_, kDraftStride, kDraftTop, scores_, a.w->pred, a.w->succ, kSelector, a.meta->tokens, n, ids_, conf_, draw, st);
    check(cudaMemcpyAsync(ids_h_, ids_, (size_t) n * 4, cudaMemcpyDeviceToHost, st));
    check(cudaMemcpyAsync(conf_h_, conf_, (size_t) n * 4, cudaMemcpyDeviceToHost, st));
    check(cudaEventRecord(done_, st));
}

int Drafter::end(int32_t* ids, float* conf, int max_n) {
    if (!pending_) return 0;
    check(cudaEventSynchronize(done_));
    // a row with no candidate, of logits that are no numbers, ends the path
    const int n = (int) (std::find(ids_h_, ids_h_ + std::min(pending_, max_n), -1) - ids_h_);
    std::copy_n(ids_h_, n, ids);
    std::copy_n(conf_h_, n, conf);
    pending_ = 0;
    return n;
}

}  // namespace granite::models::nemotron_h
