// src/models/muse_glimmer/session.cpp - a Muse Glimmer conversation on two cards in tensor parallel.
//
// Each card runs every layer on the same rows: the residual and the norms whole, and its share of each projection
// (model.hpp LayerWeights): its query heads over its own key and value head, its half of the MLP's hidden rows, its half
// of the vocabulary. A projection back to the residual is each card's part of the rows; pair_sum_half adds the two, each
// rounded to FP16, on both cards before the norm that reads the sum, so both hold the same bits of the residual. The input of such a projection
// is rounded to int8 by the largest magnitude of the whole row, of which a card holds half: the cards exchange their
// halves' first.
//
// A card keeps its own head of the attention's state. A window layer's keys and values are a ring of the last positions,
// which a checkpoint carries (running_state); a global layer's are 4-bit cells by position (save_cells). The rings hold
// more positions than a window reads, so the rows of the last windows can be dropped and read again.
//
// A start that drafts keeps the pack's drafter on the first card (dflash2.hpp): a forward leaves it the residual's rows
// after the layers it reads, a decode window all of its rows and a prompt the last ones a drafter's window reaches.
#include "models/muse_glimmer/dflash2.hpp"
#include "models/muse_glimmer/model.hpp"

#include "granite/core/card_pair.hpp"
#include "granite/core/checkpoint_regions.hpp"
#include "granite/core/conversation_cache.hpp"
#include "granite/core/diag.hpp"
#include "granite/core/stage_clock.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/pair_sum.hpp"
#include "granite/kernels/sampler.hpp"

#include <algorithm>
#include <cmath>

namespace granite::models::muse_glimmer {
namespace bk = granite::kernels;
namespace {
using model::Result;
using model::Status;
using Card = MuseModel::Card;

// --profile: the stages a forward's stamps close on each card. A wait stage holds the time a card's stream stands still
// for the other card.
enum Stage { kEmbed, kAttnIn, kAttend, kAttnOut, kFfnIn, kFfnOut, kNorm, kExchange, kHead, kContext, kStages };
const std::vector<std::string> kStageNames{"embed", "attn-in", "attend", "attn-out", "ffn-in", "ffn-out", "norm", "exchange", "head",
                                           "draft-context"};
const std::vector<bool> kStageWaits{false, false, false, false, false, false, false, true, false, false};
constexpr int kStamps = 2048, kDecodeEvery = 200, kChunkEvery = 16;
constexpr int kCellFormat = 560;   // a parked conversation's cells: a card's kKvCell bytes a global layer, by position

// A card's side of the conversation: its buffers and its head of the attention's state.
struct Lane {
    Card* c = nullptr;
    cudaStream_t st = nullptr;
    float *h = nullptr, *upd = nullptr, *proj = nullptr, *q = nullptr, *att = nullptr, *og = nullptr, *gu = nullptr;
    float *hh = nullptr, *amax = nullptr, *logits = nullptr, *inv_freq = nullptr, *part = nullptr;
    Act act_e, act_o, act_d;   // the inputs of the projections that read the residual, the heads and the hidden rows
    float* recv[2] = {};       // the other card's parts, by the exchange's parity
    int32_t* tokens = nullptr;
    uint16_t* ring = nullptr;  // [window layers][key, value][cap][128]
    uint8_t* cells = nullptr;  // [positions][global layers][kKvCell]
    unsigned exchanges = 0;
};

class Session final : public model::ModelSession {
    MuseModel& m;
    const Geometry& g;
    Lane lanes[2];
    Lane& a;   // the first card's: the logits and the draws
    cudaStream_t st;
    core::PairWords words;
    const int E, nh, qd, hf, V;
    const int64_t cap, slack;
    size_t ring_bytes, cell_stride;
    float *logits = nullptr, *bias = nullptr, *mask = nullptr, *lp = nullptr;
    int* picks = nullptr;
    int* history = nullptr;
    size_t history_cap = 0;
    int hist_len = 0, heads = 0;
    int skipped = 0;   // the last window's rows before those the draws read
    int64_t at = 0;
    int64_t hw = 0;    // the rings have been written up to here: a position they hold the window of is not below hw - slack
    bk::SamplerParams sampling;
    bool biased = false;
    std::unique_ptr<Drafter> draft;   // a start that drafts
    int64_t tap_from = 0;             // the drafter reads a forward's rows from this position on
    std::vector<uint8_t> seen[2];   // --diag-tp-check: a card's bytes read back
    core::StageClock clocks[2];     // decode windows, prompt chunks
    core::StageClock* clock = nullptr;

    // Each card in turn, its device current; the first card's is current after.
    template <class Fn>
    void each(Fn&& f) {
        for (int i : {1, 0}) {
            check(cudaSetDevice(lanes[i].c->id));
            f(lanes[i]);
        }
    }
    void mark(Lane& l, int stage) {
        if (clock) clock->stamp(l.c->index, stage, l.st);
    }
    WindowCache ring(const Lane& l, int state) const {
        uint16_t* k = l.ring + (size_t) state * 2 * (size_t) cap * kHeadDim;
        return {k, k + (size_t) cap * kHeadDim, cap};
    }
    CellCache cells(const Lane& l, int state) const { return {l.cells + (size_t) state * kKvCell, (int64_t) cell_stride}; }
    // y's `count` floats summed with the other card's part of them, on both cards. `half`: each part rounded to FP16
    // before the sum, so half the bytes cross the link (a projection's rows; a row's largest magnitude crosses whole).
    void exchange(Lane& l, float* y, int64_t count, bool half) {
        const int i = l.c->index, parity = l.exchanges++ & 1;
        bk::PairSum x;
        x.y = y;
        x.recv = l.recv[parity];
        x.peer_recv = lanes[1 - i].recv[parity];
        x.n = count;
        x.x = words.of(i);
        x.sent = words.sent(i);
        x.arrivals = words.arrivals(i);
        if (half) bk::pair_sum_half(x, l.st);
        else bk::pair_sum(x, l.st);
        mark(l, kExchange);
    }
    // The attention of layer k: the card's heads read l.act_e, and the residual takes the cards' sum.
    void attention(Lane& l, int k, int n) {
        const LayerWeights& w = l.c->layers[(size_t) k];
        const int64_t ld = w.attn_in.rows;
        fq4_rows(w.attn_in, l.act_e, n, l.proj, 0, l.st);
        mark(l, kAttnIn);
        if (w.sliding) {
            const WindowCache c = ring(l, w.state);
            attn_prepare(l.proj, ld, n, nh, at, g.rms_eps, g.qk_scale, l.inv_freq, l.q, &c, nullptr, l.st);
            window_attn(l.q, c, nh, at, n, g.window, l.part, l.att, l.st);
        } else {
            const CellCache c = cells(l, w.state);
            attn_prepare(l.proj, ld, n, nh, at, g.rms_eps, g.qk_scale, nullptr, l.q, nullptr, &c, l.st);
            cell_attn(l.q, c, nh, at, n, l.part, l.att, l.st);
        }
        mark(l, kAttend);
        gate_amax(l.att, l.proj + qd, ld, n, qd, l.c->index, l.og, l.amax, l.st);
        exchange(l, l.amax, (int64_t) n * 4, false);
        quant_rows(l.og, l.amax, n, qd, l.act_o, l.st);
        fq4_rows(w.attn_out, l.act_o, n, l.upd, 0, l.st);
        mark(l, kAttnOut);
        exchange(l, l.upd, (int64_t) n * E, true);
        residual_norm_quant(l.h, l.upd, w.attn_post_norm, g.post_eps, w.ffn_norm, g.rms_eps, n, E, l.act_e, l.st);
        mark(l, kNorm);
    }
    // The MLP of layer k, and the read of the residual that follows it: the next layer's, or the head's.
    void mlp(Lane& l, int k, int n) {
        const LayerWeights& w = l.c->layers[(size_t) k];
        const float* next = k + 1 < g.n_layers ? l.c->layers[(size_t) k + 1].attn_norm : l.c->output_norm;
        fq4_rows(w.ffn_in, l.act_e, n, l.gu, 0, l.st);
        swiglu_amax(l.gu, w.ffn_in.rows, n, hf, l.c->index, l.hh, l.amax, l.st);
        mark(l, kFfnIn);
        exchange(l, l.amax, (int64_t) n * 4, false);
        quant_rows(l.hh, l.amax, n, hf, l.act_d, l.st);
        fq4_rows(w.ffn_out, l.act_d, n, l.upd, 0, l.st);
        mark(l, kFfnOut);
        exchange(l, l.upd, (int64_t) n * E, true);
        residual_norm_quant(l.h, l.upd, w.ffn_post_norm, g.post_eps, next, g.rms_eps, n, E, l.act_e, l.st);
        mark(l, kNorm);
    }
    // The drafter's read of the residual after layer k, the first card's (its device current): the forward's rows from
    // tap_from on, and after the last layer it reads their keys and values.
    void tap(int k, int n) {
        const int slot = draft->slot_of(k);
        const int first = (int) std::clamp<int64_t>(tap_from - at, 0, n);
        if (slot < 0 || first == n) return;
        draft->tap(slot, a.h + (size_t) first * E, n - first, a.st);
        if (slot == draft->slots() - 1) draft->commit(at + first, n - first, a.st);
        mark(a, kContext);
    }
    // `n` rows at the session's position; with `head`, the logits of every row of the window (n <= kRows).
    void forward(const int32_t* ids, int n, bool head) {
        clock = clocks[n > kRows].on() ? &clocks[n > kRows] : nullptr;
        if (clock) clock->record(n);
        each([&](Lane& l) {
            const Card& c = *l.c;
            mark(l, -1);
            check(cudaMemcpyAsync(l.tokens, ids, (size_t) n * 4, cudaMemcpyHostToDevice, l.st));
            embed_rows(c.embd, c.embd_scale, c.embd_offset, l.tokens, n, E, g.rms_eps, l.h, l.st);
            residual_norm_quant(l.h, nullptr, nullptr, 0.f, c.layers[0].attn_norm, g.rms_eps, n, E, l.act_e, l.st);
            mark(l, kEmbed);
        });
        for (int k = 0; k < g.n_layers; ++k) {
            each([&](Lane& l) { attention(l, k, n); });
            each([&](Lane& l) { mlp(l, k, n); });
            if (draft) tap(k, n);
        }
        // the second card's half of the vocabulary lands in the first card's logits before the first card's stream ends
        const int64_t half = V / 2;
        if (head)
            each([&](Lane& l) {
                fq4_rows(l.c->head, l.act_e, n, l.logits, l.c->index ? half : V, l.st, g.output_mult, g.softcap);
                if (l.c->index) {
                    check(cudaMemcpy2DAsync(logits + half, (size_t) V * 4, l.logits, (size_t) half * 4, (size_t) half * 4,
                                            (size_t) n, cudaMemcpyDefault, l.st));
                    check(cudaEventRecord(l.c->ready, l.st));
                } else {
                    check(cudaStreamWaitEvent(l.st, lanes[1].c->ready));
                }
                mark(l, kHead);
            });
        if (const int64_t from = std::max(tap_from, at); draft && from < at + n) draft->note(from, (int) (at + n - from));
        at += n;
        hw = std::max(hw, at);
        each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
        if (words.aborted()) throw std::runtime_error("an exchange between the cards timed out");
        if (clock) clock->collect(n, n, "granite muse_glimmer", n > kRows ? kChunkEvery : kDecodeEvery);
        if (m.tp_check_) cards_agree(n);
    }
    // --diag-tp-check, both cards synced: the last forward's rows of the residual and the scales of the head's input hold
    // the same bits on each card.
    void cards_agree(int n) {
        auto same = [&](const char* what, const void* p0, const void* p1, size_t bytes) {
            const void* p[2] = {p0, p1};
            for (int i : {1, 0}) {
                seen[i].resize(bytes);
                check(cudaSetDevice(lanes[i].c->id));
                check(cudaMemcpy(seen[i].data(), p[i], bytes, cudaMemcpyDeviceToHost));
            }
            const auto d = std::mismatch(seen[0].begin(), seen[0].end(), seen[1].begin()).first;
            if (d != seen[0].end())
                throw std::runtime_error(std::string("tensor parallelism: the cards' ") + what + " differ at byte " +
                                         std::to_string(d - seen[0].begin()) + " before position " + std::to_string(at));
        };
        same("residual rows", lanes[0].h, lanes[1].h, (size_t) n * E * 4);
        same("head input scales", lanes[0].act_e.scale, lanes[1].act_e.scale, (size_t) n * 4);
    }
    // Whether the rings still hold the window of position p.
    bool held(int64_t p) const { return p >= std::max<int64_t>(0, hw - slack); }
    // The session at `p` for `n` rows: where it is, a restart, or back over rows the rings still hold the window of.
    Result begin(const int32_t* ids, int n, int64_t p) {
        if (!ids || p < 0 || n <= 0 || p > m.ctx_ - n) return {Status::Refused, "invalid token range or context exhausted"};
        if (std::any_of(ids, ids + n, [&](int32_t t) { return t < 0 || t >= V; })) return {Status::Refused, "invalid token id"};
        if (p == 0) at = hw = 0;
        if (p < at && held(p)) at = p;
        if (at != p) return {Status::Refused, "restore the session's state before changing position"};
        if (draft) draft->rewind(p);
        return {};
    }
    float* row(int r) const { return logits + (size_t) r * (size_t) V; }

public:
    explicit Session(MuseModel& model)
        : m(model), g(m.pack_.geo), a(lanes[0]), st(m.cards[0].stream), E(g.n_embd), nh(g.n_head / 2), qd(nh * kHeadDim),
          hf(g.n_ff / 2), V(g.n_vocab), cap(ring_cap(g.window)), slack(cap - g.window) {
        ring_bytes = (size_t) g.window_layers() * 2 * (size_t) cap * kHeadDim * 2;
        cell_stride = (size_t) g.global_layers() * kKvCell;
        const int devices[2] = {m.cards[0].id, m.cards[1].id};
        std::string err;
        if (!words.init(devices, err)) throw std::runtime_error(err);
        // the rotary frequencies, in the arithmetic the model computes them with
        float inv[kHeadDim / 2];
        for (int i = 0; i < kHeadDim / 2; ++i) inv[i] = 1.0f / std::pow(g.rope_base, (float) (2 * i) / (float) kHeadDim);
        for (int i : {0, 1}) {
            lanes[i].c = &m.cards[i];
            lanes[i].st = m.cards[i].stream;
        }
        each([&](Lane& l) {
            Card& c = *l.c;
            auto rows = [&](int64_t width) { return static_cast<float*>(c.alloc((size_t) kChunk * (size_t) width * 4)); };
            auto act = [&](int64_t K) {
                Act x;
                x.frag = static_cast<uint32_t*>(c.alloc(act_frag_bytes(kChunk, K)));
                x.sum = static_cast<float*>(c.alloc(act_sum_bytes(kChunk, K)));
                x.scale = static_cast<float*>(c.alloc((size_t) kChunk * 4));
                return x;
            };
            l.h = rows(E);
            l.upd = rows(E);
            l.proj = rows(2 * qd + 2 * kHeadDim);
            l.q = rows(qd);
            l.att = rows(qd);
            l.part = static_cast<float*>(c.alloc(attn_scratch_floats() * 4));
            l.og = rows(qd);
            l.gu = rows(2 * hf);
            l.hh = rows(hf);
            l.amax = rows(4);
            l.act_e = act(E);
            l.act_o = act(qd);
            l.act_d = act(hf);
            for (float*& r : l.recv) r = rows(E);
            l.tokens = static_cast<int32_t*>(c.alloc((size_t) kChunk * 4));
            l.ring = static_cast<uint16_t*>(c.alloc(ring_bytes));
            l.cells = static_cast<uint8_t*>(c.alloc(cell_stride * (size_t) m.ctx_));
            l.inv_freq = static_cast<float*>(c.alloc(sizeof inv));
            check(cudaMemcpy(l.inv_freq, inv, sizeof inv, cudaMemcpyHostToDevice));
            l.logits = static_cast<float*>(c.alloc((size_t) kRows * (size_t) (c.index ? V / 2 : V) * 4));
        });
        logits = a.logits;
        auto floats = [&](size_t count) { return static_cast<float*>(a.c->alloc(count * 4)); };
        bias = floats((size_t) V);
        mask = floats((size_t) V);
        lp = floats(bk::row_logprobs_scratch_floats(kRows, V) + (size_t) kRows * bk::kLogprobStride);
        picks = static_cast<int*>(a.c->alloc((size_t) kRows * 4));
        if (m.draft_) draft = std::make_unique<Drafter>(m);
        if (core::diagnostics().profile)
            for (core::StageClock& c : clocks)
                if (!c.init({devices[0], devices[1]}, kStageNames, kStageWaits, kStamps, err)) throw std::runtime_error(err);
    }
    ~Session() override {
        for (core::StageClock& c : clocks)
            if (c.on()) c.report("granite muse_glimmer");
    }

    int prompt_tail_rows() const override { return kRows; }
    // the drafter's block capped by --spec; without one, the windows the prompt-lookup drafts fill
    int max_window() const override { return draft ? std::clamp(m.spec_, 1, kRows) : kRows; }
    bool copy_drafts() const override { return true; }
    Result draft_begin(int32_t anchor, int64_t pos, int n) override try {
        if (!draft) return {Status::NotImplemented, "this start has no drafter"};
        check(cudaSetDevice(a.c->id));
        return draft->begin(anchor, pos, n, st);
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override {
        n = 0;
        if (!draft) return {Status::NotImplemented, "this start has no drafter"};
        return draft->end(ids, conf, max_n, n, st);
    }
    bool takes_guess() const override { return true; }
    bool reads_ahead() const override { return true; }
    bool goes_back_to(int64_t p) const override { return p == at || (p >= 0 && p < at && held(p)); }

    Result prefill_chunk(const model::PrefillRequest& r) override try {
        if (Result z = begin(r.tokens, r.n_tokens, r.pos); !z.ok()) return z;
        tap_from = r.pos + r.n_tokens - g.draft.window;   // the positions a block after the prompt can reach
        for (int i = 0; i < r.n_tokens; i += kChunk) {
            const int n = std::min(kChunk, r.n_tokens - i);
            forward(r.tokens + i, n, false);
            if (r.progress) r.progress(i + n);
            if (r.stop && r.stop()) break;
        }
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }

    Result decode_window(const model::DecodeRequest& r) override try {
        if (r.ahead && r.n_tokens > kRows) return {Status::Refused, "more rows read ahead than a window holds"};
        if (Result z = begin(r.tokens, r.n_tokens, r.pos); !z.ok()) return z;
        tap_from = 0;
        heads = 0;
        for (int i = 0; i < r.n_tokens; i += kRows) {
            const int n = std::min(kRows, r.n_tokens - i);
            const bool last = i + n == r.n_tokens;
            const int skip = std::clamp(r.forced - i, 0, n - 1);
            const int drawn = r.row_tokens ? n - skip : last && (r.next_token || r.logits) ? 1 : 0;
            forward(r.tokens + i, n, drawn > 0);
            heads = drawn;
            if (!heads) continue;
            skipped = n - heads;
            sampling = r.sampling ? *r.sampling : bk::SamplerParams{};
            if (!r.sampling) {
                sampling.greedy = true;
                sampling.temperature = 0;
            }
            sampling.counter += (uint64_t) (i + skipped);
            sampling.logit_bias = biased ? bias : nullptr;
            hist_len = r.history ? r.history_len : 0;
            if (hist_len > 0) {
                const size_t bytes = (size_t) hist_len * heads * 4;
                if (bytes > history_cap) {
                    history = static_cast<int*>(a.c->alloc(bytes));
                    history_cap = bytes;
                }
                check(cudaMemcpyAsync(history, r.history + (size_t) (i + skipped) * hist_len, bytes, cudaMemcpyHostToDevice, st));
            }
            bk::sample_tokens(row(skipped), heads, V, hist_len ? history : nullptr, hist_len, sampling, picks, st);
            if (r.row_tokens) check(cudaMemcpyAsync(r.row_tokens + i + skipped, picks, (size_t) heads * 4, cudaMemcpyDeviceToHost, st));
            if (last && r.next_token) check(cudaMemcpyAsync(r.next_token, picks + heads - 1, 4, cudaMemcpyDeviceToHost, st));
            if (last && r.logits) check(cudaMemcpyAsync(r.logits, row(n - 1), (size_t) V * 4, cudaMemcpyDeviceToHost, st));
            check(cudaStreamSynchronize(st));
        }
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }

    Result set_logit_bias(const float* src) override try {
        biased = src != nullptr;
        if (src) check(cudaMemcpy(bias, src, (size_t) V * 4, cudaMemcpyHostToDevice));
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    Result resample_row(int r, const float* src, int32_t& token) override try {
        if (r < skipped || r >= skipped + heads) return {Status::Error, "no logits for row"};
        bk::SamplerParams sp = sampling;
        sp.counter += (uint64_t) (r - skipped);
        if (src) {
            check(cudaMemcpyAsync(mask, src, (size_t) V * 4, cudaMemcpyHostToDevice, st));
            sp.logit_bias = mask;
        }
        bk::sample_tokens(row(r), 1, V, hist_len ? history + (size_t) (r - skipped) * hist_len : nullptr, hist_len, sp, picks, st);
        check(cudaMemcpyAsync(&token, picks, 4, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    Result copy_logits(int r, float* out) override try {
        if (r < skipped || r >= skipped + heads) return {Status::Error, "no logits for row"};
        check(cudaMemcpy(out, row(r), (size_t) V * 4, cudaMemcpyDeviceToHost));
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    Result row_logprobs(int r, int n, const int32_t* ids, int top, float* out) override try {
        if (r < skipped || n < 1 || r + n > skipped + heads || top < 0 || top > bk::kLogprobMaxTop)
            return {Status::Error, "invalid logprob range"};
        check(cudaMemcpyAsync(picks, ids, (size_t) n * 4, cudaMemcpyHostToDevice, st));
        float* dest = lp + bk::row_logprobs_scratch_floats(n, V);
        bk::row_logprobs(row(r), n, V, picks, top, dest, lp, st);
        check(cudaMemcpyAsync(out, dest, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }

    // ---- conversations: the window layers' rings by checkpoint, the global layers' cells by position
    size_t running_bytes() const override { return 2 * ring_bytes; }
    Result running_state(int64_t p, bool save, core::RunningState& r) override try {
        if (save && p >= 0 && p < at && held(p)) at = p;   // the rows past a checkpoint's position are dropped
        if (p < 0 || p > m.ctx_ || (save && p != at)) return {Status::Error, "invalid checkpoint position"};
        r.regions = {{lanes[0].ring, ring_bytes}};
        r.stream = lanes[0].st;
        r.peer_regions = {{lanes[1].ring, ring_bytes}};
        r.peer_stream = lanes[1].st;
        r.peer_device = lanes[1].c->id;
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    // The rings hold the window of `p` and nothing known of the positions before it.
    Result running_restored(int64_t p, const uint8_t*) override {
        at = p;
        hw = p + slack;
        heads = 0;
        if (draft) draft->forget(p);
        return {};
    }
    size_t cells_bytes(int64_t p) const override { return 2 * (size_t) p * cell_stride; }
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t p) override try {
        if (p < 0 || p > at) return {Status::Error, "invalid cache position"};
        kv.clear();
        bool ok = true;
        for (int i : {1, 0}) {
            check(cudaSetDevice(lanes[i].c->id));
            kv.emplace_back();
            core::ConversationKv& k = kv.back();
            k.format = kCellFormat + i;
            k.cells = p;
            k.page_size = 1;
            k.head_dim = (int64_t) cell_stride;
            k.k.resize_for_overwrite((size_t) p * cell_stride);
            ok = ok && k.k.visit(0, k.k.size(), [&](auto* out, size_t n, size_t off) {
                return cudaMemcpy(out, lanes[i].cells + off, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        }
        if (!ok) return {Status::Error, "cache save failed"};
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t p) override try {
        if (p < 0 || p > m.ctx_ || kv.size() != 2) return {Status::Error, "incompatible cache"};
        bool ok = true;
        for (const core::ConversationKv& k : kv) {
            const int i = k.format - kCellFormat;
            if ((i != 0 && i != 1) || k.cells != p || k.head_dim != (int64_t) cell_stride || k.k.size() < (size_t) p * cell_stride)
                return {Status::Error, "incompatible cache"};
            check(cudaSetDevice(lanes[i].c->id));
            ok = ok && k.k.visit(0, (size_t) p * cell_stride, [&](auto* in, size_t n, size_t off) {
                return cudaMemcpy(lanes[i].cells + off, in, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
        }
        check(cudaSetDevice(a.c->id));
        if (!ok || kv[0].format == kv[1].format) return {Status::Error, "cache restore failed"};
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    int64_t kv_bytes() const override { return (int64_t) (ring_bytes + cell_stride * (size_t) m.ctx_); }
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(MuseModel& m) { return std::make_unique<Session>(m); }

}  // namespace granite::models::muse_glimmer
