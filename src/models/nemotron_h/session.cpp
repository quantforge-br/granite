// src/models/nemotron_h/session.cpp - a Nemotron Cascade 3 conversation on two cards in tensor parallel.
//
// Both cards hold the same bits of the residual. A block reads it normed, each card makes its part of the block's output from
// its share of the weights, and the launch that adds the two parts, each rounded to FP16, also norms the residual for the next
// block. A window's parts cross between the cards inside the kernels (kernels.hpp, Link); a prompt's are copied, and a long one
// runs in two waves of rows, so that a card computes one while the other's parts cross.
//
// Mamba's states follow the conversation late: a window whose rows may be dropped leaves them where it starts, its rows stay in
// the layers' rings, and the next run takes the kept ones first. Going back is a change of position.
//
// A start with a drafter (dflash2.hpp) runs windows of drafts: the residual's launches also leave the rows it reads, which become
// its context after the forward, and a block of drafts follows a window whose picks are known.
#include "granite/core/card_pair.hpp"
#include "granite/core/checkpoint_regions.hpp"
#include "granite/core/conversation_cache.hpp"
#include "granite/core/diag.hpp"
#include "granite/core/graph.hpp"
#include "granite/core/stage_clock.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/router.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/log.hpp"
#include "granite/model/batch_window.hpp"
#include "granite/program/expert_spill.hpp"
#include "models/nemotron_h/dflash2.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <set>

namespace granite::models::nemotron_h {
namespace bk = granite::kernels;
namespace {

using model::Result;
using model::Status;
using Card = NemotronModel::Card;

constexpr const char* kTag = "granite nemotron_h";
constexpr int kHalf = kVocab / kCards;
constexpr int kCellsFormat = 590;                          // a parked cache's rows: FP16, one head
constexpr size_t kCellBytes = kHeadDim * sizeof(uint16_t);   // of a position's key, and of its value
constexpr size_t kRingFloats = (size_t) kRing * kSsmInRows, kHistoryFloats = (size_t) (kTaps - 1) * kSsmInRows;

// --profile: the stages a forward's stamps close on each card. A window's residual holds its wait for the other card.
enum Stage { kResidual, kSsmIn, kSsm, kSsmOut, kAttnIn, kAttend, kAttnOut, kRouter, kPlan, kUp, kDown, kExchange, kHead, kStages };
const std::vector<std::string> kStageNames{"residual", "ssm-in", "ssm", "ssm-out", "attn-in", "attend", "attn-out",
                                           "router", "plan", "up", "down", "exchange", "head"};
const std::vector<bool> kStageWaits{false, false, false, false, false, false, false, false, false, false, false, true, false};
constexpr int kOneWave = 768;   // the most rows of a prompt without a second wave for the cards' exchange to hide behind
constexpr int kStamps = 1024, kDecodeEvery = 200, kChunkEvery = 16;   // kStamps: of a prompt's two waves on a card

// The buffers that only a forward writes and reads: one allocation, carved in order. A pass with no base sizes it.
struct Work {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    template <class T>
    T* take(size_t n) {
        T* const p = base ? reinterpret_cast<T*>(base + bytes) : nullptr;
        bytes += (n * sizeof(T) + 4095) & ~size_t(4095);
        return p;
    }
    Act8 act8(size_t rows, int width, bool sum) {
        Act8 a;
        a.q = take<uint8_t>(rows * width);
        a.s = take<float>(rows * (width / kUnit));
        if (sum) a.sum = take<float>(rows * (width / kUnit));
        return a;
    }
};

// A card's side of the conversation.
struct Lane {
    Card* c = nullptr;
    cudaStream_t st = nullptr;
    Work work;
    // What lives from a block to the next: a prompt's two waves take turns
    struct Wave {
        int32_t* tokens;
        Place* at;
        float* h;                ///< the residual
        uint16_t *own, *other;   ///< the cards' parts of the last block's output
    } waves[2];
    float* x;                    ///< the residual normed, in the forms a block reads
    uint16_t* half;
    Act8 q;
    float *rows, *inputs, *y;    ///< Mamba's
    uint16_t* mixed;
    float *query, *scratch;      ///< an attention's
    Act8 heads;
    float *parts, *scores, *weights;   ///< the experts'
    int32_t* ids;
    ExpertPlan plan;
    Act8 hidden;
    uint16_t* slots;

    float *states, *rings, *history;   ///< Mamba's by layer; `history` is a checkpoint's
    uint32_t* arrived;
    std::vector<Cells> cells;          ///< the caches by layer
    uint32_t* words[2];                ///< a window's exchanges take turns with the two
    unsigned shares = 0;
    float* logits;                     ///< the first card: whole rows; the second: its half of the vocabulary
    int32_t* lists;                    ///< a window's candidates (sample_part): the first card's hold both cards'

    void carve() {
        work.bytes = 0;
        for (Wave& w : waves) {
            w.tokens = work.take<int32_t>(kChunk);
            w.at = work.take<Place>(1);
            w.h = work.take<float>((size_t) kChunk * kEmbd);
            w.own = work.take<uint16_t>((size_t) kChunk * kEmbd);
            w.other = work.take<uint16_t>((size_t) kChunk * kEmbd);
        }
        x = work.take<float>((size_t) kChunk * kEmbd);
        half = work.take<uint16_t>((size_t) kChunk * kEmbd);
        q = work.act8(kChunk, kEmbd, false);
        // one place for what lives inside a block of each kind
        const size_t from = work.bytes;
        size_t end = from;
        const auto inside = [&](auto&& take) {
            work.bytes = from;
            take();
            end = std::max(end, work.bytes);
        };
        inside([&] {
            rows = work.take<float>((size_t) kChunk * kSsmInRows);
            inputs = work.take<float>((size_t) (kChunk + kRing) * kSsmInputs);
            y = work.take<float>((size_t) kChunk * kInnerShare);
            mixed = work.take<uint16_t>((size_t) kChunk * kInnerShare);
        });
        inside([&] {
            query = work.take<float>((size_t) kChunk * kQShare);
            scratch = work.take<float>(attention_scratch_floats());
            heads = work.act8(kChunk, kQShare, false);
        });
        inside([&] {
            const size_t entries = plan_entries(kChunk);
            parts = work.take<float>((size_t) kRouterParts * kChunk * kExperts);
            scores = work.take<float>((size_t) kChunk * kExperts);
            weights = work.take<float>((size_t) kChunk * kUsed);
            ids = work.take<int32_t>((size_t) kChunk * kUsed);
            plan.groups = work.take<int32_t>(1);
            plan.expert = work.take<int32_t>(entries);
            plan.start = work.take<int32_t>(entries + 1);
            plan.kin = work.take<int32_t>(entries);
            plan.row = work.take<int32_t>(entries);
            plan.slot = work.take<int32_t>(entries);
            plan.weight = work.take<float>(entries);
            hidden = work.act8(entries, kFfShare, true);
            slots = work.take<uint16_t>(entries * kEmbd);
        });
        work.bytes = end;
    }
};

class Session final : public model::ModelSession {
    NemotronModel& m;
    Lane lanes[kCards];
    Lane& a;            // the first card's: the logits and the draws
    cudaStream_t st;
    core::PairWords words;
    int last_state = 0;   // the last block with a state: a prompt ends there
    float *bias, *mask, *lp;
    int32_t* picks;
    int32_t* history = nullptr;
    int hist_len = 0;
    int heads = 0, skipped = 0;        // the last window's rows with logits, and those before them
    int row_lists = 0, list_len = 0;   // the lists of a row, both cards'; the entries of the last window's
    int apart = 0;                     // the last window's rows whose second half of the logits is on the second card alone
    cudaEvent_t picked = nullptr;      // a window's picks are in host memory
    int64_t at = 0;                    // the conversation's position
    int64_t state_at = 0;              // that of Mamba's states: `at`, or where the last window started
    int64_t held_at = -1;              // the last window's start while its rows may be dropped, else -1
    bk::SamplerParams sampling;
    bool biased = false;
    std::vector<int32_t> staging;
    std::vector<uint8_t> seen[kCards];   // --diag-tp-check: a card's bytes read back
    core::StageClock clocks[2];          // decode windows, prompts
    core::StageClock* clock = nullptr;
    // A window's launches by its shape, as graphs, which the driver keeps memory for. `direct`: the shapes seen. A card starts a graph
    // when all of it has been submitted, so a window is several, each longer than the one before: a card works on the first while
    // the rest is on its way.
    using Shape = std::vector<uint64_t>;
    using Parts = std::vector<std::array<core::CapturedGraph, kCards>>;
    model::GraphLru<Parts> graphs{6 * kRows};
    Parts* recording = nullptr;
    std::set<Shape> direct;
    bool room = true;                    // for more graphs
    std::FILE* dumped = nullptr;         // --diag-dump
    double once = 0;                     // ms of the last decode_window that went into graphs
    std::unique_ptr<Drafter> draft;
    int64_t tap_from = 0;                // the drafter reads a prompt's rows from this position on
    int tapped[2] = {};                  // the first row of each wave that it reads

    // Each card in turn, its device current; the first card's is current after.
    template <class Fn>
    void each(Fn&& f) {
        for (int i : {1, 0}) {
            check(cudaSetDevice(lanes[i].c->id));
            f(lanes[i]);
        }
    }
    // --diag-dump: the first card's residual before block k (kLayers: the head's), n rows from `pos` on, after what the file holds:
    // a line of JSON (its name, sizes and position), then the values.
    void dump(Lane& l, int w, int n, int k, int64_t pos) {
        if (!dumped || l.c->index) return;
        std::vector<float> h((size_t) n * kEmbd);
        check(cudaStreamSynchronize(l.st));
        check(cudaMemcpy(h.data(), l.waves[w].h, h.size() * 4, cudaMemcpyDeviceToHost));
        std::fprintf(dumped, "{\"name\": \"residual-%d\", \"ne\": [%d, %d, 1, 1], \"type\": \"f32\", \"pos\": %lld}\n", k, kEmbd, n, (long long) pos);
        if (std::fwrite(h.data(), 4, h.size(), dumped) != h.size()) throw std::runtime_error("--diag-dump: the write failed");
    }
    // Runs `body`, a window's launches, by replaying its shape's graphs: a kernel starts sooner after the one before than on a
    // stream. A shape's first window runs direct, which also loads its kernels, and its second is captured.
    template <class Fn>
    void replay(const Shape& shape, Fn&& body) {
        auto* of = graphs.find(shape);
        if (!of && room && !direct.insert(shape).second) {
            const auto from = std::chrono::steady_clock::now();
            of = capture(shape, body);
            once += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        }
        if (!of) return body();
        std::string err;
        for (const auto& part : *of)
            each([&](Lane& l) { captured(part[l.c->index].launch(l.st, err), err); });
    }
    static void captured(bool ok, const std::string& err) {
        if (!ok) throw std::runtime_error("a window's graph: " + err);
    }
    void begin_part() {
        std::string err;
        recording->emplace_back();
        each([&](Lane& l) { captured(recording->back()[l.c->index].begin(l.st, err), err); });
    }
    void end_part() {
        std::string err;
        each([&](Lane& l) { captured(recording->back()[l.c->index].close(l.st, err), err); });
    }
    // Between two blocks of a window that is being recorded: what follows is another graph.
    void cut_after(int block) {
        if (!recording || (block != 0 && block != 3 && block != 11)) return;
        end_part();
        begin_part();
    }
    // Both cards' graphs of `body` at once; none, and none after them, when the driver has no memory for them.
    template <class Fn>
    Parts* capture(const Shape& shape, Fn&& body) {
        Parts made;
        recording = &made;
        try {
            begin_part();
            body();
            end_part();
        } catch (...) {
            recording = nullptr;
            each([&](Lane& l) {   // of a stream that records nothing: an error, and no graph
                cudaGraph_t dropped = nullptr;
                cudaStreamEndCapture(l.st, &dropped);
                if (dropped) cudaGraphDestroy(dropped);
            });
            throw;
        }
        recording = nullptr;
        std::string err;
        for (auto& part : made) each([&](Lane& l) { room = room && part[l.c->index].build(err); });
        if (room) return &graphs.insert(shape, std::move(made));
        log::warn(kTag, "%s: windows of new shapes run without graphs", err.c_str());
        return nullptr;
    }
    void mark(Lane& l, int stage) {
        if (clock) clock->stamp(l.c->index, stage, l.st);
    }

    // The words of a window's next exchange. A window has an even number of them (kLayers), so each starts from the same ones.
    Link share(Lane& l) {
        static_assert(kLayers % 2 == 0);
        const int i = l.c->index, turn = l.shares++ & 1;
        return {lanes[1 - i].words[turn], l.words[turn], words.of(i).abort};
    }
    // A prompt's part of a wave to the other card, once the part before it has been read there.
    void send(Lane& l, int w, int n) {
        const Lane& peer = lanes[1 - l.c->index];
        check(cudaEventRecord(l.c->ready, l.st));
        check(cudaStreamWaitEvent(l.c->link, l.c->ready));
        check(cudaStreamWaitEvent(l.c->link, peer.c->taken[w]));
        check(cudaMemcpyPeerAsync(peer.waves[w].other, peer.c->id, l.waves[w].own, l.c->id, (size_t) n * kEmbd * 2, l.c->link));
        check(cudaEventRecord(l.c->arrived[w], l.c->link));
    }
    // The residual with block k - 1's output (k = 0: the embeddings), read for block k, or for the head after the last; `ends`: for
    // the drafter alone.
    void residual_for(Lane& l, int w, int n, int k, bool window, bool ends) {
        const Lane::Wave& v = l.waves[w];
        Update u;
        if (k == 0) {
            u.tokens = v.tokens;
            u.embd = l.c->embd;
        } else if (window) {
            if (m.geo.block[k - 1] == Block::Moe) {
                u.slots = l.slots;
                u.link = share(l);
            } else {   // its kernel sent the card's part over these words
                u.own = v.own;
                u.link = {nullptr, l.words[(l.shares - 1) & 1], words.of(l.c->index).abort};
            }
        } else {
            for (const Card& c : m.cards) check(cudaStreamWaitEvent(l.st, c.arrived[w]));   // the other's part is here, this card's has left
            mark(l, kExchange);
            u.own = v.own;
            u.other = v.other;
        }
        Read r;
        if (draft && tapped[w] < n) draft->tap(l.c->index, w, k, tapped[w], r);
        if (ends) {
            // no block reads it
        } else if (k == kLayers) {
            r.norm = l.c->output_norm;
            r.q = l.q;
        } else {
            const BlockWeights& b = l.c->blocks[k];
            r.norm = b.norm;
            if (b.kind == Block::Mamba) r.half = l.half;
            else r.q = l.q;
            if (b.kind == Block::Moe) r.x = l.x;
        }
        residual(v.h, u, r, n, l.st, window ? ahead_of(*l.c, k) : Ahead{});
        if (k && !window) check(cudaEventRecord(l.c->taken[w], l.st));
        mark(l, kResidual);
    }
    // The weights that a window reads after the residual for block k.
    static Ahead ahead_of(const Card& c, int k) {
        if (k == kLayers) return q8_ahead(c.head, kHalf, kEmbd);
        const BlockWeights& b = c.blocks[k];
        if (b.kind == Block::Mamba) return ssm_in_ahead(b.in);
        if (b.kind == Block::Attention) return q8_ahead(b.in, kAttnRows, kEmbd);
        return q8_ahead(b.experts.shared_up, kSharedShare, kEmbd);
    }
    void mamba(Lane& l, int w, int n, const BlockWeights& b, bool window, bool keep, bool state_only) {
        const Lane::Wave& v = l.waves[w];
        float* const ring = l.rings + b.index * kRingFloats;
        if (window) ssm_in(b.in, l.half, n, v.at, ring, l.st);
        else ssm_in_prompt(b.in, l.half, n, l.rows, l.st);
        mark(l, kSsmIn);
        SsmRun r;
        r.w = b.ssm;
        r.ring = ring;
        r.rows = window ? nullptr : l.rows;
        r.state = l.states + b.index * kStateShare;
        r.at = v.at;
        r.T = n;
        r.keep = keep;
        r.y = l.y;
        r.out = l.mixed;
        r.arrived = l.arrived;
        r.inputs = window ? nullptr : l.inputs;
        ssm_run(r, l.st);
        if (!window) ssm_ring(l.rows, n, v.at, ring, l.st);
        mark(l, kSsm);
        if (state_only) return;
        if (window) ssm_out(b.out, l.mixed, n, v.own, share(l), l.st);
        else ssm_out_prompt(b.out, l.mixed, n, v.own, l.st);
        mark(l, kSsmOut);
    }
    void attend(Lane& l, int w, int n, const BlockWeights& b, bool window, int64_t pos) {
        const Lane::Wave& v = l.waves[w];
        const Cells& cells = l.cells[b.index];
        if (window) attn_in(b.in, l.q, n, l.query, cells, v.at, l.st);
        else attn_in_prompt(b.in, l.q, n, l.query, cells, pos, l.st);
        mark(l, kAttnIn);
        attention(l.query, cells, v.at, n, pos + n, l.scratch, l.heads, l.st);
        mark(l, kAttend);
        if (window) attn_out(b.out, l.heads, n, v.own, share(l), l.st);
        else attn_out_prompt(b.out, l.heads, n, v.own, l.st);
        mark(l, kAttnOut);
    }
    void experts(Lane& l, int w, int n, const BlockWeights& b, bool window) {
        const bk::RouterArgs by{kExperts, kEmbd, kUsed, kExpertScale, bk::RouterGate::Sigmoid};
        if (window) {
            bk::router(l.x, b.router, b.router_bias, n, by, l.scores, l.ids, l.weights, l.st);
        } else {
            router_logits_prompt(l.x, b.router, n, l.parts, l.scores, l.st);
            bk::router_select(l.scores, b.router_bias, n, by, l.ids, l.weights, l.st);
        }
        mark(l, kRouter);
        expert_plan(l.ids, l.weights, n, l.plan, l.st);
        mark(l, kPlan);
        experts_up(b.experts, l.plan, n, l.q, l.hidden, l.st);
        mark(l, kUp);
        experts_down(b.experts, l.plan, n, l.hidden, l.slots, l.st);
        if (!window) slots_sum(l.slots, n, l.waves[w].own, l.st);
        mark(l, kDown);
    }

    // `total` rows from `at` on: a window (kRows at most) up to the logits of its last `head`, a prompt up to its states. `keep`:
    // the window's rows stay. With `lists`, how its rows are drawn, the head leaves each half's candidates in place of whole
    // rows. A window with a head ends in decode_window: nothing waits for the cards here.
    void forward(const int32_t* ids, int total, int head, bool keep, const bk::SamplerParams* lists = nullptr) {
        const bool window = total <= kRows;
        clock = clocks[window ? 0 : 1].on() ? &clocks[window ? 0 : 1] : nullptr;
        const int waves = total > kOneWave ? 2 : 1, cut = waves > 1 ? (total / 2 + 15) / 16 * 16 : total;
        const int from[3] = {0, cut, total};
        const int shape = total | head << 13 | (int) keep << 20;
        if (clock) clock->record(shape);
        staging.assign(ids, ids + total);
        for (int w = 0; w < waves; ++w) tapped[w] = window ? 0 : (int) std::clamp<int64_t>(tap_from - at - from[w], 0, from[w + 1] - from[w]);
        Place place[2];
        for (int w = 0; w < waves; ++w) place[w] = {(int32_t) (at + from[w]), (int32_t) (w ? at + from[w] : state_at)};
        each([&](Lane& l) {
            mark(l, -1);
            for (int w = 0; w < waves; ++w) {
                check(cudaMemcpyAsync(l.waves[w].tokens, staging.data() + from[w], (size_t) (from[w + 1] - from[w]) * 4, cudaMemcpyHostToDevice, l.st));
                check(cudaMemcpyAsync(l.waves[w].at, &place[w], sizeof(Place), cudaMemcpyHostToDevice, l.st));
            }
        });
        // Block after block, wave after wave: both cards' residual first, which waits for the other card, then the rest, so that
        // what a card waits for has been launched before anything after the wait is.
        const auto blocks = [&] {
            int ends[2];   // the block that a wave stops at: a prompt's last with a state, or past it the one after the drafter's last tap
            for (int w = 0; w < waves; ++w)
                ends[w] = window ? kLayers : std::max(last_state, draft && tapped[w] < from[w + 1] - from[w] ? draft->last_tap() : 0);
            for (int k = 0; k <= std::max(ends[0], ends[waves - 1]); ++k)
                for (int w = 0; w < waves; ++w) {
                    if (k > ends[w] || (window && k == kLayers)) continue;
                    const int n = from[w + 1] - from[w];
                    const bool tap_only = !window && k > last_state && k == ends[w];
                    each([&](Lane& l) { residual_for(l, w, n, k, window, tap_only); });
                    dump(a, w, n, k, at + from[w]);
                    if (tap_only) continue;
                    each([&](Lane& l) {
                        const BlockWeights& b = l.c->blocks[k];
                        const bool state_only = !window && k == ends[w];
                        if (b.kind == Block::Mamba) mamba(l, w, n, b, window, keep || !window, state_only);
                        else if (b.kind == Block::Attention) attend(l, w, n, b, window, at + from[w]);
                        else experts(l, w, n, b, window);
                        if (!window && !state_only) send(l, w, n);
                    });
                    if (window) cut_after(k);
                }
            if (!window) return;
            each([&](Lane& l) { residual_for(l, 0, total, kLayers, true, false); });
            dump(a, 0, total, kLayers, at);
            if (head) each([&](Lane& l) {
                Act8 rows;
                rows.q = l.q.q + (size_t) (total - head) * kEmbd;
                rows.s = l.q.s + (size_t) (total - head) * (kEmbd / kUnit);
                q8_rows(l.c->head, kHalf, rows, head, l.logits, l.c->index ? kHalf : kVocab, l.st);
                mark(l, kHead);
            });
        };
        if (window && !clock && !dumped) replay({(uint64_t) shape}, blocks);
        else blocks();
        if (draft && !window) {
            for (int w = 0; w < waves; ++w) {
                const int rows = from[w + 1] - from[w] - tapped[w];
                if (!rows) continue;
                place[w].pos += tapped[w];
                each([&](Lane& l) {
                    check(cudaMemcpyAsync(l.waves[w].at, &place[w], sizeof(Place), cudaMemcpyHostToDevice, l.st));
                    draft->commit(l.c->index, w, rows, l.waves[w].at);
                });
                draft->note(place[w].pos, rows);
            }
        }
        list_len = lists ? bk::sampler_part_entries(*lists, kVocab) : 0;
        if (head) each([&](Lane& l) { gather(l, head, lists); });
        heads = head;
        apart = lists ? head : 0;
        at += total;
        const bool kept = keep || !window;
        held_at = kept ? -1 : at - total;
        state_at = kept ? at : at - total;
        if (!head) finished(shape, total, total - from[waves - 1]);
    }
    // The second card's half of the logits, or its lists of candidates, into the first card's.
    void gather(Lane& l, int head, const bk::SamplerParams* lists) {
        const int own = bk::sampler_part_lists(kHalf);
        const size_t entry = (size_t) list_len * 8;   // a list's bytes
        if (l.c->index) {
            if (lists) {
                bk::sample_part(l.logits, kHalf, head, kHalf, kHalf, kVocab, *lists, l.lists, own, 0, l.st);
                check(cudaMemcpy2DAsync(a.lists + (size_t) (row_lists - own) * list_len * 2, row_lists * entry, l.lists, own * entry, own * entry, head,
                                        cudaMemcpyDefault, l.st));
            } else {
                check(cudaMemcpy2DAsync(a.logits + kHalf, kVocab * 4, l.logits, kHalf * 4, kHalf * 4, head, cudaMemcpyDefault, l.st));
            }
            check(cudaEventRecord(l.c->ready, l.st));
        } else {
            if (lists) bk::sample_part(l.logits, kVocab, head, kHalf, 0, kVocab, *lists, l.lists, row_lists, 0, l.st);
            check(cudaStreamWaitEvent(l.st, lanes[1].c->ready));
        }
    }
    // Waits for the cards after a forward of n rows, the last wave's `tail`.
    void finished(int shape, int n, int tail) {
        each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
        if (words.aborted()) throw std::runtime_error("an exchange between the cards timed out");
        if (clock) clock->collect(shape, n, kTag, n > kRows ? kChunkEvery : kDecodeEvery);
        if (m.tp_check) cards_agree(n > kOneWave ? 1 : 0, tail);
    }
    // --diag-tp-check, both cards synced: they hold the same bits of the last forward's residual, and finite states.
    void cards_agree(int wave, int n) {
        const auto read = [&](int i, const void* p, size_t bytes) {
            seen[i].resize(bytes);
            check(cudaSetDevice(lanes[i].c->id));
            check(cudaMemcpy(seen[i].data(), p, bytes, cudaMemcpyDeviceToHost));
        };
        for (int i : {1, 0}) read(i, lanes[i].waves[wave].h, (size_t) n * kEmbd * 4);
        const auto d = std::mismatch(seen[0].begin(), seen[0].end(), seen[1].begin()).first;
        if (d != seen[0].end())
            throw std::runtime_error("tensor parallelism: the cards' residuals differ at byte " + std::to_string(d - seen[0].begin()) + " before position " + std::to_string(at));
        for (int i : {1, 0}) {
            read(i, lanes[i].states, state_bytes());
            const float* const f = reinterpret_cast<const float*>(seen[i].data());
            if (!std::all_of(f, f + state_bytes() / 4, [](float v) { return std::isfinite(v); }))
                throw std::runtime_error("tensor parallelism: a card's Mamba states hold a non-finite value before position " + std::to_string(at));
        }
    }

    // Whether a window's picks can come from the cards' lists (sampler.hpp, sample_part): a greedy request or a narrow list, with
    // no bias and no penalty, whose caller reads no row of logits with the picks. `sp` is then what the lists are made by.
    bool lists_ok(const model::DecodeRequest& r, bk::SamplerParams& sp) const {
        if (biased || r.logits || (r.history && r.history_len > 0)) return false;
        sp = params(r);
        return bk::sampler_parts_ok(sp, kVocab);
    }
    static bk::SamplerParams params(const model::DecodeRequest& r) {
        bk::SamplerParams sp = r.sampling ? *r.sampling : bk::SamplerParams{};
        if (!r.sampling) {
            sp.greedy = true;
            sp.temperature = 0;
        }
        sp.logit_bias = nullptr;
        return sp;
    }
    // The last window's logits whole, for a read of them by row.
    void join_logits() {
        if (!apart) return;
        Lane& l = lanes[1];
        check(cudaSetDevice(l.c->id));
        check(cudaMemcpy2DAsync(a.logits + kHalf, kVocab * 4, l.logits, kHalf * 4, kHalf * 4, apart, cudaMemcpyDefault, l.st));
        check(cudaStreamSynchronize(l.st));
        check(cudaSetDevice(a.c->id));
        apart = 0;
    }
    // copy(host, cells, bytes, stream) for the first `p` positions of every cache, each on its card's stream; done when it returns.
    template <class Kv, class Copy>
    Result copy_cells(Kv& kv, int64_t p, Copy&& copy) try {
        each([&](Lane& l) {
            for (size_t i = l.c->index; i < kv.size(); i += kCards) {
                const Cells& c = l.cells[i / kCards];
                for (auto [buffer, cells] : {std::pair{&kv[i].k, c.k}, std::pair{&kv[i].v, c.v}})
                    buffer->visit(0, (size_t) p * kCellBytes, [&, at = (uint8_t*) cells](auto* host, size_t n, size_t off) {
                        check(copy(host, at + off, n, l.st));
                        return true;
                    });
            }
            check(cudaStreamSynchronize(l.st));
        });
        return {};
    } catch (const std::exception& e) { return {Status::Error, std::string("a parked cache: ") + e.what()}; }
    int mambas() const { return m.geo.count(Block::Mamba); }
    size_t state_bytes() const { return mambas() * kStateShare * 4; }
    size_t history_bytes() const { return mambas() * kHistoryFloats * 4; }
    size_t cell_layers() const { return a.cells.size(); }

    // The conversation goes on at `p`: at its end, inside the last window's droppable rows, or from the start.
    Result begin(const int32_t* ids, int n, int64_t p) {
        if (!ids || p < 0 || n <= 0 || p > m.ctx - n) return {Status::Refused, "invalid token range or context exhausted"};
        if (std::any_of(ids, ids + n, [](int32_t t) { return t < 0 || t >= kVocab; })) return {Status::Refused, "invalid token id"};
        if (words.aborted()) return {Status::Error, "an exchange between the cards timed out"};   // the states are not to be trusted
        if (p && !goes_back_to(p)) return {Status::Refused, "restore the recurrent state before changing position"};
        if (!p) {
            each([&](Lane& l) {
                check(cudaMemsetAsync(l.states, 0, state_bytes(), l.st));
                check(cudaMemsetAsync(l.rings, 0, mambas() * kRingFloats * 4, l.st));
            });
            state_at = 0;
        }
        at = p;
        held_at = -1;
        if (draft) p ? draft->rewind(p) : draft->forget(0);
        check(cudaSetDevice(a.c->id));
        return {};
    }
    // The last window's rows, n of them, into the drafter's context.
    void feed(int n) {
        replay({1ull << 40 | (uint64_t) n}, [&] { each([&](Lane& l) { draft->commit(l.c->index, 0, n, l.waves[0].at); }); });
        draft->note(at - n, n);
    }
    // Where the states are read or written whole: a run of no rows brings them to `at`, and the rings' last rows go to `history`,
    // or come back from it.
    void checkpoint(bool restore) {
        const Place place{(int32_t) at, (int32_t) state_at};
        each([&](Lane& l) {
            const Place* const on = l.waves[0].at;
            check(cudaMemcpyAsync(l.waves[0].at, &place, sizeof(Place), cudaMemcpyHostToDevice, l.st));
            for (const BlockWeights& b : l.c->blocks) {
                if (restore || b.kind != Block::Mamba || at == state_at) continue;
                SsmRun r;
                r.w = b.ssm;
                r.ring = l.rings + b.index * kRingFloats;
                r.state = l.states + b.index * kStateShare;
                r.at = on;
                ssm_run(r, l.st);
            }
            ssm_history(l.rings, on, l.history, mambas(), restore, l.st);
        });
        state_at = at;
        held_at = -1;
    }

public:
    explicit Session(NemotronModel& model) : m(model), a(lanes[0]), st(m.cards[0].stream) {
        for (int k = 0; k < kLayers; ++k)
            if (m.geo.block[k] != Block::Moe) last_state = k;
        if (m.geo.block[last_state] != Block::Mamba) throw std::runtime_error("the last block with a state is not a Mamba");
        const int devices[2] = {m.cards[0].id, m.cards[1].id};
        std::string err;
        if (!words.init(devices, err)) throw std::runtime_error(err);
        const int own = bk::sampler_part_lists(kHalf);
        row_lists = kCards * own;
        // an attention's launch reads whole tiles of positions
        const size_t cells = (size_t) (m.ctx + 63) / 64 * 64 * kHeadDim;
        for (int i : {0, 1}) {
            lanes[i].c = &m.cards[i];
            lanes[i].st = m.cards[i].stream;
        }
        each([&](Lane& l) {
            Card& c = *l.c;
            l.carve();
            l.work.base = c.take<uint8_t>(l.work.bytes);
            l.carve();
            for (uint32_t*& w : l.words) {
                w = c.take<uint32_t>((size_t) kRows * kEmbd / 2);
                check(cudaMemsetAsync(w, 0, (size_t) kRows * kEmbd * 2, l.st));
            }
            l.states = c.take<float>(state_bytes() / 4);
            l.rings = c.take<float>(mambas() * kRingFloats);
            l.history = c.take<float>(history_bytes() / 4);
            l.arrived = c.take<uint32_t>(kGroupsShare);
            check(cudaMemsetAsync(l.arrived, 0, kGroupsShare * 4, l.st));
            for (int k = 0; k < m.geo.count(Block::Attention); ++k) l.cells.push_back({c.take<uint16_t>(cells), c.take<uint16_t>(cells)});
            l.logits = c.take<float>((size_t) kRows * (c.index ? kHalf : kVocab));
            l.lists = c.take<int32_t>((size_t) kRows * (c.index ? own : row_lists) * bk::kSamplerNarrowMax * 2);
            check(cudaStreamSynchronize(l.st));   // the other card writes the words on its own stream
        });
        bias = a.c->take<float>(kVocab);
        mask = a.c->take<float>(kVocab);
        lp = a.c->take<float>(bk::row_logprobs_scratch_floats(kRows, kVocab) + kRows * bk::kLogprobStride);
        picks = a.c->take<int32_t>(kRows);
        history = a.c->take<int32_t>((size_t) kRows * model::kMostHistory);
        if (!bk::sampler_wide_reserve(kVocab, st)) throw std::runtime_error("no memory for the sampler's long lists");
        check(cudaEventCreateWithFlags(&picked, cudaEventDisableTiming));
        if (m.draft.layers) {
            std::array<Drafter::Lend, kCards> lent;
            for (int i : {0, 1}) lent[(size_t) i] = {lanes[i].x, lanes[i].q, lanes[i].rows, lanes[i].scratch, words.of(i).abort};
            draft = std::make_unique<Drafter>(m, lent);
        }
        if (core::diagnostics().profile)
            for (auto& c : clocks)
                if (!c.init({devices[0], devices[1]}, kStageNames, kStageWaits, kStamps, err)) throw std::runtime_error(err);
        if (!m.dump.empty()) {
            dumped = std::fopen((m.dump + "/nemotron_h.bin").c_str(), "wb");
            if (!dumped) throw std::runtime_error("--diag-dump: cannot write in " + m.dump);
        }
    }
    ~Session() override {
        if (picked) cudaEventDestroy(picked);
        if (dumped) std::fclose(dumped);
        for (auto& c : clocks)
            if (c.on()) c.report(kTag);
    }

    bool goes_back_to(int64_t p) const override { return p == at || (held_at >= 0 && p >= held_at && p < at); }
    bool reads_ahead() const override { return true; }
    bool takes_guess() const override { return true; }
    int prompt_tail_rows() const override { return kRows; }
    double once_ms() const override { return once; }
    int max_window() const override { return draft ? std::clamp(m.spec, 1, kRows) : 1; }
    bool copy_drafts() const override { return draft != nullptr; }

    Result draft_begin(int32_t anchor, int64_t pos, int n) override try {
        if (!draft) return {Status::NotImplemented, "this start has no drafter"};
        if (const int rows = draft->begin(anchor, pos, n)) {
            replay({2ull << 40 | (uint64_t) rows}, [&] { draft->block(rows); });
            draft->walk();
        }
        return {};
    } catch (const std::exception& e) { return {Status::Error, std::string("the drafter: ") + e.what()}; }
    bool drafts_drawn() const override { return draft && draft->drawn(); }
    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override try {
        n = 0;
        if (!draft) return {Status::NotImplemented, "this start has no drafter"};
        n = draft->end(ids, conf, max_n);
        if (words.aborted()) throw std::runtime_error("an exchange between the cards timed out");
        return {};
    } catch (const std::exception& e) { return {Status::Error, std::string("the drafter: ") + e.what()}; }

    Result prefill_chunk(const model::PrefillRequest& r) override try {
        if (auto z = begin(r.tokens, r.n_tokens, r.pos); !z.ok()) return z;
        if (draft) tap_from = r.pos + r.n_tokens + std::max<int64_t>(r.rows_after, 0) - draft->reach();
        for (int i = 0, n; i < r.n_tokens; i += n) {
            n = std::min(2 * kChunk, r.n_tokens - i);
            forward(r.tokens + i, n, 0, true);
            if (draft && n <= kRows) feed(n);   // read as a window, whose rows go to the drafter by themselves
            if (r.progress) r.progress(i + n);
            if (r.stop && r.stop()) break;
        }
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }

    Result decode_window(const model::DecodeRequest& r) override try {
        if (r.ahead && r.n_tokens > kRows) return {Status::Refused, "more rows read ahead than a window holds"};
        if (r.history && r.history_len > model::kMostHistory) return {Status::Refused, "the penalties look back over more tokens than a session holds"};
        if (auto z = begin(r.tokens, r.n_tokens, r.pos); !z.ok()) return z;
        once = 0;
        for (int i = 0; i < r.n_tokens; i += kRows) {
            const int n = std::min(kRows, r.n_tokens - i);
            const bool last = i + n == r.n_tokens;
            // a window of drafts is dropped from the first draft the picks do not keep
            const bool drops = last && (r.guess || r.ahead || (r.row_tokens && n > 1));
            const int skip = std::clamp(r.forced - i, 0, n - 1);
            const int picked_rows = r.row_tokens ? n - skip : last && (r.next_token || r.logits) ? 1 : 0;
            bk::SamplerParams by;
            forward(r.tokens + i, n, picked_rows, !drops, picked_rows && lists_ok(r, by) ? &by : nullptr);
            if (!heads) {
                if (draft) feed(n);   // rows nothing is picked from are its context too
                continue;
            }
            skipped = n - heads;
            sampling = params(r);
            sampling.counter += i + skipped;
            sampling.logit_bias = biased ? bias : nullptr;
            // Speculative sampling (sampler.hpp): for a sampled request on the narrow lists that gives no seed, the drafter draws its
            // next drafts, and a window of them keeps each by its proposal, so that the tokens are distributed as the model's
            if (draft) {
                const bool draws = !sampling.greedy && sampling.temperature > 0.0f && sampling.draw_drafts &&
                                   bk::sampler_list_len(sampling.top_k, kVocab) <= bk::kSamplerNarrowMax;
                if (draws && r.drawn_drafts && draft->drawn() && i == 0 && skipped == 0 && heads > 1) {
                    sampling.drafts = draft->ids();
                    sampling.q_ids = draft->proposal_ids();
                    sampling.q_p = draft->proposal();
                    sampling.q_n = kDraftTop;
                    sampling.n_drawn = heads - 1;
                }
                draft->set_draw(draws ? sampling.temperature : 0.0f, sampling.seed);
            }
            hist_len = r.history ? r.history_len : 0;
            if (hist_len > 0) {
                const size_t bytes = (size_t) hist_len * heads * 4;
                check(cudaMemcpyAsync(history, r.history + (size_t) (i + skipped) * hist_len, bytes, cudaMemcpyHostToDevice, st));
            }
            if (apart) bk::sample_parts(a.lists, row_lists, heads, kVocab, sampling, picks, st);
            else bk::sample_tokens(a.logits, heads, kVocab, hist_len ? history : nullptr, hist_len, sampling, picks, st);
            if (r.row_tokens) check(cudaMemcpyAsync(r.row_tokens + i + skipped, picks, heads * 4, cudaMemcpyDeviceToHost, st));
            if (last && r.next_token) check(cudaMemcpyAsync(r.next_token, picks + heads - 1, 4, cudaMemcpyDeviceToHost, st));
            if (last && r.logits) check(cudaMemcpyAsync(r.logits, a.logits + (size_t) (heads - 1) * kVocab, kVocab * 4, cudaMemcpyDeviceToHost, st));
            check(cudaEventRecord(picked, st));
            if (draft) feed(n);   // while the host reads the picks
            check(cudaEventSynchronize(picked));
            if (words.aborted()) throw std::runtime_error("an exchange between the cards timed out");
            if (clock || m.tp_check) finished(n | heads << 13 | (int) !drops << 20, n, n);
        }
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }

    Result set_logit_bias(const float* src) override try {
        biased = src != nullptr;
        if (!src) return {};
        check(cudaMemcpyAsync(bias, src, kVocab * 4, cudaMemcpyHostToDevice, st));
        check(cudaStreamSynchronize(st));
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }
    Result resample_row(int row, const float* src, int32_t& token) override try {
        row -= skipped;
        if (row < 0 || row >= heads) return {Status::Error, "no logits for row"};
        join_logits();
        auto sp = sampling;
        sp.counter += row;
        sp.n_drawn = 0;   // whatever its draft was
        if (src) {
            check(cudaMemcpyAsync(mask, src, kVocab * 4, cudaMemcpyHostToDevice, st));
            sp.logit_bias = mask;
        }
        bk::sample_tokens(a.logits + (size_t) row * kVocab, 1, kVocab, hist_len ? history + row * hist_len : nullptr, hist_len, sp, picks, st);
        check(cudaMemcpyAsync(&token, picks, 4, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }
    Result copy_logits(int row, float* out) override try {
        row -= skipped;
        if (row < 0 || row >= heads) return {Status::Error, "no logits for row"};
        join_logits();
        check(cudaMemcpy(out, a.logits + (size_t) row * kVocab, kVocab * 4, cudaMemcpyDeviceToHost));
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }
    Result row_logprobs(int row, int n, const int32_t* ids, int top, float* out) override try {
        row -= skipped;
        if (row < 0 || n < 1 || row + n > heads || top < 0 || top > bk::kLogprobMaxTop) return {Status::Error, "invalid logprob range"};
        join_logits();
        check(cudaMemcpyAsync(picks, ids, n * 4, cudaMemcpyHostToDevice, st));
        float* const dest = lp + bk::row_logprobs_scratch_floats(n, kVocab);
        bk::row_logprobs(a.logits + (size_t) row * kVocab, n, kVocab, picks, top, dest, lp, st);
        check(cudaMemcpyAsync(out, dest, n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }

    size_t running_bytes() const override {
        return kCards * (state_bytes() + history_bytes() + (draft ? draft->rings(0).bytes : 0)) + (draft ? Drafter::kRecord : 0);
    }
    Result running_state(int64_t p, bool save, core::RunningState& r) override try {
        if (p < 0 || p > m.ctx || (save && !goes_back_to(p))) return {Status::Error, "invalid checkpoint position"};
        if (save) {
            at = p;
            checkpoint(false);
            if (draft) draft->rewind(p);
        }
        r.regions = {{lanes[0].states, state_bytes()}, {lanes[0].history, history_bytes()}};
        r.stream = lanes[0].st;
        r.peer_regions = {{lanes[1].states, state_bytes()}, {lanes[1].history, history_bytes()}};
        r.peer_stream = lanes[1].st;
        r.peer_device = lanes[1].c->id;
        if (draft) {
            r.regions.push_back(draft->rings(0));
            r.peer_regions.push_back(draft->rings(1));
            r.head.resize(Drafter::kRecord);
            draft->record(r.head.data());
        }
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }
    Result running_restored(int64_t p, const uint8_t* head) override try {
        at = state_at = p;
        heads = 0;
        checkpoint(true);
        if (draft) draft->restored(p, head);
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }

    // A parked cache: an entry a layer and card, each card's one key and value head.
    size_t cells_bytes(int64_t p) const override { return (size_t) p * 2 * kCellBytes * cell_layers() * kCards; }
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t p) override try {
        if (p < 0 || p > at) return {Status::Error, "invalid cache position"};
        kv.clear();
        kv.resize(cell_layers() * kCards);
        for (core::ConversationKv& to : kv) {
            to.format = kCellsFormat;
            to.cells = p;
            to.heads = to.page_size = 1;
            to.head_dim = kHeadDim;
            for (auto* buffer : {&to.k, &to.v}) buffer->resize_for_overwrite((size_t) p * kCellBytes);
        }
        return copy_cells(kv, p, [](auto* host, uint8_t* cells, size_t n, cudaStream_t s) { return cudaMemcpyAsync(host, cells, n, cudaMemcpyDeviceToHost, s); });
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }
    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t p) override {
        bool ok = p >= 0 && p <= m.ctx && kv.size() == cell_layers() * kCards;
        for (const auto& k : kv)
            ok = ok && k.format == kCellsFormat && k.cells == p && k.page_size == 1 && k.head_dim == kHeadDim && k.k.size() >= p * kCellBytes && k.v.size() >= p * kCellBytes;
        if (!ok) return {Status::Error, "incompatible cache"};
        return copy_cells(kv, p, [](auto* host, uint8_t* cells, size_t n, cudaStream_t s) { return cudaMemcpyAsync(cells, host, n, cudaMemcpyHostToDevice, s); });
    }
    int64_t kv_bytes() const override { return (int64_t) (cells_bytes(m.ctx) / kCards); }
    std::string info_words() const override {   // the cards hold every expert
        const int64_t routed = std::count(m.geo.block.begin(), m.geo.block.end(), Block::Moe);
        return "kv=fp16 " + program::spill_words({0, routed * kExperts, 0});
    }
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(NemotronModel& m) { return std::make_unique<Session>(m); }

}  // namespace granite::models::nemotron_h
