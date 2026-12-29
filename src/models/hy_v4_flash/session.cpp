// src/models/hy_v4_flash/session.cpp - a Hy4.1-flash conversation on two cards in tensor parallel.
//
// Both cards hold the same bits of the four streams. The launch between two sublayers adds the cards' parts of the last one's
// output and makes what the next one reads; from that each card computes its part with its share of the weights. In a window the
// parts cross between the cards inside the kernels, on words that are zero until they arrive (kernels.hpp).
//
// The n-gram table stays on the drive. A window's kernels start while its rows are read, and those that need rows wait for the
// host's word that they are there: the first n-gram layer's first, then the others'.
//
// A sliding layer's cache is a ring and a sparse layer's holds every position, so going back a few hundred positions is a change of
// position; further back a checkpoint brings the rings again.
#include "granite/core/card_pair.hpp"
#include "granite/core/checkpoint_regions.hpp"
#include "granite/core/conversation_cache.hpp"
#include "granite/core/diag.hpp"
#include "granite/core/graph.hpp"
#include "granite/core/stage_clock.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/log.hpp"
#include "granite/model/batch_window.hpp"
#include "granite/platform/memory.hpp"
#include "granite/program/expert_spill.hpp"
#include "models/hy_v4_flash/drafter.hpp"
#include "models/hy_v4_flash/model.hpp"
#include "models/hy_v4_flash/prompt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <set>

namespace granite::models::hy_v4_flash {
namespace bk = granite::kernels;
namespace {

using model::Result;
using model::Status;
using Card = HyModel::Card;

constexpr const char* kTag = "granite hy_v4_flash";
constexpr int kHalf = kVocab / kCards;
constexpr int kTypeQ4K = 12;                // the one type whose product reads a row's sums
constexpr int kCellsFormat = 600;           // a parked cache's rows: a sparse layer's
constexpr int kPage = kPool * kTileRows;    // positions behind one tile of pool keys
constexpr int kGoBack = kRing - kWindow;    // positions a ring can go back by
constexpr int kBasinHot = 32768;            // resident sparse-cache positions per layer at most

// --profile: the stages a window's stamps close on each card. One that begins with a wait for the other card holds the wait.
enum Stage { sStreams, sFetch, sNgrams, sOpen, sSliding, sQueries, sScore, sPick, sRead, sValues, sAttnOut, sDense, sExpOpen, sChoose, sExpIn, sExpOut, sClose, sHead, sStages };
const std::vector<std::string> kStageNames{"streams", "fetch", "n-grams", "attn-open", "sliding", "queries", "score", "pick", "read", "values", "attn-out",
                                           "dense", "experts-open", "choose", "experts-in", "experts-out", "experts-close", "head"};
constexpr int kStamps = 640, kEvery = 200;

struct Lane {
    Card* c = nullptr;
    cudaStream_t st = nullptr;
    // of a window
    int32_t* tokens = nullptr;
    Place* at = nullptr;
    float *h = nullptr, *post = nullptr, *sums = nullptr;   // the streams, and what the launches on them leave each other
    uint32_t* arrived = nullptr;
    uint16_t* rows = nullptr;                               // the n-gram layers' table rows
    int32_t* valid = nullptr;
    uint16_t* b = nullptr;                                  // what a sublayer reads, in both forms
    Act8 q;
    uint16_t* own = nullptr;                                // the card's part of a sublayer's output
    Opened opened;
    SparseWork sparse;
    Act8 heads;
    uint16_t* hidden = nullptr;                             // the dense block's
    ExpertWork experts;
    // the words the other card writes, by what they carry
    uint32_t *embd_words = nullptr, *attn_words = nullptr, *ffn_words = nullptr, *sum_words = nullptr, *ngram_words[kEngramLayers] = {};
    WindowRows window;                 // window_open's
    uint32_t* told = nullptr;          // window_heads'
    // of the conversation, by layer of a kind
    std::vector<WindowTile*> rings;
    std::vector<SparseCache> caches;
    float* tails = nullptr;                                 // the caches' `tail`, layer after layer
    float* logits = nullptr;                                // the first card: whole rows; the second: its half of the vocabulary
    int32_t* lists = nullptr;                               // a window's candidates (sample_part): the first card's hold both cards'

    Act8 act8(size_t rows, int width) {
        Act8 a;
        a.q = c->take<int8_t>(rows * width);
        a.s = c->take<float>(rows * (width / kUnit));
        a.sum = c->take<float>(rows * (width / kUnit));
        return a;
    }
    template <class V>
    V* zeros(size_t n) {
        V* const v = c->take<V>(n);
        check(cudaMemsetAsync(v, 0, n * sizeof(V), st));
        return v;
    }
    // A word that is not zero has arrived.
    uint32_t* words(size_t n) { return zeros<uint32_t>(n); }
    void allocate(int64_t positions, bool basin, uint8_t* cold, int hot, size_t layer_bytes) {
        constexpr int kMostHeads = kHeadsWide / kCards, kSparse = kHeadsSparse / kCards;
        tokens = c->take<int32_t>(kRows);
        at = c->take<Place>(1);
        h = c->take<float>((size_t) kRows * kStreams * kEmbd);
        post = c->take<float>((size_t) kRows * kStreams);
        sums = c->take<float>(kStreamFloats);
        arrived = words(kStreamCounts);
        rows = c->take<uint16_t>((size_t) kEngramLayers * kRows * kEngramIn);
        valid = c->take<int32_t>(kRows);
        b = c->take<uint16_t>((size_t) kRows * kEmbd);
        q = act8(kRows, kEmbd);
        own = c->take<uint16_t>((size_t) kRows * kEmbd);
        opened = {c->take<float>((size_t) kRows * kQueryRank), c->take<float>((size_t) kRows * kKeyRow), c->take<float>((size_t) kRows * kMostHeads * kHeadDim),
                  c->take<float>((size_t) kRows * kIndexDim)};
        heads = act8(kRows, kMostHeads * kHeadDim);
        hidden = c->take<uint16_t>((size_t) kRows * (kDenseFf / kCards));
        sparse.codes = c->take<int8_t>((size_t) kRows * kSparse * kLatent);
        sparse.scale = c->take<float>((size_t) kRows * kSparse * kKeyGroups);
        sparse.turned = c->take<uint16_t>((size_t) kRows * kSparse * kRope);
        sparse.index = c->take<int8_t>((size_t) kRows * kIndexHeads * kIndexDim);
        sparse.index_scale = c->take<float>((size_t) kRows * kIndexHeads * (kIndexDim / kUnit));
        sparse.index_weight = c->take<float>((size_t) kRows * kIndexHeads);
        sparse.pools = positions / kPool;
        sparse.scores = c->take<float>((size_t) kRows * sparse.pools);
        sparse.picked = c->take<int32_t>((size_t) kRows * (kPools + 1));
        sparse.means = c->take<uint16_t>((size_t) kRows * kSparseParts * kSparse * kLatent);
        sparse.parts = c->take<float>((size_t) kRows * kSparseParts * kSparse * 2);
        experts.scores = c->take<float>((size_t) kRows * kExperts);
        experts.input = words((size_t) kRows * kCards * kLatentWords);
        experts.shared = act8(kRows, kFfShare);
        experts.plan = c->take<Plan>(1);
        experts.hidden = act8((size_t) kRows * kUsed * kPass, kFfShare);
        experts.parts = c->take<float>((size_t) kRows * kUsed * kExpertWidth);
        experts.made = words(kOutParts);
        experts.sum = c->take<float>((size_t) kRows * (kExpertWidth / 2));
        experts.shared_sum = c->take<float>((size_t) kRows * kEmbd);
        sum_words = words((size_t) kRows * (kExpertWidth / 4));
        for (uint32_t** w : {&embd_words, &attn_words, &ffn_words}) *w = words((size_t) kRows * kEmbd / 2);
        window = {act8(kRows, kQueryRank), c->take<float>((size_t) kRows * kLatent), c->take<float>(kWindowSquares), words(4)};
        told = words(window_words(kMostHeads));
        for (uint32_t*& w : ngram_words) w = words((size_t) kRows * (kStreams + 1) * kEmbd / 2);
        // The heads read whole tiles and pools: a row that nobody has written yet has the probability zero, which gives zero under a finite scale only.
        int sparse = 0;
        for (const LayerWeights& w : c->layers) {
            if (w.window) {
                rings.push_back(zeros<WindowTile>(kRing / kTileRows));
            } else {
                SparseCache cache;
                if (basin) {
                    cache.latent = c->take<int8_t>((size_t) hot * kLatent);
                    cache.scale = zeros<uint16_t>((size_t) hot * kKeyGroups);
                    cache.rope = c->take<uint16_t>((size_t) hot * kRope);
                    cache.pools = c->take<PoolTile>((size_t) hot / kPage);
                    cache.basin = {cold + (size_t) sparse * layer_bytes, hot, (int32_t) positions};
                } else {
                    cache = {c->take<int8_t>((size_t) positions * kLatent), zeros<uint16_t>((size_t) positions * kKeyGroups),
                             c->take<uint16_t>((size_t) positions * kRope), c->take<PoolTile>((size_t) positions / kPage), nullptr, {}};
                }
                caches.push_back(cache);
                ++sparse;
            }
        }
        tails = c->take<float>(caches.size() * kTailFloats);
        for (size_t i = 0; i < caches.size(); ++i) caches[i].tail = tails + i * kTailFloats;
    }
    static constexpr size_t kTailFloats = (size_t) kTail * 2 * kIndexDim;
};

class Session final : public model::ModelSession {
    HyModel& m;
    Lane lanes[kCards];
    Lane& a;                           // the first card's: the logits and the draws
    cudaStream_t st;
    core::PairWords words;
    uint32_t* abort = nullptr;         // what ends every wait of the kernels: host memory
    int64_t positions = 0;             // of the sparse layers' caches: whole pages
    uint8_t* basin_cold = nullptr;     // mapped device pointer to one shared host backing
    void* basin_host = nullptr;        // owning host allocation, shared by both cards
    size_t basin_layer_bytes = 0;
    int basin_hot = 0;
    float *bias, *mask, *lp;
    int32_t* picks;
    int32_t* history = nullptr;
    int hist_len = 0;
    int heads = 0, skipped = 0;        // the last window's rows with logits, and those before them
    int row_lists = 0, list_len = 0;   // the lists of a row, both cards'; the entries of the last window's
    int apart = 0;                     // the last window's rows whose second half of the logits is on the second card alone
    cudaEvent_t picked = nullptr;      // a window's picks are in host memory
    int64_t at = 0, top = 0;           // the conversation's position; the one after the last the caches were written at
    std::vector<int32_t> text;         // the token at each position before `at`, from `known` on
    Pictures pictures;                 // among them
    int64_t known = 0;
    int64_t tail_from = 0, tail_top = 0;   // the tails hold the positions from tail_from on, the last kTail before tail_top
    bk::SamplerParams sampling;
    bool biased = false;
    // the host's memory that the n-gram layers' rows come through (EngramFeed)
    uint16_t* feed_rows = nullptr;
    int32_t* feed_valid = nullptr;
    uint32_t* feed_ready = nullptr;
    uint32_t turn = 0;
    std::vector<uint32_t> wanted;
    std::array<std::array<cudaEvent_t, kCards>, kFeedSlots> passed{};   // a slot's window has run
    std::vector<uint8_t> seen[kCards];   // --diag-tp-check: a card's bytes read back
    core::StageClock clock;
    using Shape = std::vector<uint64_t>;
    using Graphs = std::array<core::CapturedGraph, kCards>;
    model::GraphLru<Graphs> graphs{4 * kRows};
    std::set<Shape> direct;              // shapes that have run once
    bool room = true;                    // for more graphs
    std::FILE* dumped = nullptr;         // --diag-dump
    std::unique_ptr<PromptPass> prompts;
    std::unique_ptr<Drafter> draft;      // null when windows hold no drafts
    double once = 0;                     // ms of the last decode_window that went into graphs

    // Each card in turn, its device current; the first card's is current after.
    template <class Fn>
    void each(Fn&& f) {
        for (int i : {1, 0}) {
            check(cudaSetDevice(lanes[i].c->id));
            f(lanes[i]);
        }
    }
    void mark(Lane& l, int stage) {
        if (clock.on()) clock.stamp(l.c->index, stage, l.st);
    }
    // --diag-dump: the first card's streams h of n rows, after what the file holds: a line of JSON (their name as llama.cpp's graph
    // has it, sizes, position), then the values.
    void dump(const char* name, int layer, int n) {
        if (!dumped) return;
        check(cudaStreamSynchronize(a.st));
        write(name, layer, a.h, n, at);
    }
    void write(const char* name, int layer, const float* h, int n, int64_t at) {
        std::vector<float> v((size_t) n * kStreams * kEmbd);
        check(cudaMemcpy(v.data(), h, v.size() * 4, cudaMemcpyDeviceToHost));
        std::fprintf(dumped, "{\"name\": \"%s-%d\", \"ne\": [%d, %d, %d, 1], \"type\": \"f32\", \"pos\": %lld}\n", name, layer, kEmbd, kStreams, n, (long long) at);
        if (std::fwrite(v.data(), 4, v.size(), dumped) != v.size()) throw std::runtime_error("--diag-dump: the write failed");
    }

    // The graphs of a window's shape, null while there are none: its first window runs direct, which also loads its kernels, and its
    // second is captured. A kernel starts sooner after the one before in a graph than on a stream.
    template <class Fn>
    Graphs* graphs_of(const Shape& shape, Fn&& body) {
        auto* of = graphs.find(shape);
        if (!of && room && !direct.insert(shape).second) {
            const auto from = std::chrono::steady_clock::now();
            of = capture(shape, body);
            once += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        }
        return of;
    }
    // Both cards' graphs of `body` at once; none, and none after them, when the driver has no memory for them.
    template <class Fn>
    Graphs* capture(const Shape& shape, Fn&& body) {
        Graphs made;
        std::string err;
        const auto on = [&](bool ok) {
            if (!ok) throw std::runtime_error("a window's graph: " + err);
        };
        try {
            each([&](Lane& l) { on(made[l.c->index].begin(l.st, err)); });
            body();
            each([&](Lane& l) { on(made[l.c->index].close(l.st, err)); });
        } catch (...) {
            each([&](Lane& l) {   // of a stream that records nothing: an error, and no graph
                cudaGraph_t dropped = nullptr;
                cudaStreamEndCapture(l.st, &dropped);
                if (dropped) cudaGraphDestroy(dropped);
            });
            throw;
        }
        each([&](Lane& l) { room = room && made[l.c->index].build(err); });
        if (room) return &graphs.insert(shape, std::move(made));
        log::warn(kTag, "%s: windows of new shapes run without graphs", err.c_str());
        return nullptr;
    }

    void run(const Graphs& of) {
        std::string err;
        each([&](Lane& l) {
            if (!of[l.c->index].launch(l.st, err)) throw std::runtime_error("a window's graph: " + err);
        });
    }

    // The words that `of` picks in a lane, this card's and the other's.
    Link link(Lane& l, uint32_t* Lane::*of) { return {lanes[1 - l.c->index].*of, l.*of}; }

    // What the sublayer before layer k's attention (`ffn`: before its feed-forward block) left for the streams.
    Update left(Lane& l, int k, bool ffn) {
        Update u;
        if (ffn) {
            u.own = l.own, u.link.from = l.attn_words, u.norm = l.c->layers[k].attn_post_norm;
        } else if (k == 0) {
            u.tokens = l.tokens, u.embd = l.c->embd, u.first = l.c->index * kHalf, u.link = link(l, &Lane::embd_words);
        } else {
            u.own = l.own, u.link.from = l.ffn_words, u.norm = l.c->layers[k - 1].ffn_post_norm;
            if (k > 1) u.done = l.sum_words;
        }
        return u;
    }
    static Act8 without_sums(Act8 q) {
        q.sum = nullptr;
        return q;
    }
    void step(Lane& l, const Update& u, const Read& r, int T) {
        streams(l.h, l.post, u, r, T, l.sums, l.arrived, abort, l.st);
        mark(l, sStreams);
    }
    // The launches of a window of T rows, the last `head` of them up to their logits. Both cards make a launch that waits for the other
    // card before either makes the next: a launch may block while its card runs, and what that card waits for must be on its way.
    void launch(int T, int head) {
        for (int k = 0; k < kLayers; ++k) {
            const int ngrams = m.geo.engram[k];
            if (ngrams >= 0) {
                each([&](Lane& l) {
                    const LayerWeights& w = l.c->layers[k];
                    if (ngrams < 2) {
                        engram_fetch({feed_rows, feed_valid, feed_ready}, l.at, ngrams == 0, T, l.rows, l.valid, abort, l.st);
                        mark(l, sFetch);
                    }
                    engram_open(w.ngrams, l.c->index, l.rows + (size_t) ngrams * kRows * kEngramIn, l.valid, T, {lanes[1 - l.c->index].ngram_words[ngrams], l.ngram_words[ngrams]}, l.st);
                });
                each([&](Lane& l) {
                    engram_add(l.c->layers[k].ngrams, l.h, l.post, left(l, k, false), {{nullptr, l.ngram_words[ngrams]}, {}}, l.valid, T, l.sums, l.arrived, abort, l.st);
                    mark(l, sNgrams);
                });
                dump("engram_out", k, T);
            }
            each([&](Lane& l) {
                const LayerWeights& w = l.c->layers[k];
                step(l, ngrams >= 0 ? Update{} : left(l, k, false), {w.attn_mix, kMixes, w.attn_norm, l.b, w.head.gate.type == kTypeQ4K ? l.q : without_sums(l.q)}, T);
            });
            if (k > 0 && ngrams < 0) dump("l_out", k - 1, T);
            each([&](Lane& l) { attention(l, l.c->layers[k], T, draft ? draft->work(l.c->index, k, l.sparse) : l.sparse); });
            each([&](Lane& l) {
                const LayerWeights& w = l.c->layers[k];
                step(l, left(l, k, true), {w.ffn_mix, kMixes, w.ffn_norm, l.b, k ? without_sums(l.q) : Act8{}}, T);
            });
            dump("hc_attn_out", k, T);
            if (k == 0) {
                each([&](Lane& l) {
                    dense_in(l.c->layers[k].dense, l.b, T, l.hidden, l.st);
                    dense_out(l.c->layers[k].dense, l.hidden, T, l.own, link(l, &Lane::ffn_words), l.st);
                    mark(l, sDense);
                });
                continue;
            }
            each([&](Lane& l) {
                experts_open(l.c->layers[k].experts, l.c->index, l.b, T, l.experts, l.st);
                mark(l, sExpOpen);
                experts_choose(l.c->layers[k].experts, l.q, T, l.experts, l.st);
                mark(l, sChoose);
            });
            each([&](Lane& l) {
                experts_in(l.c->layers[k].experts.in, T, l.experts, abort, l.st);
                mark(l, sExpIn);
                experts_out(l.c->layers[k].experts, l.c->index, T, l.experts, l.st);
                mark(l, sExpOut);
            });
            each([&](Lane& l) {
                experts_close(l.c->layers[k].experts, T, l.experts, l.own, link(l, &Lane::ffn_words), abort, l.st);
                mark(l, sClose);
            });
        }
        each([&](Lane& l) { step(l, left(l, kLayers, false), {l.c->out_mix, kStreams, l.c->output_norm, draft ? draft->states(l.c->index) : nullptr, without_sums(l.q)}, T); });
        dump("l_out", kLayers - 1, T);
        if (head) each([&](Lane& l) {
            const size_t from = (size_t) (T - head);
            head_rows(l.c->output, {l.q.q + from * kEmbd, l.q.s + from * (kEmbd / kUnit), nullptr}, head, l.logits, l.c->index ? kHalf : kVocab, l.st);
            mark(l, sHead);
        });
    }
    void attention(Lane& l, const LayerWeights& w, int T, const SparseWork& sparse) {
        const Opened& o = l.opened;
        if (w.window) window_open(w.latent, l.b, l.at, T, l.rings[w.cache], l.window, abort, l.st);
        else attention_open(w.latent, w.index.key, w.head.gate, 0, l.b, l.q, T, o, l.st);
        mark(l, sOpen);
        const Act8 out = w.head.out.type == kTypeQ4K ? l.heads : without_sums(l.heads);
        if (w.window) {
            window_heads(w.head, w.heads, l.window.q, l.q, l.at, T, l.rings[w.cache], out, l.told, abort, l.st);
            mark(l, sSliding);
        } else {
            const SparseCache& c = l.caches[w.cache];
            sparse_open(w.latent, w.head, w.index, w.heads, o, l.b, l.at, T, c, sparse, l.st);
            mark(l, sQueries);
            sparse_score(l.at, T, c, sparse, l.st);
            mark(l, sScore);
            sparse_pick(l.at, 0, T, sparse, l.st);
            mark(l, sPick);
            sparse_heads(w.head.gate, w.heads, l.q, l.at, T, c, sparse, o.gate, l.st);
            mark(l, sRead);
            sparse_values(w.head, w.heads, o.gate, T, sparse, out, l.st);
            mark(l, sValues);
        }
        attention_out(w.head.out, w.heads, out, T, l.own, link(l, &Lane::attn_words), l.st);
        mark(l, sAttnOut);
    }

    // The table rows of a window's tokens, the first n-gram layer's before the others', into the slot of the window; the kernels are told as
    // they come. When the drive fails, the kernels are told to wait no more.
    void feed(const int32_t* ids, int T, int slot) {
        std::string err;
        wanted.resize((size_t) kEngramLayers * T * kEngramRows);
        for (int t = 0; t < T; ++t) {
            const auto before = [&](int back) { return at + t - back < 0 ? -1 : t >= back ? ids[t - back] : text[(size_t) (at + t - back)]; };
            for (int e = 0; e < kEngramLayers; ++e)
                feed_valid[slot * kRows + t] = m.hash.rows(e, ids[t], before(1), before(2), wanted.data() + ((size_t) e * T + t) * kEngramRows);
        }
        uint16_t* const to = feed_rows + (size_t) slot * kEngramLayers * kRows * kEngramIn;
        const auto told = [&](bool others) { std::atomic_ref<uint32_t>(feed_ready[2 * slot + others]).store(turn, std::memory_order_release); };
        bool ok = m.table.start(wanted.data(), wanted.size(), (size_t) T * kEngramRows, to, err) && m.table.wait_part(0, err);
        if (ok) told(false), ok = m.table.wait(err);
        if (ok) return told(true);
        std::atomic_ref<uint32_t>(*abort).store(1, std::memory_order_release);
        each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
        throw std::runtime_error(err);
    }

    // T rows from `at` on, the last `head` up to their logits. With `lists`, how those are drawn, the head leaves each half's candidates in
    // place of whole rows. Nothing waits for the cards here.
    void forward(const int32_t* ids, int T, int head, const bk::SamplerParams* lists = nullptr) {
        const uint64_t shape = (uint64_t) T | (uint64_t) head << 8;
        if (++turn == 0) ++turn;
        const int slot = (int) (turn % kFeedSlots);
        for (cudaEvent_t e : passed[(size_t) slot]) check(cudaEventSynchronize(e));
        const Place place{(int32_t) at, turn, pictures.shift(at), pictures.at(at / kPool * kPool)};
        if (clock.on()) clock.record((int) shape);
        each([&](Lane& l) {
            mark(l, -1);
            check(cudaMemcpyAsync(l.tokens, ids, (size_t) T * 4, cudaMemcpyHostToDevice, l.st));
            check(cudaMemcpyAsync(l.at, &place, sizeof place, cudaMemcpyHostToDevice, l.st));
        });
        const auto body = [&] { launch(T, head); };
        if (const Graphs* of = clock.on() || dumped ? nullptr : graphs_of({shape}, body)) {
            run(*of);
            feed(ids, T, slot);
        } else {   // a launch may block until the card is idle: nothing on it may wait for this thread
            feed(ids, T, slot);
            body();
        }
        list_len = lists ? bk::sampler_part_entries(*lists, kVocab) : 0;
        if (head) each([&](Lane& l) { gather(l, head, lists); });
        each([&](Lane& l) { check(cudaEventRecord(passed[(size_t) slot][l.c->index], l.st)); });
        heads = head;
        apart = lists ? head : 0;
        text.insert(text.end(), ids, ids + T);
        if (draft) draft->window(at, T);
        advance(T);
        if (!head && (clock.on() || m.tp_check)) finished(shape, T);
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
            check(cudaEventRecord(l.c->events[0], l.st));
        } else {
            if (lists) bk::sample_part(l.logits, kVocab, head, kHalf, 0, kVocab, *lists, l.lists, row_lists, 0, l.st);
            check(cudaStreamWaitEvent(l.st, lanes[1].c->events[0]));
        }
    }
    // Waits for the cards after a window of n rows.
    void finished(uint64_t shape, int n) {
        each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
        given_up();
        if (clock.on()) clock.collect((int) shape, n, kTag, kEvery);
        if (!m.tp_check) return;
        const size_t bytes = (size_t) n * kStreams * kEmbd * 4;
        for (int i : {1, 0}) {
            seen[i].resize(bytes);
            check(cudaSetDevice(lanes[i].c->id));
            check(cudaMemcpy(seen[i].data(), lanes[i].h, bytes, cudaMemcpyDeviceToHost));
        }
        const auto d = std::mismatch(seen[0].begin(), seen[0].end(), seen[1].begin()).first;
        if (d != seen[0].end())
            throw std::runtime_error("tensor parallelism: the cards' streams differ at byte " + std::to_string(d - seen[0].begin()) + " before position " + std::to_string(at));
    }
    void given_up() const {
        if (words.aborted()) throw std::runtime_error("a wait of the cards timed out");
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

    // The conversation goes on at `p`: at its end, a little before it, or from the start.
    Result begin(const int32_t* ids, int n, int64_t p) {
        if (!ids || p < 0 || n <= 0 || p > m.ctx - n) return {Status::Refused, "invalid token range or context exhausted"};
        if (std::any_of(ids, ids + n, [](int32_t t) { return t < 0 || t >= kVocab; })) return {Status::Refused, "invalid token id"};
        if (words.aborted()) return {Status::Error, "a pass has failed"};   // the caches are not to be trusted
        if (p && !goes_back_to(p)) return {Status::Refused, "restore the caches before changing position"};
        if (!p) {
            top = known = tail_from = tail_top = 0;
            if (draft) draft->window(0, 0);
        } else if (p < at && !tail_holds(p)) {   // p starts a pool, and what the tails held is not before it
            tail_from = tail_top = p;
        }
        at = p;
        text.resize((size_t) p);
        pictures.rewind(p);
        check(cudaSetDevice(a.c->id));
        return {};
    }

    // Rows from `at` on through the prompt's kernels.
    void read(PromptRead& p) {
        p.pos = at, p.pictures = &pictures;
        for (int i = 1; i < kNgram; ++i) p.before[i - 1] = at >= i ? text[(size_t) (at - i)] : -1;
        if (draft) draft->window(0, 0);
        const int n = prompts->run(p);
        given_up();
        text.insert(text.end(), p.tokens, p.tokens + n);
        advance(n);
    }

    void advance(int n) {
        at += n;
        top = std::max(top, at);
        tail_top = std::max(tail_top, at);
    }
    bool tail_holds(int64_t p) const { return p / kPool * kPool >= std::max(tail_from, tail_top - kTail); }

    // A parked cache is the first card's, the second's being the same; a layer's pool keys go by whole tiles.
    struct Part {
        core::ConversationBuffer core::ConversationKv::*buffer;
        size_t bytes;                  // a position
        uint8_t* (*of)(const SparseCache&);
        int kind;                      // the field's offset in a BasinKV host row
    };
    static constexpr size_t kPoolBytes = sizeof(PoolTile) / kPage;
    static constexpr Part kParts[] = {{&core::ConversationKv::k, kLatent, [](const SparseCache& c) { return (uint8_t*) c.latent; }, 0},
                                      {&core::ConversationKv::v, kRope * 2, [](const SparseCache& c) { return (uint8_t*) c.rope; }, 1},
                                      {&core::ConversationKv::k_scale, kKeyGroups * 2, [](const SparseCache& c) { return (uint8_t*) c.scale; }, 2},
                                      {&core::ConversationKv::v_scale, kPoolBytes, [](const SparseCache& c) { return (uint8_t*) c.pools; }, 3}};
    static_assert(sizeof(PoolTile) % kPage == 0);
    static constexpr size_t kCellBytes = kLatent + kRope * 2 + kKeyGroups * 2 + kPoolBytes;
    static int64_t pages(int64_t p) { return (p + kPage - 1) / kPage * kPage; }
    static uint8_t* basin_part(const SparseCache& c, int kind) {
        const size_t n = (size_t) (c.basin.cells - c.basin.near);
        const size_t scale = n * kLatent;
        const size_t rope = scale + n * kKeyGroups * 2;
        const size_t pools = rope + n * kRope * 2;
        return c.basin.cold + (kind == 0 ? 0 : kind == 1 ? rope : kind == 2 ? scale : pools);
    }
    // copy(host, cells, bytes) for the first `cells` positions of every sparse layer's cache on a card.
    template <class Kv, class Copy>
    void copy_cells(Lane& l, Kv& kv, int64_t cells, Copy&& copy) {
        for (size_t i = 0; i < kv.size(); ++i) {
            const SparseCache& c = l.caches[i];
            for (const Part& part : kParts) {
                const int64_t hot = c.basin.cold ? std::min<int64_t>(cells, c.basin.near) : cells;
                (kv[i].*part.buffer).visit(0, (size_t) hot * part.bytes, [&, to = part.of(c)](auto* host, size_t n, size_t off) {
                    check(copy(host, to + off, n, l.st));
                    return true;
                });
                if (hot < cells && c.basin.cold) {
                    (kv[i].*part.buffer).visit((size_t) hot * part.bytes, (size_t) (cells - hot) * part.bytes,
                                               [&, to = basin_part(c, part.kind)](auto* host, size_t n, size_t off) {
                                                   check(copy(host, to + off, n, l.st));
                                                   return true;
                                               });
                }
            }
        }
        check(cudaStreamSynchronize(l.st));
    }
    size_t ring_bytes() const { return kRing / kTileRows * sizeof(WindowTile); }
    size_t tail_bytes() const { return a.caches.size() * Lane::kTailFloats * 4; }
    /// What a checkpoint keeps on the host: how far the caches and the tails go, the two tokens before its position, and the pictures.
    struct Head {
        int64_t top, tail_from, tail_top;
        int32_t before[kNgram - 1], n_pictures;
        Pictures::Block pictures[Pictures::kMost];
    };

public:
    explicit Session(HyModel& model) : m(model), a(lanes[0]), st(m.cards[0].stream) {
        const int devices[2] = {m.cards[0].id, m.cards[1].id};
        std::string err;
        if (!words.init(devices, err)) throw std::runtime_error(err);
        abort = words.of(0).abort;
        const int own = bk::sampler_part_lists(kHalf);
        row_lists = kCards * own;
        positions = pages(m.ctx);
        if (m.basin) {
            basin_hot = (int) std::min<int64_t>(positions / 2, kBasinHot);
            basin_hot = basin_hot / kPage * kPage;
            const BasinKV layout{nullptr, basin_hot, (int32_t) positions};
            basin_layer_bytes = layout.cold_bytes();
            const int sparse_layers = (int) std::count_if(m.cards[0].layers.begin(), m.cards[0].layers.end(), [](const LayerWeights& w) { return !w.window; });
            const size_t total = (size_t) sparse_layers * basin_layer_bytes;
            bool known = false;
            const uint64_t budget = platform::ram_budget(&known);
            if (known && total > budget) throw std::runtime_error("BasinKV needs " + std::to_string(total >> 20) + " MiB of pinned RAM, only " +
                                                                  std::to_string(budget >> 20) + " MiB available after the RAM reserve");
            check(cudaSetDevice(m.cards[0].id));
            if (cudaHostAlloc(&basin_host, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(reinterpret_cast<void**>(&basin_cold), basin_host, 0) != cudaSuccess) {
                if (basin_host) cudaFreeHost(basin_host), basin_host = nullptr;
                throw std::runtime_error("cannot pin BasinKV's " + std::to_string(total >> 20) + " MiB of host memory");
            }
            std::memset(basin_host, 0, total);
            log::info(kTag, "BasinKV: %zu MiB pinned for both cards, %d resident positions/layer", total >> 20, basin_hot);
        }
        for (int i : {0, 1}) {
            lanes[i].c = &m.cards[i];
            lanes[i].st = m.cards[i].stream;
        }
        each([&](Lane& l) {
            l.allocate(positions, m.basin, basin_cold, basin_hot, basin_layer_bytes);
            l.c->event();
            l.logits = l.c->take<float>((size_t) kRows * (l.c->index ? kHalf : kVocab));
            l.lists = l.c->take<int32_t>((size_t) kRows * (l.c->index ? own : row_lists) * bk::kSamplerNarrowMax * 2);
            for (auto& slot : passed) slot[(size_t) l.c->index] = l.c->event();
        });
        for (int i : {0, 1}) {
            ExpertWork& k = lanes[i].experts;
            k.input_link = {lanes[1 - i].experts.input, k.input};
            k.sum_link = link(lanes[i], &Lane::sum_words);
        }
        each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });   // the other card writes the words on its own stream
        const auto shared = [](auto*& p, size_t n) {
            check(cudaHostAlloc(&p, n * sizeof *p, cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(p, 0, n * sizeof *p);
        };
        shared(feed_rows, (size_t) kFeedSlots * kEngramLayers * kRows * kEngramIn);
        shared(feed_valid, (size_t) kFeedSlots * kRows);
        shared(feed_ready, (size_t) kFeedSlots * 2);
        bias = a.c->take<float>(kVocab);
        mask = a.c->take<float>(kVocab);
        lp = a.c->take<float>(bk::row_logprobs_scratch_floats(kRows, kVocab) + kRows * bk::kLogprobStride);
        picks = a.c->take<int32_t>(kRows);
        history = a.c->take<int32_t>((size_t) kRows * model::kMostHistory);
        check(cudaEventCreateWithFlags(&picked, cudaEventDisableTiming));
        if (core::diagnostics().profile) {
            std::vector<bool> waits(sStages, false);
            waits[sFetch] = true;
            if (!clock.init({devices[0], devices[1]}, kStageNames, waits, kStamps, err)) throw std::runtime_error(err);
        }
        if (!m.dump.empty()) {
            dumped = std::fopen((m.dump + "/hy_v4_flash.bin").c_str(), "wb");
            if (!dumped) throw std::runtime_error("--diag-dump: cannot write in " + m.dump);
        }
        PromptSide sides[kCards];
        for (int i : {0, 1}) sides[i] = {lanes[i].c, lanes[i].sums, lanes[i].arrived, &lanes[i].rings, &lanes[i].caches};
        PromptPass::Dump to;
        if (dumped) to = [this](const char* name, int layer, const float* h, int n, int64_t pos) { write(name, layer, h, n, pos); };
        prompts = std::make_unique<PromptPass>(m, sides, positions, abort, std::move(to));
        if (m.spec) {
            DraftSide by[kCards];
            for (int i : {0, 1}) {
                const Lane& l = lanes[i];
                by[i] = {l.c, l.opened, l.sparse, l.q, l.heads, l.b, l.own, l.embd_words, l.attn_words, l.ffn_words, &l.caches};
            }
            draft = std::make_unique<Drafter>(m, by, abort);
        }
    }
    ~Session() override {
        for (Lane& l : lanes)
            if (l.st) cudaStreamSynchronize(l.st);
        for (void* p : {(void*) feed_rows, (void*) feed_valid, (void*) feed_ready})
            if (p) cudaFreeHost(p);
        if (picked) cudaEventDestroy(picked);
        if (dumped) std::fclose(dumped);
        if (clock.on()) clock.report(kTag), prompts->report();
        if (draft) draft->report();
        if (basin_host) cudaFreeHost(basin_host);
    }

    // Back from `top`, the rings still hold what a row reads, and `tail` the start of the pool that the row at p is in.
    bool goes_back_to(int64_t p) const override {
        return p == at || (p < at && p >= top - kGoBack && (!known || p >= known + kNgram - 1) && (p % kPool == 0 || tail_holds(p)));
    }
    bool reads_ahead() const override { return true; }
    bool takes_guess() const override { return true; }
    int prompt_tail_rows() const override { return kRows; }
    double once_ms() const override { return once; }
    int max_window() const override { return draft ? m.spec : 1; }
    bool copy_drafts() const override { return draft != nullptr; }

    Result draft_begin(int32_t anchor, int64_t pos, int n) override try {
        if (!draft) return {Status::NotImplemented, "this start has no drafter"};
        const int rows = draft->begin(anchor, pos, pictures.shift(pos), n);
        if (!rows) return {};
        const auto body = [&] { draft->launch(rows); };
        if (const Graphs* of = draft->timed() ? nullptr : graphs_of({1ull << 32 | (uint64_t) rows}, body)) run(*of);
        else body();
        draft->launched(rows);
        return {};
    } catch (const std::exception& e) { return {Status::Error, std::string("the drafter: ") + e.what()}; }
    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override try {
        n = 0;
        if (!draft) return {Status::NotImplemented, "this start has no drafter"};
        n = draft->end(ids, conf, max_n);
        given_up();
        return {};
    } catch (const std::exception& e) { return {Status::Error, std::string("the drafter: ") + e.what()}; }

    Result prefill_chunk(const model::PrefillRequest& r) override try {
        if (auto z = begin(r.tokens, r.n_tokens, r.pos); !z.ok()) return z;
        if (r.n_tokens >= PromptPass::kFewest) {
            PromptRead p;
            p.tokens = r.tokens, p.n = r.n_tokens, p.progress = r.progress, p.stop = r.stop;
            read(p);
            return {};
        }
        for (int i = 0, n; i < r.n_tokens; i += n) {
            n = std::min(kRows, r.n_tokens - i);
            forward(r.tokens + i, n, 0);
            if (r.progress) r.progress(i + n);
            if (r.stop && r.stop()) break;
        }
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }

    // --vision
    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override try {
        std::string err;
        if (m.images.encode(data, bytes, rows, n_rows, grid, err)) return {};
        return {Status::Error, err};
    } catch (const std::exception& e) { return {Status::Error, std::string("a picture: ") + e.what()}; }
    Result prefill_embeddings(const float* rows, int n, int64_t pos, model::ImageGrid grid) override try {
        if (m.image_pad < 0) return {Status::Refused, "started without --vision"};
        if (!rows || n < 1 || grid.nx < 1 || (int64_t) grid.nx * grid.ny != n) return {Status::Refused, "invalid picture rows"};
        if (pictures.count(pos) >= Pictures::kMost)
            return {Status::Refused, "a conversation has at most " + std::to_string(Pictures::kMost) + " pictures"};
        const std::vector<int32_t> pads((size_t) n, m.image_pad);
        if (auto z = begin(pads.data(), n, pos); !z.ok()) return z;
        pictures.add(pos, n, grid.nx);
        PromptRead p;
        p.tokens = pads.data(), p.n = n, p.picture = rows;
        read(p);
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }

    Result decode_window(const model::DecodeRequest& r) override try {
        if (r.n_tokens > kRows && (r.ahead || r.row_tokens)) return {Status::Refused, "more rows than a window holds"};   // only the last one's pick
        if (r.history && r.history_len > model::kMostHistory) return {Status::Refused, "the penalties look back over more tokens than a session holds"};
        if (auto z = begin(r.tokens, r.n_tokens, r.pos); !z.ok()) return z;
        once = 0;
        for (int i = 0; i < r.n_tokens; i += kRows) {
            const int n = std::min(kRows, r.n_tokens - i);
            const bool last = i + n == r.n_tokens;
            const int skip = std::clamp(r.forced - i, 0, n - 1);
            const int picked_rows = r.row_tokens ? n - skip : last && (r.next_token || r.logits) ? 1 : 0;
            bk::SamplerParams by;
            forward(r.tokens + i, n, picked_rows, picked_rows && lists_ok(r, by) ? &by : nullptr);
            if (!heads) continue;
            skipped = n - heads;
            sampling = params(r);
            sampling.counter += i + skipped;
            sampling.logit_bias = biased ? bias : nullptr;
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
            check(cudaEventSynchronize(picked));
            given_up();
            if (clock.on() || m.tp_check) finished((uint64_t) n | (uint64_t) heads << 8, n);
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
    Result row_logprobs(int row, int n, const int32_t* ids, int most, float* out) override try {
        row -= skipped;
        if (row < 0 || n < 1 || row + n > heads || most < 0 || most > bk::kLogprobMaxTop) return {Status::Error, "invalid logprob range"};
        join_logits();
        check(cudaMemcpyAsync(picks, ids, n * 4, cudaMemcpyHostToDevice, st));
        float* const dest = lp + bk::row_logprobs_scratch_floats(n, kVocab);
        bk::row_logprobs(a.logits + (size_t) row * kVocab, n, kVocab, picks, most, dest, lp, st);
        check(cudaMemcpyAsync(out, dest, n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }

    // A checkpoint is the first card's rings and tails: the second card's are the same.
    size_t running_bytes() const override { return sizeof(Head) + a.rings.size() * ring_bytes() + tail_bytes(); }
    Result running_state(int64_t p, bool save, core::RunningState& r) override try {
        if (p < 0 || p > m.ctx || (save && !goes_back_to(p))) return {Status::Error, "invalid checkpoint position"};
        r.head.resize(sizeof(Head));
        if (save) {
            auto h = std::make_unique<Head>(Head{top, tail_from, tail_top, {}, 0, {}});
            Pictures there = pictures;
            there.rewind(p);
            h->n_pictures = (int32_t) there.blocks().size();
            std::copy(there.blocks().begin(), there.blocks().end(), h->pictures);
            for (int i = 1; i < kNgram; ++i) h->before[i - 1] = p >= i ? text[(size_t) (p - i)] : -1;
            std::memcpy(r.head.data(), h.get(), sizeof *h);
        }
        r.regions.clear();
        for (WindowTile* ring : a.rings) r.regions.push_back({ring, ring_bytes()});
        r.regions.push_back({a.tails, tail_bytes()});
        r.stream = a.st;
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }
    Result running_restored(int64_t p, const uint8_t* head) override try {
        Lane& other = lanes[1];
        for (size_t i = 0; i < a.rings.size(); ++i) check(cudaMemcpyPeerAsync(other.rings[i], other.c->id, a.rings[i], a.c->id, ring_bytes(), a.st));
        check(cudaMemcpyPeerAsync(other.tails, other.c->id, a.tails, a.c->id, tail_bytes(), a.st));
        check(cudaStreamSynchronize(a.st));
        const auto kept = std::make_unique<Head>();
        Head& h = *kept;
        std::memcpy(&h, head, sizeof h);
        if (h.n_pictures < 0 || h.n_pictures > Pictures::kMost) return {Status::Error, "a checkpoint of another kind"};
        pictures.set(h.pictures, h.n_pictures);
        at = p;
        top = h.top, tail_from = h.tail_from, tail_top = h.tail_top;
        heads = 0;
        if (draft) draft->window(0, 0);
        text.resize((size_t) p);
        for (int i = 1; i < kNgram && i <= p; ++i) text[(size_t) (p - i)] = h.before[i - 1];
        known = std::max<int64_t>(p - (kNgram - 1), 0);
        return {};
    } catch (const std::exception& e) { return {Status::Error, e.what()}; }
    Result set_history(const int32_t* tokens, int64_t n) override {
        if (n != at) return {Status::Error, "a history of another length"};
        text.assign(tokens, tokens + n);
        known = 0;
        return {};
    }

    size_t cells_bytes(int64_t p) const override { return (size_t) pages(p) * kCellBytes * a.caches.size(); }
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t p) override try {
        if (p < 0 || p > at) return {Status::Error, "invalid cache position"};
        const int64_t cells = pages(p);
        kv.clear();
        kv.resize(a.caches.size());
        for (core::ConversationKv& to : kv) {
            to.format = kCellsFormat;
            to.cells = cells;
            to.heads = 1;
            to.page_size = kPage;
            to.head_dim = kLatent;
            for (const Part& part : kParts) (to.*part.buffer).resize_for_overwrite((size_t) cells * part.bytes);
        }
        check(cudaSetDevice(a.c->id));
        copy_cells(a, kv, cells, [](auto* host, uint8_t* cell, size_t n, cudaStream_t s) { return cudaMemcpyAsync(host, cell, n, cudaMemcpyDeviceToHost, s); });
        given_up();
        return {};
    } catch (const std::exception& e) { return {Status::Error, std::string("a parked cache: ") + e.what()}; }
    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t p) override try {
        const int64_t cells = pages(p);
        bool ok = p >= 0 && p <= m.ctx && kv.size() == a.caches.size();
        for (const auto& k : kv) {
            ok = ok && k.format == kCellsFormat && k.cells == cells && k.page_size == kPage && k.head_dim == kLatent;
            for (const Part& part : kParts) ok = ok && (k.*part.buffer).size() >= (size_t) cells * part.bytes;
        }
        if (!ok) return {Status::Error, "incompatible cache"};
        each([&](Lane& l) {
            copy_cells(l, kv, cells, [](auto* host, uint8_t* cell, size_t n, cudaStream_t s) { return cudaMemcpyAsync(cell, host, n, cudaMemcpyHostToDevice, s); });
        });
        return {};
    } catch (const std::exception& e) { return {Status::Error, std::string("a parked cache: ") + e.what()}; }
    std::string info_words() const override {   // the cards hold every expert
        return std::string("kv=") + (m.basin ? "basinkv" : "int8") + " " + program::spill_words({0, (int64_t) (kLayers - 1) * kExperts, 0});
    }
    int64_t kv_bytes() const override {
        const int64_t sparse = m.basin ? (int64_t) basin_hot * kCellBytes * (int64_t) a.caches.size() : cells_bytes(positions);
        return sparse + (int64_t) (a.rings.size() * ring_bytes() + tail_bytes());
    }
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(HyModel& m) { return std::make_unique<Session>(m); }

}  // namespace granite::models::hy_v4_flash
