// src/models/hy_v4_flash/prompt.cpp - see prompt.hpp.
#include "models/hy_v4_flash/prompt.hpp"

#include "granite/core/diag.hpp"
#include "granite/core/stage_clock.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

namespace granite::models::hy_v4_flash {
namespace {

constexpr const char* kTag = "granite hy_v4_flash prompt";
constexpr int kWaves = 2;                   // on the cards at a time
constexpr int kFeeds = 2 * kWaves;          // whose table rows have room in host memory: a pair's are read while the pair before it runs
constexpr int kLoneRows = 768;              // up to here a prompt goes in one wave: two of half the rows leave more processors idle
// A layer's steps. After each of them but the first something crosses that the wave's next one waits for.
enum class Step { Open, Read, Route, Compute, Close };
// A round: a layer of both of a pair's waves, the second half a layer behind. Between two steps of a wave the other one has work for longer than
// what crosses takes: about a millisecond for an output, a quarter of that for what the experts give.
struct Turn {
    int slot;
    Step step;
    int behind;                             // rounds
};
constexpr Turn kRound[] = {{0, Step::Open, 0},  {1, Step::Route, 1},   {0, Step::Read, 0}, {1, Step::Compute, 1}, {0, Step::Route, 0},
                           {1, Step::Close, 1}, {0, Step::Compute, 0}, {1, Step::Open, 0}, {0, Step::Close, 0},   {1, Step::Read, 0}};
constexpr int kHalf = kVocab / kCards, kHalfWidth = kExpertWidth / kCards, kKeyWidth = (kStreams + 1) * kEmbd / kCards;
constexpr int kTypeQ4K = 12;                // the one type whose product reads a row's sums

// --profile: the stages that a kernel's stamp closes on each card. sCross holds the wait for the other card's copies.
enum Stage { sCross, sGrams, sAdd, sStreams, sOpen, sQueries, sLatents, sSliding, sIndex, sPools, sRead, sValues, sOut, sDense, sRoute, sPick, sExperts, sShared, sClose, sStages };
const std::vector<std::string> kStageNames{"cross", "n-gram keys", "n-grams", "streams", "attn-open", "queries", "latents", "sliding", "index", "pools", "read", "values", "attn-out",
                                           "dense", "experts-open", "choose", "experts", "shared", "close"};
constexpr int kStampsAWave = 720, kProfiled = 8;   // waves of a pass that is timed

// What crosses between the cards, each kind in memory of its own: a wave's part of an output, by its place among the waves on the cards.
enum Cross { kKeys = kWaves, kInputs, kSums, kCrosses };

struct Wave {                               // rows of the prompt
    int first, n;
};
// Waves of about the same size, each but the first from a multiple of kSpan on.
std::vector<Wave> cut(int64_t pos, int n) {
    const int64_t end = pos + n;
    const auto farthest = [&](int64_t p) { return std::min(end, (p + kChunk) / kSpan * kSpan); };
    int left = 0;
    for (int64_t p = pos; p < end; p = farthest(p)) ++left;
    if (n > kLoneRows) left = std::max(left, kWaves);
    std::vector<Wave> waves;
    for (int64_t p = pos; p < end; --left) {
        const int64_t to = left > 1 ? std::min(farthest(p), (p + (end - p + left - 1) / left + kSpan - 1) / kSpan * kSpan) : end;
        waves.push_back({(int) (p - pos), (int) (to - p)});
        p = to;
    }
    return waves;
}

// A card's memory, dealt out: once without memory, for its size, and once with it.
struct Arena {
    uintptr_t base = 0;
    size_t at = 0, most = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) / 256 * 256;
        T* const p = reinterpret_cast<T*>(base + at);
        at += n * sizeof(T);
        most = std::max(most, at);
        return p;
    }
    Act8 act8(size_t rows, int width, bool sums = false) {
        Act8 a;
        a.q = take<int8_t>(rows * width);
        a.s = take<float>(rows * (width / kUnit));
        a.sum = sums ? take<float>(rows * (width / kUnit)) : nullptr;
        return a;
    }
};

struct Side {                               // a card
    HyModel::Card* c = nullptr;
    cudaStream_t st = nullptr, link = nullptr, feed = nullptr;   // the kernels, the copies to the other card, those from the host
    PromptSide on;
    struct Slot {                           // a wave on the cards
        int32_t *tokens, *valid;
        Place* at;
        RopePos* places;
        RowAngles angles;
        float *h, *post;
        uint16_t *own, *other;              // the cards' parts of the last sublayer's output
        Act8 shared;                        // the shared expert's, from Route to Close: the other wave routes in between
        cudaEvent_t ended;
    } slot[kWaves];
    // an n-gram layer's: the table rows, and the keys by card
    uint16_t *rows, *keys[kCards];
    cudaEvent_t fed, used;                  // the rows have come; nobody reads them any more
    cudaEvent_t ready, sent[kCrosses], cleared[kCrosses];
    // of a step
    uint16_t* b;
    Act8 q;
    float *inner_wide, *kv, *key;
    uint16_t *sigmoids, *inner_b;
    Act8 inner, heads;
    HeadQueries queries;
    LatentRows latents;
    PromptSparse sparse;
    uint16_t *grams, *hidden;
    PromptExperts experts;
    PromptExperts of(const Slot& s) const {
        PromptExperts e = experts;
        e.shared = s.shared;
        return e;
    }

    void deal(Arena& a, int64_t positions) {
        constexpr size_t T = kChunk, kWide = kHeadsWide / kCards, kFew = kHeadsSparse / kCards;
        for (Slot& s : slot) {
            s.tokens = a.take<int32_t>(T), s.valid = a.take<int32_t>(T), s.at = a.take<Place>(1), s.places = a.take<RopePos>(T);
            s.angles = {a.take<float>(T * kRope), a.take<float>(T * kRope)};
            s.h = a.take<float>(T * kStreams * kEmbd), s.post = a.take<float>(T * kStreams);
            s.own = a.take<uint16_t>(T * kEmbd), s.other = a.take<uint16_t>(T * kEmbd);
            s.shared = a.act8(T, kFfShare);
        }
        rows = a.take<uint16_t>(T * kEngramIn);
        for (uint16_t*& k : keys) k = a.take<uint16_t>(T * kKeyWidth);
        b = a.take<uint16_t>(T * kEmbd), q = a.act8(T, kEmbd, true);
        // what the experts' steps hand on, or read while the other wave is between Open and Read
        experts.scores = a.take<float>(T * kExperts);
        for (Act8& half : experts.input) half = a.act8(T, kHalfWidth);
        experts.plan = {a.take<uint16_t>(T * kUsed), a.take<float>(T * kUsed), a.take<int32_t>(2 * kExperts), a.take<int32_t>(kExperts), a.take<int32_t>(T * kUsed),
                        a.take<int32_t>(1), a.take<PromptPlan::Group>((size_t) prompt_groups(kChunk))};
        experts.sum = a.take<float>(T * kHalfWidth), experts.give = a.take<uint16_t>(T * kHalfWidth), experts.got = a.take<uint16_t>(T * kHalfWidth);
        experts.wide = a.take<uint16_t>(T * kHalfWidth), experts.back = a.take<float>(T * kEmbd);
        // an attention's memory from Open to Read, and in the same place what Compute alone uses: no attention is between the two then
        const size_t from = a.at;
        inner_wide = a.take<float>(T * kQueryRank), kv = a.take<float>(T * kKeyRow), key = a.take<float>(T * kIndexDim);
        sigmoids = a.take<uint16_t>(T * kWide * kHeadDim), inner = a.act8(T, kQueryRank), inner_b = a.take<uint16_t>(T * kQueryRank);
        heads = a.act8(T, (int) kWide * kHeadDim, true);
        queries = {a.take<int8_t>(T * kWide * kLatent), a.take<float>(T * kWide * kKeyGroups), a.take<uint16_t>(T * kWide * kRope)};
        const size_t kind = a.at;
        latents = {a.take<int8_t>((size_t) kWindowRows * kLatent), a.take<uint16_t>((size_t) kWindowRows * kKeyGroups), a.take<uint16_t>((size_t) kWindowRows * kRope), {}};
        a.at = kind;
        sparse.key = a.take<uint16_t>(T * kIndexDim), sparse.own = a.take<float>(T * 2 * kIndexDim);
        sparse.k.index = a.take<int8_t>(T * kIndexHeads * kIndexDim), sparse.k.index_scale = a.take<float>(T * kIndexHeads * (kIndexDim / 32));
        sparse.k.index_weight = a.take<float>(T * kIndexHeads);
        sparse.k.pools = positions / kPool, sparse.k.scores = a.take<float>((size_t) kScoreRows * sparse.k.pools), sparse.k.picked = a.take<int32_t>(T * (kPools + 1));
        sparse.read = a.take<uint32_t>((size_t) prompt_unions(kChunk) * kMostTogether), sparse.many = a.take<int32_t>(prompt_unions(kChunk));
        sparse.means = a.take<uint16_t>(T * kFew * kLatent);
        a.at = from;
        grams = a.take<uint16_t>(T * kEngramIn);
        const size_t block = a.at;
        hidden = a.take<uint16_t>(T * (kDenseFf / kCards));
        a.at = block;
        experts.hidden = a.act8(T * kUsed, kFfShare), experts.parts = a.take<uint16_t>(T * kUsed * kExpertWidth);
    }
};

// The table rows of a prompt's waves, read by a thread of their own in the order in which the cards take them, as far ahead as there is room.
class Feed {
    HyModel& m;
    const PromptRead& r;
    const std::vector<Wave>& waves;
    uint16_t* const rows;                   // [kFeeds][kEngramLayers][kChunk][kEngramIn], a wave's layers side by side
    int32_t* const valid;                   // [kFeeds][kChunk]
    std::mutex lock;
    std::condition_variable changed;
    int known = 0;                          // the waves whose `valid` is there
    std::vector<char> there;                // [waves][kEngramLayers]: the rows are
    int over = 0;                           // the waves whose rows nobody reads any more
    bool ended = false;
    std::string failed;
    std::thread reader;

    int32_t token(int at) const { return at >= 0 ? r.tokens[at] : r.before[-1 - at]; }
    void read() {
        struct Part {
            int round, w, e;                // sent to the cards in this round: rows of a wave for an n-gram layer
        };
        std::vector<Part> order;
        for (int w = 0; w < (int) waves.size(); ++w)
            for (int k = 1; k < kLayers; ++k)
                if (const int e = m.geo.engram[k]; e >= 0) order.push_back({w / kWaves * kLayers + k, w, e});
        std::sort(order.begin(), order.end(), [](const Part& a, const Part& b) { return std::pair(a.round, a.w) < std::pair(b.round, b.w); });
        std::vector<uint32_t> wanted;
        for (const Part& p : order) {
            {
                std::unique_lock held(lock);
                changed.wait(held, [&] { return ended || p.w < over + kFeeds; });
                if (ended) return;
            }
            const auto [first, T] = waves[(size_t) p.w];
            wanted.resize((size_t) T * kEngramRows);
            const bool opens = p.e == 0;    // the wave's first
            for (int t = 0; t < T; ++t) {
                // a picture has no n-grams
                const bool has = !r.picture && m.hash.rows(p.e, token(first + t), token(first + t - 1), token(first + t - 2), wanted.data() + (size_t) t * kEngramRows);
                if (opens) of_valid(p.w)[t] = has;
            }
            if (opens) {
                std::lock_guard held(lock);
                known = p.w + 1;
                changed.notify_all();
            }
            std::string err;
            const bool ok = r.picture || m.table.read(wanted.data(), wanted.size(), of_layer(p.w, p.e), err);
            std::lock_guard held(lock);
            if (ok) there[(size_t) p.w * kEngramLayers + p.e] = 1;
            else failed = err.empty() ? "the n-gram table cannot be read" : err;
            changed.notify_all();
            if (!ok) return;
        }
    }

public:
    Feed(HyModel& m, const PromptRead& r, const std::vector<Wave>& waves, uint16_t* rows, int32_t* valid) : m(m), r(r), waves(waves), rows(rows), valid(valid), there(waves.size() * kEngramLayers), reader([this] { read(); }) {}
    ~Feed() {
        {
            std::lock_guard held(lock);
            ended = true;
        }
        changed.notify_all();
        reader.join();
    }
    int32_t* of_valid(int w) const { return valid + (size_t) (w % kFeeds) * kChunk; }
    uint16_t* of_layer(int w, int e) const { return rows + ((size_t) (w % kFeeds) * kEngramLayers * kChunk + (size_t) e * waves[(size_t) w].n) * kEngramIn; }
    /// Until a wave's `valid` is there; until its rows of n-gram layer e are.
    void await_valid(int w) {
        std::unique_lock held(lock);
        changed.wait(held, [&] { return known > w || !failed.empty(); });
        if (known <= w) throw std::runtime_error(failed);
    }
    void await(int w, int e) {
        const size_t at = (size_t) w * kEngramLayers + e;
        std::unique_lock held(lock);
        changed.wait(held, [&] { return there[at] || !failed.empty(); });
        if (!there[at]) throw std::runtime_error(failed);
    }
    /// Nobody reads the rows of the waves before w any more.
    void release(int w) {
        {
            std::lock_guard held(lock);
            over = w;
        }
        changed.notify_all();
    }
};

}  // namespace

struct PromptPass::Impl {
    HyModel& m;
    Side sides[kCards];
    uint32_t* const abort;
    const Dump dump;
    uint16_t* feed_rows = nullptr;          // Feed's memory
    int32_t* feed_valid = nullptr;
    core::StageClock clock;

    Impl(HyModel& m, const PromptSide (&on)[kCards], int64_t positions, uint32_t* abort, Dump dump) : m(m), abort(abort), dump(std::move(dump)) {
        for (int i : {0, 1}) sides[i].on = on[i], sides[i].c = on[i].card, sides[i].st = on[i].card->stream, sides[i].link = on[i].card->link;
        each([&](Side& d) {
            Arena a;
            d.deal(a, positions);
            a = {reinterpret_cast<uintptr_t>(d.c->alloc(a.most))};
            d.deal(a, positions);
            check(cudaStreamCreateWithFlags(&d.feed, cudaStreamNonBlocking));
            for (Side::Slot& s : d.slot) s.ended = d.c->event();
            d.fed = d.c->event(), d.used = d.c->event(), d.ready = d.c->event();
            for (int x = 0; x < kCrosses; ++x) d.sent[x] = d.c->event(), d.cleared[x] = d.c->event();
        });
        const auto shared = [](auto*& p, size_t n) { check(cudaHostAlloc(&p, n * sizeof *p, cudaHostAllocPortable)); };
        shared(feed_rows, (size_t) kFeeds * kEngramLayers * kChunk * kEngramIn);
        shared(feed_valid, (size_t) kFeeds * kChunk);
        // a picture's waves read rows nobody wrote and weigh them with zero, which a value that is not finite would survive
        std::memset(feed_rows, 0, (size_t) kFeeds * kEngramLayers * kChunk * kEngramIn * sizeof *feed_rows);
        std::string err;
        std::vector<bool> waits(sStages, false);
        waits[sCross] = true;
        if (core::diagnostics().profile && !clock.init({sides[0].c->id, sides[1].c->id}, kStageNames, waits, kStampsAWave * kProfiled, err)) throw std::runtime_error(err);
    }
    ~Impl() {
        drain();
        for (Side& d : sides)
            if (d.feed) cudaSetDevice(d.c->id), cudaStreamDestroy(d.feed);
        cudaSetDevice(sides[0].c->id);
        for (void* p : {(void*) feed_rows, (void*) feed_valid})
            if (p) cudaFreeHost(p);
    }

    void drain() {
        for (Side& d : sides) {
            if (!d.feed) continue;
            cudaSetDevice(d.c->id);
            for (cudaStream_t s : {d.st, d.link, d.feed}) cudaStreamSynchronize(s);
        }
        cudaSetDevice(sides[0].c->id);
    }

    // Each card in turn, its device current; the first card's is current after.
    template <class Fn>
    void each(Fn&& f) {
        for (int i : {1, 0}) {
            check(cudaSetDevice(sides[i].c->id));
            f(sides[i]);
        }
    }
    void mark(Side& d, int stage) {
        if (clock.on()) clock.stamp(d.c->index, stage, d.st);
    }
    Side& other(const Side& d) { return sides[1 - d.c->index]; }

    // Copies what this card's kernels so far make into the other card's memory, once that card's kernels have cleared it. Both cards queue the
    // clearing before either sends.
    struct Part {
        void* to;
        const void* from;
        size_t bytes;
    };
    void send(Side& d, int what, std::initializer_list<Part> parts) {
        check(cudaEventRecord(d.ready, d.st));
        check(cudaStreamWaitEvent(d.link, d.ready));
        check(cudaStreamWaitEvent(d.link, other(d).cleared[what]));
        for (const Part& p : parts) check(cudaMemcpyPeerAsync(p.to, other(d).c->id, p.from, d.c->id, p.bytes, d.link));
        check(cudaEventRecord(d.sent[what], d.link));
    }
    // The card's kernels from here on may read what the other card sent, and write again what this one did.
    void arrive(Side& d, int what) {
        for (Side& s : sides) check(cudaStreamWaitEvent(d.st, s.sent[what]));
        mark(d, sCross);
    }
    // The other card may write what crosses here from this point of the card's kernels on.
    void clear(Side& d, int what) { check(cudaEventRecord(d.cleared[what], d.st)); }

    // Sends the wave's table rows of an n-gram layer to the cards.
    void bring(Feed& feed, const std::vector<Wave>& waves, int w, int e) {
        feed.await(w, e);
        each([&](Side& d) {
            check(cudaStreamWaitEvent(d.feed, d.used));
            check(cudaMemcpyAsync(d.rows, feed.of_layer(w, e), (size_t) waves[(size_t) w].n * kEngramIn * 2, cudaMemcpyHostToDevice, d.feed));
            check(cudaEventRecord(d.fed, d.feed));
        });
    }
    // The keys of the n-gram layer that comes after this feed-forward block.
    void keys(const EngramWeights& (*of)(const Side&, int), int k, int s, int T) {
        each([&](Side& d) {
            check(cudaStreamWaitEvent(d.st, d.fed));
            prompt_engram(of(d, k), d.c->index, d.rows, d.slot[s].valid, T, d.grams, d.keys[d.c->index], d.st);
            check(cudaEventRecord(d.used, d.st));
            mark(d, sGrams);
        });
        each([&](Side& d) { send(d, kKeys, {{other(d).keys[d.c->index], d.keys[d.c->index], (size_t) T * kKeyWidth * 2}}); });
    }

    // An attention's rows and all that is made of them alone; nothing after this reads d.b and d.q again.
    void opens(const PromptRead& r, int k, int s, int T, int64_t pos) {
        each([&](Side& d) {
            const LayerWeights& w = d.c->layers[(size_t) k];
            Side::Slot& v = d.slot[s];
            Update u;
            if (k == 0 && !r.picture) {     // a picture's streams start in begin()
                u.tokens = v.tokens, u.embd = d.c->embd, u.embd_other = other(d).c->embd, u.first = d.c->index * kHalf;
            } else if (k) {
                arrive(d, s);
                u.own = v.own, u.other = v.other, u.norm = d.c->layers[(size_t) k - 1].ffn_post_norm;
            }
            if (w.engram >= 0) {
                arrive(d, kKeys);
                engram_add(w.ngrams, v.h, v.post, u, {{}, {d.keys[0], d.keys[1]}}, v.valid, T, d.on.sums, d.on.arrived, abort, d.st);
                clear(d, kKeys);
                mark(d, sAdd);
                u = {};
            }
            if (w.engram >= 0) see("engram_out", k, d, s, T, pos);
            const bool last = k == kLayers - 1;
            streams(v.h, v.post, u, {w.attn_mix, kMixes, w.attn_norm, d.b, last ? Act8{} : with_sums(d.q, w.head.gate.type == kTypeQ4K)}, T, d.on.sums, d.on.arrived, abort, d.st);
            clear(d, s);
            mark(d, sStreams);
            if (k > 0 && w.engram < 0) see("l_out", k - 1, d, s, T, pos);
            prompt_open(w.latent, w.index.key, w.head.gate, w.heads, d.b, d.q, T, {d.inner_wide, d.kv, nullptr, w.window ? nullptr : d.key}, last ? nullptr : d.sigmoids, d.st);
            mark(d, sOpen);
            if (w.window) sliding(d, w, v, T);
            else if (last) caches(d, w, v, T);
            else choosing(d, w, v, T);
        });
    }
    // What its heads read, and its output.
    void reads(int k, int s, int T) {
        each([&](Side& d) {
            const LayerWeights& w = d.c->layers[(size_t) k];
            Side::Slot& v = d.slot[s];
            const Act8 heads = with_sums(d.heads, w.head.out.type == kTypeQ4K);
            if (w.window) {
                prompt_window(w.head, w.heads, d.queries, d.latents, d.sigmoids, v.at, T, heads, d.st);
                mark(d, sSliding);
            } else {
                const SparseCache& c = (*d.on.caches)[(size_t) w.cache];
                prompt_choose(v.at, T, c, d.sparse, d.st);
                mark(d, sPools);
                prompt_sparse(w.head, w.heads, d.queries, c, v.at, T, d.sparse, d.st);
                mark(d, sRead);
                prompt_values(w.head, w.heads, d.sigmoids, T, d.sparse, heads, d.st);
                mark(d, sValues);
            }
            prompt_attention_out(w.head.out, w.heads, heads, T, v.own, d.st);
            mark(d, sOut);
        });
        swap_outputs(s, T);
    }
    void sliding(Side& d, const LayerWeights& w, const Side::Slot& v, int T) {
        const Place* const at = v.at;
        WindowTile* const ring = (*d.on.rings)[(size_t) w.cache];
        prompt_inner(w.latent, d.inner_wide, T, d.inner, nullptr, d.st);
        prompt_queries(w.head, w.heads, d.inner, v.angles.window, T, d.queries, d.st);
        mark(d, sQueries);
        prompt_window_open(ring, at, d.latents, d.st);
        prompt_latents(w.latent, false, d.kv, at, v.places, T, d.latents, d.st);
        prompt_window_close(d.latents, at, T, ring, d.st);
        mark(d, sLatents);
    }
    void choosing(Side& d, const LayerWeights& w, const Side::Slot& v, int T) {
        const Place* const at = v.at;
        const SparseCache& c = (*d.on.caches)[(size_t) w.cache];
        prompt_inner(w.latent, d.inner_wide, T, d.inner, d.inner_b, d.st);
        prompt_queries(w.head, w.heads, d.inner, v.angles.sparse, T, d.queries, d.st);
        mark(d, sQueries);
        prompt_latents(w.latent, true, d.kv, at, v.places, T, {c.latent, c.scale, c.rope, c.basin}, d.st);
        mark(d, sLatents);
        prompt_index(w.index, d.inner_b, d.b, d.key, at, v.places, v.angles.sparse, T, c, d.sparse, d.st);
        mark(d, sIndex);
    }
    void caches(Side& d, const LayerWeights& w, const Side::Slot& v, int T) {
        const SparseCache& c = (*d.on.caches)[(size_t) w.cache];
        prompt_latents(w.latent, true, d.kv, v.at, v.places, T, {c.latent, c.scale, c.rope, c.basin}, d.st);
        mark(d, sLatents);
        prompt_index(w.index, nullptr, nullptr, d.key, v.at, v.places, nullptr, T, c, d.sparse, d.st);
        mark(d, sIndex);
    }
    // A feed-forward block's rows; the routing of a layer that has experts, and what these read.
    void routes(int k, int s, int T, int64_t pos) {
        each([&](Side& d) {
            const LayerWeights& w = d.c->layers[(size_t) k];
            block(d, k, s, T, pos);
            prompt_experts_open(w.experts, d.c->index, d.b, d.q, T, d.of(d.slot[s]), d.st);
            mark(d, sRoute);
        });
        each([&](Side& d) {
            const Act8 &from = d.experts.input[d.c->index], &to = other(d).experts.input[d.c->index];
            send(d, kInputs, {{to.q, from.q, (size_t) T * kHalfWidth}, {to.s, from.s, (size_t) T * (kHalfWidth / kUnit) * 4}});
        });
        each([&](Side& d) {
            prompt_experts_choose(d.c->layers[(size_t) k].experts.bias, T, d.experts, d.st);
            mark(d, sPick);
        });
    }
    void block(Side& d, int k, int s, int T, int64_t pos) {
        const LayerWeights& w = d.c->layers[(size_t) k];
        Side::Slot& v = d.slot[s];
        arrive(d, s);
        Update u;
        u.own = v.own, u.other = v.other, u.norm = w.attn_post_norm;
        streams(v.h, v.post, u, {w.ffn_mix, kMixes, w.ffn_norm, d.b, k ? with_sums(d.q, false) : Act8{}}, T, d.on.sums, d.on.arrived, abort, d.st);
        clear(d, s);
        mark(d, sStreams);
        see("hc_attn_out", k, d, s, T, pos);
    }
    void dense(int k, int s, int T, int64_t pos) {
        each([&](Side& d) {
            block(d, k, s, T, pos);
            prompt_dense(d.c->layers[(size_t) k].dense, d.b, T, d.hidden, d.slot[s].own, d.st);
            mark(d, sDense);
        });
        swap_outputs(s, T);
    }
    void computes(int k, int T) {
        each([&](Side& d) {
            const ExpertWeights& w = d.c->layers[(size_t) k].experts;
            arrive(d, kInputs);
            prompt_experts(w.in, w.out, d.c->index, T, d.experts, d.st);
            clear(d, kInputs);
            mark(d, sExperts);
        });
        each([&](Side& d) { send(d, kSums, {{other(d).experts.got, d.experts.give, (size_t) T * kHalfWidth * 2}}); });
    }
    void closes(int k, int s, int T) {
        each([&](Side& d) {
            const ExpertWeights& w = d.c->layers[(size_t) k].experts;
            prompt_experts_shared(w, T, d.of(d.slot[s]), d.st);
            mark(d, sShared);
            arrive(d, kSums);
            prompt_experts_close(w, T, d.experts, d.slot[s].own, d.st);
            clear(d, kSums);
            mark(d, sClose);
        });
        swap_outputs(s, T);
    }
    void swap_outputs(int s, int T) {
        each([&](Side& d) { send(d, s, {{other(d).slot[s].other, d.slot[s].own, (size_t) T * kEmbd * 2}}); });
    }
    static Act8 with_sums(Act8 a, bool sums) {
        if (!sums) a.sum = nullptr;
        return a;
    }
    void see(const char* name, int layer, Side& d, int s, int T, int64_t pos) {
        if (!dump || d.c->index) return;
        check(cudaStreamSynchronize(d.st));
        dump(name, layer, d.slot[s].h, T, pos);
    }

    void begin(const PromptRead& r, Feed& feed, const std::vector<Wave>& waves, int w) {
        const auto [first, T] = waves[(size_t) w];
        feed.await_valid(w);
        const int64_t pos = r.pos + first;
        const Place place{(int32_t) pos, 1, 0, r.pictures->at(pos / kPool * kPool)};
        std::vector<RopePos> places((size_t) T);
        for (int t = 0; t < T; ++t) places[(size_t) t] = r.pictures->at(pos + t);
        each([&](Side& d) {
            Side::Slot& s = d.slot[w % kWaves];
            check(cudaMemcpyAsync(s.tokens, r.tokens + first, (size_t) T * 4, cudaMemcpyHostToDevice, d.st));
            check(cudaMemcpyAsync(s.valid, feed.of_valid(w), (size_t) T * 4, cudaMemcpyHostToDevice, d.st));
            check(cudaMemcpyAsync(s.at, &place, sizeof place, cudaMemcpyHostToDevice, d.st));
            check(cudaMemcpyAsync(s.places, places.data(), places.size() * sizeof places[0], cudaMemcpyHostToDevice, d.st));
            prompt_angles(s.places, T, s.angles, d.st);
            if (!r.picture) return;
            constexpr size_t kRow = kEmbd * sizeof(float);      // a row starts each of its streams
            check(cudaMemcpy2DAsync(s.h, kStreams * kRow, r.picture + (size_t) first * kEmbd, kRow, kRow, T, cudaMemcpyHostToDevice, d.st));
            for (int i = 1; i < kStreams; ++i) check(cudaMemcpy2DAsync(s.h + i * kEmbd, kStreams * kRow, s.h, kStreams * kRow, kRow, T, cudaMemcpyDeviceToDevice, d.st));
        });
    }
    void step(const PromptRead& r, Feed& feed, const std::vector<Wave>& waves, int w, int k, Step step) {
        if (k == kLayers - 1 && step != Step::Open) return;
        const int s = w % kWaves, T = waves[(size_t) w].n;
        const int64_t pos = r.pos + waves[(size_t) w].first;
        const int next = k + 1 < kLayers ? m.geo.engram[k + 1] : -1;
        switch (step) {
            case Step::Open: return opens(r, k, s, T, pos);
            case Step::Read:
                reads(k, s, T);             // first: the rows may still be on their way from the drive
                if (next >= 0) bring(feed, waves, w, next);
                return;
            case Step::Route:
                if (k) routes(k, s, T, pos);
                return;
            case Step::Compute:
                if (next >= 0) keys([](const Side& d, int l) -> const EngramWeights& { return d.c->layers[(size_t) l].ngrams; }, k + 1, s, T);
                return k ? computes(k, T) : dense(k, s, T, pos);
            case Step::Close:
                if (k) closes(k, s, T);
                return;
        }
    }
    // Waits for the cards after a wave, and compares their streams.
    void ended(const std::vector<Wave>& waves, int w) {
        for (Side& d : sides) check(cudaEventSynchronize(d.slot[w % kWaves].ended));
        if (!m.tp_check) return;
        std::vector<uint8_t> seen[kCards];
        const size_t bytes = (size_t) waves[(size_t) w].n * kStreams * kEmbd * 4;
        each([&](Side& d) {
            seen[d.c->index].resize(bytes);
            check(cudaMemcpy(seen[d.c->index].data(), d.slot[w % kWaves].h, bytes, cudaMemcpyDeviceToHost));
        });
        const auto at = std::mismatch(seen[0].begin(), seen[0].end(), seen[1].begin()).first;
        if (at != seen[0].end()) throw std::runtime_error("tensor parallelism: the cards' streams differ at byte " + std::to_string(at - seen[0].begin()) + " of a prompt's wave");
    }

    // A pass that fails leaves the caches half written: no wait goes on, nothing runs after it, and the session takes no more rows.
    int run(const PromptRead& r) try {
        return read(r);
    } catch (...) {
        std::atomic_ref<uint32_t>(*abort).store(1, std::memory_order_release);
        drain();
        throw;
    }
    int read(const PromptRead& r) {
        const std::vector<Wave> waves = cut(r.pos, r.n);
        int count = (int) waves.size(), over = 0;   // the waves to run, those that have ended
        const auto over_to = [&](int w) {
            for (; over < w; ++over) {
                ended(waves, over);
                if (r.progress) r.progress(waves[(size_t) over].first + waves[(size_t) over].n);
            }
        };
        if (clock.on()) clock.record(0);
        each([&](Side& d) { mark(d, -1); });
        {
            Feed feed(m, r, waves, feed_rows, feed_valid);
            for (int round = 0, done = 0; done < count; ++round) {
                for (const Turn& turn : kRound) {
                    const int l = round - turn.behind, w = l / kLayers * kWaves + turn.slot, k = l % kLayers;
                    if (l < 0 || w >= count) continue;
                    if (turn.step == Step::Open && k == 0) {
                        over_to(w - kWaves + 1);
                        feed.release(over);
                        if (w && r.stop && r.stop()) {
                            count = w;
                            continue;
                        }
                        begin(r, feed, waves, w);
                    }
                    step(r, feed, waves, w, k, turn.step);
                    if (turn.step == Step::Open && k == kLayers - 1) {
                        each([&](Side& d) { check(cudaEventRecord(d.slot[turn.slot].ended, d.st)); });
                        ++done;
                    }
                }
            }
            over_to(count);
        }
        if (clock.on()) clock.collect(0, r.n, kTag, 1);
        return waves[(size_t) count - 1].first + waves[(size_t) count - 1].n;
    }
};

PromptPass::PromptPass(HyModel& m, const PromptSide (&sides)[kCards], int64_t positions, uint32_t* abort, Dump dump)
    : impl_(std::make_unique<Impl>(m, sides, positions, abort, std::move(dump))) {}
PromptPass::~PromptPass() = default;
int PromptPass::run(const PromptRead& r) {
    if (r.n < 1) throw std::runtime_error("a prompt's pass: no rows");
    if (!impl_->clock.on()) return impl_->run(r);
    // a clock has room for so many waves
    int read = 0;
    while (read < r.n) {
        PromptRead part = r;
        const int most = (kProfiled - 1) * kChunk, left = r.n - read;
        part.tokens += read, part.pos += read, part.n = left <= most ? left : most - kChunk;
        for (int i = 0; read && i < kNgram - 1; ++i) part.before[i] = r.tokens[read - 1 - i];
        if (r.picture) part.picture += (size_t) read * kEmbd;
        if (r.progress) part.progress = [&, from = read](int n) { r.progress(from + n); };
        const int n = impl_->run(part);
        read += n;
        if (n < part.n) break;
    }
    return read;
}
void PromptPass::report() {
    if (impl_->clock.on()) impl_->clock.report(kTag);
}

}  // namespace granite::models::hy_v4_flash
