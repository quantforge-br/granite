// src/models/inkling2/session.cpp - one conversation of Inkling 2: its caches (a window ring per sliding-window visit, a
// position per cell for the full-attention visits, the short convolutions' rings) and the forward of a decode window,
// replayed from a CUDA graph per window shape.
//
// A token visits 48 layer applications: the prelude (layers 0..5), the loop's core (6..17) three times, the coda
// (18..23). Each visit has its own caches. A layer's inputs are block-attention mixes of the finished blocks and the
// partial sum; in the loop's later passes they also take a message read from the previous pass through gated controllers.
// A row's result does not depend on the other rows of its call: the products take 8 rows at most per launch with the
// single-row reduction order, the attention and the glue run a block per row (or row and head), the experts per (row,
// slot) entry. The positions and tokens are read on the card, and the attention's launch bound (a power of two of keys)
// only sizes its grid. With a spill, the experts in RAM run on the CPU beside the card's (cpu_experts.hpp): the layers that
// have any are part of a window's shape, and the window's captured graph queues their CPU work too.
//
// Tensor parallelism (model.hpp cards()): each card runs every visit on the same rows with its own caches and its half of
// the experts. At each visit each card writes its experts' sum into the other's receive buffer as it writes its own, and
// both add the two in card order (MoeFinish::part), so both hold the same bits. The head, the draws and the drafter are
// the first card's; a window's graph forks the second card's stream from the first's and joins it back.
#include "granite/core/card_pair.hpp"
#include "granite/core/conversation_cache.hpp"
#include "granite/core/elastic_array.hpp"
#include "granite/core/elastic_kv.hpp"
#include "granite/core/graph.hpp"
#include "granite/kernels/iq_kernels.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/kernels/pdl.hpp"
#include "granite/kernels/router.hpp"
#include "granite/kernels/row_norm.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/log.hpp"
#include "granite/model/batch_driver.hpp"
#include "granite/models/inkling2/iq_dense.hpp"
#include "granite/models/inkling2/iq_experts.hpp"
#include "granite/models/inkling2/kernels.hpp"
#include "granite/program/expert_spill.hpp"
#include "models/inkling2/caches.hpp"
#include "models/inkling2/cpu_experts.hpp"
#include "models/inkling2/drafter.hpp"   // DSPARK HOOK
#include "models/inkling2/expert_map.hpp"
#include "models/inkling2/model.hpp"
#include "models/inkling2/prompt.hpp"
#include "models/inkling2/walk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace granite::models::inkling2 {
namespace {

namespace bk = granite::kernels;

constexpr int kMaxRows = kDecodeRows;    // rows of one forward call (a decode window, a step of a prompt)
constexpr int kOutRows = 3072;           // the attention output's width (heads x head width)
constexpr int kStage = 64;               // windows whose tokens and positions are in flight from the pinned ring at once
constexpr int kHeadChunks = 4;           // tensor parallelism: the second card's head rows in this many products (split_head)

// The full-attention visits' launch bound of a call whose last row sits at `last`: its keys rounded up to a power of two.
int64_t full_keys_of(int64_t last) {
    int64_t full_keys = 1024;
    while (full_keys < last + 1) full_keys <<= 1;
    return full_keys;
}

// The forward scratch: the rows of one call through the layers and the head. Every session of the model runs on the same
// buffers (Shared below), one call at a time: each call syncs its stream before it returns, and a batch window syncs every
// session's stream before it starts.
struct Scratch {
    float* role_[kBufs] = {};
    float* emb_ = nullptr;
    float *mix_ = nullptr, *msg_ = nullptr, *ctrl_scr_ = nullptr, *nrm_ = nullptr, *y_ = nullptr;
    float *q_ = nullptr, *r_ = nullptr, *sink_ = nullptr, *o_ = nullptr, *resid_ = nullptr, *fin_ = nullptr;
    void* att_scr_ = nullptr;
    void* xq_[3] = {};                       // the products' q8_1 inputs of the hidden width
    void* xo_ = nullptr;                     // the output projection's
    float *rlog_ = nullptr, *rw_ = nullptr;
    int32_t* ids_ = nullptr;
    uint32_t* rplan_done_ = nullptr;            // dedicated main-stream completion counter for router_plan_fused (never shared with ra_st)
    unsigned long long* ex_ptr_ = nullptr;
    int32_t *ex_start_ = nullptr, *ex_ng_ = nullptr, *ex_dst_ = nullptr, *ex_tok_ = nullptr;
    void* ex_scr_ = nullptr;
    float* ex_rows_ = nullptr;
    float* nrm1_ = nullptr;                     // [visit][kGuessRows][E] a guessed window's MLP inputs, a visit each
    int32_t* gs_ids_ = nullptr;                 // [visit][kGuessExperts] the guessed experts
    float *gs_log_ = nullptr, *gs_w_ = nullptr; // the guess's router scratch
    uint32_t* pf_sink_ = nullptr;               // the prefetch's keep-alive word
    float* lp_ = nullptr;                       // the log probabilities' scratch
    float* blog_ = nullptr;                     // a batch window's logits, every row, before each session takes its own
    int32_t *io_d_ = nullptr, *tok_d_ = nullptr, *pos_d_ = nullptr;   // a call's tokens, then its positions
    float* part_ = nullptr;                     // tensor parallelism: the card's experts' sum [rows][E]
    float* recv_[2] = {};                       // and the other card's, by the exchange's parity
    float* o_recv_ = nullptr;                   // and the other card's heads' output projection [rows][E]
    float* hlog_ = nullptr;                     // and the card's head rows of a window, [rows][its rows] (split_head)
    static constexpr int kGuessExperts = 8;     // the experts a window's guess requests a visit (rows x kGuessExperts / rows)
    static constexpr int kGuessRows = 2;        // the widest window guessed (wider ones keep the read-ahead)
};

// What the sessions of one model share: the forward scratch, the prompt path, the drafter's tap, the CPU experts and the
// batch windows' graphs. Made by the first session; the model keeps a weak reference (InklingModel::shared()).
struct Shared {
    Scratch x;
    Scratch x1;                             // tensor parallelism: the second card's
    std::unique_ptr<PromptRunner> prompt;   // PROMPT HOOK
    std::unique_ptr<CpuExperts> cpu;        // with a spill: the RAM experts' rows
    float* tap = nullptr;                   // DSPARK HOOK: the drafter's features of a call's rows (dspark_tap_bytes)
    model::BatchShared batch;
    std::vector<std::pair<int, void*>> bufs;   // (device, allocation)
    core::PairWords words;                  // tensor parallelism: the cards' exchange words
    int sessions = 0;                       // the sessions made so far
    ~Shared() {
        prompt.reset();
        cpu.reset();
        int dev = 0;
        cudaGetDevice(&dev);
        for (auto [d, p] : bufs) {
            cudaSetDevice(d);
            cudaFree(p);
        }
        cudaSetDevice(dev);
    }
    bool init(InklingModel& m, cudaStream_t const streams[2], std::string& err) {
        if (!alloc_scratch(m, x, m.device(), true, err)) return false;
        if (m.cards() > 1) {
            cudaSetDevice(m.card_device(1));
            const bool ok = alloc_scratch(m, x1, m.card_device(1), false, err);
            cudaSetDevice(m.device());
            if (!ok) return false;
            const int devs[2] = {m.device(), m.card_device(1)};
            if (!words.init(devs, err)) return false;
        }
        if (!(cpu = CpuExperts::make(m, err)) && !err.empty()) return false;
        void* const st[2] = {streams[0], streams[1]};
        prompt = make_prompt(m, st, err);   // PROMPT HOOK
        return prompt != nullptr || err.empty();
    }
    // One card's scratch on the current device (`dev`); the first card's also the drafter's tap.
    bool alloc_scratch(InklingModel& m, Scratch& x, int dev, bool first, std::string& err) {
        const Geometry& g = m.geo();
        bool ok = true;
        const auto alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
                ok = false;
                return nullptr;
            }
            bufs.emplace_back(dev, p);
            return p;
        };
        auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4); };
        const int64_t E = g.n_embd, R = kMaxRows;
        const int64_t ctx = m.context();
        // the row buffers of one call, by their roles in the walk
        for (float*& b : x.role_) b = f(R * E);
        x.emb_ = f(R * E);
        x.mix_ = f(3 * R * E);
        x.msg_ = f((int64_t) (g.loop_end - g.loop_start) * kStreams * R * E);
        x.ctrl_scr_ = f((int64_t) ctrl_scratch_floats());
        // the controllers' counters start at 0 (the device's streams do not wait for the default one)
        if (ok && (cudaMemset(x.ctrl_scr_, 0, ctrl_scratch_floats() * 4) != cudaSuccess ||
                   cudaDeviceSynchronize() != cudaSuccess))
            ok = false;
        x.nrm_ = f(R * E);
        x.y_ = f(R * kProj);
        x.q_ = f(R * kHeads * kHeadDim); x.r_ = f(R * kHeads * kRel); x.sink_ = f(R * kHeads);
        x.o_ = f(R * E); x.resid_ = f(R * E); x.fin_ = f(R * E);
        // the largest bound a launch passes: a full visit's at the context's last position (past `ctx` when it is no
        // power of two), a ring's its window
        x.att_scr_ = alloc(attention_decode_scratch(kMaxRows, std::max<int64_t>(full_keys_of(ctx - 1), g.window)));
        for (void*& q : x.xq_) q = alloc(bk::native_q8_1_bytes((int) E, kMaxRows));
        x.xo_ = alloc(bk::native_q8_1_bytes(kOutRows, kMaxRows));
        x.rlog_ = f(R * g.n_expert); x.rw_ = f(R * g.n_used); x.ids_ = (int32_t*) alloc((size_t) R * g.n_used * 4);
        x.rplan_done_ = (uint32_t*) alloc(4);
        if (ok && (cudaMemset(x.rplan_done_, 0, 4) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)) ok = false;
        const int64_t pairs = R * g.n_used;
        x.ex_ptr_ = (unsigned long long*) alloc((size_t) pairs * 8);
        x.ex_start_ = (int32_t*) alloc((size_t) (pairs + 2) * 4);
        x.ex_ng_ = (int32_t*) alloc(16);
        x.ex_dst_ = (int32_t*) alloc((size_t) pairs * 4);
        x.ex_tok_ = (int32_t*) alloc((size_t) pairs * 4);
        x.ex_scr_ = alloc(bk::native_expert_scratch_bytes(pairs, g.n_ff_exp));
        x.ex_rows_ = f(pairs * E);
        x.nrm1_ = f((int64_t) g.visits.size() * Scratch::kGuessRows * E);
        x.gs_ids_ = (int32_t*) alloc((size_t) g.visits.size() * Scratch::kGuessExperts * 4);
        x.gs_log_ = f((int64_t) Scratch::kGuessRows * g.n_expert);
        x.gs_w_ = f(Scratch::kGuessExperts);
        x.pf_sink_ = (uint32_t*) alloc(4);
        x.lp_ = f((int64_t) bk::row_logprobs_scratch_floats(kMaxRows, g.n_vocab) + R * (bk::kLogprobStride + 1));
        x.blog_ = f(R * (int64_t) g.n_vocab);
        x.io_d_ = (int32_t*) alloc((size_t) 2 * R * 4);
        x.tok_d_ = x.io_d_;
        x.pos_d_ = x.io_d_ + R;
        if (m.cards() > 1) {
            x.part_ = f(R * E);
            for (float*& p : x.recv_) p = f(R * E);
            x.o_recv_ = f(R * E);
            x.hlog_ = f(R * (g.n_vocab - m.head_first(first ? 0 : 1)));
        }
        if (first && m.dspark()) tap = (float*) alloc(dspark_tap_bytes(std::max(kMaxRows, kPromptChunk)));   // DSPARK HOOK
        if (!ok) {
            cudaGetLastError();
            err = "out of device memory for the sessions' scratch";
            return false;
        }
        return true;
    }
};

// The experts' reads ahead of their kernels (a guessed window's experts, or a wider window's from the window before, into
// L2 on a side stream): off. An RTX 3090's 6 MB L2 holds two of a visit's experts' gate/up rows, so the reads would evict
// one another before the experts run; on only where a measurement shows a gain.
constexpr bool kExpertsAhead = false;

// A card's side of a session's forward: its scratch, caches, streams and events, and its running counts of the experts'
// lookups (the first card's are the session's own members, stream_, ...; the side streams and the counts are its alone).
struct Lane {
    int device = 0;
    const Scratch* x = nullptr;
    cudaStream_t stream = nullptr, ra_st = nullptr, pf_st = nullptr;
    cudaEvent_t ra_ev = nullptr, ra_join = nullptr, gs_ev = nullptr, pf_ev = nullptr, pf_join = nullptr;
    uint32_t* ex_tally = nullptr;               // [layer][expert] lookups of the card's layers
    unsigned long long* rec_blobs = nullptr;    // [visit][kAheadExperts] the experts each visit took in the last window
    int32_t* rec_n = nullptr;                   // [visit] how many
    bool ra_on = false, pf_on = false;
    std::vector<VisitCache>* vc = nullptr;      // the session's caches on this card
};

// The current device for a scope.
struct OnCard {
    int prev = 0;
    explicit OnCard(int dev) {
        cudaGetDevice(&prev);
        if (dev != prev) cudaSetDevice(dev);
    }
    ~OnCard() {
        int now = 0;
        cudaGetDevice(&now);
        if (now != prev) cudaSetDevice(prev);
    }
};

class Session final : public model::BatchSession, private Scratch {
public:
    explicit Session(InklingModel& m) : m_(m), g_(m.geo()) {}
    ~Session() override {
        if (stream_) cudaStreamSynchronize(stream_);
        if (stream1_) cudaStreamSynchronize(stream1_);
        if (tp_checks_ > 0)
            granite::log::info("granite inkling2", "diag-tp-check: the two cards held the same caches after each of %lld calls", (long long) tp_checks_);
        if (m_.spill().any() && ex_tally_) {   // how decode's lookups fell between the card and RAM
            std::vector<uint32_t> t;
            if (read_tally(t)) {
                const CardShare sh = card_share(t, g_.n_expert, [&](int l, int e) { return m_.on_card(l, e); });
                const uint64_t all = sh.all, card = sh.card;
                granite::log::info("granite inkling2", "experts: %llu decode lookups, %.2f%% on the card, %llu on the CPU",
                                  (unsigned long long) all, all ? 100.0 * (double) card / (double) all : 100.0,
                                  (unsigned long long) (all - card));
            }
        }
        for (auto [d, p] : bufs_) {
            cudaSetDevice(d);
            cudaFree(p);
        }
        for (void* p : pinned_) cudaFreeHost(p);
        cudaSetDevice(m_.device());
        for (cudaEvent_t e : stage_ev_)
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : {ra_ev_, ra_join_, gs_ev_, pf_ev_, pf_join_, fork_ev_, pre1_ev_})
            if (e) cudaEventDestroy(e);
        if (ra_st_) cudaStreamDestroy(ra_st_);
        if (pf_st_) cudaStreamDestroy(pf_st_);
        if (stream_) cudaStreamDestroy(stream_);
        if (m_.cards() > 1) {
            OnCard on(m_.card_device(1));
            for (cudaEvent_t e : {join_ev_, st1_ev_, hc_ev_, hc_join_})
                if (e) cudaEventDestroy(e);
            if (hc_st_) cudaStreamDestroy(hc_st_);
            if (stream1_) cudaStreamDestroy(stream1_);
        }
    }

    bool init(std::string& err) {
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ra_st_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&pf_st_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ra_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ra_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&gs_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&pf_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&pf_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&pre1_ev_, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create a stream";
            return false;
        }
        const bool tp = m_.cards() > 1;
        if (tp) {   // the second card's streams and the events recorded on them
            OnCard on(m_.card_device(1));
            if (cudaStreamCreateWithFlags(&stream1_, cudaStreamNonBlocking) != cudaSuccess ||
                cudaStreamCreateWithFlags(&hc_st_, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&st1_ev_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&hc_ev_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&hc_join_, cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create a stream on CUDA" + std::to_string(m_.card_device(1));
                return false;
            }
        }
        if (!walk(g_, walk_, err)) return false;
        bool ok = true;
        auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4, ok); };
        const int64_t E = g_.n_embd, R = kMaxRows;
        const size_t elem = (m_.cache_fp8() || m_.cache_int8()) ? 1 : 2;
        const bool i8 = m_.cache_int8();
        const int64_t ctx = m_.context();
        int max_slot = 0;
        for (const Visit& v : g_.visits) max_slot = std::max(max_slot, v.slot);
        // each card's sharded KV caches (kKvHeads / cards() heads per card; the second's never elastic)
        const int kv_h = kv_heads_local();
        for (int card = 0; card < m_.cards(); ++card) {
            OnCard on(m_.card_device(card));
            std::vector<VisitCache>& vcs = card == 0 ? vc_ : vc1_;
            vcs.assign((size_t) max_slot + 1, VisitCache{});
            for (const Visit& v : g_.visits) {
                VisitCache& c = vcs[(size_t) v.slot];
                c.ring = g_.swa[(size_t) v.layer];
                c.cap = c.ring ? (int64_t) g_.window + kMaxRows : ctx;
                const size_t bytes = (size_t) kv_h * (size_t) c.cap * kHeadDim * elem;
                if (!c.ring && m_.elastic() && card == 0) {   // the elastic KV: the range reserved, its first kElasticKvBase cells backed
                    for (int j = 0; j < 2; ++j) {
                        auto a = std::make_unique<core::ElasticArray>();
                        if (ok && (!a->open(bytes, err) || !a->ensure(cell_bytes() * (uint64_t) core::kElasticKvBase, 0, err))) ok = false;
                        (j ? c.v : c.k) = a->data();
                        elastic_.push_back(std::move(a));
                    }
                    backed_ = core::kElasticKvBase;
                } else {
                    c.k = alloc(bytes, ok);
                    c.v = alloc(bytes, ok);
                }
                if (i8) {
                    const size_t sbytes = (size_t) kv_h * (size_t) c.cap * (kHeadDim / 64) * 2;
                    if (!c.ring && m_.elastic() && card == 0) {
                        for (int j = 0; j < 2; ++j) {
                            auto a = std::make_unique<core::ElasticArray>();
                            if (ok && (!a->open(sbytes, err) || !a->ensure(scale_cell_bytes() * (uint64_t) core::kElasticKvBase, 0, err))) ok = false;
                            (j ? c.vs : c.ks) = (uint16_t*) a->data();
                            elastic_sc_.push_back(std::move(a));
                        }
                    } else {
                        c.ks = (uint16_t*) alloc(sbytes, ok);
                        c.vs = (uint16_t*) alloc(sbytes, ok);
                    }
                }
                c.k_ring = f((int64_t) kConvRing * kKvHeads * kHeadDim);
                c.v_ring = f((int64_t) kConvRing * kKvHeads * kHeadDim);
                c.a_ring = f((int64_t) kConvRing * E);
                c.m_ring = f((int64_t) kConvRing * E);
            }
        }
        ex_tally_ = (uint32_t*) alloc((size_t) expert_pairs() * 4, ok);
        rec_blobs_ = (unsigned long long*) alloc((size_t) g_.visits.size() * kAheadExperts * 8, ok);
        rec_n_ = (int32_t*) alloc((size_t) g_.visits.size() * 4, ok);
        logits_ = f(R * (int64_t) g_.n_vocab);
        pick_ = (int32_t*) alloc(4 * 32, ok);
        if (ok && cudaMallocHost((void**) &pick_h_, 4 * 32) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(pick_h_);
        if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * R * 4) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(io_h_);
        for (cudaEvent_t& e : stage_ev_)
            if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (!ok) {
            err = "out of device memory for the session";
            return false;
        }
        // the scratch every session of the model shares: the first session makes it
        sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
        if (!sh_) {
            sh_ = std::make_shared<Shared>();
            const cudaStream_t st[2] = {stream_, stream1_};
            if (!sh_->init(m_, st, err)) return false;
            m_.shared() = sh_;
        }
        const int made = sh_->sessions++;
        static_cast<Scratch&>(*this) = sh_->x;
        lane_[0] = Lane{m_.device(), &sh_->x, stream_, ra_st_, pf_st_, ra_ev_, ra_join_, gs_ev_, pf_ev_, pf_join_, ex_tally_, rec_blobs_, rec_n_};
        lane_[0].vc = &vc_;
        if (tp) {
            lane_[1].device = m_.card_device(1);
            lane_[1].x = &sh_->x1;
            lane_[1].stream = stream1_;
            lane_[1].vc = &vc1_;
        }
        for (int card = 0; card < m_.cards(); ++card) {
            OnCard on(lane_[card].device);
            for (const VisitCache& c : *lane_[card].vc) {
                cudaMemsetAsync(c.k_ring, 0, (size_t) kConvRing * kKvHeads * kHeadDim * 4, lane_[card].stream);
                cudaMemsetAsync(c.v_ring, 0, (size_t) kConvRing * kKvHeads * kHeadDim * 4, lane_[card].stream);
                cudaMemsetAsync(c.a_ring, 0, (size_t) kConvRing * E * 4, lane_[card].stream);
                cudaMemsetAsync(c.m_ring, 0, (size_t) kConvRing * E * 4, lane_[card].stream);
            }
            cudaStreamSynchronize(lane_[card].stream);
        }
        if (ok) cudaMemsetAsync(ex_tally_, 0, (size_t) expert_pairs() * 4, stream_);
        if (ok) cudaMemsetAsync(rec_n_, 0, (size_t) g_.visits.size() * 4, stream_);
        cudaStreamSynchronize(stream_);
        // DSPARK HOOK: a split drafter leaves the second card what the later sessions' caches take there
        const uint64_t later =
            tp ? (uint64_t) std::max(m_.sessions() - made - 1, 0) * session_bytes(g_, m_.context(), m_.cache_kv(), m_.cards()) : 0;
        return dspark_.init(m_.dspark(), g_, m_.context(), std::max(kMaxRows, kPromptChunk), sh_->tap, m_.flags().diag_dump,
                            tp ? m_.card_device(1) : -1, later, err);
    }

    model::Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens < 1) return {model::Status::Error, "inkling2: an empty window"};
        if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "inkling2: the window runs past the context"};
        std::string err;
        if (!ensure_positions(r.pos + r.n_tokens, err)) return {model::Status::Refused, "inkling2: " + err};
        hist_.resize((size_t) r.pos);
        for (int t0 = 0; t0 < r.n_tokens; t0 += kMaxRows) {
            const int n = std::min(kMaxRows, r.n_tokens - t0);
            const bool last = t0 + n == r.n_tokens;
            const bool want = r.row_tokens || (last && (r.next_token || r.logits));
            const int head = !want ? 0 : r.row_tokens ? n : 1;
            if (!forward(r.tokens + t0, nullptr, n, r.pos + t0, head, err)) return {model::Status::Error, "inkling2: " + err};
            lookups_ += (int64_t) n * g_.n_used * (int64_t) g_.visits.size();
            for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
            head_rows_ = head;
            if (!want) continue;
            if (!pick(r, t0 + n - head, head, err)) return {model::Status::Error, "inkling2: " + err};
            if (r.row_tokens)
                for (int i = 0; i < n; ++i) r.row_tokens[t0 + i] = picks_[(size_t) i];
            if (last && r.next_token) *r.next_token = picks_[(size_t) head - 1];
            if (last && r.logits)
                cudaMemcpyAsync(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, stream_);
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "inkling2: the window failed"};
        return cards_agree({});
    }

    // ---- batch windows (docs/design/batching.md): several sessions' windows in one pass through the weights, on this
    // session's scratch and stream. Each conversation keeps its caches and rings (the kernels take them per segment), its
    // drafter's context, its logits and its draws; a row gives the bits it gives in its own window.
    int batch_rows() const override { return kMaxRows; }

protected:
    // the hooks of the shared driver (model/batch_driver.hpp)
    const char* batch_name() const override { return "inkling2"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return sh_->batch; }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override { return ensure_positions(r.pos + r.n_tokens, err); }
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override {
        key.push_back((uint64_t) stage(v.w.tokens.data(), nullptr, v.w.rows, 0, v.w.positions.data()));
        key.push_back(cpu_ = cpu_layers());
        return check(err);
    }
    bool batch_forward(const model::BatchView& v, std::string&) override {
        view_ = &v;
        body(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos));
        view_ = nullptr;
        return true;
    }
    void batch_take(const model::BatchView& v, int i) override {
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const int h = v.head[i];
        const int64_t V = g_.n_vocab;
        hist_.resize((size_t) r.pos);
        hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
        dspark_.note(r.pos, r.n_tokens);   // DSPARK HOOK
        lookups_ += (int64_t) r.n_tokens * g_.n_used * (int64_t) g_.visits.size();
        head_rows_ = h;
        if (h == 0) return;
        cudaMemcpyAsync(logits_, blog_ + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
        if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
    }
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override {
        return draw(v.reqs[i], v.w.segs[(size_t) i].rows - v.head[i], v.head[i], err, v.stream);
    }
    model::Result batch_landed(const model::BatchView&, int) override { return cards_agree({}); }

public:
    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "inkling2: the prompt runs past the context"};
        if (r.pos == 0) restart_positions(r.n_tokens);
        if (std::string e; !ensure_positions(r.pos + r.n_tokens, e)) return {model::Status::Refused, "inkling2: " + e};
        hist_.resize((size_t) r.pos);
        if (sh_->prompt && r.n_tokens > 16) return cards_agree(sh_->prompt->read(r, hist_, target()));   // PROMPT HOOK
        std::string err;
        for (int t0 = 0; t0 < r.n_tokens; t0 += kMaxRows) {
            if (r.stop && r.stop()) break;
            const int n = std::min(kMaxRows, r.n_tokens - t0);
            if (!forward(r.tokens + t0, nullptr, n, r.pos + t0, 0, err)) return {model::Status::Error, "inkling2: " + err};
            for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
            if (r.progress && ((t0 / kMaxRows) % 64 == 63 || t0 + n == r.n_tokens)) {
                cudaStreamSynchronize(stream_);
                r.progress(t0 + n);
            }
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "inkling2: the prompt failed"};
        return cards_agree({});
    }

    // ---- [vision] images (vision.hpp, vision_encoder.hpp): a picture's rows stand in for its pad tokens' embeddings, taken
    // as they are (no embedding norm); the history holds the pad token at their positions.
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override {
        ImageEncoder& enc = m_.encoder();
        if (!enc.staged()) return {model::Status::NotImplemented, "inkling2: started without --vision"};
        std::string err;
        if (!enc.encode(data, bytes, rows, n_rows, grid, err)) return {model::Status::Error, "inkling2: " + err};
        if (n_rows <= 0 || rows.size() != (size_t) n_rows * (size_t) g_.n_embd)
            return {model::Status::Error, "inkling2: the projector's rows are not the model's width"};
        return {};
    }
    void images_done() override { m_.encoder().release(); }
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) override {
        if (pos + n_rows > m_.context()) return {model::Status::Refused, "inkling2: the picture runs past the context"};
        if (std::string e; !ensure_positions(pos + n_rows, e)) return {model::Status::Refused, "inkling2: " + e};
        hist_.resize((size_t) pos);
        if (sh_->prompt && n_rows > 16) return cards_agree(sh_->prompt->read_rows(rows, n_rows, pos, g_.image_token, hist_, target()));
        std::string err;
        for (int at = 0; at < n_rows; at += kMaxRows) {
            const int n = std::min(kMaxRows, n_rows - at);
            if (!forward(nullptr, rows + (size_t) at * g_.n_embd, n, pos + at, 0, err)) return {model::Status::Error, "inkling2: " + err};
            for (int i = 0; i < n; ++i) hist_.push_back(g_.image_token);
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "inkling2: the image rows failed"};
        return cards_agree({});
    }

    model::Result set_logit_bias(const float* bias) override {
        bias_on_ = bias != nullptr;
        if (!bias_on_) return {};
        std::string e;
        if (!device_bias(d_bias_, bias, e)) return {model::Status::Error, "inkling2: " + e};
        return {};
    }

    // a draw of one row again, with the tokens the mask bans
    model::Result resample_row(int row, const float* bias, int32_t& token) override {
        std::string e;
        if (row < 0 || row >= head_rows_) return {model::Status::Error, "inkling2: the row is not in the last window"};
        if (!device_bias(d_mask_, bias, e)) return {model::Status::Error, "inkling2: " + e};
        bk::SamplerParams sp = sampling_;
        sp.logit_bias = d_mask_;
        sp.counter += (uint64_t) row;
        bk::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab,
                          history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr, history_len_, sp, pick_ + 24, stream_);
        int32_t t = 0;
        if (cudaMemcpyAsync(&t, pick_ + 24, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "inkling2: the masked draw failed"};
        token = t;
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "inkling2: the session keeps the last window's logits only"};
        float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
        int32_t* d_pick = pick_ + 16;
        if (cudaMemcpyAsync(d_pick, picks, (size_t) n * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "inkling2: the picks' upload failed"};
        bk::row_logprobs(logits_ + (size_t) row0 * g_.n_vocab, n, g_.n_vocab, d_pick, top, d_out, lp_, stream_);
        if (cudaMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "inkling2: the log probabilities failed"};
        return {};
    }

    // SLEEP / WAKE: the card's copies of the RAM experts go back to RAM (decode reads them there) and return at the wake; the
    // driver moves the rest. A model that kept every expert on the card has nothing to lend: ok, no slots, SLEEP goes on.
    model::Result set_low_memory(bool low, int64_t& expert_slots) override {
        if (!m_.elastic()) return {};
        cudaStreamSynchronize(stream_);
        const int64_t before = m_.promoted();
        m_.lend(low, stream_);
        granite::log::info("granite inkling2", low ? "sleep: %lld expert copies go back to RAM (decode reads them there)" : "wake: %lld expert copies return to the card",
                          (long long) (low ? before : m_.promoted()));
        expert_slots = expert_pairs() - m_.spill().spilled + m_.promoted();
        return {};
    }

    // VRAM: the copies resize to leave `mib` free (< 0: the start's --vram-reserve-mib). A static spill or none has no
    // copies to resize: refused unless the card already leaves that much.
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override {
        cudaStreamSynchronize(stream_);
        const bool fits = m_.resize_reserve((uint64_t) (mib < 0 ? std::max(m_.flags().vram_reserve_mib, 0) : mib) << 20, stream_);
        expert_slots = m_.elastic() ? expert_pairs() - m_.spill().spilled + m_.promoted() : -1;
        if (!fits) return {model::Status::Error, "inkling2: the card cannot leave " + std::to_string(mib) + " MiB free: the experts it holds are not copies"};
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        if (row < 0 || row >= head_rows_) return {model::Status::Error, "inkling2: no logits for that row"};
        if (cudaMemcpy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "inkling2: copying the logits failed"};
        return {};
    }

    model::Result set_history(const int32_t* tokens, int64_t n) override {
        hist_.assign(tokens, tokens + n);
        return {};
    }

    // DSPARK HOOK: the drafter's windows (the anchor and up to seven drafts) and blocks
    int max_window() const override { return dspark_.on() ? std::clamp(m_.flags().spec, 1, kMaxRows) : 1; }
    bool copy_drafts() const override { return max_window() > 1; }   // prompt lookup: any window's rows verify alike
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override { return dspark_.draft_begin(anchor, pos, n, stream_); }
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override {
        return dspark_.draft_end(ids, conf, max_n, n, need, stream_);
    }

    // ---- conversations: the full-attention visits' cells by position (save_cells / restore_cells), the window rings and
    // the convolutions' rings by checkpoint (running_state). A window ring holds window + kMaxRows positions and a
    // convolution ring kConvRing, so a checkpoint at `pos` is intact while the session has not run more than kMaxRows
    // rows past it.
    int kv_heads_local() const { return kKvHeads / m_.cards(); }
    size_t elem() const { return (m_.cache_fp8() || m_.cache_int8()) ? 1 : 2; }
    uint64_t cell_bytes() const { return (uint64_t) kv_heads_local() * kHeadDim * elem(); }
    uint64_t scale_cell_bytes() const { return m_.cache_int8() ? (uint64_t) kv_heads_local() * (kHeadDim / 64) * 2 : 0; }
    size_t scale_bytes_of(const VisitCache& c) const {
        return (size_t) scale_cell_bytes() * (size_t) c.cap;
    }

    // The elastic KV: before a run reaches `positions`, the full visits' caches back them (in steps of kElasticKvStep cells),
    // and when the card has no room the RAM experts' card copies go back to RAM first, the least routed first. False when
    // even without any copy there is no room.
    static constexpr int64_t kElasticKvStep = 8192;
    static constexpr uint64_t kElasticKeep = 512ull << 20;   // free bytes a grow leaves (the driver, the graphs)
    bool ensure_positions(int64_t positions, std::string& err) {
        if (elastic_.empty() || positions <= backed_) return true;
        const int64_t target = std::min<int64_t>(m_.context(), (positions + kElasticKvStep - 1) / kElasticKvStep * kElasticKvStep);
        const uint64_t bytes = cell_bytes() * (uint64_t) target;
        const uint64_t sbytes = scale_cell_bytes() * (uint64_t) target;
        uint64_t grow = (uint64_t) elastic_.size() * (bytes - std::min<uint64_t>(bytes, elastic_[0]->backed())) + (64ull << 20);
        if (!elastic_sc_.empty())
            grow += (uint64_t) elastic_sc_.size() * (sbytes - std::min<uint64_t>(sbytes, elastic_sc_[0]->backed()));
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const uint64_t keep_free = m_.held_free(kElasticKeep);
        if (free_b < grow + keep_free) {
            const uint64_t freed = m_.demote(grow + keep_free - free_b, stream_);
            granite::log::info("granite inkling2", "elastic spill: the caches grow to %lld positions; %.2f GiB of expert copies go back to RAM "
                              "(%lld stay on the card)", (long long) target, (double) freed / (double) (1ull << 30), (long long) m_.promoted());
        }
        for (auto& a : elastic_)
            if (!a->ensure(bytes, 0, err)) {
                err = "the caches cannot grow to " + std::to_string(target) + " positions: " + err;
                return false;
            }
        for (auto& a : elastic_sc_)
            if (!a->ensure(sbytes, 0, err)) {
                err = "the cache scales cannot grow to " + std::to_string(target) + " positions: " + err;
                return false;
            }
        backed_ = target;
        return true;
    }
    // A conversation starts over (a prompt at position 0): the caches give back the cells past what it needs (never below
    // the base), and the RAM experts come back to the card while it has room.
    void restart_positions(int64_t positions) {
        if (elastic_.empty()) return;
        const int64_t keep = std::max<int64_t>(core::kElasticKvBase, (positions + kElasticKvStep - 1) / kElasticKvStep * kElasticKvStep);
        if (keep < backed_) {
            cudaStreamSynchronize(stream_);
            for (auto& a : elastic_) a->trim(cell_bytes() * (uint64_t) keep);
            for (auto& a : elastic_sc_) a->trim(scale_cell_bytes() * (uint64_t) keep);
            backed_ = std::min<int64_t>(backed_, (int64_t) (elastic_[0]->backed() / cell_bytes()));
        }
        if (m_.promoted() < m_.spill().spilled && !m_.lent()) {
            cudaStreamSynchronize(stream_);
            const uint64_t need_cells = (uint64_t) std::max<int64_t>(0, keep - backed_);
            m_.promote(m_.held_free(kElasticKeep) +
                       ((uint64_t) elastic_.size() * cell_bytes() + (uint64_t) elastic_sc_.size() * scale_cell_bytes()) * need_cells);
        }
    }
    size_t kv_bytes_of(const VisitCache& c) const { return (size_t) kv_heads_local() * (size_t) c.cap * kHeadDim * elem(); }
    size_t conv_ring_bytes() const { return (size_t) kConvRing * (2 * kKvHeads * kHeadDim + 2 * (size_t) g_.n_embd) * 4; }

    size_t running_bytes() const override {
        size_t n = 0;
        const size_t kv_ring = (size_t) kConvRing * kKvHeads * kHeadDim * 4;
        for (const VisitCache& c : vc_) {
            n += (c.ring ? 2 * (kv_bytes_of(c) + scale_bytes_of(c)) : 0) + conv_ring_bytes();
            if (m_.cards() > 1)
                n += (c.ring ? 2 * (kv_bytes_of(c) + scale_bytes_of(c)) : 0) + 2 * kv_ring;
        }
        return n + dspark_.running_bytes();   // DSPARK HOOK
    }

    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override {
        if (save && (int64_t) hist_.size() - pos > kMaxRows)
            return {model::Status::Error, "inkling2: the rings have moved on more than " + std::to_string(kMaxRows) + " positions past the checkpoint"};
        if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "inkling2: a checkpoint past the session's position"};
        const size_t kv_ring = (size_t) kConvRing * kKvHeads * kHeadDim * 4, e_ring = (size_t) kConvRing * g_.n_embd * 4;
        for (const VisitCache& c : vc_) {
            std::vector<core::DeviceRegion>& to = st.regions;
            if (c.ring) {
                to.push_back({c.k, kv_bytes_of(c)});
                to.push_back({c.v, kv_bytes_of(c)});
                if (m_.cache_int8()) {
                    to.push_back({c.ks, scale_bytes_of(c)});
                    to.push_back({c.vs, scale_bytes_of(c)});
                }
            }
            to.push_back({c.k_ring, kv_ring});
            to.push_back({c.v_ring, kv_ring});
            to.push_back({c.a_ring, e_ring});
            to.push_back({c.m_ring, e_ring});
        }
        dspark_.running_regions(st);   // DSPARK HOOK
        st.stream = stream_;
        if (m_.cards() > 1) {   // card 1 holds its own sharded KV rings and k_ring/v_ring shard
            for (const VisitCache& c : vc1_) {
                if (c.ring) {
                    st.peer_regions.push_back({c.k, kv_bytes_of(c)});
                    st.peer_regions.push_back({c.v, kv_bytes_of(c)});
                    if (m_.cache_int8()) {
                        st.peer_regions.push_back({c.ks, scale_bytes_of(c)});
                        st.peer_regions.push_back({c.vs, scale_bytes_of(c)});
                    }
                }
                st.peer_regions.push_back({c.k_ring, kv_ring});
                st.peer_regions.push_back({c.v_ring, kv_ring});
            }
            st.peer_stream = stream1_;
            st.peer_device = m_.card_device(1);
        }
        return {};
    }

    model::Result running_restored(int64_t pos, const uint8_t*) override {
        if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
        if (m_.cards() > 1) {   // card 1's sharded KV rings and k_ring/v_ring came via peer_regions; replicate a_ring/m_ring
            const size_t e_ring = (size_t) kConvRing * g_.n_embd * 4;
            bool ok = true;
            const auto copy = [&](void* to, const void* from, size_t n) {
                if (to && from) ok = cudaMemcpyAsync(to, from, n, cudaMemcpyDefault, stream_) == cudaSuccess && ok;
            };
            for (size_t i = 0; i < vc_.size(); ++i) {
                const VisitCache &a = vc_[i], &b = vc1_[i];
                copy(b.a_ring, a.a_ring, e_ring);
                copy(b.m_ring, a.m_ring, e_ring);
            }
            if (!ok || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "inkling2: copying the rings to the second card failed"};
        }
        return {};
    }

    int cell_format() const { return m_.cache_int8() ? 4 : m_.cache_fp8() ? 1 : 3; }   // 3: fp16, 1: E4M3, 4: int8 g64

    size_t cells_bytes(int64_t positions) const override {
        size_t n = 0;
        const size_t per = (size_t) kKvHeads * kHeadDim * elem() + (m_.cache_int8() ? (size_t) kKvHeads * (kHeadDim / 64) * 2 : 0);
        for (const VisitCache& c : vc_)
            if (!c.ring) n += 2 * (size_t) positions * per;
        return n + dspark_.cells_bytes(positions);   // DSPARK HOOK
    }

    // A full-attention visit's cache is persisted in canonical 8-head cell-major layout ([cell][kKvHeads][dim]),
    // interoperable between 1-GPU and 2-GPU TP2 sharded KV sessions via per-cell gather/scatter.
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (positions > m_.context()) return {model::Status::Error, "inkling2: positions past the context"};
        cudaStreamSynchronize(stream_);
        if (m_.cards() > 1) {
            OnCard on(m_.card_device(1));
            cudaStreamSynchronize(stream1_);
        }
        kv.clear();
        const size_t run = (size_t) positions * kKvHeads * kHeadDim * elem();
        const size_t srun = m_.cache_int8() ? (size_t) positions * kKvHeads * (kHeadDim / 64) * 2 : 0;
        const size_t half_cell = (size_t) kv_heads_local() * kHeadDim * elem();
        const size_t half_scell = (size_t) scale_cell_bytes();
        const auto down_single = [](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return cudaMemcpy(p, (const uint8_t*) dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        const auto down_gather = [&](const void* d0, const void* d1, size_t cell_b, core::ConversationBuffer& to) {
            return split_cells_down(d0, d1, m_.card_device(1), stream_, stream1_, cell_b, positions, to);
        };
        for (size_t slot = 0; slot < vc_.size(); ++slot) {
            const VisitCache& c = vc_[slot];
            if (c.ring) continue;
            core::ConversationKv k;
            k.format = cell_format();
            k.page_size = 1;
            k.cells = positions;
            k.heads = kKvHeads;
            k.head_dim = kHeadDim;
            k.k.resize_for_overwrite(run);
            k.v.resize_for_overwrite(run);
            if (srun) {
                k.k_scale.resize_for_overwrite(srun);
                k.v_scale.resize_for_overwrite(srun);
            }
            bool ok = true;
            if (m_.cards() == 1) {
                ok = down_single(c.k, k.k) && down_single(c.v, k.v) &&
                     (!srun || (down_single(c.ks, k.k_scale) && down_single(c.vs, k.v_scale)));
            } else {
                const VisitCache& c1 = vc1_[slot];
                ok = down_gather(c.k, c1.k, half_cell, k.k) && down_gather(c.v, c1.v, half_cell, k.v) &&
                     (!srun || (down_gather(c.ks, c1.ks, half_scell, k.k_scale) &&
                                down_gather(c.vs, c1.vs, half_scell, k.v_scale)));
            }
            if (!ok) return {model::Status::Error, "inkling2: reading a cache back failed"};
            kv.push_back(std::move(k));
        }
        if (!dspark_.save_cells(kv, positions, stream_)) return {model::Status::Error, "inkling2: reading the drafter's cache back failed"};   // DSPARK HOOK
        return {};
    }

    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (positions > m_.context()) return {model::Status::Error, "inkling2: positions past the context"};
        if (std::string e; !ensure_positions(positions, e)) return {model::Status::Refused, "inkling2: " + e};
        cudaStreamSynchronize(stream_);
        if (m_.cards() > 1) {
            OnCard on(m_.card_device(1));
            cudaStreamSynchronize(stream1_);
        }
        const size_t run = (size_t) positions * kKvHeads * kHeadDim * elem();
        const size_t srun = m_.cache_int8() ? (size_t) positions * kKvHeads * (kHeadDim / 64) * 2 : 0;
        const size_t half_cell = (size_t) kv_heads_local() * kHeadDim * elem();
        const size_t half_scell = (size_t) scale_cell_bytes();
        const auto up_single = [&](void* dev, const core::ConversationBuffer& from, size_t nbytes, cudaStream_t st) {
            return from.visit(0, nbytes, [&](const uint8_t* p, size_t n, size_t at) {
                return cudaMemcpyAsync((uint8_t*) dev + at, p, n, cudaMemcpyHostToDevice, st) == cudaSuccess;
            });
        };
        const auto up_scatter = [&](void* d0, void* d1, size_t cell_b, const core::ConversationBuffer& from) {
            return split_cells_up(d0, d1, m_.card_device(1), stream_, stream1_, cell_b, positions, from);
        };
        size_t i = 0;
        for (size_t slot = 0; slot < vc_.size(); ++slot) {
            const VisitCache& c = vc_[slot];
            if (c.ring) continue;
            if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != kKvHeads ||
                kv[i].k.size() < run || kv[i].v.size() < run || (srun && (kv[i].k_scale.size() < srun || kv[i].v_scale.size() < srun)))
                return {model::Status::Error, "inkling2: a parked conversation has other caches"};
            if (m_.cards() == 1) {
                if (!up_single(c.k, kv[i].k, run, stream_) || !up_single(c.v, kv[i].v, run, stream_) ||
                    (srun && (!up_single(c.ks, kv[i].k_scale, srun, stream_) || !up_single(c.vs, kv[i].v_scale, srun, stream_))))
                    return {model::Status::Error, "inkling2: writing a cache back failed"};
            } else {
                const VisitCache& c1 = vc1_[slot];
                if (!up_scatter(c.k, c1.k, half_cell, kv[i].k) || !up_scatter(c.v, c1.v, half_cell, kv[i].v) ||
                    (srun && (!up_scatter(c.ks, c1.ks, half_scell, kv[i].k_scale) ||
                              !up_scatter(c.vs, c1.vs, half_scell, kv[i].v_scale))))
                    return {model::Status::Error, "inkling2: writing sharded caches back failed"};
            }
            ++i;
        }
        if (dspark_.on() && !dspark_.restore_cells(kv, i, positions, stream_))   // DSPARK HOOK
            return {model::Status::Error, "inkling2: a parked conversation has no drafter cells"};
        if (cudaStreamSynchronize(stream_) != cudaSuccess || (m_.cards() > 1 && cudaStreamSynchronize(stream1_) != cudaSuccess))
            return {model::Status::Error, "inkling2: writing a cache back failed"};
        return {};
    }

    int64_t kv_bytes() const override {
        int64_t n = 0;
        for (const VisitCache& c : vc_) n += 2 * (int64_t) (kv_bytes_of(c) + scale_bytes_of(c));
        return n * (int64_t) m_.cards();
    }

    // ---- the console's experts: a lookup is a hit when its expert is on the card. With every expert resident that is each
    // window's rows times the experts a row takes at each of its visits; with a spill the card's running counts say which
    // experts the lookups went to, and those whose experts are in RAM are no hits
    ExpertCounts expert_counts() const override {
        if (!m_.spill().any() || !ex_tally_) return {lookups_, lookups_, 0, 0};
        std::vector<uint32_t> t;
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !read_tally(t)) return {lookups_, lookups_, 0, 0};
        const CardShare sh = card_share(t, g_.n_expert, [&](int l, int e) { return m_.on_card(l, e); });
        return {(int64_t) sh.card, (int64_t) sh.all, 0, 0};
    }
    // tensor parallelism: each card its half of every expert (half the slots) and a copy of the caches
    std::vector<CardExperts> experts_by_card() const override {
        std::vector<CardExperts> out;
        for (int card = 0; card < m_.cards(); ++card) {
            CardExperts ce{m_.card_device(card), 0, 0, card > 0};
            for (int l = 0; l < g_.n_layers; ++l) {
                const LayerWeights& w = m_.layer(l, card);
                ce.slots += (g_.n_expert - w.n_spill) / m_.cards();
                ce.bytes += (uint64_t) (g_.n_expert - w.n_spill) * w.expert_stride;
            }
            out.push_back(ce);
        }
        return out;
    }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !read_tally(tally_h_)) return false;
        map_.take(tally_h_, total, homes, routed);
        return true;
    }
    std::string info_words() const override {
        const std::string n = std::to_string(expert_pairs() - m_.spill().spilled);
        uint64_t ram = 0;
        for (int l = 0; l < g_.n_layers; ++l) ram += (uint64_t) m_.layer(l).n_spill * m_.layer(l).expert_stride;
        return "expert_slots=" + n + " expert_slots_primary=" + n + " ram_experts_mib=" + std::to_string(ram >> 20) +
               (m_.cache_int8() ? " kv=int8 " : m_.cache_fp8() ? " kv=fp8 " : " kv=fp16 ") +
               program::spill_words({0, expert_pairs(), 0});
    }

private:
    int64_t expert_pairs() const { return (int64_t) g_.n_layers * g_.n_expert; }

    // After a call that returned `r` with both cards synced: a call whose exchange timed out fails (Exchange; so does
    // every later one). --diag-tp-check: under TP2 KV sharding, each card holds disjoint KV heads [0..3] vs [4..7],
    // while post-attention (a_ring) and post-MLP (m_ring) residual states MUST match bitwise at every visit; sharded
    // k_ring/v_ring slices and KV slabs are verified finite and readable on both cards.
    model::Result cards_agree(model::Result r) {
        if (!r.ok() || m_.cards() < 2) return r;
        if (sh_->words.aborted())
            return {model::Status::Error, "inkling2: tensor parallelism: a card waited too long for the other card's experts' sum"};
        if (!m_.flags().diag_tp_check) return r;
        if (cudaStreamSynchronize(stream1_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "inkling2: a card failed before the tensor-parallel check"};
        const size_t kv_ring = (size_t) kConvRing * kKvHeads * kHeadDim * 4, e_ring = (size_t) kConvRing * g_.n_embd * 4;
        const int half_ch = (kKvHeads / 2) * kHeadDim;
        std::vector<uint8_t> a, b;
        std::string bad;
        const auto same = [&](const void* p0, const void* p1, size_t n, const char* what, size_t slot) {
            if (!bad.empty() || n == 0) return;
            a.resize(n);
            b.resize(n);
            if (cudaMemcpy(a.data(), p0, n, cudaMemcpyDeviceToHost) != cudaSuccess)
                bad = std::string("reading card 0 ") + what + " back failed";
            else {
                OnCard on(m_.card_device(1));
                if (cudaMemcpy(b.data(), p1, n, cudaMemcpyDeviceToHost) != cudaSuccess)
                    bad = std::string("reading card 1 ") + what + " back failed";
            }
            if (bad.empty() && std::memcmp(a.data(), b.data(), n) != 0)
                bad = std::string("the cards' ") + what + " of visit cache " + std::to_string(slot) + " differ";
        };
        const auto finite_ring_shards = [&](const float* p0, const float* p1, const char* what, size_t slot) {
            if (!bad.empty()) return;
            a.resize(kv_ring);
            b.resize(kv_ring);
            if (cudaMemcpy(a.data(), p0, kv_ring, cudaMemcpyDeviceToHost) != cudaSuccess) {
                bad = std::string("reading card 0 ") + what + " back failed";
                return;
            }
            {
                OnCard on(m_.card_device(1));
                if (cudaMemcpy(b.data(), p1, kv_ring, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    bad = std::string("reading card 1 ") + what + " back failed";
                    return;
                }
            }
            const float* f0 = reinterpret_cast<const float*>(a.data());
            const float* f1 = reinterpret_cast<const float*>(b.data());
            for (int r_i = 0; r_i < kConvRing && bad.empty(); ++r_i) {
                for (int c_i = 0; c_i < half_ch; ++c_i) {
                    if (!std::isfinite(f0[(size_t) r_i * kKvHeads * kHeadDim + c_i]) ||
                        !std::isfinite(f1[(size_t) r_i * kKvHeads * kHeadDim + half_ch + c_i])) {
                        bad = std::string("non-finite ") + what + " shard in visit cache " + std::to_string(slot);
                        break;
                    }
                }
            }
        };
        const auto check_kv_shard = [&](const void* p0, const void* p1, size_t n, const char* what, size_t slot) {
            if (!bad.empty() || n == 0) return;
            a.resize(n);
            b.resize(n);
            if (cudaMemcpy(a.data(), p0, n, cudaMemcpyDeviceToHost) != cudaSuccess) {
                bad = std::string("reading card 0 ") + what + " in visit cache " + std::to_string(slot) + " back failed";
                return;
            }
            OnCard on(m_.card_device(1));
            if (cudaMemcpy(b.data(), p1, n, cudaMemcpyDeviceToHost) != cudaSuccess)
                bad = std::string("reading card 1 ") + what + " in visit cache " + std::to_string(slot) + " back failed";
        };
        const size_t cells = (size_t) hist_.size() * (size_t) cell_bytes();
        const size_t scells = (size_t) hist_.size() * (size_t) scale_cell_bytes();
        for (size_t i = 0; i < vc_.size(); ++i) {
            const VisitCache &c0 = vc_[i], &c1 = vc1_[i];
            check_kv_shard(c0.k, c1.k, c0.ring ? kv_bytes_of(c0) : cells, "sharded keys", i);
            check_kv_shard(c0.v, c1.v, c0.ring ? kv_bytes_of(c0) : cells, "sharded values", i);
            if (m_.cache_int8()) {
                check_kv_shard(c0.ks, c1.ks, c0.ring ? scale_bytes_of(c0) : scells, "sharded key scales", i);
                check_kv_shard(c0.vs, c1.vs, c0.ring ? scale_bytes_of(c0) : scells, "sharded value scales", i);
            }
            finite_ring_shards(c0.k_ring, c1.k_ring, "key convolution ring", i);
            finite_ring_shards(c0.v_ring, c1.v_ring, "value convolution ring", i);
            same(c0.a_ring, c1.a_ring, e_ring, "attention convolution ring", i);
            same(c0.m_ring, c1.m_ring, e_ring, "experts' convolution ring", i);
        }
        if (!bad.empty()) return {model::Status::Error, "inkling2: tensor parallelism: " + bad + " at position " + std::to_string(hist_.size())};
        ++tp_checks_;
        return r;
    }

    // On the current device.
    void* alloc(size_t bytes, bool& ok) {
        void* p = nullptr;
        int dev = 0;
        if (!ok || cudaGetDevice(&dev) != cudaSuccess || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs_.emplace_back(dev, p);
        return p;
    }

    // The running counts of the experts' lookups.
    bool read_tally(std::vector<uint32_t>& t) const {
        t.assign((size_t) expert_pairs(), 0u);
        return cudaMemcpy(t.data(), ex_tally_, t.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    }

    // A visit is three calls: run_attention, run_experts, finish_layer. Tensor parallelism makes each of them on both cards
    // before the next. The first and the last end in a kernel that waits on its card until the other card's has started, and
    // the first launch of a kernel can wait until its card is idle: one launched between the two would never see it idle.
    //
    // Visit `v` on card `card` over `rows` rows, up to its MLP's input: `hid` its input, `blocks` the finished blocks before
    // it, `msgs` (or null) the previous pass's messages [kStreams][rows][E]; `full_keys` bounds a full-attention visit's keys.
    void run_attention(int card, const Visit& v, const float* hid, const float* const* blocks, int n_blocks, const float* msgs,
                       int rows, int64_t full_keys) {
        const int l = v.layer;
        Lane& k = lane_[card];
        const Scratch& x = *k.x;
        const LayerWeights& w = m_.layer(l, card);
        const bool full = !g_.swa[(size_t) l];
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        VisitCache& c = (*k.vc)[(size_t) v.slot];
        const bool ahead = kExpertsAhead && m_.cards() == 1;   // the side streams are a lone card's
        const float* norms[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm, full ? w.v_norm : w.attn_norm};
        const int n_in = full ? 3 : 1;   // the attention's distinct inputs before the controllers
        // the attention's inputs: the mixes (layer 0's input as it is), normed into q8_1; in the loop's later passes each
        // first takes its message through its controller
        MixNorm mn;
        for (int i = 0; i < n_blocks; ++i) mn.st.s[mn.st.n++] = blocks[i];
        mn.st.s[mn.st.n++] = hid;
        mn.queries = w.attn_query;
        mn.eps = g_.rms_eps;
        mn.kv_pos = view_ ? nullptr : x.pos_d_;   // the attention's older cells into L2 while this mix and the projections run
        mn.kv_k = view_ ? nullptr : c.k;          // (one conversation's window only)
        mn.kv_v = c.v;
        mn.kv_cap = c.cap;
        mn.kv_window = c.ring ? g_.window : 0;
        mn.kv_cell = (int) cell_bytes();
        mn.ring_k = c.k_ring;
        mn.ring_v = c.v_ring;
        mn.ring_a = c.a_ring;
        if (!msgs) {
            for (int j = 0; j < n_in; ++j) {
                mn.norm[j] = norms[j];
                mn.q8[j] = x.xq_[j];
            }
            mix_norm(mn, n_in, rows, k.stream);
        } else {
            mn.mix_out = x.mix_;
            mn.out_stride = (int64_t) RE;
            mix_norm(mn, n_in, rows, k.stream);
            CtrlArgs ca;
            for (int s = 0; s < 3; ++s) {
                ca.dest[s] = x.mix_ + (full ? s : 0) * RE;
                ca.msg[s] = msgs + s * RE;
                ca.down[s] = w.ctrl_down[s];
                ca.up[s] = w.ctrl_gf[s];
                ca.norm[s] = norms[s];
                ca.q8[s] = x.xq_[s];
            }
            ca.scratch = x.ctrl_scr_;
            ca.eps = g_.rms_eps;
            controllers(ca, 3, rows, k.stream);
        }
        // tensor parallelism: card c computes ONLY its own key/value groups [g0, g0 + ng) (both Q/R/Gate/Sink and
        // sharded K/V + full-layer dynamic conv taps), saving -120.3 MB/tok/GPU in w.proj and -50% KV VRAM per card.
        const int ng = kKvHeads / m_.cards(), g0 = card * ng;
        // the projections: one product over every row of the fused matrix when the three inputs are one
        AttnPrep ap;
        if (!w.proj_tiles.empty()) {   // each part of the card's rows as the file has it, where the whole product writes it
            const bool one = !full && !msgs;
            float* yk = one ? x.y_ + kProjQ : x.y_ + (size_t) rows * kProjQ;
            float* yv = one ? yk + kProjKV : yk + (size_t) rows * kProjKV;
            ap.yq = x.y_;
            ap.yk = yk;
            ap.yv = yv;
            ap.ldq = one ? kProj : kProjQ;
            ap.ldk = ap.ldv = one ? kProj : kProjKV;
            DenseCall dc;
            for (const DenseTiles& d : w.proj_tiles) {
                DensePart& p = dc.part[dc.n++];
                const int in = d.row0 < kRowK ? 0 : d.row0 < kRowV ? 1 : 2;
                p.type = d.type;
                p.rows = d.rows;
                p.w = d.w;
                p.x = x.xq_[one ? 0 : in];
                p.y = in == 0 ? x.y_ + d.row0 : in == 1 ? yk + (d.row0 - kRowK) : yv + (d.row0 - kRowV);
                p.ld = in == 0 ? ap.ldq : ap.ldk;
            }
            dense_rows(dc, rows, k.stream);
        } else if (m_.cards() > 1) {
            const bool one = !full && !msgs;
            const int h0 = g0 * (kHeads / kKvHeads), nh = ng * (kHeads / kKvHeads);
            const int ldq = one ? kProj : kProjQ, ldkv = one ? kProj : kProjKV;
            float* yk = one ? x.y_ + kProjQ : x.y_ + (size_t) rows * kProjQ;
            float* yv = one ? yk + kProjKV : yk + (size_t) rows * kProjKV;
            bk::Q80Segments sg;
            const auto add = [&](int row0, int n, const void* in, float* y, int ld) {
                sg.row0[sg.n] = row0, sg.n_out[sg.n] = n, sg.x[sg.n] = in, sg.y[sg.n] = y, sg.ld[sg.n] = ld;
                ++sg.n;
            };
            // the card's query-side rows (each range's first row and rows a head), each where the whole product writes it
            constexpr int kSide[4][2] = {{kOffQ, kHeadDim}, {kOffR, kRel}, {kOffGate, kHeadDim}, {kOffSink, 1}};
            for (const auto& s : kSide) add(s[0] + h0 * s[1], nh * s[1], x.xq_[0], x.y_ + s[0] + h0 * s[1], ldq);
            // the card's sharded K and V rows (and dynamic conv taps on full-attention layers)
            const void* xk = one ? x.xq_[0] : x.xq_[1];
            const void* xv = one ? x.xq_[0] : x.xq_[2];
            add(kRowK + g0 * kHeadDim, ng * kHeadDim, xk, yk + g0 * kHeadDim, ldkv);
            add(kRowV + g0 * kHeadDim, ng * kHeadDim, xv, yv + g0 * kHeadDim, ldkv);
            if (full) {
                add(kRowK + kOffTaps + g0 * kConv, ng * kConv, xk, yk + kOffTaps + g0 * kConv, ldkv);
                add(kRowV + kOffTaps + g0 * kConv, ng * kConv, xv, yv + kOffTaps + g0 * kConv, ldkv);
            }
            bk::native_q8_0_mmvq_segments(w.proj, sg, E, rows, k.stream);
            ap.yq = x.y_;
            ap.yk = yk;
            ap.yv = yv;
            ap.ldq = ldq;
            ap.ldk = ap.ldv = ldkv;
        } else if (!full && !msgs) {
            bk::native_q8_0_mmvq(w.proj, x.xq_[0], x.y_, E, kProj, rows, k.stream);
            ap.yq = x.y_;
            ap.yk = x.y_ + kProjQ;
            ap.yv = x.y_ + kProjQ + kProjKV;
            ap.ldq = ap.ldk = ap.ldv = kProj;
        } else {
            float* yk = x.y_ + (size_t) rows * kProjQ;
            float* yv = yk + (size_t) rows * kProjKV;
            // the three products in one launch, each row range with its own input (the same bits as three calls)
            bk::Q80Segments sg;
            sg.n = 3;
            sg.row0[0] = 0, sg.row0[1] = kRowK, sg.row0[2] = kRowV;
            sg.n_out[0] = kProjQ, sg.n_out[1] = sg.n_out[2] = kProjKV;
            sg.x[0] = x.xq_[0], sg.x[1] = x.xq_[1], sg.x[2] = x.xq_[2];
            sg.y[0] = x.y_, sg.y[1] = yk, sg.y[2] = yv;
            bk::native_q8_0_mmvq_segments(w.proj, sg, E, rows, k.stream);
            ap.yq = x.y_;
            ap.yk = yk;
            ap.yv = yv;
            ap.ldq = kProjQ;
            ap.ldk = ap.ldv = kProjKV;
        }
        // a window of up to kGuessRows rows: the experts guessed for this visit beside the visit before's router (each row's
        // kGuessExperts / rows best) into L2 on the other side stream, while the attention and the glue before the experts
        // run (it starts once the projections are done)
        const int vi = (int) (&v - g_.visits.data());
        const bool guess = guesses(rows);
        if (guess && vi > 0) {
            const bk::NativeExpertLayout Lx = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            cudaEventRecord(k.pf_ev, k.stream);
            cudaStreamWaitEvent(k.pf_st, k.pf_ev, 0);
            cudaStreamWaitEvent(k.pf_st, k.gs_ev, 0);
            expert_prefetch(x.gs_ids_ + (size_t) vi * kGuessExperts, kGuessExperts / rows * rows, w.blob_table, (uint64_t) Lx.down_off & ~(uint64_t) 15,
                            x.pf_sink_, k.pf_st);
            k.pf_on = true;
        }
        // convolutions, clips, caches (the attention prepares them)
        ap.pos = x.pos_d_;
        ap.full = full;
        ap.k_conv = w.k_conv;
        ap.v_conv = w.v_conv;
        ap.q_scale = w.q_clip;
        ap.r_scale = w.r_clip;
        ap.qk_clip = g_.qk_clip;
        ap.rel_clip = g_.rel_clip;
        ap.eps = g_.rms_eps;
        ap.log_floor = g_.log_floor;
        ap.log_alpha = g_.log_alpha;
        ap.k_ring = c.k_ring;
        ap.v_ring = c.v_ring;
        ap.k_cache = c.k;
        ap.v_cache = c.v;
        ap.k_scale = c.ks;
        ap.v_scale = c.vs;
        ap.cap = c.cap;
        ap.fp8 = m_.cache_fp8();
        ap.q = x.q_;
        ap.r = x.r_;
        ap.sink = x.sink_;
        // the attention, gated by its row's gate projection and rounded for the output projection
        AttnArgs aa;
        aa.q = x.q_;
        aa.r = x.r_;
        aa.sink = x.sink_;
        aa.rel_table = w.rel_table;
        aa.pos = x.pos_d_;
        aa.k_cache = c.k;
        aa.v_cache = c.v;
        aa.k_scale = c.ks;
        aa.v_scale = c.vs;
        aa.cap = c.cap;
        aa.fp8 = m_.cache_fp8();
        aa.window = c.ring ? g_.window : 0;
        aa.scale = 1.0f / std::sqrt((float) kHeadDim);
        aa.gate = ap.yq + kOffGate;
        aa.gate_ld = ap.ldq;
        aa.q8 = x.xo_;
        ap.g0 = aa.g0 = g0;
        ap.ng = aa.ng = ng;
        ap.kv_stride = aa.kv_stride = ng;
        if (m_.cards() > 1) aa.sent = sh_->words.sent(card);   // the output projection below sends the card's share
        const Segments seg = segments(card, v.slot);   // a batch window's: each conversation's caches of this visit
        ap.seg = aa.seg = seg;
        attention_window(ap, aa, rows, c.ring ? (int64_t) g_.window : full_keys, x.att_scr_, k.stream);
        if (m_.cards() > 1) {   // the card's heads' columns: its sum here and in the other card's rows (post_attn adds them)
            bk::Q80Segments op;
            op.n = 1;
            op.n_out[0] = E;
            op.x[0] = x.xo_;
            op.y[0] = x.o_;
            op.y2[0] = lane_[1 - card].x->o_recv_;
            bk::native_q8_0_mmvq_segments(w.out_part, op, kOutRows / m_.cards(), rows, k.stream);
        } else {
            bk::native_q8_0_mmvq(w.out, x.xo_, x.o_, kOutRows, E, rows, k.stream);
        }
        // a wider window: the experts this visit took in the window before into L2 on the side stream, while the glue
        // before the experts runs (it starts once the output projection is done)
        if (ahead && !guess) {
            const bk::NativeExpertLayout Lx = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            cudaEventRecord(k.ra_ev, k.stream);
            cudaStreamWaitEvent(k.ra_st, k.ra_ev, 0);
            expert_read_ahead(k.rec_blobs + (size_t) vi * kAheadExperts, k.rec_n + vi, (uint64_t) Lx.down_off & ~(uint64_t) 15, k.ra_st);
            k.ra_on = true;
        }
        // the attention's convolution and the residual (a block's first layer starts a new sum), then the MLP's input
        PostAttn pa;
        pa.o = x.o_;
        if (m_.cards() > 1) {   // card 0's heads' sum, then card 1's, on both cards
            pa.part[card] = x.o_;
            pa.part[1 - card] = x.o_recv_;
            pa.xch = exchange_of(card);
        }
        pa.pos = x.pos_d_;
        pa.taps = w.attn_post_conv;
        pa.ring = c.a_ring;
        pa.seg = seg;
        pa.hid = hid;
        pa.boundary = g_.boundary(l);
        pa.resid = x.resid_;
        for (int i = 0; i < n_blocks; ++i) pa.blocks[pa.n_blocks++] = blocks[i];
        pa.query = w.ffn_query;
        pa.norm = w.ffn_norm;
        pa.eps = g_.rms_eps;
        pa.q8 = x.xq_[0];
        pa.norm_out = mlp_in(card, vi, rows);
        if (msgs) pa.mix_out = x.mix_;
        post_attn(pa, rows, k.stream);
    }

    // A window of up to kGuessRows rows on a lone card guesses each visit's experts ahead of its router.
    bool guesses(int rows) const { return kExpertsAhead && m_.cards() == 1 && rows <= kGuessRows; }

    // Where visit `vi`'s normed MLP input goes on card `card`: with guesses its own rows, which the next visit's reads later.
    float* mlp_in(int card, int vi, int rows) const {
        const Scratch& x = *lane_[card].x;
        return guesses(rows) ? x.nrm1_ + (size_t) vi * kGuessRows * g_.n_embd : x.nrm_;
    }

    // Visit `v`'s experts on card `card`, from the MLP's input to their sum (tensor parallelism: also into the other card's
    // receive buffer `parity`); `msgs` as in run_attention.
    void run_experts(int card, const Visit& v, const float* msgs, int rows, int parity) {
        const int l = v.layer;
        Lane& k = lane_[card];
        const Scratch& x = *k.x;
        const LayerWeights& w = m_.layer(l, card);
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        const int vi = (int) (&v - g_.visits.data());
        const bool guess = guesses(rows);
        float* nrm = mlp_in(card, vi, rows);
        if (msgs) {
            CtrlArgs ca;
            ca.dest[0] = x.mix_;
            ca.msg[0] = msgs + 3 * RE;
            ca.down[0] = w.ctrl_down[3];
            ca.up[0] = w.ctrl_gf[3];
            ca.norm[0] = w.ffn_norm;
            ca.q8[0] = x.xq_[0];
            ca.norm_out = nrm;
            ca.scratch = x.ctrl_scr_;
            ca.eps = g_.rms_eps;
            controllers(ca, 1, rows, k.stream);
        }
        // the experts: for rows <= 4, fused router_logits + router_select + moe_plan (1.23x-1.77x faster on sm_86,
        // dedicated x.rplan_done_ isolated from k.ra_st); for rows > 4, standalone parallel router_select stays faster.
        const bool guess_next = guess && vi + 1 < (int) g_.visits.size();
        if (guess_next) cudaEventRecord(k.ra_ev, k.stream);   // the MLP input is in
        if (rows <= 4) {
            RouterPlanArgs rp;
            rp.x = nrm;
            rp.gate = w.router;
            rp.bias = w.router_bias;
            rp.n_expert = g_.n_expert;
            rp.k = g_.n_used;
            rp.weight_scale = g_.expert_scale;
            rp.blobs = w.blob_table;
            rp.logits = x.rlog_;
            rp.ids = x.ids_;
            rp.weights = x.rw_;
            rp.ptr = x.ex_ptr_;
            rp.start = x.ex_start_;
            rp.n_groups = x.ex_ng_;
            rp.dst = x.ex_dst_;
            rp.tok = x.ex_tok_;
            rp.done = x.rplan_done_;
            rp.tally = k.ex_tally ? k.ex_tally + (size_t) l * g_.n_expert : nullptr;
            rp.rec_blobs = k.rec_blobs ? k.rec_blobs + (size_t) vi * kAheadExperts : nullptr;
            rp.rec_n = k.rec_n ? k.rec_n + vi : nullptr;
            router_plan_fused(rp, rows, k.stream);
        } else {
            bk::RouterArgs ra;
            ra.n_expert = g_.n_expert;
            ra.n_embd = E;
            ra.k = g_.n_used;
            ra.weight_scale = g_.expert_scale;
            ra.gate = bk::RouterGate::Sigmoid;
            bk::router(nrm, w.router, w.router_bias, rows, ra, x.rlog_, x.ids_, x.rw_, k.stream);
        }
        if (guess_next) {   // the next visit's experts: standalone router on side stream k.ra_st (never touches x.rplan_done_)
            const LayerWeights& nw = m_.layer(g_.visits[(size_t) vi + 1].layer);
            bk::RouterArgs ga;
            ga.n_expert = g_.n_expert;
            ga.n_embd = E;
            ga.k = kGuessExperts / rows;
            ga.weight_scale = g_.expert_scale;
            ga.gate = bk::RouterGate::Sigmoid;
            cudaStreamWaitEvent(k.ra_st, k.ra_ev, 0);
            bk::router(nrm, nw.router, nw.router_bias, rows, ga, x.gs_log_, x.gs_ids_ + (size_t) (vi + 1) * kGuessExperts, x.gs_w_, k.ra_st);
            cudaEventRecord(k.gs_ev, k.ra_st);
            k.ra_on = true;
        }
        if (rows > 4) {
            moe_plan(x.ids_, rows, g_.n_used, g_.n_expert, w.blob_table, x.ex_ptr_, x.ex_start_, x.ex_ng_, x.ex_dst_, x.ex_tok_, k.stream,
                     k.ex_tally ? k.ex_tally + (size_t) l * g_.n_expert : nullptr, k.rec_blobs ? k.rec_blobs + (size_t) vi * kAheadExperts : nullptr,
                     k.rec_n ? k.rec_n + vi : nullptr);
        }
        const bool on_cpu = cpu_ >> l & 1;   // the RAM experts' pairs on the CPU, beside the card's
        if (on_cpu) sh_->cpu->start(l, rows, nrm, x.ids_, k.stream);
        const int pairs = rows * g_.n_used;
        if (w.tiled) {
            const TiledExperts L = tiled_layout(w.gu_type, w.d_type, w.n_ff, g_.gate_softcap, g_.up_softcap);
            tiled_experts(L, x.ex_ptr_, x.ex_start_, x.ex_ng_, x.ex_dst_, x.ex_tok_, std::min(pairs, g_.n_expert), rows, x.xq_[0], x.ex_scr_,
                          x.ex_rows_, k.stream);
        } else {
            bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, w.n_ff);
            L.gate_softcap = g_.gate_softcap;
            L.up_softcap = g_.up_softcap;
            bk::native_expert_grouped(L, x.ex_ptr_, x.ex_start_, x.ex_ng_, x.ex_dst_, x.ex_tok_, std::min(pairs, g_.n_expert), pairs, x.xq_[0], x.ex_scr_,
                                      x.ex_rows_, k.stream);
        }
        if (on_cpu) sh_->cpu->finish(l, rows, x.ids_, x.ex_rows_, k.ex_tally + (size_t) l * g_.n_expert, k.stream);
        if (m_.cards() > 1)   // the card's experts' sum, here and into the other card's receive buffer, counted as sent
            moe_combine(x.ex_rows_, x.rw_, rows, g_.n_used, x.part_, k.stream, lane_[1 - card].x->recv_[parity], sh_->words.sent(card));
    }

    // Tensor parallelism: card `card`'s words of the cards' exchanges (one count of both a visit's exchanges).
    Exchange exchange_of(int card) const { return sh_->words.of(card); }

    // Visit `v`'s end on card `card`: the experts' sum (tensor parallelism: both cards' sums, card 0's first, once the other
    // card's is in: the kernel waits for it, Exchange), the MLP's convolution and the residual into `out`, and into `tap`
    // too when set.
    void finish_layer(int card, const Visit& v, int rows, float* out, float* tap, int parity) {
        Lane& k = lane_[card];
        const Scratch& x = *k.x;
        MoeFinish mf;
        mf.rows = x.ex_rows_;
        mf.w = x.rw_;
        mf.k = g_.n_used;
        if (m_.cards() > 1) {
            mf.xch = exchange_of(card);
            mf.part[0] = card == 0 ? x.part_ : x.recv_[parity];
            mf.part[1] = card == 0 ? x.recv_[parity] : x.part_;
        }
        mf.pos = x.pos_d_;
        mf.taps = m_.layer(v.layer, card).ffn_post_conv;
        mf.ring = (*k.vc)[(size_t) v.slot].m_ring;
        mf.seg = segments(card, v.slot);
        mf.resid = x.resid_;
        mf.out = out;
        mf.tap = tap;
        moe_finish(mf, rows, k.stream);
    }

    float* buf(Buf b) const { return role_[(int) b]; }
    float* buf(int card, Buf b) const { return lane_[card].x->role_[(int) b]; }

    // The prompt path's view of this session.
    PromptTarget target() {
        PromptTarget t;
        t.caches[0] = &vc_;
        t.caches[1] = &vc1_;
        t.stream[0] = stream_;
        t.stream[1] = stream1_;
        t.dspark = &dspark_;
        return t;
    }

    // The kernels' segment table of visit cache `slot` on card `card` in the batch window in flight (none outside one).
    Segments segments(int card, int slot) const {
        Segments s;
        if (!view_) return s;
        s.at = view_->w.device_segs();
        for (int i = 0; i < view_->n; ++i) {
            const VisitCache& c = (*static_cast<const Session*>(view_->ss[i])->lane_[card].vc)[(size_t) slot];
            s.c[i] = {c.k, c.v, c.ks, c.vs, c.k_ring, c.v_ring, c.a_ring, c.m_ring};
        }
        return s;
    }

    // The forward of `rows` rows at positions pos0.. (tokens, or host embedding rows when `emb` is set, which must stay
    // as they are until the window's sync); then the head over the last `head` rows (0: none).
    bool forward(const int32_t* tokens, const float* emb, int rows, int64_t pos0, int head, std::string& err) {
        cpu_ = cpu_layers();
        if (!layers(rows, head, stage(tokens, emb, rows, pos0, nullptr), err) || !check(err)) return false;
        dspark_.note(pos0, rows);   // DSPARK HOOK: the host's record of the rows the drafter took
        return true;
    }

    // A call's inputs to the card: its tokens and positions (pos0.., or every row's own in `positions`), its first rows;
    // returns the full visits' launch bound.
    int64_t stage(const int32_t* tokens, const float* emb, int rows, int64_t pos0, const int32_t* positions) {
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        // the tokens and positions through a ring of pinned slots: a slot is written again once its copy has run
        const int slot = (int) (stage_n_++ % kStage);
        cudaEventSynchronize(stage_ev_[slot]);
        int32_t* io = io_h_ + (size_t) slot * 2 * kMaxRows;
        int64_t last = 0;
        for (int i = 0; i < rows; ++i) {
            io[i] = tokens ? tokens[i] : 0;
            io[kMaxRows + i] = positions ? positions[i] : (int32_t) (pos0 + i);
            last = std::max<int64_t>(last, io[kMaxRows + i]);
        }
        cudaMemcpyAsync(io_d_, io, (size_t) 2 * kMaxRows * 4, cudaMemcpyHostToDevice, stream_);
        if (m_.cards() > 1) cudaEventRecord(pre1_ev_, stream_);   // the window before has run on both cards (its graph is stream_'s)
        for (int card = 0; card < m_.cards(); ++card) {   // each card its own first rows, the same bits
            const Lane& k = lane_[card];
            OnCard on(k.device);
            if (card > 0) {
                cudaStreamWaitEvent(k.stream, pre1_ev_, 0);
                cudaMemcpyAsync(k.x->io_d_, io, (size_t) 2 * kMaxRows * 4, cudaMemcpyHostToDevice, k.stream);
            }
            float* x0 = buf(card, Buf::X0);
            if (emb) {
                cudaMemcpyAsync(x0, emb, RE * 4, cudaMemcpyHostToDevice, k.stream);
            } else {
                bk::iq_embed_rows(m_.embed_type(), m_.embedding(), m_.embed_row_bytes(), k.x->tok_d_, rows, E, k.x->emb_, k.stream);
                bk::rms_norm_rows(k.x->emb_, m_.embed_norm(card), rows, E, g_.rms_eps, x0, k.stream);
            }
            if (card > 0) {
                cudaEventRecord(st1_ev_, k.stream);
                cudaStreamWaitEvent(stream_, st1_ev_, 0);
            }
        }
        cudaEventRecord(stage_ev_[slot], stream_);   // the slot is free once both cards' copies have run
        return full_keys_of(last);
    }

    // The layers with experts on the CPU (bit l: layer l) for the next window: part of its shape.
    uint64_t cpu_layers() const { return sh_->cpu ? m_.cpu_layers() : 0; }

    // The layers and the head of a window of `rows` rows: replayed from its shape's graph, captured on the shape's second
    // window (its first runs direct, outside a capture).
    bool layers(int rows, int head, int64_t full_keys, std::string& err) {
        const Shape key{cpu_, ((uint64_t) full_keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows};
        auto it = graphs_.find(key);
        if (it != graphs_.end()) return it->second.launch(stream_, err);
        if (direct_.insert(key).second) {
            body(rows, head, full_keys);
            return true;
        }
        core::CapturedGraph g;
        if (!g.begin(stream_, err)) return false;
        body(rows, head, full_keys);
        if (!g.end(stream_, err)) return false;
        return graphs_.emplace(key, std::move(g)).first->second.launch(stream_, err);
    }

    // Launches only: the visits, then the head. Each kernel may start while the one before it finishes (it waits for it
    // before reading what it wrote), so a product streams its first weights during the glue before it.
    void body(int rows, int head, int64_t full_keys) {
        const bool tp = m_.cards() > 1;
        if (tp) {   // the second card's stream forks from the window's (in a capture: it joins the capture)
            cudaEventRecord(fork_ev_, stream_);
            cudaStreamWaitEvent(stream1_, fork_ev_, 0);
        }
        lane_[0].ra_on = lane_[0].pf_on = false;
        visits_and_head(rows, head, full_keys);
        join_sides(lane_[0]);
        if (tp) {   // and joins it back
            {
                OnCard on(m_.card_device(1));
                cudaEventRecord(join_ev_, stream1_);
            }
            cudaStreamWaitEvent(stream_, join_ev_, 0);
        }
    }

    // The side streams join the window stream.
    static void join_sides(Lane& k) {
        if (k.ra_on) {
            cudaEventRecord(k.ra_join, k.ra_st);
            cudaStreamWaitEvent(k.stream, k.ra_join, 0);
        }
        if (k.pf_on) {
            cudaEventRecord(k.pf_join, k.pf_st);
            cudaStreamWaitEvent(k.stream, k.pf_join, 0);
        }
        k.ra_on = k.pf_on = false;
    }

    void visits_and_head(int rows, int head, int64_t full_keys) {
        bk::PdlScope pdl(true);
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        const float* blocks[kMaxMix];
        bool tapped_in = false;   // the visit's input rows were written to its drafter tap by the visit before
        const int nc = m_.cards();
        for (size_t si = 0; si < walk_.steps.size(); ++si) {
            const Step& s = walk_.steps[si];
            const Visit& v = g_.visits[(size_t) s.visit];
            if (s.msgs && s.mix_msgs) {   // a pass's messages, every core layer's four streams, from its bank (on each card)
                const int core = g_.loop_end - g_.loop_start;
                for (int c = 0; c < nc; ++c) {
                    OnCard on(lane_[c].device);
                    MixNorm mm;
                    mm.st.s[mm.st.n++] = buf(c, s.bank[0]);
                    mm.st.s[mm.st.n++] = buf(c, s.bank[1]);
                    mm.queries = m_.msg_queries(c);
                    mm.mix_out = lane_[c].x->msg_;
                    mm.out_stride = (int64_t) RE;
                    mix_norm(mm, core * kStreams, rows, lane_[c].stream);
                }
            }
            if (int t = dspark_.slot_of_visit(s.visit); t >= 0 && !tapped_in)   // DSPARK HOOK: the visit's input rows
                cudaMemcpyAsync(dspark_.tap(t), buf(s.hid), RE * 4, cudaMemcpyDeviceToDevice, stream_);
            // the next visit's tap, when its input is this visit's output, is written by this visit's last kernel
            float* tap = nullptr;
            if (si + 1 < walk_.steps.size()) {
                const Step& nx = walk_.steps[si + 1];
                if (int t = dspark_.slot_of_visit(nx.visit); t >= 0 && nx.hid == s.out) tap = dspark_.tap(t);
            }
            tapped_in = tap != nullptr;
            const int parity = (int) (si & 1);
            const auto msgs = [&](int c) {
                return s.msgs ? lane_[c].x->msg_ + (size_t) (v.layer - g_.loop_start) * kStreams * RE : nullptr;
            };
            for (int c = 0; c < nc; ++c) {
                OnCard on(lane_[c].device);
                for (int i = 0; i < s.n_blocks; ++i) blocks[i] = buf(c, s.blocks[i]);
                run_attention(c, v, buf(c, s.hid), blocks, s.n_blocks, msgs(c), rows, full_keys);
            }
            for (int c = 0; c < nc; ++c) {
                OnCard on(lane_[c].device);
                run_experts(c, v, msgs(c), rows, parity);
            }
            for (int c = 0; c < nc; ++c) {
                OnCard on(lane_[c].device);
                finish_layer(c, v, rows, buf(c, s.out), c == 0 ? tap : nullptr, parity);
            }
        }
        const bool tapped = dspark_.on();   // DSPARK HOOK: the drafter reads every row's final normed state
        if (head <= 0 && !tapped) return;
        // the final normed state over the last `head` rows (every row for the drafter), then the head over the last `head`
        const int first = tapped ? 0 : rows - head, n_fin = rows - first;
        MixNorm hn;
        for (int i = 0; i < walk_.n_blocks; ++i) hn.st.s[hn.st.n++] = buf(walk_.blocks[i]) + (size_t) first * E;
        hn.st.s[hn.st.n++] = buf(walk_.final_hid) + (size_t) first * E;
        hn.queries = m_.output_query();
        hn.norm[0] = m_.output_norm();
        hn.q8[0] = xq_[0];
        hn.norm_out = tapped ? dspark_.tap(kDsTargets - 1) : fin_;
        hn.eps = g_.rms_eps;
        mix_norm(hn, 1, n_fin, stream_);
        if (tapped && !view_) dspark_.commit(pos_d_, rows, stream_);   // DSPARK HOOK: the rows' context for the drafter
        if (tapped && view_)   // a batch window's: each conversation's rows of the shared tap into its own drafter's context
            for (int i = 0; i < view_->n; ++i) {
                const model::BatchWindow::Seg& sg = view_->w.segs[(size_t) i];
                static_cast<Session*>(view_->ss[i])->dspark_.commit(pos_d_ + sg.row0, sg.rows, stream_, sg.row0);
            }
        if (head <= 0) return;
        const size_t q8_row = (size_t) E / 32 * 36;   // the head's rows' q8_1 blocks follow the rows before them
        float* lg = view_ ? blog_ : logits_;          // a batch window's rows go to each session in batch_take
        const void* hx = (const uint8_t*) xq_[0] + (size_t) (rows - head - first) * q8_row;
        if (nc > 1) return split_head(lg, hx, rows, head);
        head_rows(0, 0, g_.n_vocab, hx, lg, head, stream_);
        softcap(lg, head, g_.n_vocab, g_.n_vocab, g_.logit_softcap, stream_);
    }

    // Rows [r0, r0 + n) of the head's on card `card` (r0 a multiple of 16) by `head` q8_1 rows, into y [head][n].
    void head_rows(int card, int r0, int n, const void* xq, float* y, int head, cudaStream_t s) {
        const DenseTiles& t = m_.head_tiles(card);
        if (!t.w) {
            bk::native_q8_0_mmvq(m_.head(card) + (size_t) r0 * ((size_t) g_.n_embd / 32 * 34), xq, y, g_.n_embd, n, head, s);
            return;
        }
        DenseCall c;
        c.n = 1;
        c.part[0].type = t.type;
        c.part[0].rows = n;
        c.part[0].w = t.w + dense_bytes(t.type, r0);
        c.part[0].x = xq;
        c.part[0].y = y;
        c.part[0].ld = n;
        dense_rows(c, head, s);
    }

    // Tensor parallelism: the head's rows [0, s) on the first card and [s, n_vocab) on the second (s = head_first(1)),
    // after its own final norm of the head's rows (the same bits: both cards hold the same states), in kHeadChunks chunks
    // whose logits a side stream copies into the first card's while the next chunk runs. Each row's logit takes the
    // kernels one card's does, so it keeps its bits.
    void split_head(float* lg, const void* hx, int rows, int head) {
        const int V = g_.n_vocab, E = g_.n_embd;
        const int s = m_.head_first(1);
        {
            OnCard on(lane_[1].device);
            const Scratch& x1 = *lane_[1].x;
            MixNorm hn;
            for (int i = 0; i < walk_.n_blocks; ++i) hn.st.s[hn.st.n++] = buf(1, walk_.blocks[i]) + (size_t) (rows - head) * E;
            hn.st.s[hn.st.n++] = buf(1, walk_.final_hid) + (size_t) (rows - head) * E;
            hn.queries = m_.output_query(1);
            hn.norm[0] = m_.output_norm(1);
            hn.q8[0] = x1.xq_[0];
            hn.norm_out = x1.fin_;
            hn.eps = g_.rms_eps;
            mix_norm(hn, 1, head, stream1_);
            const int n1 = V - s;
            for (int c = 0, r0 = 0; c < kHeadChunks; ++c) {
                const int r1 = c + 1 == kHeadChunks ? n1 : (int) ((int64_t) n1 * (c + 1) / kHeadChunks) / kDenseTile * kDenseTile, n = r1 - r0;
                float* y = x1.hlog_ + (size_t) r0 * head;
                head_rows(1, r0, n, x1.xq_[0], y, head, stream1_);
                softcap(y, head, n, n, g_.logit_softcap, stream1_);
                cudaEventRecord(hc_ev_, stream1_);
                cudaStreamWaitEvent(hc_st_, hc_ev_, 0);
                cudaMemcpy2DAsync(lg + s + r0, (size_t) V * 4, y, (size_t) n * 4, (size_t) n * 4, (size_t) head, cudaMemcpyDeviceToDevice,
                                  hc_st_);
                r0 = r1;
            }
            cudaEventRecord(hc_join_, hc_st_);
            cudaStreamWaitEvent(stream1_, hc_join_, 0);
        }
        // the first card's rows: one row straight into the logits, more through its own [head][s] block
        float* y = head == 1 ? lg : hlog_;
        head_rows(0, 0, s, hx, y, head, stream_);
        softcap(y, head, s, head == 1 ? V : s, g_.logit_softcap, stream_);
        if (head > 1)
            cudaMemcpy2DAsync(lg, (size_t) V * 4, y, (size_t) s * 4, (size_t) s * 4, (size_t) head, cudaMemcpyDeviceToDevice, stream_);
    }

    bool check(std::string& err) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("CUDA: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    bool device_bias(float*& dev, const float* host, std::string& err) {
        const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
        if (dev == nullptr) {
            bool ok = true;
            dev = (float*) alloc(bytes, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for a logit bias";
                return false;
            }
        }
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "the logit bias upload failed";
            return false;
        }
        return true;
    }

    // The draws of the `rows` rows of logits_, the request's rows from `first` on, synced, into picks_.
    bool pick(const model::DecodeRequest& r, int first, int rows, std::string& err) {
        const int32_t* p = draw(r, first, rows, err, stream_);
        if (p == nullptr) return false;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "the pick failed";
            return false;
        }
        picks_.assign(p, p + rows);
        return true;
    }

    // The draws of the `rows` rows of logits_, the request's rows from `first` on, queued on `st`; the host array they land
    // in, read once `st` has run.
    const int32_t* draw(const model::DecodeRequest& r, int first, int rows, std::string& err, cudaStream_t st) {
        bk::SamplerParams sp;
        if (r.sampling) sp = *r.sampling;
        else sp.greedy = true;
        if (!r.sampling) sp.temperature = 0.f;
        sp.counter += (uint64_t) first;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (history_len_ > 0) {   // the penalties' history of each row of the window
            const size_t n = (size_t) kMaxRows * history_len_;
            if (d_hist_len_ < n) {
                bool ok = true;
                d_hist_ = (int32_t*) alloc(n * 4, ok);
                if (!ok) {
                    cudaGetLastError();
                    err = "out of device memory for the sampling history";
                    return nullptr;
                }
                d_hist_len_ = n;
            }
            cudaMemcpyAsync(d_hist_, r.history + (size_t) first * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
        }
        sampling_ = sp;
        bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
        if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            err = "the pick failed";
            return nullptr;
        }
        return pick_h_;
    }

    InklingModel& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    std::vector<std::pair<int, void*>> bufs_;   // (device, allocation)
    std::vector<void*> pinned_;
    Lane lane_[2];                           // each card's side of the forward (the first's: the members below)
    std::vector<VisitCache> vc_;
    // tensor parallelism: the second card's caches, stream and events (fork: the window's stream to the second card's;
    // join: back; pre1/st1: a window's first rows on the second card)
    std::vector<VisitCache> vc1_;
    cudaStream_t stream1_ = nullptr;
    cudaStream_t hc_st_ = nullptr;                    // the second card's copies of its head rows (split_head)
    cudaEvent_t hc_ev_ = nullptr, hc_join_ = nullptr;
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr, pre1_ev_ = nullptr, st1_ev_ = nullptr;
    std::shared_ptr<Shared> sh_;             // the scratch, the prompt path and the batch graphs every session shares
    DraftHook dspark_;                       // DSPARK HOOK
    Walk walk_;
    // a window's shape: the layers with experts on the CPU; rows, head rows and the full visits' launch bound
    using Shape = std::pair<uint64_t, uint64_t>;
    std::map<Shape, core::CapturedGraph> graphs_;      // by window shape
    std::set<Shape> direct_;                           // the shapes whose first window has run
    uint64_t cpu_ = 0;                                 // the window in flight's layers with experts on the CPU
    const model::BatchView* view_ = nullptr;           // the batch window in flight, while batch_forward runs it
    float* logits_ = nullptr;                // the last window's head rows (row_logprobs, copy_logits, resample_row)
    uint32_t* ex_tally_ = nullptr;           // [layer][expert] the card's running count of each expert's lookups
    unsigned long long* rec_blobs_ = nullptr;   // [visit][kAheadExperts] the experts each visit took in the last window
    int32_t* rec_n_ = nullptr;                  // [visit] how many
    cudaStream_t ra_st_ = nullptr;              // the side stream (the read-ahead, the guesses), its fork and join events
    cudaEvent_t ra_ev_ = nullptr, ra_join_ = nullptr, gs_ev_ = nullptr;   // gs_ev_: a guess is in
    cudaStream_t pf_st_ = nullptr;              // the guesses' prefetch stream, its fork and join events
    cudaEvent_t pf_ev_ = nullptr, pf_join_ = nullptr;
    std::vector<uint32_t> tally_h_;
    ResidentExpertMap map_;
    int64_t lookups_ = 0;                    // decode's routed lookups so far
    int64_t tp_checks_ = 0;                  // --diag-tp-check: the calls checked
    // the elastic KV (model.hpp elastic()): the full visits' caches back their first backed_ cells
    std::vector<std::unique_ptr<core::ElasticArray>> elastic_;
    std::vector<std::unique_ptr<core::ElasticArray>> elastic_sc_;
    int64_t backed_ = 0;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> picks_;
    std::vector<int32_t> hist_;
    float *d_bias_ = nullptr, *d_mask_ = nullptr;
    bool bias_on_ = false;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    int head_rows_ = 0;
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(InklingModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace granite::models::inkling2
