// src/models/qwen4exp/session.cpp - a Qwen4-35B-A3B conversation: every layer's state and the decode window (1 ..
// kMaxRows rows) that reads and extends it.
//
// A window runs its rows from the kept state and leaves that state so that only kept rows count: the GDN state is not
// written (the window stores what a replay needs), attention cells past the kept rows are never read, and the indexer
// tail and the n-gram history keep a copy from before the window. The next call's position says how many of the
// window's rows were kept; the commit then replays them into the GDN state and puts the indexer and the n-gram history
// where the kept rows left them. A prompt reads as windows whose rows are all kept.
//
// Tensor parallelism (model.hpp cards()): each card runs every layer on the same rows with its own state, for its share
// of the GDN heads, the attention heads and the FFN rows (the indexer runs whole on both, so both select the same cells).
// A GDN or attention layer's output projection and an FFN's sum are each card's part of the rows, rounded to FP16 before
// the two are added. The next hyper-connection read of each card sends its part to the other as LL words, takes the
// other's and adds the two (pair_sum_half where the n-gram embedding folds the write instead), so both hold the same bits
// of the residual streams. Each card scores its share of the vocabulary into the first card's logits; the draws are the
// first card's.
#include "models/qwen4exp/model.hpp"

#include "models/qwen4exp/basin_layout.hpp"
#include "models/qwen4exp/carve.hpp"
#include "models/qwen4exp/dims.hpp"
#include "models/qwen4exp/prompt.hpp"

#include "granite/core/card_pair.hpp"
#include "granite/core/checkpoint_regions.hpp"
#include "granite/core/conversation_store.hpp"
#include "granite/core/diag.hpp"
#include "granite/core/graph.hpp"
#include "granite/core/on_device.hpp"
#include "granite/core/stage_clock.hpp"
#include "granite/kernels/pair_sum.hpp"

#include "granite/kernels/bf16_gemv.hpp"
#include "granite/models/qwen4exp/kernels/gdn_window.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/kernels/rope_scaling.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/log.hpp"
#include "granite/models/qwen4exp/kernels/dense_i8row.hpp"
#include "granite/models/qwen4exp/kernels/dense_w8a8.hpp"
#include "granite/models/qwen4exp/kernels/gsq_moe.hpp"
#include "granite/models/qwen4exp/kernels/hc_read.hpp"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"
#include "granite/models/qwen4exp/kernels/native_moe.hpp"
#include "granite/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "granite/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "granite/models/qwen4exp/kernels/native_router.hpp"
#include "granite/models/qwen4exp/kernels/ple.hpp"
#include "granite/models/qwen4exp/kernels/ple_dev.hpp"
#include "granite/models/qwen4exp/kernels/qsa.hpp"
#include "granite/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "granite/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "granite/models/qwen4exp/kernels/qsa_select.hpp"
#include "granite/models/qwen4exp/kernels/shared_expert.hpp"
#include "granite/models/qwen4exp/kernels/w4_experts.hpp"
#include "granite/models/qwen4exp/kernels/window_inputs.hpp"
#include "granite/platform/memory.hpp"
#include "granite/program/expert_spill.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace granite::models::qwen4exp {
namespace {

namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;

constexpr int kMaxRows = qk::kDecMaxT;          // rows of one window
constexpr int kPlanEntries = kMaxRows * kTopK;  // routed (row, expert) entries of one window
constexpr int kStageSlots = 8;                  // staging slots in flight before the host waits for the oldest
constexpr int kProfileEvery = 200;              // --profile: windows a report sums

// One window's device inputs, written by the host in one copy: the tokens, the attention steps, the rotary positions,
// the n-gram predecessors of the first row, the rows' positions on three axes (the drafter's context), and the commit's
// kept rows and their cells.
enum : int {
    kStTok = 0,
    kStStep = kStTok + kMaxRows,
    kStPosQ = kStStep + kMaxRows * qk::kStepCount,
    kStPosK = kStPosQ + kMaxRows * kA3b.heads,
    kStPosI = kStPosK + kMaxRows * kKvHeads,
    kStPrev = kStPosI + kMaxRows * kIdxHeads,
    kStPos3 = kStPrev + 2,
    kStKeep = kStPos3 + 3 * kMaxRows,
    kStCell = kStKeep + 1,
    kStWords = kStCell + kMaxRows,
};

/// A session's device memory: the conversation's state, then a window's scratch.
struct Bufs {
    KvHistory kv;
    // state
    float* gdn = nullptr;                 // [n_gdn][gdn_floats]
    float *tail = nullptr, *dead = nullptr, *pooled = nullptr;
    int32_t* block_pos = nullptr;
    float* ple_hist = nullptr;
    // window inputs, at one address (a replayed window reads them there)
    int32_t* stage = nullptr;             // [kStWords]
    // the residual streams and the halves between them; the other card's parts of bo, FP16: pair_sum_half's, and the LL
    // words of the reads of even and of odd place in the window
    float *emb = nullptr, *R = nullptr, *mixed = nullptr, *bo = nullptr, *inj = nullptr, *inj2 = nullptr;
    float* recv = nullptr;
    uint32_t* ll[2] = {};
    float* head_mixed = nullptr;
    void *xq = nullptr, *sh_xq = nullptr, *head_act = nullptr;
    void* hc_scr = nullptr;
    // GDN: what a commit replays (per layer), the window's own rows
    float *qkv = nullptr, *h = nullptr, *gate = nullptr, *beta = nullptr, *z = nullptr, *o = nullptr;
    uint32_t* gdn_done = nullptr;   // the recurrence's scratch, zero between its launches
    // sparse attention
    float *qfull = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr, *idx_raw = nullptr, *qidx = nullptr;
    void* topk_scratch = nullptr;
    float *scores = nullptr, *attn = nullptr, *attn32 = nullptr, *attn_scr = nullptr, *tail_snap = nullptr;
    int32_t* sel = nullptr;
    // feed-forward
    float *rlog = nullptr, *w = nullptr, *sh_g = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *shared = nullptr, *parts = nullptr;
    int32_t *ids = nullptr, *plan = nullptr, *res = nullptr;
    void* ex_scr = nullptr;
    // n-gram embedding
    float *ple_rows = nullptr, *ple_val = nullptr, *ple_key = nullptr, *hist_snap = nullptr, *hist_pre = nullptr, *ple_scr = nullptr;
    // head and draws
    float *logits = nullptr, *lp = nullptr, *bias = nullptr, *mask = nullptr;
    int32_t* pick = nullptr;
    int32_t* penalized = nullptr;   // each row's last tokens, for the penalties
};

void lay(Bufs& b, Carve& c, const Geometry& g, const Dims& d, bool basin) {
    const qk::QsaShapes s = card_shapes(g);
    const uint64_t N = (uint64_t) g.n_embd, HN = (uint64_t) g.hc * N, C = (uint64_t) g.conv_channels(), V = (uint64_t) g.value_dim();
    const uint64_t HV = (uint64_t) g.ssm_v_heads, R = kMaxRows, KVW = (uint64_t) g.n_head_kv * g.head_dim, ID = (uint64_t) g.idx_dim;
    const uint64_t cells = (uint64_t) d.cells, nq = (uint64_t) d.n_qsa, ng = (uint64_t) d.n_gdn;
    b.gdn = c.take<float>(ng * d.gdn_floats);
    if (basin) {
        b.kv.basin = basin_layout(c, d.n_qsa, d.cells / s.page_size, g.n_head_kv);
    } else {
        b.kv.lay(c, d.n_qsa, cells * KVW);
    }
    b.kv.pages = c.take<int32_t>(cells / (uint64_t) s.page_size);
    b.tail = c.take<float>(nq * (uint64_t) (s.idx_block - 1) * ID);
    b.dead = c.take<float>(nq * ID);
    b.pooled = c.take<float>(nq * (uint64_t) d.pooled_rows * ID);
    b.block_pos = c.take<int32_t>(nq * 4);
    b.ple_hist = c.take<float>(d.hist_floats);
    b.stage = c.take<int32_t>((uint64_t) kStWords);
    b.emb = c.take<float>(R * N);
    b.R = c.take<float>(R * HN);
    b.mixed = c.take<float>(R * N);
    b.bo = c.take<float>(R * N);
    b.recv = c.take<float>(R * N / 2);
    for (uint32_t*& r : b.ll) r = c.take<uint32_t>(R * N / 2);
    b.inj = c.take<float>(R * (uint64_t) g.hc);
    b.inj2 = c.take<float>(R * (uint64_t) g.hc);
    b.head_mixed = c.take<float>(R * N);
    b.xq = c.take<uint8_t>(bk::native_q8_1_bytes((int) std::max(V, (uint64_t) g.n_head * g.head_dim), kMaxRows));
    b.sh_xq = c.take<uint8_t>(bk::native_q8_1_bytes((int) g.n_ff, kMaxRows));
    b.head_act = c.take<uint8_t>(qk::w8a8_act_bytes((int) N, kMaxRows));
    b.hc_scr = c.take<uint8_t>(hc_read_scratch_bytes());
    b.qkv = c.take<float>(ng * R * C);
    b.h = c.take<float>(ng * R * C);
    b.gate = c.take<float>(ng * R * HV);
    b.beta = c.take<float>(ng * R * HV);
    b.z = c.take<float>(R * V);
    b.o = c.take<float>(R * V);
    b.gdn_done = c.take<uint32_t>(HV);
    b.qfull = c.take<float>(R * (uint64_t) g.n_head * g.head_dim * 2);
    b.qcur = c.take<float>(R * (uint64_t) g.n_head * g.head_dim);
    b.kcur = c.take<float>(R * KVW);
    b.vcur = c.take<float>(R * KVW);
    b.idx_raw = c.take<float>(nq * R * ID);
    b.qidx = c.take<float>(R * (uint64_t) g.idx_heads * ID);
    b.topk_scratch = c.take<uint8_t>(qk::qsa_topk_scratch_bytes(R));
    b.scores = c.take<float>(R * (uint64_t) d.max_blocks);
    b.sel = c.take<int32_t>(R * (uint64_t) d.cap);
    b.attn = c.take<float>(R * (uint64_t) g.n_head * g.head_dim);
    b.attn32 = c.take<float>(R * (uint64_t) g.n_head * g.head_dim);
    b.attn_scr = c.take<float>(R * qk::qsa_decode_attn_scratch_floats(d.cap, s));
    b.tail_snap = c.take<float>(nq * (uint64_t) (s.idx_block - 1) * ID);
    b.rlog = c.take<float>(R * (uint64_t) g.n_expert);
    b.w = c.take<float>(R * (uint64_t) g.n_used);
    b.sh_g = c.take<float>(R + 4);
    b.sh_gate = c.take<float>(R * (uint64_t) g.n_ff);
    b.sh_up = c.take<float>(R * (uint64_t) g.n_ff);
    b.shared = c.take<float>(R * N);
    b.parts = c.take<float>((uint64_t) kPlanEntries * N);
    b.ids = c.take<int32_t>(R * (uint64_t) g.n_used);
    b.plan = c.take<int32_t>((uint64_t) qk::expert_plan_words(kPlanEntries));
    b.res = c.take<int32_t>((uint64_t) g.n_expert);
    b.ex_scr = c.take<uint8_t>(std::max(qk::gsq_moe_scratch_bytes(kPlanEntries, g.n_ff), qk::w4::row_bytes(kPlanEntries, g.n_ff)));
    b.ple_rows = c.take<float>(R * N);
    b.ple_val = c.take<float>(R * N);
    b.ple_key = c.take<float>(R * HN);
    b.hist_snap = c.take<float>(R * d.hist_floats);
    b.hist_pre = c.take<float>(d.hist_floats);
    b.ple_scr = c.take<float>(2 * R * HN);
    b.logits = c.take<float>(R * (uint64_t) g.n_vocab);
    b.lp = c.take<float>(bk::row_logprobs_scratch_floats(kMaxRows, g.n_vocab) + R * bk::kLogprobStride);
    b.bias = c.take<float>((uint64_t) g.n_vocab);
    b.mask = c.take<float>((uint64_t) g.n_vocab);
    b.pick = c.take<int32_t>(32);
    b.penalized = c.take<int32_t>(R * model::kMostHistory);
}

/// --profile: the stages a window's stamps close on every card. A read's time holds its wait for the other card's part.
enum ProfStage { kProfEmbed, kProfReadMixer, kProfGdn, kProfAttention, kProfReadFfn, kProfFfn, kProfNgram, kProfReadHead, kProfHead };

/// A card's side of a session: its stream, its state and scratch, the events of the host's staging slots.
struct Lane {
    int device = 0;
    cudaStream_t s = nullptr;
    void* arena = nullptr;
    void* history = nullptr;   // pinned INT8 backing store for this card
    Bufs b;
    cudaEvent_t slot_ev[kStageSlots] = {};
    cudaEvent_t head_ev = nullptr;   // the second card's rows of the logits are on the first
    cudaEvent_t turn_ev = nullptr;   // the other card's stream waits for this one around a window
    cudaStream_t side = nullptr;     // work beside the window's stream: it forks at fork_ev and joins at join_ev
    cudaEvent_t fork_ev = nullptr, join_ev = nullptr;
    int commit_blocks = 32;  // the GDN commit's persistent blocks
};

class Session final : public model::ModelSession {
public:
    Session(QwenModel& m, int64_t context)
        : m_(m), g_(m.card_geo()), ctx_(context), d_(dims_of(m.card_geo(), context)), n_(m.cards()) {}

    ~Session() override {
        if (clock_.on()) clock_.report("granite qwen4exp");
        if (tp_checks_ > 0)
            granite::log::info("granite qwen4exp", "diag-tp-check: the two cards held the same state after each of %lld calls", (long long) tp_checks_);
        for (int c = 0; c < n_; ++c) {
            core::OnDevice on(lane_[c].device);
            if (lane_[c].s) cudaStreamSynchronize(lane_[c].s);
            if (lane_[c].side) cudaStreamSynchronize(lane_[c].side);   // a commit whose draft nobody asked for
        }
        graphs_.clear();
        if (df_) {
            core::OnDevice on(lane_[0].device);
            df_.reset();
        }
        for (int c = 0; c < n_; ++c) {
            Lane& k = lane_[c];
            core::OnDevice on(k.device);
            if (k.s) cudaStreamSynchronize(k.s);
            for (cudaEvent_t e : k.slot_ev)
                if (e) cudaEventDestroy(e);
            if (k.head_ev) cudaEventDestroy(k.head_ev);
            if (k.turn_ev) cudaEventDestroy(k.turn_ev);
            if (k.fork_ev) cudaEventDestroy(k.fork_ev);
            if (k.join_ev) cudaEventDestroy(k.join_ev);
            if (k.side) cudaStreamDestroy(k.side);
            if (k.history) cudaFreeHost(k.history);
            if (k.arena) cudaFree(k.arena);
            if (k.s) cudaStreamDestroy(k.s);
        }
        if (host_) cudaFreeHost(host_);
    }

    bool init(std::string& err) {
        const Geometry& g = g_;
        if (!qk::dec_gdn_rec_supported(g.n_embd) || !qk::native_router_supported(g.n_expert, g.n_used) ||
            !qk::qsa_dec_fused_supported(shapes_)) {
            err = "the decode kernels are not built for this geometry";
            return false;
        }
        for (int l = 0; l < g.n_layers; ++l) {
            const auto& layout = m_.layer(l).layout;
            if (!(m_.pack().int4 ? qk::w4::supported(layout.gu_type, layout.d_type, g.n_ff)
                                 : qk::gsq_supported(layout.gu_type, layout.d_type, g.n_ff))) {
                err = "unsupported grouped expert layout at layer " + std::to_string(l);
                return false;
            }
        }
        rope_.freq_base = g.rope_base;
        for (int l = 0, gi = 0, qi = 0; l < g.n_layers; ++l) of_.push_back(g.is_qsa(l) ? qi++ : gi++);
        if (cudaHostAlloc((void**) &host_, ((size_t) kStageSlots * kStWords + kMaxRows) * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "cannot pin the staging memory";
            return false;
        }
        pick_h_ = host_ + (size_t) kStageSlots * kStWords;
        // the identity page table and residency table: every cell and every expert is where its index says
        std::vector<int32_t> ident((size_t) std::max<int64_t>(d_.cells / shapes_.page_size, g.n_expert));
        for (size_t i = 0; i < ident.size(); ++i) ident[i] = (int32_t) i;
        for (int c = 0; c < n_; ++c) {
            Lane& k = lane_[c];
            k.device = m_.card_device(c);
            core::OnDevice on(k.device);
            const std::string at = " on CUDA" + std::to_string(k.device);
            int sms = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, k.device);
            k.commit_blocks = 2 * std::max(sms, 1);   // the commit alone on the stream: two blocks an SM
            if (cudaStreamCreateWithFlags(&k.s, cudaStreamNonBlocking) != cudaSuccess ||
                cudaStreamCreateWithFlags(&k.side, cudaStreamNonBlocking) != cudaSuccess) {
                err = "cannot create a stream" + at;
                return false;
            }
            const bool basin = m_.flags().kv == "basinkv";
            Carve count(nullptr);
            lay(k.b, count, g, d_, basin);
            if (cudaMalloc(&k.arena, count.bytes()) != cudaSuccess) {
                cudaGetLastError();
                err = "out of device memory for the session (" + std::to_string(count.bytes() >> 20) + " MiB)" + at;
                return false;
            }
            uint8_t* base = (uint8_t*) (((uintptr_t) k.arena + 255) & ~(uintptr_t) 255);
            Carve carve(base);
            lay(k.b, carve, g, d_, basin);
            if (cudaMemsetAsync(k.arena, 0, count.bytes(), k.s) != cudaSuccess) {
                err = "cannot clear the session's memory" + at;
                return false;
            }
            if (basin) {
                const uint64_t elements = (uint64_t) (d_.cells - k.b.kv.basin.hot_cells()) * g.n_head_kv * g.head_dim;
                Carve size(nullptr);
                k.b.kv.lay(size, d_.n_qsa, elements);
                bool known = false;
                const uint64_t budget = platform::ram_budget(&known);
                if (known && size.bytes() > budget) {
                    err = "BasinKV needs " + std::to_string(size.bytes() >> 20) + " MiB of pinned RAM" + at +
                          ", only " + std::to_string(budget >> 20) + " MiB available after the RAM reserve";
                    return false;
                }
                void* mapped = nullptr;
                if (cudaHostAlloc(&k.history, size.bytes(), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer(&mapped, k.history, 0) != cudaSuccess ||
                    !qk::basin_init(k.b.kv.basin, k.s)) {
                    err = "cannot set up BasinKV (" + std::to_string(size.bytes() >> 20) + " MiB pinned host memory)" + at;
                    return false;
                }
                Carve host(static_cast<uint8_t*>(mapped));
                k.b.kv.lay(host, d_.n_qsa, elements);
                granite::log::info("granite qwen4exp", "BasinKV CUDA%d: %llu MiB pinned, %d shared slots, %d resident cells/layer, %llu MiB session",
                                   k.device, (unsigned long long) (size.bytes() >> 20), qk::kBasinSlots, k.b.kv.basin.hot_cells(),
                                   (unsigned long long) (count.bytes() >> 20));
            }
            for (cudaEvent_t& e : k.slot_ev)
                if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                    err = "cannot create the staging events" + at;
                    return false;
                }
            if (cudaEventCreateWithFlags(&k.head_ev, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&k.turn_ev, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&k.fork_ev, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&k.join_ev, cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create the session's events" + at;
                return false;
            }
            if (cudaMemcpyAsync(k.b.kv.pages, ident.data(), (size_t) (d_.cells / shapes_.page_size) * 4, cudaMemcpyHostToDevice, k.s) != cudaSuccess ||
                cudaMemcpyAsync(k.b.res, ident.data(), (size_t) g.n_expert * 4, cudaMemcpyHostToDevice, k.s) != cudaSuccess ||
                cudaStreamSynchronize(k.s) != cudaSuccess) {
                err = "cannot set up the session's tables" + at;
                return false;
            }
        }
        if (n_ > 1) {
            const int devs[2] = {lane_[0].device, lane_[1].device};
            if (!words_.init(devs, err)) return false;
        }
        if (core::diagnostics().profile) {
            std::vector<int> devs;
            for (int c = 0; c < n_; ++c) devs.push_back(lane_[c].device);
            if (!clock_.init(devs, {"embed", "read-mixer", "gdn", "attention", "read-ffn", "ffn", "ngram", "read-head", "head"},
                             {false, true, false, false, true, false, false, true, false}, 4 * g.n_layers + 8, err))
                return false;
        }
        const auto& kv = lane_[0].b.kv;
        const qk::QsaAttnPools pools{kv.k, kv.v, kv.ks, kv.vs, kv.pages};
        if (!qk::qsa_dec_attn_supported(pools, shapes_)) {
            err = "the attention kernels do not take these KV pools";
            return false;
        }
        if (const Dflash2Weights* w = m_.drafter()) {
            core::OnDevice on(lane_[0].device);
            df_ = std::make_unique<Dflash2Hook>();
            if (!df_->init(w, err)) return false;
        }
        return true;
    }
    bool reserve_long_lists(std::string& err) {
        const Lane& k = lane_[0];
        core::OnDevice on(k.device);
        if (bk::sampler_wide_reserve((int) g_.n_vocab, k.s)) return true;
        err = "no memory for the sampler's long lists on CUDA" + std::to_string(k.device);
        return false;
    }

    model::Result decode_window(const model::DecodeRequest& r) override {
        const int T = r.n_tokens;
        if (T < 1 || T > kMaxRows || r.tokens == nullptr) return fail("a window holds 1 to " + std::to_string(kMaxRows) + " rows");
        if (r.history != nullptr && r.history_len > model::kMostHistory)
            return {model::Status::Refused, "the penalties look back over more tokens than a session holds"};
        if (r.pos < 0 || r.pos + T > ctx_) return fail("the window passes the context");
        if (model::Result e = settle(r.pos); !e.ok()) return e;
        try {
            stage(r.tokens, T, r.pos);
            forward(T, true, r.pos + T);
        } catch (const std::exception& e) {
            return fail(e.what());
        }
        if (df_ && !df_quiet_) df_->note(r.pos, T);
        hold(r.tokens, T, r.pos);
        head_rows_ = T;
        std::string err;
        const int32_t* picks = nullptr;
        int first = 0, n = 0;
        if (r.row_tokens) n = T;
        else if (r.next_token) first = T - 1, n = 1;
        if (n > 0 && !(picks = draw(r, first, n, err))) return fail(err);
        const Lane& k = lane_[0];
        if (r.logits &&
            cudaMemcpyAsync(r.logits, k.b.logits + (size_t) (T - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, k.s) != cudaSuccess)
            return fail("the logits copy failed");
        if (model::Result e = sync("the window"); !e.ok()) return e;
        if (clock_.on()) clock_.collect(graph_key(T, true, r.pos + T), T, "granite qwen4exp", kProfileEvery);
        if (r.row_tokens) std::memcpy(r.row_tokens, picks, (size_t) T * 4);
        else if (r.next_token) *r.next_token = picks[0];
        return cards_agree(T, r.pos + T);
    }

    model::Result prefill_embeddings(const float* rows, int count, int64_t pos, model::ImageGrid grid) override {
        PromptPath* pp = m_.prompt();
        if (!pp) return fail("image input requires the prompt workspace");
        if (g_.rope_sections != std::array<int, 4>{11, 11, 10, 0} || g_.ple_image < 0 || g_.ple_image >= g_.n_vocab)
            return fail("unsupported image token or rotary sections");
        if (grid.nx <= 0 || grid.ny <= 0 || (int64_t) grid.nx * grid.ny != count)
            return fail("invalid image grid");
        if (!rows || count <= 0 || pos < 0 || pos > ctx_ - count) return fail("invalid image rows");
        if (model::Result e = settle(pos); !e.ok()) return e;
        // The n-gram hash still sees pad ids, including across image and chunk boundaries.
        const std::vector<int32_t> pads(std::min(count, kPromptChunk), g_.ple_image);
        try {
            for (int i = 0; i < count; i += kPromptChunk) {
                const int n = std::min(count - i, kPromptChunk);
                prompt_rows(*pp, pads.data(), n, pos + i, pos + count, rows + (size_t) i * g_.n_embd, grid.nx, i);
            }
        } catch (const std::exception& e) {
            return fail(e.what());
        }
        rotary_.offset += std::max(grid.nx, grid.ny) - count;
        return cards_agree(0, pos + count);
    }

    // --vision: the encoder on the first card, as granite-vision runs it; its rows go to prefill_embeddings
    bool reads_patches() const override { return m_.encoder().staged(); }

    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override {
        const core::OnDevice on(m_.device());
        std::string err;
        if (!m_.encoder().encode(data, bytes, rows, n_rows, grid, err)) return fail(err);
        return {};
    }

    model::Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override {
        const core::OnDevice on(m_.device());
        std::string err;
        if (!m_.encoder().encode_patches(patches, w, h, rows, err)) return fail(err);
        return {};
    }

    void images_done() override {
        const core::OnDevice on(m_.device());
        m_.encoder().release();
    }

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.n_tokens <= 0) return {};
        if (r.tokens == nullptr || r.pos < 0 || r.pos + r.n_tokens > ctx_) return fail("the prompt passes the context");
        if (model::Result e = settle(r.pos); !e.ok()) return e;
        int done = 0;
        try {
            while (done < r.n_tokens) {
                if (r.stop && r.stop()) break;
                // more rows than a window: the prompt path's chunks, the rest a window at a time
                if (PromptPath* pp = m_.prompt(); pp && (rotary_.offset || r.n_tokens - done > kMaxRows)) {
                    const int left = r.n_tokens - done;
                    const int T = left >= prompt_capacity(n_) ? prompt_capacity(n_) : std::min(kPromptChunk, left);
                    prompt_rows(*pp, r.tokens + done, T, r.pos + done, r.pos + r.n_tokens);
                    done += T;
                    if (r.progress) r.progress(done);
                    continue;
                }
                const int T = std::min(kMaxRows, r.n_tokens - done);
                stage(r.tokens + done, T, r.pos + done);
                forward(T, false, r.pos + done + T);
                if (df_ && !df_quiet_) df_->note(r.pos + done, T);
                hold(r.tokens + done, T, r.pos + done);
                commit(T);
                done += T;
                if (r.progress && done % 1024 < T) {
                    if (!sync("the prompt").ok()) break;
                    r.progress(done);
                }
            }
        } catch (const std::exception& e) {
            return fail(e.what());
        }
        if (model::Result e = sync("the prompt"); !e.ok()) return e;
        head_rows_ = 0;
        if (r.progress) r.progress(done);
        return cards_agree(0, r.pos + done);
    }

    // the drafter's block capped by --spec; without one, the windows the prompt-lookup drafts fill
    int max_window() const override { return df_ ? std::clamp(m_.flags().spec, 1, kMaxRows) : kMaxRows; }
    bool copy_drafts() const override { return true; }

    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        if (!df_) return {model::Status::NotImplemented, "this start has no drafter"};
        core::OnDevice on(lane_[0].device);
        if (model::Result r = df_->draft_begin(anchor, pos, n, lane_[0].b.logits, head_rows_, lane_[0].s); !r.ok()) return r;
        // the block follows the rows the last window keeps: they become the state while it runs
        if (const int64_t k = pos - win_pos_; rows_ > 0 && k > 0 && k <= rows_) {
            try {
                commit((int) k, true);
            } catch (const std::exception& e) {
                return fail(e.what());
            }
        }
        return {};
    }
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override {
        n = 0;
        if (!df_) return {model::Status::NotImplemented, "this start has no drafter"};
        core::OnDevice on(lane_[0].device);
        model::Result r = df_->draft_end(ids, conf, max_n, n, lane_[0].s);
        after_commit();
        return r;
    }
    int64_t kv_bytes() const override {
        const int64_t cells = lane_[0].b.kv.basin.map ? lane_[0].b.kv.basin.slots() * 4 : d_.n_qsa * d_.cells;
        return cells * (int64_t) qk::kv_q8_bytes_per_cell(shapes_);
    }
    int64_t disk_min_tokens() const override { return 8192; }

    // ---- checkpoints: what does not rewind. On every card the GDN states and convolution histories, the n-gram
    // history and each sparse-attention layer's indexer tail, spare key and block position; on the host the n-gram
    // hash's last two tokens. The KV cells, the completed blocks' pooled keys and the drafter's rings hold positions:
    // they stay valid below a checkpoint's.
    void running_regions(const Bufs& b, std::vector<core::DeviceRegion>& out) const {
        const size_t ID = (size_t) g_.idx_dim, nq = (size_t) d_.n_qsa;
        out.push_back({b.gdn, (size_t) d_.n_gdn * d_.gdn_floats * 4});
        out.push_back({b.ple_hist, (size_t) d_.hist_floats * 4});
        out.push_back({b.tail, nq * (size_t) (shapes_.idx_block - 1) * ID * 4});
        out.push_back({b.dead, nq * ID * 4});
        out.push_back({b.block_pos, nq * 4 * 4});
    }
    size_t running_bytes() const override {
        std::vector<core::DeviceRegion> r;
        for (int c = 0; c < n_; ++c) running_regions(lane_[c].b, r);
        return sizeof prev_ + sizeof rotary_ + core::RunningState::sum(r);
    }
    void drafter_quiet(bool on) override { df_quiet_ = on; }
    void clear_launch_error() override {
        for (int c = 0; c < n_; ++c) {
            core::OnDevice on(lane_[c].device);
            cudaGetLastError();
        }
    }
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override {
        after_commit();
        st.head.assign(sizeof prev_ + sizeof rotary_, 0);
        if (save) {
            if (model::Result e = settle(pos); !e.ok()) return e;
            std::memcpy(st.head.data(), prev_, sizeof prev_);
            std::memcpy(st.head.data() + sizeof prev_, &rotary_, sizeof rotary_);
        }
        running_regions(lane_[0].b, st.regions);
        st.stream = lane_[0].s;
        if (n_ > 1) {
            running_regions(lane_[1].b, st.peer_regions);
            st.peer_stream = lane_[1].s;
            st.peer_device = lane_[1].device;
        }
        return {};
    }
    /// The checkpoint's regions are back: the spare pooled row after the completed blocks is the spare key again, the
    /// drafter's record ends at the position.
    model::Result running_restored(int64_t pos, const uint8_t* head) override {
        std::memcpy(prev_, head, sizeof prev_);
        std::memcpy(&rotary_, head + sizeof prev_, sizeof rotary_);
        const size_t ID = (size_t) g_.idx_dim, row = (size_t) (pos / shapes_.idx_block);
        for (int c = 0; c < n_; ++c) {
            const Lane& k = lane_[c];
            core::OnDevice on(k.device);
            for (int qi = 0; qi < d_.n_qsa; ++qi) {
                const qk::QsaIndexerBuffers x = indexer_of(k.b, qi);
                if (cudaMemcpyAsync(x.pooled + row * ID, x.dead, ID * 4, cudaMemcpyDeviceToDevice, k.s) != cudaSuccess)
                    return fail("the spare key's copy failed");
            }
        }
        if (df_) df_->rewind(pos);
        pos0_ = pos;
        rows_ = 0;
        head_rows_ = 0;
        return sync("restoring a checkpoint");
    }

    uint64_t edit_identity() const override {
        uint64_t h = 0;
        for (const ResidualEdit& e : m_.edits()) {
            h = core::conversation_store_hash(&e.layer, sizeof e.layer, h);
            h = core::conversation_store_hash(&e.scale, sizeof e.scale, h);
        }
        const std::vector<uint8_t>& basis = m_.edit_bytes();
        return m_.edits().empty() ? 0 : core::conversation_store_hash(basis.data(), basis.size(), h);
    }
    bool switches_edit() const override { return !m_.edits().empty(); }
    model::Result set_edit(bool on) override {
        if (!on && !switches_edit()) return {model::Status::Refused, "qwen4exp: no residual edit is loaded"};
        edit_ = on;
        return {};
    }

    model::Result set_logit_bias(const float* bias) override {
        const Lane& k = lane_[0];
        bias_on_ = bias != nullptr;
        if (bias_on_ && cudaMemcpyAsync(k.b.bias, bias, (size_t) g_.n_vocab * 4, cudaMemcpyHostToDevice, k.s) != cudaSuccess)
            return fail("the logit bias upload failed");
        return {};
    }

    model::Result resample_row(int row, const float* bias, int32_t& token) override {
        const Lane& k = lane_[0];
        if (row < 0 || row >= head_rows_) return fail("the row is not in the last window");
        if (cudaMemcpyAsync(k.b.mask, bias, (size_t) g_.n_vocab * 4, cudaMemcpyHostToDevice, k.s) != cudaSuccess)
            return fail("the mask upload failed");
        bk::SamplerParams sp = sampling_;
        sp.logit_bias = k.b.mask;
        sp.counter += (uint64_t) row;
        bk::sample_tokens(k.b.logits + (size_t) row * g_.n_vocab, 1, g_.n_vocab, history_len_ > 0 ? k.b.penalized + (size_t) row * history_len_ : nullptr,
                          history_len_, sp, k.b.pick + 24, k.s);
        int32_t t = 0;
        if (cudaMemcpyAsync(&t, k.b.pick + 24, 4, cudaMemcpyDeviceToHost, k.s) != cudaSuccess || cudaStreamSynchronize(k.s) != cudaSuccess)
            return fail("the masked draw failed");
        token = t;
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        const Lane& k = lane_[0];
        if (row0 < 0 || n < 1 || row0 + n > head_rows_) return fail("the session keeps the last window's logits only");
        float* d_out = k.b.lp + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
        int32_t* d_pick = k.b.pick + 8;
        if (cudaMemcpyAsync(d_pick, picks, (size_t) n * 4, cudaMemcpyHostToDevice, k.s) != cudaSuccess)
            return fail("the picks' upload failed");
        bk::row_logprobs(k.b.logits + (size_t) row0 * g_.n_vocab, n, g_.n_vocab, d_pick, top, d_out, k.b.lp, k.s);
        if (cudaMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, k.s) != cudaSuccess ||
            cudaStreamSynchronize(k.s) != cudaSuccess)
            return fail("the log probabilities failed");
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        const Lane& k = lane_[0];
        if (row < 0 || row >= head_rows_) return fail("the row is not in the last window");
        if (cudaMemcpyAsync(out, k.b.logits + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, k.s) != cudaSuccess ||
            cudaStreamSynchronize(k.s) != cudaSuccess)
            return fail("the logits copy failed");
        return {};
    }

    std::string info_words() const override {   // the cards hold every expert
        std::string link;
        if (n_ > 1) {
            const core::PairLink& l = m_.link();
            char buf[96];
            std::snprintf(buf, sizeof buf, " p2p_gbps=%.1f/%.1f p2p_us=%.1f/%.1f", l.gbps[0], l.gbps[1], l.us[0], l.us[1]);
            link = buf;
        }
        const bool basin = lane_[0].b.kv.basin.map != nullptr;
        return (basin ? "kv=basinkv window=" : "kv=int8 window=") + std::to_string(kMaxRows) + " cards=" + std::to_string(n_) +
               " session_mib=" + std::to_string(session_bytes(g_, ctx_, basin) >> 20) + (df_ ? " drafter=dflash2" : "") + link + " " +
               program::spill_words({0, (int64_t) g_.n_layers * g_.n_expert, 0});
    }

private:
    model::Result fail(const std::string& e) const { return {model::Status::Error, "qwen4exp: " + e}; }

    /// Both cards have run what was queued; a failed card or an exchange that timed out fails the call (and every later one).
    model::Result sync(const char* what) {
        for (int c = n_ - 1; c >= 0; --c) {
            core::OnDevice on(lane_[c].device);
            if (cudaError_t e = cudaStreamSynchronize(lane_[c].s); e != cudaSuccess)
                return fail(std::string(what) + " failed on CUDA" + std::to_string(lane_[c].device) + ": " + cudaGetErrorString(e));
        }
        if (n_ > 1 && words_.aborted()) return fail("tensor parallelism: a card waited too long for the other card's part");
        return {};
    }

    /// --diag-tp-check on two cards, after a call that left both synced: what both cards run whole holds the same bits on
    /// each (the residual streams and the head's input of the last window's `rows`, every sparse-attention layer's indexer
    /// tail, spare key, block positions and pooled keys up to position `end`, the n-gram history), and each card's half
    /// of the Gated DeltaNet states is finite. A difference fails the call.
    model::Result cards_agree(int rows, int64_t end) {
        if (n_ < 2 || !m_.flags().diag_tp_check) return {};
        const Geometry& g = g_;
        const uint64_t ID = (uint64_t) g.idx_dim, N = (uint64_t) g.n_embd, HN = (uint64_t) g.hc * N;
        const uint64_t tail = (uint64_t) (shapes_.idx_block - 1) * ID;
        const uint64_t pooled = (uint64_t) std::min<int64_t>(d_.pooled_rows, end / shapes_.idx_block + 2);
        std::vector<uint8_t> a, b;
        std::string bad;
        const auto read = [&](int c, const void* p, size_t n, std::vector<uint8_t>& out) {
            out.resize(n);
            core::OnDevice on(lane_[c].device);
            return cudaMemcpy(out.data(), p, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        };
        const auto same = [&](const std::string& what, const void* p0, const void* p1, size_t n) {
            if (!bad.empty() || n == 0) return;
            if (!read(0, p0, n, a) || !read(1, p1, n, b)) {
                bad = "reading the " + what + " back failed";
                return;
            }
            const auto at = std::mismatch(a.begin(), a.end(), b.begin()).first;
            if (at != a.end()) bad = "the cards' " + what + " differ at byte " + std::to_string(at - a.begin());
        };
        const Bufs &b0 = lane_[0].b, &b1 = lane_[1].b;
        same("residual streams", b0.R, b1.R, (size_t) rows * HN * 4);
        same("head input", b0.head_mixed, b1.head_mixed, (size_t) rows * N * 4);
        same("n-gram history", b0.ple_hist, b1.ple_hist, (size_t) d_.hist_floats * 4);
        for (int qi = 0; qi < d_.n_qsa; ++qi) {
            const std::string layer = " of sparse-attention layer " + std::to_string(qi);
            same("indexer tail" + layer, b0.tail + qi * tail, b1.tail + qi * tail, (size_t) tail * 4);
            same("indexer spare key" + layer, b0.dead + qi * ID, b1.dead + qi * ID, (size_t) ID * 4);
            same("block positions" + layer, b0.block_pos + qi * 4, b1.block_pos + qi * 4, 4 * 4);
            same("pooled keys" + layer, b0.pooled + qi * (uint64_t) d_.pooled_rows * ID, b1.pooled + qi * (uint64_t) d_.pooled_rows * ID,
                 (size_t) pooled * ID * 4);
        }
        for (int c = 0; c < n_ && bad.empty(); ++c) {
            const size_t n = (size_t) d_.n_gdn * d_.gdn_floats;
            if (!read(c, lane_[c].b.gdn, n * 4, a)) {
                bad = "reading CUDA" + std::to_string(lane_[c].device) + "'s Gated DeltaNet states back failed";
                break;
            }
            const float* f = reinterpret_cast<const float*>(a.data());
            for (size_t i = 0; i < n; ++i)
                if (!std::isfinite(f[i])) {
                    bad = "CUDA" + std::to_string(lane_[c].device) + "'s Gated DeltaNet states hold a non-finite value in layer " +
                          std::to_string(i / d_.gdn_floats);
                    break;
                }
        }
        if (!bad.empty()) return fail("tensor parallelism: " + bad + " at position " + std::to_string(end));
        ++tp_checks_;
        return {};
    }

    qk::QsaIndexerBuffers indexer_of(const Bufs& b, int qi) const {
        const uint64_t ID = (uint64_t) g_.idx_dim;
        qk::QsaIndexerBuffers x;
        x.tail = b.tail + qi * (uint64_t) (shapes_.idx_block - 1) * ID;
        x.dead = b.dead + qi * ID;
        x.pooled = b.pooled + qi * (uint64_t) d_.pooled_rows * ID;
        x.pooled_stride = (int64_t) ID;
        x.block_pos = b.block_pos + qi * 4;
        return x;
    }

    /// The next staging slot, once the copies it carried last have run on every card: its host words and its index.
    int32_t* next_slot(int& i) {
        i = (int) (slot_++ % kStageSlots);
        for (int c = 0; c < n_; ++c) cudaEventSynchronize(lane_[c].slot_ev[i]);
        return host_ + (size_t) i * kStWords;
    }

    /// The window's inputs on every card: tokens, steps, rotary positions and the first row's n-gram predecessors.
    void stage(const int32_t* tokens, int T, int64_t pos) {
        int i = 0;
        int32_t* h = next_slot(i);
        for (int t = 0; t < T; ++t) {
            h[kStTok + t] = tokens[t];
            qk::qsa_step_fill(h + kStStep + t * qk::kStepCount, pos + t, shapes_);
            for (int j = 0; j < g_.n_head; ++j) h[kStPosQ + t * g_.n_head + j] = (int32_t) (pos + t) + rotary_.offset;
            for (int j = 0; j < g_.n_head_kv; ++j) h[kStPosK + t * g_.n_head_kv + j] = (int32_t) (pos + t) + rotary_.offset;
            for (int j = 0; j < g_.idx_heads; ++j) h[kStPosI + t * g_.idx_heads + j] = (int32_t) (pos + t) + rotary_.offset;
        }
        h[kStPrev] = prev_[0];
        h[kStPrev + 1] = prev_[1];
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < 3; ++j) h[kStPos3 + 3 * t + j] = (int32_t) (pos + t);
        for (int c = 0; c < n_; ++c) {
            Lane& k = lane_[c];
            core::OnDevice on(k.device);
            if (cudaMemcpyAsync(k.b.stage, h, (size_t) kStKeep * 4, cudaMemcpyHostToDevice, k.s) != cudaSuccess ||
                cudaEventRecord(k.slot_ev[i], k.s) != cudaSuccess)
                throw std::runtime_error("the window's inputs did not reach the card");
        }
    }

    /// A window just ran: its rows wait for the next call to say how many were kept.
    void hold(const int32_t* tokens, int T, int64_t pos) {
        win_pos_ = pos;
        rows_ = T;
        std::copy(tokens, tokens + T, win_tok_);
    }

    /// T rows at pos through the prompt path, into the conversation's state on every card: the state and the n-gram
    /// predecessors as T committed window rows leave them. The request's rows end at `end`: the drafter takes only the
    /// rows its window still reads from there on.
    void prompt_rows(PromptPath& pp, const int32_t* tokens, int T, int64_t pos, int64_t end, const float* image = nullptr,
                     int width = 0, int row = 0) {
        PromptTarget t;
        t.image = image;
        t.image_width = width;
        t.image_row = row;
        t.offset = rotary_.offset;
        t.block_start = rotary_.block;
        for (int c = 0; c < n_; ++c) {
            const Lane& k = lane_[c];
            const Bufs& b = k.b;
            PromptCard& pc = t.card[c];
            pc.stream = k.s;
            pc.gdn = b.gdn;
            pc.kv = b.kv;
            pc.tail = b.tail;
            pc.dead = b.dead;
            pc.pooled = b.pooled;
            pc.block_pos = b.block_pos;
            pc.ple_hist = b.ple_hist;
        }
        t.edit = edit_;
        t.drafter = df_quiet_ ? nullptr : df_.get();
        if (t.drafter) t.draft_from = end - m_.drafter()->meta.window;
        pp.read(t, tokens, T, pos, prev_);
        for (int i = std::max(0, T - 2); i < T; ++i) {
            prev_[0] = prev_[1];
            prev_[1] = tokens[i];
        }
        pos0_ = pos + T;
        rows_ = 0;
        head_rows_ = 0;
    }

    /// The call at `pos` keeps the last window's first pos - start rows; position 0 starts a new conversation.
    model::Result settle(int64_t pos) {
        after_commit();
        if (pos == 0) return reset();
        if (rows_ == 0) {
            if (pos != pos0_)
                return fail("position " + std::to_string(pos) + " is not where the conversation stands (" + std::to_string(pos0_) +
                            "): the recurrent state does not rewind");
            return {};
        }
        const int64_t k = pos - win_pos_;
        if (k < 0 || k > rows_)
            return fail("position " + std::to_string(pos) + " is outside the last window (" + std::to_string(win_pos_) + " + " +
                        std::to_string(rows_) + " rows): the recurrent state does not rewind");
        if (rows_ == 1 && k == 0)
            return fail("position " + std::to_string(pos) + " drops the last window's one row, which it wrote into the recurrent "
                        "state: the state does not rewind");
        try {
            commit((int) k);
        } catch (const std::exception& e) {
            return fail(e.what());
        }
        return {};
    }

    /// A new conversation: the recurrent state, the indexer and the n-gram history cleared on every card (the KV cells
    /// are read only below the position, so they stay).
    model::Result reset() {
        const Geometry& g = g_;
        const qk::QsaShapes& s = shapes_;
        const uint64_t ID = (uint64_t) g.idx_dim, nq = (uint64_t) d_.n_qsa;
        for (int c = 0; c < n_; ++c) {
            const Lane& k = lane_[c];
            core::OnDevice on(k.device);
            const std::pair<void*, uint64_t> spans[] = {
                {k.b.gdn, (uint64_t) d_.n_gdn * d_.gdn_floats * 4},
                {k.b.tail, nq * (uint64_t) (s.idx_block - 1) * ID * 4},
                {k.b.dead, nq * ID * 4},
                {k.b.pooled, nq * (uint64_t) d_.pooled_rows * ID * 4},
                {k.b.block_pos, nq * 4 * 4},
                {k.b.ple_hist, d_.hist_floats * 4},
            };
            for (const auto& [p, n] : spans)
                if (cudaMemsetAsync(p, 0, n, k.s) != cudaSuccess) return fail("cannot clear the conversation's state");
        }
        rotary_ = {};
        prev_[0] = prev_[1] = TOKEN_NULL;
        rows_ = 0;
        head_rows_ = 0;
        pos0_ = 0;
        return {};
    }

    /// The last window's first k rows become the state on every card: the GDN replay, the indexer and the n-gram history
    /// as those rows left them, the n-gram predecessors past them. `beside`: the first card runs the drafter's block, so
    /// its commit goes on the side stream, in few blocks, until after_commit().
    void commit(int k, bool beside = false) {
        const Geometry& g = g_;
        int i = 0;
        int32_t* h = next_slot(i);
        h[kStKeep] = k;
        for (int t = 0; t < kMaxRows; ++t) h[kStCell + t] = t < k ? (int32_t) (win_pos_ + t) : -1;
        const int C = g.conv_channels(), HV = g.ssm_v_heads;
        for (int c = 0; c < n_; ++c) {
            const Lane& ln = lane_[c];
            const Bufs& b = ln.b;
            const bool side = beside && c == 0;
            cudaStream_t s = side ? ln.side : ln.s;
            core::OnDevice on(ln.device);
            int32_t* dev = b.stage;
            if (cudaMemcpyAsync(dev + kStKeep, h + kStKeep, (size_t) (kStWords - kStKeep) * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaEventRecord(ln.slot_ev[i], s) != cudaSuccess)
                throw std::runtime_error("the commit's inputs did not reach the card");
            if (k > 0) {
                qk::GdnCommitLayers gc;
                gc.state = b.gdn;
                gc.h = b.h;
                gc.qkv = b.qkv;
                gc.gate = b.gate;
                gc.beta = b.beta;
                gc.state_stride = d_.gdn_floats;
                gc.h_stride = (size_t) kMaxRows * C;
                gc.gb_stride = (size_t) kMaxRows * HV;
                gc.C = C;
                gc.h_k = g.ssm_k_heads;
                gc.h_v = HV;
                gc.n_layers = d_.n_gdn;
                gc.n_keep = dev + kStKeep;
                gc.conv_only = rows_ == 1;   // a one-row window wrote its state (gdn)
                qk::gdn_commit_layers(gc, s, side ? ln.commit_blocks / 4 : ln.commit_blocks);
            }
            if (k < rows_) {
                // the window appended every row: back to the tail it started from, then the kept rows again
                qk::QsaCommitLayers q;
                for (int l = 0; l < g.n_layers; ++l) {
                    if (!g.is_qsa(l)) continue;
                    const int qi = of_[(size_t) l];
                    const qk::QsaIndexerBuffers x = indexer_of(b, qi);
                    qk::QsaCommitLayer& cl = q.layer[qi];
                    cl.raw = b.idx_raw + (size_t) qi * kMaxRows * g.idx_dim;
                    cl.tail_snap = b.tail_snap + (size_t) qi * (shapes_.idx_block - 1) * g.idx_dim;
                    cl.gamma = m_.layer(l, c).idx_k_norm;
                    cl.tail = x.tail;
                    cl.dead = x.dead;
                    cl.pooled = x.pooled;
                    cl.block_pos = x.block_pos;
                    cl.max_cells = (int) d_.cells;
                    cl.pooled_stride = g.idx_dim;
                }
                q.pos = dev + kStCell;
                q.rope_pos = dev + kStPosK;
                q.rope_stride = g.n_head_kv;
                q.epsilon = g.eps;
                q.n_layers = d_.n_qsa;
                q.n_tok = rows_;
                qk::native_qsa_indexer_commit_layers(q, shapes_, rope_, s);
                const float* from = k == 0 ? b.hist_pre : b.hist_snap + (size_t) (k - 1) * d_.hist_floats;
                cudaMemcpyAsync(b.ple_hist, from, d_.hist_floats * 4, cudaMemcpyDeviceToDevice, s);
            }
        }
        for (int t = 0; t < k; ++t) {
            prev_[0] = prev_[1];
            prev_[1] = win_tok_[t];
            if ((win_pos_ + t) % 4 == 0) std::fill_n(rotary_.block, 3, (int32_t) (win_pos_ + t) + rotary_.offset);
        }
        pos0_ = win_pos_ + k;
        rows_ = 0;
        beside_ = beside_ || beside;
    }
    /// The first card's next work follows a commit that ran beside the drafter.
    void after_commit() {
        if (!beside_) return;
        core::OnDevice on(lane_[0].device);
        join(lane_[0]);
        beside_ = false;
    }

    // ---- the forward of a window ------------------------------------------------------------------------------------

    /// The write a read folds, each card holding its part of it: a mixer's output (bo), or the routed experts' parts and the
    /// shared expert's rows, which the read sums.
    enum class Fold { None, Mixer, Experts };
    /// `from`: the layer whose write the read folds, for its residual edit.
    void read(int c, const HcWeights& w, int T, Fold fold, const LayerWeights* from, const float* inj_prev, float* inj_out,
              float* mixed, void* xq) {
        const Lane& k = lane_[c];
        HcReadArgs a;
        a.T = T;
        a.index = reads_[c]++;
        a.R = k.b.R;
        a.R_out = k.b.R;
        a.apply = fold != Fold::None;
        if (a.apply && from && edit_) {
            a.edit = from->edit;
            a.edit_scale = from->edit_scale;
        }
        if (fold == Fold::Mixer) a.bo_prev = k.b.bo;
        if (fold == Fold::Experts) {
            a.c_parts = k.b.parts;
            a.c_w = k.b.w;
            a.c_k = g_.n_used;
            a.c_shared = k.b.shared;
            a.c_shared_gate = k.b.sh_g;
        }
        if (a.apply && n_ > 1) {
            for (int p = 0; p < 2; ++p) {
                a.peer_ll[p] = k.b.ll[p];
                a.send_ll[p] = lane_[1 - c].b.ll[p];
            }
            a.abort = words_.of(c).abort;
        }
        a.inj_prev = inj_prev;
        a.w_norm = w.norm;
        a.down_codes = w.down.codes;
        a.down_scales = w.down.scales;
        a.up_codes = w.up.codes;
        a.up_scales = w.up.scales;
        a.w_inject = w.inject;
        a.eps = g_.eps;
        a.inject_out = inj_out;
        a.mixed = mixed;
        a.xq = xq;
        a.scratch = k.b.hc_scr;
        hc_read(a, k.s);
    }

    /// bo's T rows, the card's part of a write that no read folds, to the sum on both cards. One receive buffer is enough:
    /// between two of these the cards trade the parts of a read, which each sends only once it is done with the buffer.
    void sum_parts(int c, int T) {
        const int64_t n = (int64_t) T * g_.n_embd;
        if (n_ < 2) {
            bk::pair_sum_half_local(lane_[c].b.bo, nullptr, n, lane_[c].s);
            return;
        }
        bk::PairSum a;
        a.y = lane_[c].b.bo;
        a.recv = lane_[c].b.recv;
        a.peer_recv = lane_[1 - c].b.recv;
        a.n = n;
        a.x = words_.of(c);
        a.sent = words_.sent(c);
        a.arrivals = words_.arrivals(c);
        bk::pair_sum_half(a, lane_[c].s);
    }

    // the n-gram embedding of layer ple_layer: it folds the pending write of the layer before
    void ple(int c, int T) {
        const Lane& k = lane_[c];
        const Bufs& b = k.b;
        cudaStream_t s = k.s;
        const int N = g_.n_embd;
        cudaMemcpyAsync(b.hist_pre, b.ple_hist, d_.hist_floats * 4, cudaMemcpyDeviceToDevice, s);
        ple_dev_gather(m_.ple_dev(), k.b.stage + kStTok, k.b.stage + kStPrev, T, b.ple_rows, s);
        bk::bf16_gemv_fp32_mmvf_multi(b.ple_rows, N, m_.ple(c).value_bf16, b.ple_val, N, N, N, T, s);
        ple_key_rows(b.ple_rows, T, m_.ple(c), b.ple_key, s);
        PleWindowArgs a;
        a.R = b.R;
        a.block_out = b.bo;
        a.inject = b.inj2;
        a.key = b.ple_key;
        a.value = b.ple_val;
        a.history = b.ple_hist;
        a.hist_snap = b.hist_snap;
        a.scratch = b.ple_scr;
        a.T = T;
        native_ple_window(a, m_.ple(c), s);
    }

    void gdn(int c, int l, int T) {
        const Lane& k = lane_[c];
        const Bufs& b = k.b;
        cudaStream_t s = k.s;
        const Geometry& g = g_;
        const LayerWeights& w = m_.layer(l, c);
        const int gi = of_[(size_t) l], N = g.n_embd, C = g.conv_channels(), V = g.value_dim(), HV = g.ssm_v_heads;
        float* qkv = b.qkv + (size_t) gi * kMaxRows * C;
        const qk::I8RowMat mats[2] = {{w.qkv.codes, qkv, C}, {w.z.codes, b.z, V}};
        qk::i8row_mmvq_multi(mats, 2, b.xq, N, T, s);
        qk::DecRecArgs a;
        a.state = b.gdn + (size_t) gi * d_.gdn_floats;
        a.qkv = qkv;
        a.conv_w = w.conv1d;
        a.x = b.mixed;
        a.w_alpha = w.alpha;
        a.w_beta = w.beta;
        a.dt = w.dt_bias;
        a.ssm_a = w.ssm_a;
        a.z = b.z;
        a.gamma = w.ssm_norm;
        a.h = b.h + (size_t) gi * kMaxRows * C;
        a.gate = b.gate + (size_t) gi * kMaxRows * HV;
        a.beta = b.beta + (size_t) gi * kMaxRows * HV;
        a.o = b.o;
        a.yq = b.xq;
        a.done = b.gdn_done;
        a.C = C;
        a.n_embd = N;
        a.h_k = g.ssm_k_heads;
        a.h_v = HV;
        a.eps = g.eps;
        a.single_in_place = T == 1;   // the row of a one-row window is kept (settle refuses to drop it)
        qk::dec_gdn_rec(a, T, s);
        qk::i8row_mmvq(w.ssm_out.codes, b.xq, b.bo, V, N, T, s);
    }

    void attention(int c, int l, int T, int64_t bound, bool paged) {
        const Lane& k = lane_[c];
        const Bufs& b = k.b;
        cudaStream_t s = k.s;
        const Geometry& g = g_;
        const LayerWeights& w = m_.layer(l, c);
        const int qi = of_[(size_t) l], N = g.n_embd, ID = g.idx_dim, IQ = g.idx_heads * ID;
        const int Q = g.n_head * g.head_dim * 2, KVW = g.n_head_kv * g.head_dim;
        const int32_t* steps = k.b.stage + kStStep;
        // the selection needs nothing of q, k and v: the indexer's projections, its append, the scores and the top-k run
        // beside their product and the cache's append
        float* raw = b.idx_raw + (size_t) qi * kMaxRows * ID;
        qk::QsaDecQPost qp;
        qp.q_full = b.qfull;
        qp.qcur = b.qcur;
        qp.pos_q = k.b.stage + kStPosQ;
        qp.q_norm = w.q_norm;
        qp.q_idx = b.qidx;
        qp.pos_i = k.b.stage + kStPosI;
        qp.idx_q_norm = w.idx_q_norm;
        qp.eps = g.eps;
        const qk::QsaIndexerBuffers x = indexer_of(b, qi);
        qk::QsaDecKvPost kp;
        kp.kcur = b.kcur;
        kp.vcur = b.vcur;
        kp.pos_k = k.b.stage + kStPosK;
        kp.k_norm = w.k_norm;
        kp.steps = steps;
        kp.idx_raw = raw;
        kp.idx_k_norm = w.idx_k_norm;
        kp.tail = x.tail;
        kp.dead = x.dead;
        kp.pooled = x.pooled;
        kp.block_pos = x.block_pos;
        kp.tail_snap = b.tail_snap + (size_t) qi * (shapes_.idx_block - 1) * ID;
        kp.max_cells = (int) d_.cells;
        kp.pooled_stride = ID;
        kp.eps = g.eps;
        auto pools = b.kv.bind(kp, qi, paged);
        fork(k);
        qp.part = kp.part = 2;   // the indexer's
        bk::bf16_gemv_fp32_mmvf_pair(b.mixed, N, w.idx_q, b.qidx, IQ, IQ, w.idx_k, raw, ID, ID, N, T, k.side);
        qk::qsa_dec_q_post(qp, T, shapes_, rope_, k.side);
        qk::qsa_dec_kv_post(kp, T, shapes_, rope_, k.side);
        // no active count: a replayed window's context grows past its capture's
        qk::qsa_block_scores(x.pooled, ID, x.dead, b.qidx, steps, T, d_.max_blocks, shapes_, b.scores, k.side, -1, true);
        qk::qsa_block_topk(b.scores, steps, T, d_.max_blocks, d_.cap, shapes_, b.sel, k.side, bound, b.topk_scratch);
        qp.part = kp.part = 1;   // the attention's
        const qk::I8RowMat mats[3] = {{w.q.codes, b.qfull, Q}, {w.k.codes, b.kcur, KVW}, {w.v.codes, b.vcur, KVW}};
        qk::i8row_mmvq_multi(mats, 3, b.xq, N, T, s);
        qk::qsa_dec_q_post(qp, T, shapes_, rope_, s);
        qk::qsa_dec_kv_post(kp, T, shapes_, rope_, s);
        join(k);
        if (paged) {
            qk::basin_written(b.kv.basin, qi, steps, T, s);
            pools = qk::basin_gather(b.kv.basin, qi, pools, b.sel, steps, (int) d_.cap, T, s);
        }
        qk::qsa_dec_attn(b.qcur, pools, b.sel, steps, d_.cap, shapes_, b.attn_scr, b.attn, T, s, b.qfull, b.attn32, b.xq);
        qk::i8row_mmvq(w.o.codes, b.xq, b.bo, g.n_head * g.head_dim, N, T, s);
    }

    void ffn(int c, int l, int T, bool head) {
        const Lane& k = lane_[c];
        const Bufs& b = k.b;
        cudaStream_t s = k.s;
        const Geometry& g = g_;
        const LayerWeights& w = m_.layer(l, c);
        const int N = g.n_embd;
        // the shared expert runs beside the router and the routed experts; its gate is applied in the combine
        qk::NativeSharedWeights nw;
        nw.gate_data = w.sh_gate.codes;
        nw.up_data = w.sh_up.codes;
        nw.down_data = w.sh_down.codes;
        nw.q8_1 = b.sh_xq;
        fork(k);
        qk::shared_expert_multi_rows(T, b.xq, nw, b.sh_gate, b.sh_up, b.shared, N, g.n_ff, k.side);
        bk::bf16_gemv_fp32_mmvf_pair(b.mixed, N, w.router, b.rlog, g.n_expert, g.n_expert, w.sh_gate_inp, b.sh_g, 1, 1, N, T, s);
        qk::ResidentPlanArgs pa;
        pa.res = b.res;
        pa.n_expert = g.n_expert;
        pa.cache_base = w.experts;
        pa.blob = (long long) w.layout.bytes;
        pa.plan = b.plan;
        pa.capx = kPlanEntries;
        qk::native_router_plan(b.rlog, b.ids, b.w, T, g.n_expert, g.n_used, g.norm_topk, pa, s);
        const qk::ExpertPlan plan = qk::expert_plan(b.plan, kPlanEntries);
        if (m_.pack().int4) qk::w4::window(w.layout, plan, T * g.n_used, b.xq, b.ex_scr, b.parts, s);
        else qk::gsq_moe(w.layout, plan, kPlanEntries, b.xq, b.ex_scr, b.parts, s);
        join(k);
        if (l + 1 == g.ple_layer || (l + 1 == g.n_layers && !head)) {   // no read folds the sum next
            qk::CombineMore more;
            more.shared_gate = b.sh_g;
            qk::native_moe_combine_multi(b.parts, b.w, b.shared, b.bo, N, g.n_used, T, s, more);
            sum_parts(c, T);
        }
    }

    // A graph covering only short prefixes needs no separate passes to narrow the selection. Replays above the
    // bound have their own graph, sized for the entire context.
    static constexpr int kShortBlocks = 4096;
    int graph_key(int T, bool head, int64_t end) const {
        return 16 * T + (head ? 1 : 0) + (end / shapes_.idx_block < kShortBlocks ? 0 : 2) +
               (lane_[0].b.kv.basin.paged(end) ? 4 : 0) + (edit_ ? 0 : 8);
    }

    /// body() replayed from its shape's graph, captured on the shape's second window (its first runs direct). What a
    /// replay reads that changes from window to window is data at fixed addresses, and the reads take their buffers by their
    /// place in the window.
    void forward(int T, bool head, int64_t end) {
        // The rows of a question the reply goes back from are not the shape's own: a replay would carry the tap that
        // writes the drafter's rings, and a capture taken from them would leave every later window of that shape
        // without it. They run direct, and the shape's own graph stays as it was.
        const int key = graph_key(T, head, end);
        auto it = df_quiet_ ? graphs_.end() : graphs_.find(key);
        const bool capture = !df_quiet_ && it == graphs_.end() && !direct_.insert(key).second;
        const cudaStream_t s = lane_[0].s;
        std::string err;
        order(1, 0);   // the second card's inputs are there
        if (it == graphs_.end()) {
            core::CapturedGraph graph;
            if (capture && !graph.begin(s, err)) throw std::runtime_error(err);
            try {
                if (clock_.on()) clock_.record(key);
                order(0, 1);   // the second card's stream joins the window (in a capture: the capture)
                body(T, head, end / shapes_.idx_block < kShortBlocks ? kShortBlocks : -1, lane_[0].b.kv.basin.paged(end));
                order(1, 0);   // and the first card's stream waits for it
            } catch (...) {
                if (capture) {
                    cudaGraph_t dropped = nullptr;
                    cudaStreamEndCapture(s, &dropped);
                    if (dropped) cudaGraphDestroy(dropped);
                }
                throw;
            }
            if (capture) {
                if (!graph.end(s, err)) throw std::runtime_error(err);
                it = graphs_.emplace(key, std::move(graph)).first;
            }
        }
        if (it != graphs_.end() && !it->second.launch(s, err)) throw std::runtime_error(err);
        order(0, 1);   // the second card's next work follows the window
    }

    /// The card's side stream starts after what its stream has queued (in a capture: it joins the capture).
    static void fork(const Lane& k) {
        if (cudaEventRecord(k.fork_ev, k.s) != cudaSuccess || cudaStreamWaitEvent(k.side, k.fork_ev, 0) != cudaSuccess)
            throw std::runtime_error("the side stream's fork failed");
    }
    /// The card's stream waits for what its side stream has queued.
    static void join(const Lane& k) {
        if (cudaEventRecord(k.join_ev, k.side) != cudaSuccess || cudaStreamWaitEvent(k.s, k.join_ev, 0) != cudaSuccess)
            throw std::runtime_error("the side stream's join failed");
    }

    /// Card `to`'s stream waits for what card `from`'s has queued (two cards only).
    void order(int from, int to) {
        if (n_ < 2) return;
        {
            core::OnDevice on(lane_[from].device);
            if (cudaEventRecord(lane_[from].turn_ev, lane_[from].s) != cudaSuccess) throw std::runtime_error("the cards' order failed");
        }
        core::OnDevice on(lane_[to].device);
        if (cudaStreamWaitEvent(lane_[to].s, lane_[from].turn_ev, 0) != cudaSuccess) throw std::runtime_error("the cards' order failed");
    }

    /// The window's T rows through every layer on every card; with `head`, the logits of each row on the first (each card
    /// scores its share of the vocabulary). A read waits for the other card's share of the write it folds, so the host
    /// queues both cards' reads before either card's next kernels: a launch that stalls the host on one card then never
    /// holds back the read the other card's wait needs.
    void body(int T, bool head, int64_t bound, bool paged) {
        const Geometry& g = g_;
        const int N = g.n_embd;
        for (int c = 0; c < n_; ++c) {
            const Lane& k = lane_[c];
            core::OnDevice on(k.device);
            reads_[c] = 0;
            mark(c, -1);
            embed_rows(m_.embedding(c), k.b.stage + kStTok, T, N, k.b.emb, k.s);
            broadcast_streams(k.b.emb, k.b.R, N, g.hc, T, k.s);
            mark(c, kProfEmbed);
        }
        // each half's write waits, with its inject, until the next read folds it in
        Fold pending = Fold::None;
        for (int l = 0; l < g.n_layers; ++l) {
            if (l == g.ple_layer) {
                for (int c = 0; c < n_; ++c) {
                    core::OnDevice on(lane_[c].device);
                    ple(c, T);
                    mark(c, kProfNgram);
                }
                pending = Fold::None;
            }
            for (int half = 0; half < 2; ++half) {
                for (int c = 0; c < n_; ++c) {
                    const Bufs& b = lane_[c].b;
                    const LayerWeights& w = m_.layer(l, c);
                    core::OnDevice on(lane_[c].device);
                    if (half == 0) read(c, w.hc[0], T, pending, l > 0 ? &m_.layer(l - 1, c) : nullptr, b.inj2, b.inj, b.mixed, b.xq);
                    else read(c, w.hc[1], T, Fold::Mixer, &w, b.inj, b.inj2, b.mixed, b.xq);
                    mark(c, half == 0 ? kProfReadMixer : kProfReadFfn);
                }
                if (half == 0 && df_) tap(l, T);
                for (int c = 0; c < n_; ++c) {
                    core::OnDevice on(lane_[c].device);
                    if (half == 1) ffn(c, l, T, head);
                    else if (g.is_qsa(l)) attention(c, l, T, bound, paged);
                    else gdn(c, l, T);
                    mark(c, half == 1 ? kProfFfn : g.is_qsa(l) ? kProfAttention : kProfGdn);
                }
            }
            pending = Fold::Experts;
        }
        if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("a launch failed: ") + cudaGetErrorString(e));
        if (!head) {
            join_drafter();
            return;
        }
        // Each card scores its rows of the vocabulary into the first card's logits.
        for (int c = 0; c < n_; ++c) {
            const Lane& k = lane_[c];
            core::OnDevice on(k.device);
            HcWeights hh = m_.head_hc(c);
            hh.inject = nullptr;
            read(c, hh, T, Fold::Experts, &m_.layer(g.n_layers - 1, c), k.b.inj2, nullptr, k.b.head_mixed, nullptr);
            mark(c, kProfReadHead);
        }
        for (int c = n_ - 1; c >= 0; --c) {
            const Lane& k = lane_[c];
            core::OnDevice on(k.device);
            qk::w8a8_quantize(k.b.head_mixed, k.b.head_act, N, T, k.s);
            const HeadDev& h = m_.head(c);
            float* y = lane_[0].b.logits + m_.head_first(c);
            if (h.bits == 4) qk::w4a8_head_part(h.plane, N, h.out, h.out, k.b.head_act, T, y, g.n_vocab, k.s);
            else qk::w8a8_head_part(h.plane, N, h.out, 0, h.out, k.b.head_act, T, y, g.n_vocab, k.s);
            if (c > 0) {
                if (cudaEventRecord(k.head_ev, k.s) != cudaSuccess) throw std::runtime_error("the head's event failed");
            } else if (n_ > 1 && cudaStreamWaitEvent(k.s, lane_[1].head_ev, 0) != cudaSuccess) {
                throw std::runtime_error("the head's wait on the second card failed");
            }
            mark(c, kProfHead);
        }
        join_drafter();
        if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("a launch failed: ") + cudaGetErrorString(e));
    }

    /// The drafter's tap: the first card's rows of layer l's first read, when l is one it reads; after the last, the rows'
    /// context forks onto the drafter's stream (the window's rows, accepted or not: a later window overwrites the rest).
    void tap(int l, int T) {
        if (df_quiet_) return;
        const int slot = df_->slot_of_layer(l);
        if (slot < 0) return;
        const Lane& k = lane_[0];
        core::OnDevice on(k.device);
        const size_t row = (size_t) g_.n_embd * 4;
        if (cudaMemcpy2DAsync(df_->tap() + (size_t) slot * g_.n_embd, (size_t) df_->tap_ld() * 4, k.b.mixed, row, row, (size_t) T,
                              cudaMemcpyDeviceToDevice, k.s) != cudaSuccess)
            throw std::runtime_error("the drafter's tap failed");
        if (l == df_->last_tap_layer()) df_->commit(k.b.stage + kStPos3, T, k.s);
    }
    /// --profile: card c's stream stamps the end of stage `stage` (-1 opens the window); card c's device is current.
    void mark(int c, int stage) {
        if (clock_.on()) clock_.stamp(c, stage, lane_[c].s);
    }

    /// The window's stream waits for the drafter's commit.
    void join_drafter() {
        if (!df_ || df_quiet_) return;   // a quiet window committed nothing: there is no event of its own to wait for
        core::OnDevice on(lane_[0].device);
        df_->join(lane_[0].s);
    }

    // The draws of rows first .. first+n of the last window, queued on the first card; the host array they land in once
    // its stream has run.
    const int32_t* draw(const model::DecodeRequest& r, int first, int n, std::string& err) {
        const Lane& k = lane_[0];
        bk::SamplerParams sp;
        if (r.sampling) sp = *r.sampling;
        else {
            sp.greedy = true;
            sp.temperature = 0.f;
        }
        sp.logit_bias = bias_on_ ? k.b.bias : nullptr;
        sampling_ = sp;   // of row 0: resample_row adds its row
        sp.counter += (uint64_t) first;
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (history_len_ > 0) {
            if (cudaMemcpyAsync(k.b.penalized, r.history, (size_t) r.n_tokens * history_len_ * 4, cudaMemcpyHostToDevice, k.s) != cudaSuccess) {
                err = "the sampling history's copy failed";
                return nullptr;
            }
        }
        bk::sample_tokens(k.b.logits + (size_t) first * g_.n_vocab, n, g_.n_vocab,
                          history_len_ > 0 ? k.b.penalized + (size_t) first * history_len_ : nullptr, history_len_, sp, k.b.pick, k.s);
        if (cudaMemcpyAsync(pick_h_, k.b.pick, (size_t) n * 4, cudaMemcpyDeviceToHost, k.s) != cudaSuccess) {
            err = "the pick failed";
            return nullptr;
        }
        return pick_h_;
    }

    QwenModel& m_;
    const Geometry& g_;                    // a card's share (model.hpp card_geo())
    const int64_t ctx_;
    const Dims d_;
    const int n_;                          // cards
    const qk::QsaShapes shapes_ = card_shapes(g_);
    bk::RopeScaling rope_;
    std::vector<int> of_;                  // layer -> its index among the GDN or the sparse-attention layers
    Lane lane_[2];
    std::unique_ptr<Dflash2Hook> df_;      // the drafter's tap, context and block (a start with one)
    bool df_quiet_ = false;                // the rows being read leave the drafter's rings and record alone
    core::PairWords words_;
    std::map<int, core::CapturedGraph> graphs_;   // the forward by window shape (graph_key)
    std::set<int> direct_;                 // shapes whose first window ran outside a capture
    int reads_[2] = {};                    // per card: the window's hyper-connection reads queued so far
    int32_t* host_ = nullptr;              // pinned: the staging slots, then the picks
    int32_t* pick_h_ = nullptr;
    uint64_t slot_ = 0;
    // the conversation
    int64_t pos0_ = 0;                     // positions kept
    int64_t win_pos_ = 0;                  // the last window's first position, and its rows (0: none waiting)
    int rows_ = 0;
    bool edit_ = true;                     // the rows read from now on take the residual edit
    bool beside_ = false;                  // the first card's side stream holds a commit its stream does not wait for yet
    int32_t win_tok_[kMaxRows] = {};
    struct {
        int32_t offset = 0;
        int32_t block[3] = {};
    } rotary_;
    int32_t prev_[2] = {TOKEN_NULL, TOKEN_NULL};   // the two tokens before pos0_, oldest first
    int head_rows_ = 0;                    // rows of logits the last window left
    int64_t tp_checks_ = 0;                // --diag-tp-check: the calls checked
    core::StageClock clock_;               // --profile: the windows' stage times
    // draws
    bk::SamplerParams sampling_;
    bool bias_on_ = false;
    int history_len_ = 0;
};

}  // namespace

uint64_t session_bytes(const Geometry& g, int64_t context, bool basin) {
    Bufs b;
    Carve c(nullptr);
    lay(b, c, g, dims_of(g, context), basin);
    return c.bytes();
}

std::unique_ptr<model::ModelSession> make_session(QwenModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model, model.context());
    if (!s->init(err)) return nullptr;
    return s;
}

bool reserve_long_lists(model::ModelSession& session, std::string& err) { return static_cast<Session&>(session).reserve_long_lists(err); }

}  // namespace granite::models::qwen4exp
