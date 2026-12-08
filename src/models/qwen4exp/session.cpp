// src/models/qwen4exp/session.cpp - a Qwen4-35B-A3B conversation on one card: every layer's state and the decode window
// (1 .. kMaxRows rows) that reads and extends it.
//
// A window runs its rows from the kept state and leaves that state so that only kept rows count: the GDN state is not
// written (the window stores what a replay needs), attention cells past the kept rows are never read, and the indexer
// tail and the n-gram history keep a copy from before the window. The next call's position says how many of the
// window's rows were kept; the commit then replays them into the GDN state and puts the indexer and the n-gram history
// where the kept rows left them. A prompt reads as windows whose rows are all kept.
#include "models/qwen4exp/model.hpp"

#include "granite/kernels/bf16_gemv.hpp"
#include "granite/kernels/gdn_window.hpp"
#include "granite/kernels/iq_kernels.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/kernels/rope_scaling.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/log.hpp"
#include "granite/models/qwen4exp/kernels/dense_w8a8.hpp"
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
#include "granite/models/qwen4exp/kernels/window_inputs.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace granite::models::qwen4exp {
namespace {

namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;

constexpr int kMaxRows = bk::kDecMaxT;          // rows of one window
constexpr int kPlanEntries = kMaxRows * kTopK;  // routed (row, expert) entries of one window
constexpr int kTypeQ8_0 = 8;
constexpr int kStageSlots = 8;                  // staging slots in flight before the host waits for the oldest

// One window's device inputs, written by the host in one copy: the tokens, the attention steps, the rotary positions,
// the n-gram predecessors of the first row, and the commit's kept rows and their cells.
enum : int {
    kStTok = 0,
    kStStep = kStTok + kMaxRows,
    kStPosQ = kStStep + kMaxRows * qk::kStepCount,
    kStPosK = kStPosQ + kMaxRows * kA3b.heads,
    kStPosI = kStPosK + kMaxRows * kKvHeads,
    kStPrev = kStPosI + kMaxRows * kIdxHeads,
    kStKeep = kStPrev + 2,
    kStCell = kStKeep + 1,
    kStWords = kStCell + kMaxRows,
};

/// A resident plan of `capx` entries (resident_plan.hpp): counts | start | dst | tok | pad | ptr | ptr2 | start2.
struct PlanLayout {
    long long capx;
    long long start() const { return 4; }
    long long dst() const { return 4 + capx + 1; }
    long long tok() const { return dst() + capx; }
    long long ptr() const { return (tok() + capx + 1) & ~1ll; }
    long long words() const { return ptr() + 4 * capx + capx + 1; }
};

/// The sizes a session's state and scratch follow from.
struct Dims {
    int64_t cells = 0;         // KV cells per layer (whole pages)
    int64_t pooled_rows = 0;   // indexer rows: one per completed block, then the spare
    int64_t max_blocks = 0;    // scored blocks per query
    int64_t cap = 0;           // selected cells per query
    int n_gdn = 0, n_qsa = 0;
    uint64_t gdn_floats = 0;   // one GDN layer's state and conv history
    uint64_t hist_floats = 0;  // the n-gram history
};

Dims dims_of(const Geometry& g, int64_t context) {
    const qk::QsaShapes s = qk::qsa_shapes();
    Dims d;
    d.cells = (context + s.page_size - 1) / s.page_size * s.page_size;
    d.pooled_rows = d.cells / s.idx_block + 2;
    d.max_blocks = d.cells / s.idx_block + 2;
    d.cap = qk::qsa_selection_width(qk::kTopkMaxCells, s);
    for (int l = 0; l < g.n_layers; ++l) (g.is_qsa(l) ? d.n_qsa : d.n_gdn)++;
    d.gdn_floats = (uint64_t) g.ssm_state * g.ssm_v_heads * g.ssm_state + (uint64_t) g.conv_channels() * (g.ssm_conv - 1);
    d.hist_floats = (uint64_t) NG_HIST * NG_HC_DIM;
    return d;
}

/// Hands out 256-byte aligned pieces of one allocation; with no base it only counts.
class Carve {
public:
    explicit Carve(uint8_t* base) : base_(base) {}
    template <class T>
    T* take(uint64_t n) {
        off_ = (off_ + 255) & ~uint64_t(255);
        T* p = base_ ? reinterpret_cast<T*>(base_ + off_) : nullptr;
        off_ += n * sizeof(T);
        return p;
    }
    uint64_t bytes() const { return off_ + 255; }

private:
    uint8_t* base_;
    uint64_t off_ = 0;
};

/// A session's device memory: the conversation's state, then a window's scratch.
struct Bufs {
    // state
    float* gdn = nullptr;                 // [n_gdn][gdn_floats]
    int8_t *kq = nullptr, *vq = nullptr;  // [n_qsa][cells][kv heads][head_dim]
    uint16_t *ks = nullptr, *vs = nullptr;   // [n_qsa][cells][kv heads][head_dim / 64]
    int32_t* pages = nullptr;             // identity page table
    float *tail = nullptr, *dead = nullptr, *pooled = nullptr;
    int32_t* block_pos = nullptr;
    float* ple_hist = nullptr;
    // window inputs (staging slots)
    int32_t* stage = nullptr;             // [kStageSlots][kStWords]
    // the residual streams and the halves between them
    float *emb = nullptr, *R = nullptr, *mixed = nullptr, *bo = nullptr, *inj = nullptr, *inj2 = nullptr;
    float* head_mixed = nullptr;
    void *xq = nullptr, *sh_xq = nullptr;
    void* hc_scr = nullptr;
    // GDN: what a commit replays (per layer), the window's own rows
    float *qkv = nullptr, *h = nullptr, *gate = nullptr, *beta = nullptr, *z = nullptr, *o = nullptr;
    // sparse attention
    float *qfull = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr, *idx_raw = nullptr, *qidx = nullptr;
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
};

void lay(Bufs& b, Carve& c, const Geometry& g, const Dims& d) {
    const qk::QsaShapes s = qk::qsa_shapes();
    const uint64_t N = (uint64_t) g.n_embd, HN = (uint64_t) g.hc * N, C = (uint64_t) g.conv_channels(), V = (uint64_t) g.value_dim();
    const uint64_t HV = (uint64_t) g.ssm_v_heads, R = kMaxRows, KVW = (uint64_t) g.n_head_kv * g.head_dim, ID = (uint64_t) g.idx_dim;
    const uint64_t cells = (uint64_t) d.cells, nq = (uint64_t) d.n_qsa, ng = (uint64_t) d.n_gdn;
    b.gdn = c.take<float>(ng * d.gdn_floats);
    b.kq = c.take<int8_t>(nq * cells * KVW);
    b.vq = c.take<int8_t>(nq * cells * KVW);
    b.ks = c.take<uint16_t>(nq * cells * KVW / qk::KV_Q8_GROUP);
    b.vs = c.take<uint16_t>(nq * cells * KVW / qk::KV_Q8_GROUP);
    b.pages = c.take<int32_t>(cells / (uint64_t) s.page_size);
    b.tail = c.take<float>(nq * (uint64_t) (s.idx_block - 1) * ID);
    b.dead = c.take<float>(nq * ID);
    b.pooled = c.take<float>(nq * (uint64_t) d.pooled_rows * ID);
    b.block_pos = c.take<int32_t>(nq * 4);
    b.ple_hist = c.take<float>(d.hist_floats);
    b.stage = c.take<int32_t>((uint64_t) kStageSlots * kStWords);
    b.emb = c.take<float>(R * N);
    b.R = c.take<float>(R * HN);
    b.mixed = c.take<float>(R * N);
    b.bo = c.take<float>(R * N);
    b.inj = c.take<float>(R * (uint64_t) g.hc);
    b.inj2 = c.take<float>(R * (uint64_t) g.hc);
    b.head_mixed = c.take<float>(R * N);
    b.xq = c.take<uint8_t>(bk::native_q8_1_bytes((int) std::max(V, (uint64_t) g.n_head * g.head_dim), kMaxRows));
    b.sh_xq = c.take<uint8_t>(bk::native_q8_1_bytes((int) N, kMaxRows));
    b.hc_scr = c.take<uint8_t>(hc_read_scratch_bytes());
    b.qkv = c.take<float>(ng * R * C);
    b.h = c.take<float>(ng * R * C);
    b.gate = c.take<float>(ng * R * HV);
    b.beta = c.take<float>(ng * R * HV);
    b.z = c.take<float>(R * V);
    b.o = c.take<float>(R * V);
    b.qfull = c.take<float>(R * (uint64_t) g.n_head * g.head_dim * 2);
    b.qcur = c.take<float>(R * (uint64_t) g.n_head * g.head_dim);
    b.kcur = c.take<float>(R * KVW);
    b.vcur = c.take<float>(R * KVW);
    b.idx_raw = c.take<float>(nq * R * ID);
    b.qidx = c.take<float>(R * (uint64_t) g.idx_heads * ID);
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
    b.plan = c.take<int32_t>((uint64_t) PlanLayout{kPlanEntries}.words());
    b.res = c.take<int32_t>((uint64_t) g.n_expert);
    b.ex_scr = c.take<uint8_t>(bk::native_expert_scratch_bytes(kPlanEntries, g.n_ff));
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
}

class Session final : public model::ModelSession {
public:
    Session(QwenModel& m, int64_t context) : m_(m), g_(m.geo()), ctx_(context), d_(dims_of(m.geo(), context)) {}

    ~Session() override {
        if (stream_) cudaStreamSynchronize(stream_);
        for (cudaEvent_t e : slot_ev_)
            if (e) cudaEventDestroy(e);
        if (arena_) cudaFree(arena_);
        if (hist_) cudaFree(hist_);
        if (host_) cudaFreeHost(host_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    bool init(std::string& err) {
        const Geometry& g = g_;
        if (!bk::dec_gdn_rec_supported(g.n_embd) || !qk::native_router_supported(g.n_expert, g.n_used) ||
            !qk::qsa_dec_fused_supported(shapes_)) {
            err = "the decode kernels are not built for this geometry";
            return false;
        }
        L_ = bk::native_expert_layout(m_.pack().experts[0].gu_type, m_.pack().experts[0].d_type, g.n_embd, g.n_ff);
        for (const ExpertLayer& e : m_.pack().experts)
            if (e.gu_type != m_.pack().experts[0].gu_type || e.d_type != m_.pack().experts[0].d_type || e.blob_bytes != L_.bytes ||
                !bk::native_expert_supported(e.gu_type, e.d_type, g.n_embd, g.n_ff)) {
                err = "the routed experts are not one native layout the grouped kernels take";
                return false;
            }
        rope_.freq_base = g.rope_base;
        int dev = 0, sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        commit_blocks_ = 2 * std::max(sms, 1);   // the commit alone on the stream: two blocks an SM
        for (int l = 0, gi = 0, qi = 0; l < g.n_layers; ++l) of_.push_back(g.is_qsa(l) ? qi++ : gi++);
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cannot create a stream";
            return false;
        }
        Carve count(nullptr);
        lay(b_, count, g, d_);
        if (cudaMalloc(&arena_, count.bytes()) != cudaSuccess) {
            cudaGetLastError();
            err = "out of device memory for the session (" + std::to_string(count.bytes() >> 20) + " MiB)";
            return false;
        }
        uint8_t* base = (uint8_t*) (((uintptr_t) arena_ + 255) & ~(uintptr_t) 255);
        Carve carve(base);
        lay(b_, carve, g, d_);
        if (cudaMemsetAsync(arena_, 0, count.bytes(), stream_) != cudaSuccess) {
            err = "cannot clear the session's memory";
            return false;
        }
        if (cudaHostAlloc((void**) &host_, ((size_t) kStageSlots * kStWords + kMaxRows) * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "cannot pin the staging memory";
            return false;
        }
        for (cudaEvent_t& e : slot_ev_)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create the staging events";
                return false;
            }
        pick_h_ = host_ + (size_t) kStageSlots * kStWords;
        // the identity page table and residency table: every cell and every expert is where its index says
        std::vector<int32_t> ident((size_t) std::max<int64_t>(d_.cells / shapes_.page_size, g.n_expert));
        for (size_t i = 0; i < ident.size(); ++i) ident[i] = (int32_t) i;
        if (cudaMemcpyAsync(b_.pages, ident.data(), (size_t) (d_.cells / shapes_.page_size) * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(b_.res, ident.data(), (size_t) g.n_expert * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "cannot set up the session's tables";
            return false;
        }
        qk::QsaAttnPools pools = pools_of(0);
        if (!qk::qsa_dec_attn_supported(pools, shapes_)) {
            err = "the attention kernels do not take these KV pools";
            return false;
        }
        return true;
    }

    model::Result decode_window(const model::DecodeRequest& r) override {
        const int T = r.n_tokens;
        if (T < 1 || T > kMaxRows || r.tokens == nullptr) return fail("a window holds 1 to " + std::to_string(kMaxRows) + " rows");
        if (r.pos < 0 || r.pos + T > ctx_) return fail("the window passes the context");
        if (model::Result e = settle(r.pos); !e.ok()) return e;
        try {
            stage(r.tokens, T, r.pos);
            body(T, true);
        } catch (const std::exception& e) {
            return fail(e.what());
        }
        hold(r.tokens, T, r.pos);
        head_rows_ = T;
        std::string err;
        const int32_t* picks = nullptr;
        int first = 0, n = 0;
        if (r.row_tokens) n = T;
        else if (r.next_token) first = T - 1, n = 1;
        if (n > 0 && !(picks = draw(r, first, n, err))) return fail(err);
        if (r.logits &&
            cudaMemcpyAsync(r.logits, b_.logits + (size_t) (T - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            return fail("the logits copy failed");
        if (cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess) return fail(std::string("the window failed: ") + cudaGetErrorString(e));
        if (r.row_tokens) std::memcpy(r.row_tokens, picks, (size_t) T * 4);
        else if (r.next_token) *r.next_token = picks[0];
        return {};
    }

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.n_tokens <= 0) return {};
        if (r.tokens == nullptr || r.pos < 0 || r.pos + r.n_tokens > ctx_) return fail("the prompt passes the context");
        if (model::Result e = settle(r.pos); !e.ok()) return e;
        int done = 0;
        try {
            while (done < r.n_tokens) {
                if (r.stop && r.stop()) break;
                const int T = std::min(kMaxRows, r.n_tokens - done);
                stage(r.tokens + done, T, r.pos + done);
                body(T, false);
                hold(r.tokens + done, T, r.pos + done);
                commit(T);
                done += T;
                if (r.progress && done % 1024 < T) {
                    if (cudaStreamSynchronize(stream_) != cudaSuccess) break;
                    r.progress(done);
                }
            }
        } catch (const std::exception& e) {
            return fail(e.what());
        }
        if (cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess) return fail(std::string("the prompt failed: ") + cudaGetErrorString(e));
        head_rows_ = 0;
        if (r.progress) r.progress(done);
        return {};
    }

    int max_window() const override { return kMaxRows; }
    bool copy_drafts() const override { return true; }
    int64_t kv_bytes() const override { return (int64_t) d_.n_qsa * d_.cells * (int64_t) qk::kv_q8_bytes_per_cell(shapes_); }
    int64_t disk_min_tokens() const override { return 8192; }

    model::Result set_logit_bias(const float* bias) override {
        bias_on_ = bias != nullptr;
        if (bias_on_ && cudaMemcpyAsync(b_.bias, bias, (size_t) g_.n_vocab * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("the logit bias upload failed");
        return {};
    }

    model::Result resample_row(int row, const float* bias, int32_t& token) override {
        if (row < 0 || row >= head_rows_) return fail("the row is not in the last window");
        if (cudaMemcpyAsync(b_.mask, bias, (size_t) g_.n_vocab * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail("the mask upload failed");
        bk::SamplerParams sp = sampling_;
        sp.logit_bias = b_.mask;
        sp.counter += (uint64_t) row;
        bk::sample_tokens(b_.logits + (size_t) row * g_.n_vocab, 1, g_.n_vocab, history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr,
                          history_len_, sp, b_.pick + 24, stream_);
        int32_t t = 0;
        if (cudaMemcpyAsync(&t, b_.pick + 24, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
            return fail("the masked draw failed");
        token = t;
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (row0 < 0 || n < 1 || row0 + n > head_rows_) return fail("the session keeps the last window's logits only");
        float* d_out = b_.lp + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
        int32_t* d_pick = b_.pick + 8;
        cudaMemcpyAsync(d_pick, picks, (size_t) n * 4, cudaMemcpyHostToDevice, stream_);
        bk::row_logprobs(b_.logits + (size_t) row0 * g_.n_vocab, n, g_.n_vocab, d_pick, top, d_out, b_.lp, stream_);
        if (cudaMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return fail("the log probabilities failed");
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        if (row < 0 || row >= head_rows_) return fail("the row is not in the last window");
        if (cudaMemcpyAsync(out, b_.logits + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return fail("the logits copy failed");
        return {};
    }

    std::string info_words() const override {
        return "kv=int8 window=" + std::to_string(kMaxRows) + " session_mib=" + std::to_string(session_bytes(g_, ctx_) >> 20);
    }

private:
    model::Result fail(const std::string& e) const { return {model::Status::Error, "qwen4exp: " + e}; }

    qk::QsaAttnPools pools_of(int qi) const {
        const uint64_t KVW = (uint64_t) g_.n_head_kv * g_.head_dim, cells = (uint64_t) d_.cells;
        qk::QsaAttnPools p;
        p.k_q = b_.kq + qi * cells * KVW;
        p.v_q = b_.vq + qi * cells * KVW;
        p.k_scale = b_.ks + qi * cells * KVW / qk::KV_Q8_GROUP;
        p.v_scale = b_.vs + qi * cells * KVW / qk::KV_Q8_GROUP;
        p.page_table = b_.pages;
        return p;
    }
    qk::QsaIndexerBuffers indexer_of(int qi) const {
        const uint64_t ID = (uint64_t) g_.idx_dim;
        qk::QsaIndexerBuffers x;
        x.tail = b_.tail + qi * (uint64_t) (shapes_.idx_block - 1) * ID;
        x.dead = b_.dead + qi * ID;
        x.pooled = b_.pooled + qi * (uint64_t) d_.pooled_rows * ID;
        x.pooled_stride = (int64_t) ID;
        x.block_pos = b_.block_pos + qi * 4;
        return x;
    }

    /// The next staging slot, once the copy it carried last has run.
    int32_t* next_slot(int32_t*& dev, cudaEvent_t& ev) {
        const int i = slot_++ % kStageSlots;
        cudaEventSynchronize(slot_ev_[i]);
        dev = b_.stage + (size_t) i * kStWords;
        ev = slot_ev_[i];
        return host_ + (size_t) i * kStWords;
    }

    /// The window's inputs on the device: tokens, steps, rotary positions and the first row's n-gram predecessors.
    void stage(const int32_t* tokens, int T, int64_t pos) {
        cudaEvent_t ev;
        int32_t* h = next_slot(st_, ev);
        for (int t = 0; t < T; ++t) {
            h[kStTok + t] = tokens[t];
            qk::qsa_step_fill(h + kStStep + t * qk::kStepCount, pos + t, shapes_);
            for (int j = 0; j < g_.n_head; ++j) h[kStPosQ + t * g_.n_head + j] = (int32_t) (pos + t);
            for (int j = 0; j < g_.n_head_kv; ++j) h[kStPosK + t * g_.n_head_kv + j] = (int32_t) (pos + t);
            for (int j = 0; j < g_.idx_heads; ++j) h[kStPosI + t * g_.idx_heads + j] = (int32_t) (pos + t);
        }
        win_end_ = pos + T - 1;
        h[kStPrev] = prev_[0];
        h[kStPrev + 1] = prev_[1];
        if (cudaMemcpyAsync(st_, h, (size_t) kStKeep * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess || cudaEventRecord(ev, stream_) != cudaSuccess)
            throw std::runtime_error("the window's inputs did not reach the card");
    }

    /// A window just ran: its rows wait for the next call to say how many were kept.
    void hold(const int32_t* tokens, int T, int64_t pos) {
        win_pos_ = pos;
        rows_ = T;
        std::copy(tokens, tokens + T, win_tok_);
    }

    /// The call at `pos` keeps the last window's first pos - start rows; position 0 starts a new conversation.
    model::Result settle(int64_t pos) {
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
        try {
            commit((int) k);
        } catch (const std::exception& e) {
            return fail(e.what());
        }
        return {};
    }

    /// A new conversation: the recurrent state, the indexer and the n-gram history cleared (the KV cells are read only
    /// below the position, so they stay).
    model::Result reset() {
        const Geometry& g = g_;
        const qk::QsaShapes& s = shapes_;
        const uint64_t ID = (uint64_t) g.idx_dim, nq = (uint64_t) d_.n_qsa;
        const std::pair<void*, uint64_t> spans[] = {
            {b_.gdn, (uint64_t) d_.n_gdn * d_.gdn_floats * 4},
            {b_.tail, nq * (uint64_t) (s.idx_block - 1) * ID * 4},
            {b_.dead, nq * ID * 4},
            {b_.pooled, nq * (uint64_t) d_.pooled_rows * ID * 4},
            {b_.block_pos, nq * 4 * 4},
            {b_.ple_hist, d_.hist_floats * 4},
        };
        for (const auto& [p, n] : spans)
            if (cudaMemsetAsync(p, 0, n, stream_) != cudaSuccess) return fail("cannot clear the conversation's state");
        prev_[0] = prev_[1] = TOKEN_NULL;
        rows_ = 0;
        pos0_ = 0;
        return {};
    }

    /// The last window's first k rows become the state: the GDN replay, the indexer and the n-gram history as those
    /// rows left them, the n-gram predecessors past them.
    void commit(int k) {
        cudaStream_t s = stream_;
        const Geometry& g = g_;
        cudaEvent_t ev;
        int32_t* dev = nullptr;
        int32_t* h = next_slot(dev, ev);
        h[kStKeep] = k;
        for (int t = 0; t < kMaxRows; ++t) h[kStCell + t] = t < k ? (int32_t) (win_pos_ + t) : -1;
        if (cudaMemcpyAsync(dev + kStKeep, h + kStKeep, (size_t) (kStWords - kStKeep) * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaEventRecord(ev, s) != cudaSuccess)
            throw std::runtime_error("the commit's inputs did not reach the card");
        const int C = g.conv_channels(), HV = g.ssm_v_heads;
        if (k > 0) {
            bk::GdnCommitLayers c;
            c.state = b_.gdn;
            c.h = b_.h;
            c.qkv = b_.qkv;
            c.gate = b_.gate;
            c.beta = b_.beta;
            c.state_stride = d_.gdn_floats;
            c.h_stride = (size_t) kMaxRows * C;
            c.gb_stride = (size_t) kMaxRows * HV;
            c.C = C;
            c.h_k = g.ssm_k_heads;
            c.h_v = HV;
            c.n_layers = d_.n_gdn;
            c.n_keep = dev + kStKeep;
            bk::gdn_commit_layers(c, s, commit_blocks_);
        }
        if (k < rows_) {
            // the window appended every row: back to the tail it started from, then the kept rows again
            qk::QsaCommitLayers q;
            for (int l = 0; l < g.n_layers; ++l) {
                if (!g.is_qsa(l)) continue;
                const int qi = of_[(size_t) l];
                const qk::QsaIndexerBuffers x = indexer_of(qi);
                qk::QsaCommitLayer& c = q.layer[qi];
                c.raw = b_.idx_raw + (size_t) qi * kMaxRows * g.idx_dim;
                c.tail_snap = b_.tail_snap + (size_t) qi * (shapes_.idx_block - 1) * g.idx_dim;
                c.gamma = m_.layer(l).idx_k_norm;
                c.tail = x.tail;
                c.dead = x.dead;
                c.pooled = x.pooled;
                c.block_pos = x.block_pos;
                c.max_cells = (int) d_.cells;
                c.pooled_stride = g.idx_dim;
            }
            q.pos = dev + kStCell;
            q.epsilon = g.eps;
            q.n_layers = d_.n_qsa;
            q.n_tok = rows_;
            qk::native_qsa_indexer_commit_layers(q, shapes_, rope_, s);
            const float* from = k == 0 ? b_.hist_pre : b_.hist_snap + (size_t) (k - 1) * d_.hist_floats;
            cudaMemcpyAsync(b_.ple_hist, from, d_.hist_floats * 4, cudaMemcpyDeviceToDevice, s);
        }
        for (int t = 0; t < k; ++t) {
            prev_[0] = prev_[1];
            prev_[1] = win_tok_[t];
        }
        pos0_ = win_pos_ + k;
        rows_ = 0;
    }

    // ---- the forward of a window ------------------------------------------------------------------------------------

    void read(const HcWeights& w, int T, bool apply, const float* inj_prev, float* inj_out, float* mixed, void* xq) {
        HcReadArgs a;
        a.T = T;
        a.R = b_.R;
        a.R_out = b_.R;
        a.apply = apply;
        a.bo_prev = b_.bo;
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
        a.scratch = b_.hc_scr;
        hc_read(a, stream_);
    }

    // the n-gram embedding of layer ple_layer: it folds the pending write of the layer before
    void ple(int T) {
        cudaStream_t s = stream_;
        const int N = g_.n_embd;
        cudaMemcpyAsync(b_.hist_pre, b_.ple_hist, d_.hist_floats * 4, cudaMemcpyDeviceToDevice, s);
        ple_dev_gather(m_.ple_dev(), st_ + kStTok, st_ + kStPrev, T, b_.ple_rows, s);
        bk::bf16_gemv_fp32_mmvf_multi(b_.ple_rows, N, m_.ple().value_bf16, b_.ple_val, N, N, N, T, s);
        ple_key_rows(b_.ple_rows, T, m_.ple(), b_.ple_key, s);
        PleWindowArgs a;
        a.R = b_.R;
        a.block_out = b_.bo;
        a.inject = b_.inj2;
        a.key = b_.ple_key;
        a.value = b_.ple_val;
        a.history = b_.ple_hist;
        a.hist_snap = b_.hist_snap;
        a.scratch = b_.ple_scr;
        a.T = T;
        native_ple_window(a, m_.ple(), s);
    }

    void gdn(int l, int T) {
        cudaStream_t s = stream_;
        const Geometry& g = g_;
        const LayerWeights& w = m_.layer(l);
        const int gi = of_[(size_t) l], N = g.n_embd, C = g.conv_channels(), V = g.value_dim(), HV = g.ssm_v_heads;
        float* qkv = b_.qkv + (size_t) gi * kMaxRows * C;
        const bk::I8RowMat mats[2] = {{w.qkv.codes, qkv, C}, {w.z.codes, b_.z, V}};
        bk::native_i8row_mmvq_multi(mats, 2, b_.xq, N, T, s);
        bk::DecRecArgs a;
        a.state = b_.gdn + (size_t) gi * d_.gdn_floats;
        a.qkv = qkv;
        a.conv_w = w.conv1d;
        a.x = b_.mixed;
        a.w_alpha = w.alpha;
        a.w_beta = w.beta;
        a.dt = w.dt_bias;
        a.ssm_a = w.ssm_a;
        a.z = b_.z;
        a.gamma = w.ssm_norm;
        a.h = b_.h + (size_t) gi * kMaxRows * C;
        a.gate = b_.gate + (size_t) gi * kMaxRows * HV;
        a.beta = b_.beta + (size_t) gi * kMaxRows * HV;
        a.o = b_.o;
        a.yq = b_.xq;
        a.C = C;
        a.n_embd = N;
        a.h_k = g.ssm_k_heads;
        a.h_v = HV;
        a.eps = g.eps;
        bk::dec_gdn_rec_split(a, T, s);
        bk::dec_gdn_rec_norm(a, T, s);
        bk::native_i8row_mmvq(w.ssm_out.codes, b_.xq, b_.bo, V, N, T, s);
    }

    void attention(int l, int T) {
        cudaStream_t s = stream_;
        const Geometry& g = g_;
        const LayerWeights& w = m_.layer(l);
        const int qi = of_[(size_t) l], N = g.n_embd, ID = g.idx_dim, IQ = g.idx_heads * ID;
        const int Q = g.n_head * g.head_dim * 2, KVW = g.n_head_kv * g.head_dim;
        const int32_t* steps = st_ + kStStep;
        const bk::I8RowMat mats[3] = {{w.q.codes, b_.qfull, Q}, {w.k.codes, b_.kcur, KVW}, {w.v.codes, b_.vcur, KVW}};
        bk::native_i8row_mmvq_multi(mats, 3, b_.xq, N, T, s);
        float* raw = b_.idx_raw + (size_t) qi * kMaxRows * ID;
        bk::bf16_gemv_fp32_mmvf_pair(b_.mixed, N, w.idx_q, b_.qidx, IQ, IQ, w.idx_k, raw, ID, ID, N, T, s);
        qk::QsaDecQPost qp;
        qp.q_full = b_.qfull;
        qp.qcur = b_.qcur;
        qp.pos_q = st_ + kStPosQ;
        qp.q_norm = w.q_norm;
        qp.q_idx = b_.qidx;
        qp.pos_i = st_ + kStPosI;
        qp.idx_q_norm = w.idx_q_norm;
        qp.eps = g.eps;
        qk::qsa_dec_q_post(qp, T, shapes_, rope_, s);
        const qk::QsaAttnPools pools = pools_of(qi);
        const qk::QsaIndexerBuffers x = indexer_of(qi);
        qk::QsaDecKvPost kp;
        kp.kcur = b_.kcur;
        kp.vcur = b_.vcur;
        kp.pos_k = st_ + kStPosK;
        kp.k_norm = w.k_norm;
        kp.steps = steps;
        const uint64_t KVc = (uint64_t) d_.cells * KVW;
        kp.k_q = b_.kq + qi * KVc;
        kp.v_q = b_.vq + qi * KVc;
        kp.k_scale = b_.ks + qi * KVc / qk::KV_Q8_GROUP;
        kp.v_scale = b_.vs + qi * KVc / qk::KV_Q8_GROUP;
        kp.page_table = b_.pages;
        kp.idx_raw = raw;
        kp.idx_k_norm = w.idx_k_norm;
        kp.tail = x.tail;
        kp.dead = x.dead;
        kp.pooled = x.pooled;
        kp.block_pos = x.block_pos;
        kp.tail_snap = b_.tail_snap + (size_t) qi * (shapes_.idx_block - 1) * ID;
        kp.max_cells = (int) d_.cells;
        kp.pooled_stride = ID;
        kp.eps = g.eps;
        qk::qsa_dec_kv_post(kp, T, shapes_, rope_, s);
        // only the blocks the window's last row reaches: its n_bid and the spare
        const int64_t active = (win_end_ + 1) / shapes_.idx_block + 1;
        qk::qsa_block_scores(x.pooled, ID, x.dead, b_.qidx, steps, T, d_.max_blocks, shapes_, b_.scores, s, active, true);
        qk::qsa_block_topk(b_.scores, steps, T, d_.max_blocks, d_.cap, shapes_, b_.sel, s, active);
        qk::qsa_dec_attn(b_.qcur, pools, b_.sel, steps, d_.cap, shapes_, b_.attn_scr, b_.attn, T, s, b_.qfull, b_.attn32, b_.xq);
        bk::native_i8row_mmvq(w.o.codes, b_.xq, b_.bo, g.n_head * g.head_dim, N, T, s);
    }

    void ffn(int l, int T) {
        cudaStream_t s = stream_;
        const Geometry& g = g_;
        const LayerWeights& w = m_.layer(l);
        const int N = g.n_embd;
        bk::bf16_gemv_fp32_mmvf_pair(b_.mixed, N, w.router, b_.rlog, g.n_expert, g.n_expert, w.sh_gate_inp, b_.sh_g, 1, 1, N, T, s);
        qk::ResidentPlanArgs pa;
        pa.res = b_.res;
        pa.n_expert = g.n_expert;
        pa.cache_base = w.experts;
        pa.blob = (long long) w.blob_bytes;
        pa.plan = b_.plan;
        pa.capx = kPlanEntries;
        qk::native_router_plan(b_.rlog, b_.ids, b_.w, T, g.n_expert, g.n_used, g.norm_topk, pa, s);
        qk::NativeSharedWeights nw;
        nw.gate_type = nw.up_type = nw.down_type = bk::kNativeI8Row;
        nw.gate_data = w.sh_gate.codes;
        nw.up_data = w.sh_up.codes;
        nw.down_data = w.sh_down.codes;
        nw.q8_1 = b_.sh_xq;
        qk::shared_expert_multi(T, b_.mixed, nw, nullptr, b_.sh_gate, b_.sh_up, b_.sh_g, b_.shared, N, g.n_ff, s);
        const PlanLayout pl{kPlanEntries};
        bk::native_expert_grouped(L_, (const unsigned long long*) (b_.plan + pl.ptr()), b_.plan + pl.start(), b_.plan,
                                  b_.plan + pl.dst(), b_.plan + pl.tok(), kPlanEntries, kPlanEntries, b_.xq, b_.ex_scr, b_.parts, s);
        qk::native_moe_combine_multi(b_.parts, b_.w, b_.shared, b_.bo, N, g.n_used, T, s);
    }

    /// The window's T rows through every layer; with `head`, the logits of each row.
    void body(int T, bool head) {
        cudaStream_t s = stream_;
        const Geometry& g = g_;
        const int N = g.n_embd;
        bk::iq_embed_rows(kTypeQ8_0, m_.embedding(), (size_t) N / 32 * 34, st_ + kStTok, T, N, b_.emb, s);
        broadcast_streams(b_.emb, b_.R, N, g.hc, T, s);
        // each half's write waits in (bo, its inject) until the next read folds it in
        bool pending = false;
        for (int l = 0; l < g.n_layers; ++l) {
            const LayerWeights& w = m_.layer(l);
            if (l == g.ple_layer) {
                ple(T);
                pending = false;
            }
            read(w.hc[0], T, pending, b_.inj2, b_.inj, b_.mixed, b_.xq);
            if (g.is_qsa(l)) attention(l, T);
            else gdn(l, T);
            read(w.hc[1], T, true, b_.inj, b_.inj2, b_.mixed, b_.xq);
            ffn(l, T);
            pending = true;
        }
        if (!head) return;
        HcWeights hh = m_.head_hc();
        hh.inject = nullptr;
        read(hh, T, true, b_.inj2, nullptr, b_.head_mixed, nullptr);
        qk::w8a8_quantize(b_.head_mixed, b_.xq, N, T, s);
        qk::w8a8_head(m_.head().codes, N, g.n_vocab, b_.xq, T, b_.logits, s);
        if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("a launch failed: ") + cudaGetErrorString(e));
    }

    // The draws of rows first .. first+n of the last window, queued; the host array they land in once the stream has run.
    const int32_t* draw(const model::DecodeRequest& r, int first, int n, std::string& err) {
        bk::SamplerParams sp;
        if (r.sampling) sp = *r.sampling;
        else {
            sp.greedy = true;
            sp.temperature = 0.f;
        }
        sp.counter += (uint64_t) first;
        sp.logit_bias = bias_on_ ? b_.bias : nullptr;
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (history_len_ > 0) {
            const size_t want = (size_t) kMaxRows * history_len_;
            if (d_hist_len_ < want) {
                if (hist_) cudaFree(hist_);
                hist_ = nullptr;
                d_hist_len_ = 0;
                if (cudaMalloc(&hist_, want * 4) != cudaSuccess) {
                    cudaGetLastError();
                    err = "out of device memory for the sampling history";
                    return nullptr;
                }
                d_hist_len_ = want;
            }
            d_hist_ = (int32_t*) hist_;
            cudaMemcpyAsync(d_hist_, r.history, (size_t) r.n_tokens * history_len_ * 4, cudaMemcpyHostToDevice, stream_);
        }
        sampling_ = sp;
        bk::sample_tokens(b_.logits + (size_t) first * g_.n_vocab, n, g_.n_vocab,
                          history_len_ > 0 ? d_hist_ + (size_t) first * history_len_ : nullptr, history_len_, sp, b_.pick, stream_);
        if (cudaMemcpyAsync(pick_h_, b_.pick, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
            err = "the pick failed";
            return nullptr;
        }
        return pick_h_;
    }

    QwenModel& m_;
    const Geometry& g_;
    const int64_t ctx_;
    const Dims d_;
    const qk::QsaShapes shapes_ = qk::qsa_shapes();
    bk::RopeScaling rope_;
    bk::NativeExpertLayout L_;
    std::vector<int> of_;                  // layer -> its index among the GDN or the sparse-attention layers
    cudaStream_t stream_ = nullptr;
    void* arena_ = nullptr;
    Bufs b_;
    int32_t* host_ = nullptr;              // pinned: the staging slots, then the picks
    int32_t* pick_h_ = nullptr;
    cudaEvent_t slot_ev_[kStageSlots] = {};
    uint64_t slot_ = 0;
    int32_t* st_ = nullptr;                // the current window's staging slot on the device
    // the conversation
    int64_t pos0_ = 0;                     // positions kept
    int64_t win_pos_ = 0;                  // the last window's first position, and its rows (0: none waiting)
    int rows_ = 0;
    int32_t win_tok_[kMaxRows] = {};
    int32_t prev_[2] = {TOKEN_NULL, TOKEN_NULL};   // the two tokens before pos0_, oldest first
    int64_t win_end_ = 0;                  // the running window's last position
    int commit_blocks_ = 32;               // the GDN commit's persistent blocks
    int head_rows_ = 0;                    // rows of logits the last window left
    // draws
    bk::SamplerParams sampling_;
    bool bias_on_ = false;
    void* hist_ = nullptr;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
};

}  // namespace

uint64_t session_bytes(const Geometry& g, int64_t context) {
    Bufs b;
    Carve c(nullptr);
    lay(b, c, g, dims_of(g, context));
    return c.bytes();
}

std::unique_ptr<model::ModelSession> make_session(QwenModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model, model.context());
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace granite::models::qwen4exp
