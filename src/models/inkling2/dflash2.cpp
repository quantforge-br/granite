// src/models/inkling2/dflash2.cpp - Inkling 2's DFlash 2 drafter (see dflash2.hpp). The block's products run on the window
// gemm over NVFP4 planes, a decode window's context on Q8_0 MMVQ and a prompt chunk's on MMQ; attn_qk_prepare rotates the
// heads and writes the rings, gqa_window_attn reads them, dyn_conv2 is the shared convolution; the features' rows, the
// block's inputs, the head's shortlist and the selector's walk are in kernels/dflash2.cu, the head's 2-bit copy is DSpark's.
#include "models/inkling2/dflash2.hpp"

#include "granite/kernels/dense_ops.hpp"
#include "granite/kernels/gqa_attn.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/kernels/nvfp4_planes.hpp"
#include "granite/log.hpp"
#include "granite/models/inkling2/kernels.hpp"
#include "granite/prefill/moe_mmq.hpp"
#include "models/inkling2/prompt.hpp"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <stdexcept>

namespace granite::models::inkling2 {
namespace {

namespace bk = granite::kernels;
namespace wg = granite::kernels::wgemm;

constexpr int64_t kE = kWidth;
constexpr int kSlice = 8;                // rows of one commit step (MMVQ's widest)
constexpr int kJoinSlice = 1024;         // rows of a prompt chunk whose features go through fc at once: their q8_1 rows are as
                                         // long as four rows of the width
constexpr int kRingExtra = 64;           // a ring's cells past its window: a block and a window's rows
constexpr int kMaxLayers = 8;
constexpr int kDumpBlocks = 24;          // blocks --diag-dump writes

uint64_t q8_bytes(uint64_t rows, uint64_t n_in) { return rows * (n_in / 32) * 34; }

/// The products' sizes.
struct Dims {
    int64_t Q = 0, KV = 0, ff = 0, G = 0, conv = 0;   // G: the convolutions' groups; conv: their projections' rows, padded
};

Dims dims_of(const Dflash2Geometry& d) {
    Dims m;
    m.Q = (int64_t) d.n_head * d.head_dim;
    m.KV = (int64_t) d.n_head_kv * d.head_dim;
    m.ff = d.n_ff;
    m.G = kE / std::max(d.conv_group, 1);
    m.conv = (4 * m.G + 127) / 128 * 128;   // the window gemm's rows come in 128s: the rows past 4 G are zeros
    return m;
}

int64_t ring_cells(const Dflash2Geometry& d) { return (int64_t) d.window + kRingExtra; }

bk::RopeSpec rope_of(const Dflash2Geometry& d) {
    bk::RopeSpec r;
    r.rot = d.head_dim;
    r.theta = d.rope_base;
    r.scaling.freq_base = d.rope_base;
    return r;
}

// The window gemm's split-K scratch over the block's products: the convolutions' projections, q + k + v, o, gate + up, down
// and the selector's.
void ws_need(const Dims& m, size_t& partial, size_t& tickets) {
    partial = tickets = 0;
    const auto need = [&](int64_t K, std::initializer_list<int64_t> rows, wg::Epilogue epi) {
        wg::Call c;
        c.K = K;
        c.epi = epi;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    };
    need(kE, {m.conv}, wg::Epilogue::Store);
    need(kE, {m.Q, m.KV, m.KV}, wg::Epilogue::Store);
    need(m.Q, {kE}, wg::Epilogue::Store);
    need(kE, {m.ff, m.ff}, wg::Epilogue::SwiGLU);
    need(m.ff, {kE}, wg::Epilogue::Store);
    need(kE, {kDfRank}, wg::Epilogue::Store);
}

// Lays buffers out one after another, each at a multiple of 256 bytes; without a base it only counts.
struct Lay {
    uint8_t* base = nullptr;
    uint64_t at = 0;
    template <class T>
    void operator()(T*& p, uint64_t bytes) {
        p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += (std::max<uint64_t>(bytes, 16) + 255) / 256 * 256;
    }
};

void lay(Dflash2Bufs& b, Lay& c, const Dflash2Geometry& d, int64_t n_vocab) {
    const Dims m = dims_of(d);
    const uint64_t B = kDfBlock, S = kSlice, E = (uint64_t) kE, Q = (uint64_t) m.Q, KV = (uint64_t) m.KV;
    c(b.join, S * kDfContext * 4);
    c(b.ctx, S * E * 4);
    c(b.ctxn, S * E * 4);
    c(b.kv, S * 2 * KV * 4);
    c(b.xq_join, bk::native_q8_1_bytes(kDfContext, kSlice));
    c(b.xq_ctx, bk::native_q8_1_bytes((int) kE, kSlice));
    c(b.pos3, S * 3 * 4);
    c(b.bounds, 4 * 4);
    c(b.rings, (uint64_t) d.n_layers * 2 * (uint64_t) ring_cells(d) * KV * 2);
    c(b.meta, 2 * 4);
    c(b.pos3b, B * 3 * 4);
    c(b.x, B * E * 4);
    c(b.xn, B * E * 4);
    c(b.u, B * E * 4);
    c(b.tmp, B * E * 4);
    c(b.dyn, B * (uint64_t) m.conv * 4);
    c(b.q, B * Q * 4);
    c(b.qr, B * Q * 4);
    c(b.kb, B * KV * 4);
    c(b.vb, B * KV * 4);
    c(b.attn, B * Q * 4);
    c(b.att_scr, bk::gqa_decode_scratch_floats(ring_cells(d), kDfBlock, d.n_head, d.head_dim) * 4);
    c(b.act_a, wg::act_bytes(std::max(kE, m.Q)));
    c(b.act_h, wg::act_bytes(m.ff));
    size_t pf = 0, tk = 0;
    ws_need(m, pf, tk);
    c(b.ws_partial, pf * 4);
    c(b.ws_tickets, tk * 4);
    c(b.hq, bk::native_q8_1_bytes((int) kE, kDfDrafts));
    c(b.approx, (uint64_t) kDfDrafts * (uint64_t) dspark_screen_rows(n_vocab) * 4);
    c(b.cand, kDfDrafts * kDfTop * 4);
    c(b.raw, kDfDrafts * kDfTop * 4);
    c(b.selh, kDfDrafts * kDfRank * 4);
    c(b.conf, kDfDrafts * 4);
    c(b.ids, kDfDrafts * 4);
}

wg::Matrix mat(const void* w, int64_t rows, const float* scale, float* y, int64_t ld_y) {
    return wg::Matrix{(const uint8_t*) w, rows, scale, y, ld_y};
}

}  // namespace

// ---- weights --------------------------------------------------------------------------------------------------------------

Dflash2Weights::~Dflash2Weights() {
    for (void* p : allocs_) cudaFree(p);
}

void* Dflash2Weights::dev(uint64_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<uint64_t>(bytes, 16)) != cudaSuccess) {
        cudaGetLastError();
        ok = false;
        return nullptr;
    }
    allocs_.push_back(p);
    bytes_ += bytes;
    return p;
}

model::Result dflash2_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<Dflash2Weights>& out) {
    out.reset();
    const Dflash2Geometry& d = pack.dflash2;
    const Geometry& g = pack.geo;
    auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "inkling2: the drafter: " + e}; };
    if (!d.present) return {};
    // the layout the kernels take
    const Dims m = dims_of(d);
    if (g.n_embd != kE || d.block != kDfBlock || d.n_layers < 1 || d.n_layers > kMaxLayers || d.head_dim != kHeadDim ||
        d.n_head_kv < 1 || d.n_head % d.n_head_kv || d.n_head / d.n_head_kv > 4 || m.Q % 128 || m.KV % 128 || m.ff < 128 ||
        m.ff % 128 || d.conv_taps != 2 || d.conv_group < 1 || kE % d.conv_group || d.rank != kDfRank || d.top_k != kDfTop ||
        m.KV > kProjKV || d.window < 1 || d.window > kPromptChunk - kRingExtra || d.mask_id < 0 || d.mask_id >= g.n_vocab || !(d.softcap > 0) ||
        !(d.rope_base > 0) || !(d.rms_eps > 0) || (int) d.targets.size() != kDfTargets)
        return fail("a DFlash 2 layout this engine does not run (a block of 8, heads of 128, products in rows of 128, two-tap "
                    "convolutions, a rank-256 selector over 16 candidates, a window up to " + std::to_string(kPromptChunk - kRingExtra) +
                    ", 4 target features)");
    for (int k = 0; k + 1 < kDfTargets; ++k)
        if (d.targets[(size_t) k] < 0 || d.targets[(size_t) k] >= (int) g.visits.size() ||
            (k > 0 && d.targets[(size_t) k] <= d.targets[(size_t) k - 1]))
            return fail("its target visits are not in order within the target's visits");
    if (d.targets.back() != (int) g.visits.size()) return fail("its last target is not the target's final normed state");

    auto w = std::make_unique<Dflash2Weights>();
    w->geo = d;
    w->n_vocab = g.n_vocab;
    bool ok = true;
    std::string err;
    // tensor `name` of the drafter to `at` (null: its own allocation), read as it is or converted as it loads
    auto load = [&](const std::string& name, Form form, uint64_t values, void* at = nullptr) -> void* {
        if (!ok) return nullptr;
        core::LoadItem it;
        if (!pack.source("dflash2." + name, form, values, file, it, err)) {
            ok = false;
            return nullptr;
        }
        if (!at) at = w->dev(form == Form::F32 ? values * 4 : form == Form::Bf16 ? values * 2 : q8_bytes(values / 32, 32), ok);
        if (!ok) {
            err = "out of device memory for " + name;
            return nullptr;
        }
        it.dev = at;
        it.device = device;
        reads.add(it);
        return at;
    };
    const uint64_t E = (uint64_t) kE, Q = (uint64_t) m.Q, KV = (uint64_t) m.KV, ff = (uint64_t) m.ff, G4 = 4 * (uint64_t) m.G;
    auto q8 = [&](const std::string& name, uint64_t rows, uint64_t k) { return load(name, Form::Q8_0, rows * k); };
    auto f32 = [&](const std::string& name, uint64_t n) { return (float*) load(name, Form::F32, n); };
    // a convolution's projection, zero rows after its own
    auto conv = [&](const std::string& name) -> void* {
        void* p = w->dev(q8_bytes((uint64_t) m.conv, E), ok);
        if (!ok || cudaMemset(p, 0, q8_bytes((uint64_t) m.conv, E)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        return load(name, Form::Q8_0, G4 * E, p);
    };
    w->layer.assign((size_t) d.n_layers, Dflash2Layer{});
    for (int l = 0; l < d.n_layers; ++l) {
        Dflash2Layer& L = w->layer[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        L.mat[0] = q8(b + "attn_q.weight", Q, E);
        L.mat[1] = q8(b + "attn_k.weight", KV, E);
        L.mat[2] = q8(b + "attn_v.weight", KV, E);
        L.mat[3] = q8(b + "attn_output.weight", E, Q);
        L.mat[4] = q8(b + "ffn_gate.weight", ff, E);
        L.mat[5] = q8(b + "ffn_up.weight", ff, E);
        L.mat[6] = q8(b + "ffn_down.weight", E, ff);
        L.mat[7] = conv(b + "attn_conv.weight");
        L.mat[8] = conv(b + "ffn_conv.weight");
        L.kv_ctx = w->dev(q8_bytes(2 * KV, E), ok);   // the same k and v, kept Q8_0 for the context
        load(b + "attn_k.weight", Form::Q8_0, KV * E, L.kv_ctx);
        load(b + "attn_v.weight", Form::Q8_0, KV * E, ok ? static_cast<uint8_t*>(L.kv_ctx) + q8_bytes(KV, E) : nullptr);
        L.attn_norm = f32(b + "attn_norm.weight", E);
        L.post_norm = f32(b + "ffn_norm.weight", E);
        L.q_norm = f32(b + "attn_q_norm.weight", (uint64_t) d.head_dim);
        L.k_norm = f32(b + "attn_k_norm.weight", (uint64_t) d.head_dim);
        L.base_a = f32(b + "attn_conv.base", 4 * E);
        L.base_f = f32(b + "ffn_conv.base", 4 * E);
        L.fp4_scale = (float*) w->dev(kDfMats * 4, ok);
    }
    w->fc = q8("fc.weight", E, kDfContext);
    w->hidden_norm = f32("hidden_norm.weight", E);
    w->norm = f32("norm.weight", E);
    w->sel = q8("selector.weight", kDfRank, E);
    w->sel_scale = (float*) w->dev(4, ok);
    w->pred = (uint16_t*) load("selector_pred.weight", Form::Bf16, (uint64_t) g.n_vocab * kDfRank);
    w->succ = (uint16_t*) load("selector_succ.weight", Form::Bf16, (uint64_t) g.n_vocab * kDfRank);
    w->mask = (float*) w->dev(E * 4, ok);
    w->head_sc = w->dev(dspark_screen_bytes((int) kE, g.n_vocab), ok);
    if (!ok) return fail(err.empty() ? "out of device memory" : err);
    granite::log::info("granite inkling2",
                       "drafter: DFlash 2, %d layers reading target visits %d, %d, %d, %.2f GiB on CUDA%d (NVFP4 block products, Q8_0 "
                       "context projections, the head's screen, BF16 selector codebooks)",
                       d.n_layers, d.targets[0], d.targets[1], d.targets[2], (double) w->bytes() / (double) (1ull << 30), device);
    out = std::move(w);
    return {};
}

model::Result Dflash2Weights::finish(const void* head_q8, const void* emb, bool emb_q8, const float* en, void* stream) {
    head = head_q8;
    embedding = emb;
    embed_q8 = emb_q8;
    embed_norm = en;
    if (finished_) return {};
    const cudaStream_t s = (cudaStream_t) stream;
    const Dims m = dims_of(geo);
    // the block's products rounded from their Q8_0 to NVFP4 planes in place (the planes are shorter), through a copy of
    // each: the drafts' precision only, every draft is verified exactly
    void* tmp = nullptr;
    int32_t* tok = nullptr;
    const uint64_t most = (uint64_t) std::max({m.ff, m.Q, m.KV, m.conv, (decltype(m.ff)) kDfRank});   // each is most x kE or kE x most
    if (cudaMalloc(&tmp, q8_bytes(most, (uint64_t) kE)) != cudaSuccess ||
        cudaMalloc(&tok, 8 * 4) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(tmp);
        return {model::Status::Error, "inkling2: the drafter: out of device memory rounding its products"};
    }
    const auto round = [&](void* w, int64_t rows, int64_t K, float* scale) {
        cudaMemcpyAsync(tmp, w, q8_bytes((uint64_t) rows, (uint64_t) K), cudaMemcpyDeviceToDevice, s);
        bk::nvfp4p::from_q8(tmp, rows, K, w, scale, s);
    };
    model::Result r;
    try {
        for (Dflash2Layer& L : layer) {
            const struct { int64_t rows, K; } shape[kDfMats] = {{m.Q, kE},  {m.KV, kE}, {m.KV, kE},   {kE, m.Q},   {m.ff, kE},
                                                                {m.ff, kE}, {kE, m.ff}, {m.conv, kE}, {m.conv, kE}};
            for (int i = 0; i < kDfMats; ++i) round(L.mat[i], shape[i].rows, shape[i].K, L.fp4_scale + i);
        }
        round(sel, kDfRank, kE, sel_scale);
        dspark_screen_pack(head, (int) kE, n_vocab, head_sc, s);
        const int32_t mt[2] = {geo.mask_id, 0};   // the mask token's row, as the anchor's is made
        cudaMemcpyAsync(tok, mt, sizeof(mt), cudaMemcpyHostToDevice, s);
        dflash2_block_inputs(embedding, embed_q8, tok, embed_norm, geo.rms_eps, nullptr, 1, mask, tok + 4, s);
        if (const cudaError_t e = cudaStreamSynchronize(s); e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    } catch (const std::exception& e) {
        r = {model::Status::Error, std::string("inkling2: the drafter: rounding its products failed: ") + e.what()};
    }
    cudaFree(tmp);
    cudaFree(tok);
    finished_ = r.ok();
    return r;
}

DsHead Dflash2Weights::head_args() const {
    DsHead h;
    h.head = head;
    h.head_sc = head_sc;
    h.n_vocab = n_vocab;
    h.cap = geo.softcap;
    return h;
}

uint64_t dflash2_session_bytes(const Pack& pack) {
    if (!pack.dflash2.present) return 0;
    Dflash2Bufs b;
    Lay c;
    lay(b, c, pack.dflash2, pack.geo.n_vocab);
    return c.at;
}

// ---- the session's hook ---------------------------------------------------------------------------------------------------

Dflash2Hook::~Dflash2Hook() {
    for (cudaGraphExec_t g : g_stage_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaGraphExec_t g : g_drafts_)
        if (g) cudaGraphExecDestroy(g);
    if (dump_) std::fclose(dump_);
    if (arena_) cudaFree(arena_);
    if (meta_h_) cudaFreeHost(meta_h_);
}

bool Dflash2Hook::init(const Dflash2Weights* w, const Geometry& g, int tap_rows, float* tap, const std::string& dump, std::string& err) {
    const Dflash2Geometry& d = w->geo;
    Lay count;
    lay(b_, count, d, w->n_vocab);
    if (cudaMalloc(&arena_, count.at) != cudaSuccess) {
        cudaGetLastError();
        arena_ = nullptr;
        err = "out of device memory for the drafter (" + std::to_string(count.at >> 20) + " MiB)";
        return false;
    }
    Lay place;
    place.base = static_cast<uint8_t*>(arena_);
    lay(b_, place, d, w->n_vocab);
    size_t pf = 0, tk = 0;
    ws_need(dims_of(d), pf, tk);
    ws_.partial = b_.ws_partial;
    ws_.tickets = b_.ws_tickets;
    ws_.partial_floats = pf;
    ws_.tickets_n = tk;
    cap_ = ring_cells(d);
    // pinned: the block's words, then the drafts and their chances
    if (cudaMallocHost((void**) &meta_h_, (2 + 2 * kDfDrafts) * 4) != cudaSuccess) {
        cudaGetLastError();
        meta_h_ = nullptr;
        err = "cannot pin the drafter's staging";
        return false;
    }
    ids_h_ = meta_h_ + 2;
    conf_h_ = (float*) (ids_h_ + kDfDrafts);
    const int32_t rb[2] = {0, (int32_t) cap_};   // a full ring's rows (commit_prompt)
    if (cudaMemset(arena_, 0, count.at) != cudaSuccess ||   // the rings and the gemm's tickets start at zero
        cudaMemcpy(b_.bounds + 2, rb, sizeof(rb), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot set up the drafter's session";
        return false;
    }
    tap_rows_ = std::max(tap_rows, kSlice);
    tap_ = tap;
    slot_.assign(g.visits.size(), -1);
    for (int k = 0; k + 1 < kDfTargets; ++k) slot_[(size_t) d.targets[(size_t) k]] = k;
    g_stage_.assign((size_t) d.n_layers, nullptr);
    if (!dump.empty()) {
        const std::string path = dump + "/dflash2.bin";
        dump_ = std::fopen(path.c_str(), "wb");
        if (!dump_) granite::log::warn("granite inkling2", "--diag-dump: cannot write %s", path.c_str());
    }
    w_ = w;
    return true;
}

int Dflash2Hook::slot_of_visit(int visit) const {
    return w_ && visit >= 0 && visit < (int) slot_.size() ? slot_[(size_t) visit] : -1;
}

uint16_t* Dflash2Hook::ring(int l, int kv) const {
    const Dflash2Geometry& d = w_->geo;
    return b_.rings + (2 * (size_t) l + (size_t) kv) * (size_t) cap_ * (size_t) d.n_head_kv * (size_t) d.head_dim;
}

void Dflash2Hook::commit(const int32_t* pos_d, int rows, void* stream, int row0) {
    if (!w_ || rows <= 0) return;
    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const int KV = (int) dims_of(d).KV;
    const bk::RopeSpec rope = rope_of(d);
    for (int r0 = 0; r0 < rows; r0 += kSlice) {
        const int n = std::min(kSlice, rows - r0);
        dflash2_context_rows(tap_ + (size_t) (row0 + r0) * kE, (int64_t) tap_rows_ * kE, n, pos_d + r0, b_.join, b_.pos3, nullptr, stream);
        bk::native_quantize_q8_1(b_.join, b_.xq_join, kDfContext, n, stream);
        bk::native_q8_0_mmvq(w.fc, b_.xq_join, b_.ctx, kDfContext, (int) kE, n, stream);
        bk::rms_norm_rows(b_.ctx, w.hidden_norm, b_.ctxn, n, kE, d.rms_eps, stream);
        bk::native_quantize_q8_1(b_.ctxn, b_.xq_ctx, (int) kE, n, stream);
        for (int l = 0; l < d.n_layers; ++l) {
            const Dflash2Layer& L = w.layer[(size_t) l];
            bk::native_q8_0_mmvq(L.kv_ctx, b_.xq_ctx, b_.kv, (int) kE, 2 * KV, n, stream);
            bk::attn_qk_prepare(nullptr, b_.kv, b_.kv + KV, nullptr, L.k_norm, d.rms_eps, rope, b_.pos3, n, 0, d.n_head_kv, nullptr,
                                ring(l, 0), ring(l, 1), 0, stream, d.head_dim, false, cap_, pos_d + r0, {}, {}, 2 * KV);
        }
    }
}

void Dflash2Hook::commit_prompt(const int32_t* pos_d, int rows, granite::prefill::mmq::Context& mmq, const DsparkHook::PromptScratch& s,
                                void* stream) {
    if (!w_ || rows <= 0) return;
    // only a ring's last cells stay: older rows of the chunk would be overwritten
    const int keep = (int) std::min<int64_t>(rows, cap_), first = rows - keep;
    pos_d += first;
    if (keep <= kSlice) {
        commit(pos_d, keep, stream, first);
        return;
    }
    namespace pm = granite::prefill::mmq;
    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const int KV = (int) dims_of(d).KV;
    const bk::RopeSpec rope = rope_of(d);
    // a matrix of [w_rows][w_cols] Q8_0 over `n` rows of s.xq
    const auto product = [&](const void* weights, int64_t w_rows, int64_t w_cols, int n, const int32_t* bounds, float* dst) {
        pm::Product p;
        p.type = 8;
        p.w_rows = w_rows;
        p.w_cols = w_cols;
        p.expert_bytes = pm::matrix_bytes(8, w_rows, w_cols);
        p.n = 1;
        p.xq = s.xq;
        p.bounds = bounds;
        p.ids = s.ident;
        p.total_rows = n;
        p.max_rows = n;
        p.ld_dst = w_rows;
        p.w = static_cast<const uint8_t*>(weights);
        p.dst = dst;
        mmq.run(p, stream);
    };
    // the scratch's rows (3 kPromptChunk of the width): a slice's features side by side, the context, the context normed
    static_assert(kDfTargets * kJoinSlice <= kPromptChunk, "a slice's features fit a third of the scratch");
    float *const ctx = s.mix + (size_t) kPromptChunk * kE, *const ctxn = ctx + (size_t) kPromptChunk * kE;
    for (int r0 = 0; r0 < keep; r0 += kJoinSlice) {
        const int n = std::min(kJoinSlice, keep - r0);
        dflash2_context_rows(tap_ + (size_t) (first + r0) * kE, (int64_t) tap_rows_ * kE, n, pos_d + r0, s.mix, s.pos3 + (size_t) r0 * 3,
                             b_.bounds, stream);
        pm::quantize(s.mix, nullptr, s.xq, 8, kDfContext, kDfContext, n, stream);
        product(w.fc, kE, kDfContext, n, b_.bounds, ctx + (size_t) r0 * kE);
    }
    bk::rms_norm_rows(ctx, w.hidden_norm, ctxn, keep, kE, d.rms_eps, stream);
    pm::quantize(ctxn, nullptr, s.xq, 8, kE, kE, keep, stream);
    const int32_t* bounds = keep == rows ? s.bounds : b_.bounds + 2;
    for (int l = 0; l < d.n_layers; ++l) {
        const Dflash2Layer& L = w.layer[(size_t) l];
        product(L.kv_ctx, KV, kE, keep, bounds, s.kb);
        product(static_cast<const uint8_t*>(L.kv_ctx) + q8_bytes((uint64_t) KV, (uint64_t) kE), KV, kE, keep, bounds, s.vb);
        bk::attn_qk_prepare(nullptr, s.kb, s.vb, nullptr, L.k_norm, d.rms_eps, rope, s.pos3, keep, 0, d.n_head_kv, nullptr, ring(l, 0),
                            ring(l, 1), 0, stream, d.head_dim, false, cap_, pos_d);
    }
}

void Dflash2Hook::note(int64_t pos0, int rows) {
    if (!w_ || rows <= 0) return;
    if (pos0 > hi_ || pos0 + rows < lo_) lo_ = pos0;   // a gap or a jump back: the record starts again at this run
    else lo_ = std::min(lo_, pos0);
    hi_ = pos0 + rows;
    if (dump_) {   // 'C', pos0, rows, then slot by slot the rows' features
        const int32_t n = rows;
        std::vector<float> h((size_t) rows * kE);
        cudaDeviceSynchronize();
        std::fputc('C', dump_);
        std::fwrite(&pos0, 8, 1, dump_);
        std::fwrite(&n, 4, 1, dump_);
        for (int k = 0; k < kDfTargets; ++k) {
            cudaMemcpy(h.data(), tap(k), h.size() * 4, cudaMemcpyDeviceToHost);
            std::fwrite(h.data(), 4, h.size(), dump_);
        }
    }
}

// The block's stage k (0 .. layers): the half after the attention of layer k - 1 and its MLP half (k > 0), then the half
// before the attention of layer k (k < layers) or the `n` drafts (k = layers). Everything a stage reads of the block's
// anchor and position is on the device (b_.meta), so a stage is captured once and replayed.
void Dflash2Hook::stage(int k, int n, cudaStream_t s) {
    const Dflash2Weights& w = *w_;
    const Dflash2Geometry& d = w.geo;
    const Dims m = dims_of(d);
    const int B = kDfBlock, group = d.conv_group;
    const auto gemm1 = [&](const void* wt, int64_t rows, const float* scale, float* y, int64_t K, const void* act, int T) {
        wg::Call c;
        c.K = K;
        c.m[0] = mat(wt, rows, scale, y, rows);
        wg::gemm(c, act, T, ws_, s);
    };
    // u = dconv(rms(x) * norm, conv's first kernels), packed as the next product's input
    const auto conv_in = [&](const float* norm, const void* conv, const float* scale, const float* base) {
        bk::rms_norm_rows(b_.x, norm, b_.xn, B, kE, d.rms_eps, s);
        wg::pack(b_.xn, kE, kE, B, b_.act_a, s);
        gemm1(conv, m.conv, scale, b_.dyn, kE, b_.act_a, B);
        bk::dyn_conv2(b_.xn, b_.dyn, m.conv, base, b_.u, B, kE, group, s);
        wg::pack(b_.u, kE, kE, B, b_.act_a, s);
    };
    // x += dconv(tmp, conv's second kernels)
    const auto conv_out = [&](const float* base) {
        bk::dyn_conv2_add(b_.tmp, b_.dyn + 2 * m.G, m.conv, base + 2 * kE, b_.x, B, kE, group, s);
    };
    if (k == 0)
        dflash2_block_inputs(w.embedding, w.embed_q8, b_.meta, w.embed_norm, d.rms_eps, w.mask, B, b_.x, b_.pos3b, s);
    if (k > 0) {
        const Dflash2Layer& L = w.layer[(size_t) k - 1];
        const float* sc = L.fp4_scale;
        wg::pack(b_.attn, m.Q, m.Q, B, b_.act_a, s);
        gemm1(L.mat[3], kE, sc + 3, b_.tmp, m.Q, b_.act_a, B);
        conv_out(L.base_a);
        conv_in(L.post_norm, L.mat[8], sc + 8, L.base_f);
        wg::Call gu;
        gu.K = kE;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = mat(L.mat[4], m.ff, sc + 4, nullptr, m.ff);
        gu.m[1] = mat(L.mat[5], m.ff, sc + 5, nullptr, m.ff);
        gu.act_out = b_.act_h;
        wg::gemm(gu, b_.act_a, B, ws_, s);
        gemm1(L.mat[6], kE, sc + 6, b_.tmp, m.ff, b_.act_h, B);
        conv_out(L.base_f);
    }
    if (k < d.n_layers) {
        const Dflash2Layer& L = w.layer[(size_t) k];
        const float* sc = L.fp4_scale;
        conv_in(L.attn_norm, L.mat[7], sc + 7, L.base_a);
        wg::Call qkv;
        qkv.K = kE;
        qkv.n = 3;
        qkv.m[0] = mat(L.mat[0], m.Q, sc + 0, b_.q, m.Q);
        qkv.m[1] = mat(L.mat[1], m.KV, sc + 1, b_.kb, m.KV);
        qkv.m[2] = mat(L.mat[2], m.KV, sc + 2, b_.vb, m.KV);
        wg::gemm(qkv, b_.act_a, B, ws_, s);
        bk::attn_qk_prepare(b_.q, b_.kb, b_.vb, L.q_norm, L.k_norm, d.rms_eps, rope_of(d), b_.pos3b, B, d.n_head, d.n_head_kv, b_.qr,
                            ring(k, 0), ring(k, 1), 0, s, d.head_dim, false, cap_, b_.meta + 1);
        return;
    }
    // rows 1 .. n: the target's head, each row's likeliest; the selector's projection; one path
    bk::rms_norm_rows(b_.x + kE, w.norm, b_.xn, n, kE, d.rms_eps, s);
    const DsHead head = w.head_args();
    bk::native_quantize_q8_1(b_.xn, b_.hq, (int) kE, n, s);
    dspark_head_base(head, b_.hq, n, b_.approx, s);
    dflash2_shortlist(head, b_.hq, b_.approx, n, b_.cand, b_.raw, s);
    wg::pack(b_.xn, kE, kE, n, b_.act_a, s);
    gemm1(w.sel, kDfRank, w.sel_scale, b_.selh, kE, b_.act_a, n);
    dflash2_path(b_.cand, b_.raw, b_.selh, w.pred, w.succ, d.softcap, b_.meta, n, b_.ids, b_.conf, s);
    cudaMemcpyAsync(ids_h_, b_.ids, (size_t) n * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(conf_h_, b_.conf, (size_t) n * 4, cudaMemcpyDeviceToHost, s);
}

// Stage k as a graph: captured the first time, then launched. False when the stream cannot capture (the stage then runs
// directly, and every later block's stages too).
bool Dflash2Hook::stage_graph(int k, int n, cudaStream_t s) {
    cudaGraphExec_t& g = k < w_->geo.n_layers ? g_stage_[(size_t) k] : g_drafts_[n];
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        try {
            stage(k, n, s);
        } catch (...) {   // the stream must not stay in capture
            cudaStreamEndCapture(s, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        const cudaError_t ce = cudaStreamEndCapture(s, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            g = nullptr;
            granite::log::warn("granite inkling2", "drafter: a graph of its block failed (%s); it runs without graphs", cudaGetErrorString(ci));
            return false;
        }
    }
    return cudaGraphLaunch(g, s) == cudaSuccess;
}

model::Result Dflash2Hook::draft_begin(int32_t anchor, int64_t pos, int n, void* stream) {
    if (!w_) return {model::Status::NotImplemented, "inkling2: the session has no drafter"};
    pending_ = 0;
    n = std::min(n, kDfDrafts);
    // the block reads the context before it: the rings must hold the position before the anchor's, and nothing past the
    // block may have taken its window's cells
    if (n < 1 || pos < 1 || pos > hi_ || pos - 1 < lo_ || hi_ - pos > kRingExtra - kDfBlock || pos + kDfBlock > INT32_MAX) return {};
    const Dflash2Geometry& d = w_->geo;
    const cudaStream_t s = (cudaStream_t) stream;
    meta_h_[0] = anchor;
    meta_h_[1] = (int32_t) pos;
    cudaMemcpyAsync(b_.meta, meta_h_, 2 * 4, cudaMemcpyHostToDevice, s);
    // the stages captured as graphs; the attention between them runs directly: its window follows the position
    if (!stream) graphs_ = false;
    const int64_t lo = std::max<int64_t>(0, pos - d.window + 1);
    const int64_t cells = std::min(cap_, pos + kDfBlock - lo + 64);
    try {
        for (int k = 0; k <= d.n_layers; ++k) {
            if (k > 0)
                bk::gqa_window_attn(b_.qr, ring(k - 1, 0), ring(k - 1, 1), d.n_head, d.n_head_kv, d.head_dim, pos, kDfBlock, pos + kDfBlock,
                                    d.window, cap_, b_.att_scr, cells, b_.attn, s, false);
            if (!graphs_ || !stage_graph(k, n, s)) {
                graphs_ = false;
                stage(k, n, s);
            }
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: the drafter: ") + e.what()};
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        return {model::Status::Error, std::string("inkling2: the drafter: ") + cudaGetErrorString(e)};
    pending_ = n;
    return {};
}

model::Result Dflash2Hook::draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream) {
    n = 0;
    if (!w_) return {model::Status::NotImplemented, "inkling2: the session has no drafter"};
    if (pending_ == 0) return {};
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess)
        return {model::Status::Error, std::string("inkling2: the drafter: ") + cudaGetErrorString(cudaGetLastError())};
    const int most = std::min(pending_, max_n);
    for (int i = 0; i < most && ids_h_[i] >= 0; ++i, ++n) {   // -1: a row without a candidate (its scores were not numbers)
        ids[i] = ids_h_[i];
        conf[i] = conf_h_[i];
    }
    if (dump_ && dumped_ < kDumpBlocks) dump_block(pending_);
    pending_ = 0;
    return {};
}

// 'B', pos, anchor, drafts, then the draft rows' final normed states, each row's candidates and their logits, the selector's
// rows, the drafts and their chances, and every token's exact logits.
void Dflash2Hook::dump_block(int n) {
    const size_t V = (size_t) w_->n_vocab, N = (size_t) n;
    const int64_t pos = meta_h_[1];
    const int32_t m = n;
    std::vector<float> logits(N * V);
    float* dl = nullptr;
    if (cudaMalloc(&dl, logits.size() * 4) != cudaSuccess) {
        cudaGetLastError();
        granite::log::warn("granite inkling2", "--diag-dump: no memory for a block's logits");
        dumped_ = kDumpBlocks;
        return;
    }
    std::string err;
    try {
        dflash2_head_exact(w_->head_args(), b_.hq, n, dl, nullptr);
        if (const cudaError_t e = cudaMemcpy(logits.data(), dl, logits.size() * 4, cudaMemcpyDeviceToHost); e != cudaSuccess)
            err = cudaGetErrorString(e);
    } catch (const std::exception& e) {
        err = e.what();
    }
    cudaFree(dl);
    if (!err.empty()) {
        granite::log::warn("granite inkling2", "--diag-dump: a block's logits failed (%s)", err.c_str());
        dumped_ = kDumpBlocks;
        return;
    }
    const auto put = [&](const void* p, size_t bytes) {
        std::vector<uint8_t> h(bytes);
        cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost);
        std::fwrite(h.data(), 1, bytes, dump_);
    };
    std::fputc('B', dump_);
    std::fwrite(&pos, 8, 1, dump_);
    std::fwrite(&meta_h_[0], 4, 1, dump_);
    std::fwrite(&m, 4, 1, dump_);
    put(b_.xn, N * (size_t) kE * 4);
    put(b_.cand, N * kDfTop * 4);
    put(b_.raw, N * kDfTop * 4);
    put(b_.selh, N * kDfRank * 4);
    std::fwrite(ids_h_, 4, N, dump_);
    std::fwrite(conf_h_, 4, N, dump_);
    std::fwrite(logits.data(), 4, logits.size(), dump_);
    std::fflush(dump_);
    ++dumped_;
}

size_t Dflash2Hook::running_bytes() const {
    if (!w_) return 0;
    return (size_t) w_->geo.n_layers * 2 * (size_t) cap_ * (size_t) w_->geo.n_head_kv * (size_t) w_->geo.head_dim * 2;
}

void Dflash2Hook::running_regions(core::RunningState& st) const {
    if (w_) st.regions.push_back({b_.rings, running_bytes()});
}

}  // namespace granite::models::inkling2
