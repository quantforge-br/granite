// src/models/qwen4exp/dflash2.cpp - Qwen4-35B-A3B's DFlash 2 drafter (see dflash2.hpp). The block's products run on the
// window gemm over NVFP4 planes; the context's on Q8_0 MMVQ; attn_qk_prepare rotates the heads and writes the rings; what
// lies between the block's products is in kernels/draft_block.hpp.
//
// The forward follows Basalt main 27f1d111 (src/models/qwen4exp/decode/dflash2.cpp).
#include "models/qwen4exp/dflash2.hpp"

#include "granite/core/on_device.hpp"
#include "granite/kernels/dense_ops.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/kernels/nvfp4_planes.hpp"
#include "granite/log.hpp"
#include "granite/models/qwen4exp/kernels/dense_w8a8.hpp"
#include "granite/models/qwen4exp/kernels/window_inputs.hpp"
#include "models/qwen4exp/carve.hpp"

#include <algorithm>
#include <initializer_list>
#include <numeric>
#include <stdexcept>

namespace granite::models::qwen4exp {
namespace {

namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;
namespace wg = granite::kernels::wgemm;

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBf16 = 30;
constexpr int kDrafts = kDfBlock - 1;   // the block's rows after its anchor
constexpr int kMetaFloor = 2 + 3 * kDfBlock, kMetaWords = kMetaFloor + 1;
static_assert(kDfBlock == qk::kDraftRows);

uint64_t q8_bytes(uint64_t rows, uint64_t n_in) { return rows * (n_in / 32) * 34; }

qk::DraftRange draft_range(const DraftHead& head, int p) {
    const int n = head.rows[p];
    const int prefix = p == 0 ? std::min(n, 32768) : 0;
    const int suffix = p == head.parts - 1 ? std::min(n - prefix, 512) : 0;
    return {head.first[p], n, prefix, suffix};
}

/// The products' sizes.
struct Dims {
    int64_t N = 0, AQ = 0, KV = 0, ff = 0, G = 0, rank = 0, V = 0, K_ctx = 0;   // G: the convolutions' groups
};

Dims dims_of(const Dflash2Meta& d, int n_embd, int n_vocab) {
    Dims m;
    m.N = n_embd;
    m.AQ = (int64_t) d.n_head * d.head_dim;
    m.KV = (int64_t) d.n_kv * d.head_dim;
    m.ff = d.n_ff;
    m.G = n_embd / std::max(d.conv_group, 1);
    m.rank = d.rank;
    m.V = n_vocab;
    m.K_ctx = (int64_t) d.targets.size() * n_embd;
    return m;
}

bk::RopeSpec rope_of(const Dflash2Meta& d) {
    bk::RopeSpec r;
    r.rot = d.head_dim;
    r.theta = d.theta;
    r.scaling.freq_base = d.theta;
    return r;
}

// The window gemm's split-K scratch over the block's products: the kernels' projections, q + k + v, o, gate + up, down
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
    need(m.N, {4 * m.G}, wg::Epilogue::Store);
    need(m.N, {m.AQ, m.KV, m.KV}, wg::Epilogue::Store);
    need(m.AQ, {m.N}, wg::Epilogue::Store);
    need(m.N, {m.ff, m.ff}, wg::Epilogue::SwiGLU);
    need(m.ff, {m.N}, wg::Epilogue::Store);
    need(m.N, {m.rank}, wg::Epilogue::Store);
}

void lay(Dflash2Bufs& b, Carve& c, const Dflash2Meta& d, const Dims& m) {
    const uint64_t B = kDfBlock, R = kDfTapRows;
    b.meta = c.take<int32_t>(kMetaWords);
    b.tap = c.take<float>(R * (uint64_t) m.K_ctx);
    b.xq_tap = c.take<uint8_t>(bk::native_q8_1_bytes((int) m.K_ctx, kDfTapRows));
    b.xq_ctx = c.take<uint8_t>(bk::native_q8_1_bytes((int) m.N, kDfTapRows));
    b.ctx = c.take<float>(R * (uint64_t) m.N);
    b.ctxn = c.take<float>(R * (uint64_t) m.N);
    b.kc = c.take<float>(R * (uint64_t) m.KV);
    b.vc = c.take<float>(R * (uint64_t) m.KV);
    b.rings = c.take<uint16_t>((uint64_t) d.layers * 2 * (uint64_t) qk::kDraftCells * (uint64_t) m.KV);
    b.x = c.take<float>(B * (uint64_t) m.N);
    b.xn = c.take<float>(B * (uint64_t) m.N);
    b.tmp = c.take<float>(B * (uint64_t) m.N);
    b.dyn = c.take<float>(B * 4 * (uint64_t) m.G);
    b.mask_x = c.take<float>((uint64_t) kDrafts * (uint64_t) m.N);
    b.q = c.take<float>(B * (uint64_t) m.AQ);
    b.qr = c.take<float>(B * (uint64_t) m.AQ);
    b.kb = c.take<float>(B * (uint64_t) m.KV);
    b.vb = c.take<float>(B * (uint64_t) m.KV);
    b.att_scr = c.take<uint8_t>(qk::draft_attn_scratch_bytes());
    b.act_a = c.take<uint8_t>(wg::act_bytes(std::max(m.N, m.AQ)));
    b.act_h = c.take<uint8_t>(wg::act_bytes(m.ff));
    size_t pf = 0, tk = 0;
    ws_need(m, pf, tk);
    b.ws_partial = c.take<float>(std::max<size_t>(pf, 1));
    b.ws_tickets = c.take<int32_t>(std::max<size_t>(tk, 1));
    b.head_act = c.take<uint8_t>(qk::w8a8_act_bytes((int) m.N, kDrafts));
    b.map = c.take<int32_t>((uint64_t) m.V);
    b.logits = c.take<float>((uint64_t) kDrafts * (uint64_t) m.V);
    b.pick_scr = c.take<uint8_t>(qk::draft_pick_scratch_bytes((int) m.V));
    b.selh = c.take<float>((uint64_t) kDrafts * (uint64_t) m.rank);
    b.ids = c.take<int32_t>(kDfBlock);
}

void lay(Dflash2PeerBufs& b, Carve& c, const Dims& m) {
    b.head_act = c.take<uint8_t>(qk::w8a8_act_bytes((int) m.N, kDrafts));
    b.map = c.take<int32_t>((uint64_t) m.V);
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
    const Dflash2Meta& d = pack.dflash2;
    auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "qwen4exp: the drafter: " + e}; };
    if (!d.present) return fail("the pack has no dflash2 section");
    const Geometry& g = pack.geo;
    const Dims m = dims_of(d, g.n_embd, g.n_vocab);
    // the layout the kernels take
    if (d.block != kDfBlock || d.layers < 1 || g.n_embd != qk::kDraftEmbd || d.n_head != qk::kDraftHeads || d.n_kv != qk::kDraftKvHeads ||
        d.head_dim != qk::kDraftDim || d.window != qk::kDraftWindow || d.conv_group != qk::kDraftGroup || !d.causal ||
        d.top_k != qk::kDraftTop || d.rank != qk::kDraftRank || d.n_ff < 1 || d.n_ff % 128 != 0 || d.targets.empty() ||
        d.targets.size() > 8 || d.mask_id < 0 || d.mask_id >= g.n_vocab)
        return fail("a DFlash 2 layout this engine does not run (a causal block of 8 rows of 2048 over a window of 2048, 16 heads of "
                    "128 over 2, convolution groups of 16, 16 candidates a row and a selector of rank 256, at most 8 targets)");
    for (size_t k = 1; k < d.targets.size(); ++k)
        if (d.targets[k] <= d.targets[k - 1]) return fail("its target layers are not in order");

    auto w = std::make_unique<Dflash2Weights>();
    w->meta = d;
    w->n_embd = g.n_embd;
    w->n_vocab = g.n_vocab;
    bool ok = true;
    std::string err;
    // a tensor of the drafter to the card: its type and shape checked, read as it is or converted as it loads
    auto load = [&](const std::string& name, int type, std::initializer_list<uint64_t> shape, core::Conv conv) -> void* {
        if (!ok) return nullptr;
        const DraftTensor* t = d.find(name);
        uint64_t values = 1;
        for (uint64_t v : shape) values *= v;
        const uint64_t in = type == kTypeQ8_0 ? values / 32 * 34 : values * 2;
        if (t == nullptr || t->type != type || t->shape != std::vector<uint64_t>(shape) || t->bytes != in) {
            err = name + " is missing or not " + (type == kTypeQ8_0 ? "Q8_0" : "BF16") + " of the shape the meta's settings give";
            ok = false;
            return nullptr;
        }
        void* p = w->dev(core::conv_out_bytes(conv, in), ok);
        if (!ok) {
            err = "out of device memory for " + name;
            return nullptr;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = p;
        it.device = device;
        it.conv = conv;
        reads.add(it);
        return p;
    };
    const uint64_t N = (uint64_t) m.N, AQ = (uint64_t) m.AQ, KV = (uint64_t) m.KV, ff = (uint64_t) m.ff, G4 = 4 * (uint64_t) m.G;
    using core::Conv;
    auto q8 = [&](const std::string& name, uint64_t rows, uint64_t k) { return load(name, kTypeQ8_0, {rows, k}, Conv::Copy); };
    auto f32 = [&](const std::string& name, std::initializer_list<uint64_t> shape) {
        return (float*) load(name, kTypeBf16, shape, Conv::Bf16ToF32);
    };
    w->layer.assign((size_t) d.layers, Dflash2Layer{});
    for (int l = 0; l < d.layers; ++l) {
        Dflash2Layer& L = w->layer[(size_t) l];
        const std::string p = "layers." + std::to_string(l) + ".";
        L.mat[0] = q8(p + "self_attn.q_proj.weight", AQ, N);
        L.mat[1] = q8(p + "self_attn.k_proj.weight", KV, N);
        L.mat[2] = q8(p + "self_attn.v_proj.weight", KV, N);
        L.mat[3] = q8(p + "self_attn.o_proj.weight", N, AQ);
        L.mat[4] = q8(p + "mlp.gate_proj.weight", ff, N);
        L.mat[5] = q8(p + "mlp.up_proj.weight", ff, N);
        L.mat[6] = q8(p + "mlp.down_proj.weight", N, ff);
        L.mat[7] = load(p + "attention_conv.kernel_projection.weight", kTypeBf16, {G4, N}, Conv::Bf16ToQ8_0);
        L.mat[8] = load(p + "mlp_conv.kernel_projection.weight", kTypeBf16, {G4, N}, Conv::Bf16ToQ8_0);
        L.k_ctx = q8(p + "self_attn.k_proj.weight", KV, N);   // the context's keys and values stay Q8_0
        L.v_ctx = q8(p + "self_attn.v_proj.weight", KV, N);
        L.attn_norm = f32(p + "input_layernorm.weight", {N});
        L.post_norm = f32(p + "post_attention_layernorm.weight", {N});
        L.q_norm = f32(p + "self_attn.q_norm.weight", {(uint64_t) d.head_dim});
        L.k_norm = f32(p + "self_attn.k_norm.weight", {(uint64_t) d.head_dim});
        L.base_a = f32(p + "attention_conv.base_kernel", {2, 2, N});
        L.base_f = f32(p + "mlp_conv.base_kernel", {2, 2, N});
        L.fp4_scale = (float*) w->dev(kDfMats * 4, ok);
    }
    w->fc = q8("fc.weight", N, (uint64_t) m.K_ctx);
    w->hidden_norm = f32("hidden_norm.weight", {N});
    w->norm = f32("norm.weight", {N});
    w->sel = load("candidate_selector.hidden_projection.weight", kTypeBf16, {(uint64_t) m.rank, N}, Conv::Bf16ToQ8_0);
    w->sel_scale = (float*) w->dev(4, ok);
    w->pred = (uint16_t*) load("candidate_selector.predecessor_codebook", kTypeBf16, {(uint64_t) m.V, (uint64_t) m.rank}, Conv::Copy);
    w->succ = (uint16_t*) load("candidate_selector.successor_codebook", kTypeBf16, {(uint64_t) m.V, (uint64_t) m.rank}, Conv::Copy);
    if (!ok) return fail(err.empty() ? "out of device memory" : err);
    granite::log::info("granite qwen4exp",
                       "drafter: DFlash 2, %d layers reading the inputs of layers %d .. %d, %.2f GiB on CUDA%d (NVFP4 block products, "
                       "Q8_0 context projections, BF16 selector codebooks)",
                       d.layers, d.targets.front() + 1, d.targets.back() + 1, (double) w->bytes() / (double) (1ull << 30), device);
    out = std::move(w);
    return {};
}

model::Result Dflash2Weights::finish(const DraftHead& h, const void* emb, void* stream) {
    head = h;
    embedding = emb;
    if (finished_) return {};
    const cudaStream_t s = (cudaStream_t) stream;
    const Dims m = dims_of(meta, n_embd, n_vocab);
    // the block's products rounded from their Q8_0 to NVFP4 planes in place (the planes are shorter), through a copy of
    // each: the drafts' precision only, every draft is verified exactly
    void* tmp = nullptr;
    const uint64_t rows = (uint64_t) std::max<int64_t>({m.ff, m.AQ, m.KV, 4 * m.G, m.rank});   // each is rows x N or N x rows
    const uint64_t most = std::max(q8_bytes(rows, (uint64_t) m.N), q8_bytes((uint64_t) m.N, rows));
    if (cudaMalloc(&tmp, most) != cudaSuccess) {
        cudaGetLastError();
        return {model::Status::Error, "qwen4exp: the drafter: out of device memory rounding its products"};
    }
    const auto round = [&](void* w, int64_t rows, int64_t K, float* scale) {
        cudaMemcpyAsync(tmp, w, q8_bytes((uint64_t) rows, (uint64_t) K), cudaMemcpyDeviceToDevice, s);
        bk::nvfp4p::from_q8(tmp, rows, K, w, scale, s);
    };
    model::Result r;
    try {
        for (Dflash2Layer& L : layer) {
            const struct { int64_t rows, K; } shape[kDfMats] = {{m.AQ, m.N}, {m.KV, m.N}, {m.KV, m.N}, {m.N, m.AQ}, {m.ff, m.N},
                                                                {m.ff, m.N}, {m.N, m.ff}, {4 * m.G, m.N}, {4 * m.G, m.N}};
            for (int i = 0; i < kDfMats; ++i) round(L.mat[i], shape[i].rows, shape[i].K, L.fp4_scale + i);
        }
        round(sel, m.rank, m.N, sel_scale);
        if (cudaStreamSynchronize(s) != cudaSuccess) throw std::runtime_error(cudaGetErrorString(cudaGetLastError()));
    } catch (const std::exception& e) {
        r = {model::Status::Error, std::string("qwen4exp: the drafter: rounding its products failed: ") + e.what()};
    }
    cudaFree(tmp);
    finished_ = r.ok();
    return r;
}

namespace {

/// commit_prompt's scratch.
struct ContextWork {
    float *ctx = nullptr, *ctxn = nullptr, *kv = nullptr, *scale = nullptr;
    uint16_t* x = nullptr;
};
void lay(ContextWork& b, Carve& c, const Dflash2Meta& d, const Dims& m, uint64_t rows) {
    b.ctx = c.take<float>(rows * (uint64_t) m.N);
    b.ctxn = c.take<float>(rows * (uint64_t) m.N);
    b.x = c.take<uint16_t>(rows * (uint64_t) m.N);
    b.scale = c.take<float>(rows);
    b.kv = c.take<float>(rows * (uint64_t) d.layers * 2 * (uint64_t) m.KV);
}

}  // namespace

uint64_t dflash2_context_work(const Dflash2Weights& w, int64_t rows) {
    ContextWork b;
    Carve c(nullptr);
    lay(b, c, w.meta, dims_of(w.meta, w.n_embd, w.n_vocab), (uint64_t) rows);
    return c.bytes();
}

uint64_t dflash2_context_bytes(const Dflash2Weights& w) {
    const Dims m = dims_of(w.meta, w.n_embd, w.n_vocab);
    return qk::f16_matrix_bytes(m.N, m.K_ctx) + qk::f16_matrix_bytes((int64_t) w.meta.layers * 2 * m.KV, m.N);
}

Dflash2Context dflash2_context(const Dflash2Weights& w, void* at, void* stream) {
    const Dims m = dims_of(w.meta, w.n_embd, w.n_vocab);
    const cudaStream_t s = (cudaStream_t) stream;
    constexpr int kRows = 128;   // expanded at a time
    void* tmp = nullptr;
    if (cudaMalloc(&tmp, (size_t) kRows * (size_t) m.K_ctx * 4 + kRows * 4) != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error("the drafter: out of device memory for its context projections");
    }
    const auto drop = [](void* p) { cudaFree(p); };
    const std::unique_ptr<void, decltype(drop)> held(tmp, drop);   // a launch may throw
    float* x = static_cast<float*>(tmp);
    int32_t* ids = reinterpret_cast<int32_t*>(x + (int64_t) kRows * m.K_ctx);
    int32_t order[kRows];
    std::iota(order, order + kRows, 0);
    cudaMemcpyAsync(ids, order, sizeof order, cudaMemcpyHostToDevice, s);
    const auto expand = [&](const void* q8, int64_t rows, int64_t K, uint16_t* y, float* scale) {
        for (int64_t r = 0; r < rows; r += kRows) {
            const int n = (int) std::min<int64_t>(kRows, rows - r);
            embed_rows(static_cast<const uint8_t*>(q8) + q8_bytes((uint64_t) r, (uint64_t) K), ids, n, K, x, s);
            qk::f16_rows(x, K, n, y + r * K, scale + r, s);
        }
    };
    const int64_t n_kv = (int64_t) w.meta.layers * 2 * m.KV;
    uint16_t* fc = static_cast<uint16_t*>(at);
    uint16_t* kv = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(at) + qk::f16_matrix_bytes(m.N, m.K_ctx));
    float *fc_scale = reinterpret_cast<float*>(fc + m.N * m.K_ctx), *kv_scale = reinterpret_cast<float*>(kv + n_kv * m.N);
    expand(w.fc, m.N, m.K_ctx, fc, fc_scale);
    for (size_t l = 0; l < w.layer.size(); ++l) {
        const int64_t k = (int64_t) l * 2 * m.KV, v = k + m.KV;
        expand(w.layer[l].k_ctx, m.KV, m.N, kv + k * m.N, kv_scale + k);
        expand(w.layer[l].v_ctx, m.KV, m.N, kv + v * m.N, kv_scale + v);
    }
    if (const cudaError_t e = cudaStreamSynchronize(s); e != cudaSuccess)
        throw std::runtime_error(std::string("the drafter's context projections: ") + cudaGetErrorString(e));
    return {{fc, fc_scale, m.N}, {kv, kv_scale, n_kv}};
}

uint64_t dflash2_session_bytes(const Dflash2Weights& w, int card) {
    const Dims m = dims_of(w.meta, w.n_embd, w.n_vocab);
    Carve c(nullptr);
    if (card == 0) {
        Dflash2Bufs b;
        lay(b, c, w.meta, m);
    } else {
        Dflash2PeerBufs b;
        lay(b, c, m);
    }
    return c.bytes();
}

// ---- the session's hook ---------------------------------------------------------------------------------------------------

Dflash2Hook::~Dflash2Hook() {
    if (side_) cudaStreamSynchronize(side_);
    for (cudaGraphExec_t g : graph_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaEvent_t e : {fork_ev_, join_ev_, sent_ev_})
        if (e) cudaEventDestroy(e);
    if (side_) cudaStreamDestroy(side_);
    if (arena_) cudaFree(arena_);
    if (peer_arena_ || peer_ || scored_ev_) {
        const core::OnDevice on(w_ ? w_->peer : -1);
        if (peer_) cudaStreamSynchronize(peer_);
        if (scored_ev_) cudaEventDestroy(scored_ev_);
        if (peer_) cudaStreamDestroy(peer_);
        if (peer_arena_) cudaFree(peer_arena_);
    }
    if (choice_h_) cudaFreeHost(choice_h_);
}

bool Dflash2Hook::init(const Dflash2Weights* w, std::string& err) {
    const Dflash2Meta& d = w->meta;
    const Dims m = dims_of(d, w->n_embd, w->n_vocab);
    Carve count(nullptr);
    lay(b_, count, d, m);
    if (cudaMalloc(&arena_, count.bytes()) != cudaSuccess) {
        cudaGetLastError();
        arena_ = nullptr;
        err = "out of device memory for the drafter's session (" + std::to_string(count.bytes() >> 20) + " MiB)";
        return false;
    }
    Carve carve((uint8_t*) (((uintptr_t) arena_ + 255) & ~(uintptr_t) 255));
    lay(b_, carve, d, m);
    size_t pf = 0, tk = 0;
    ws_need(m, pf, tk);
    ws_.partial = b_.ws_partial;
    ws_.tickets = b_.ws_tickets;
    ws_.partial_floats = pf;
    ws_.tickets_n = tk;
    // pinned: the block's words, the mask's ids, the drafts' choices
    if (cudaMallocHost((void**) &choice_h_, sizeof(qk::DraftChoice) + (kMetaWords + kDrafts) * 4) != cudaSuccess) {
        choice_h_ = nullptr;
        err = "cannot pin the drafter's staging";
        return false;
    }
    meta_h_ = reinterpret_cast<int32_t*>(choice_h_ + 1);
    ids_h_ = meta_h_ + kMetaWords;
    // the rings start at zero
    if (cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&sent_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaMemsetAsync(arena_, 0, count.bytes(), side_) != cudaSuccess || cudaStreamSynchronize(side_) != cudaSuccess) {
        err = "cannot set up the drafter's session";
        return false;
    }
    w_ = w;
    if (w->peer >= 0) {
        const core::OnDevice on(w->peer);
        Carve need(nullptr);
        lay(p_, need, m);
        if (cudaMalloc(&peer_arena_, need.bytes()) != cudaSuccess ||
            cudaStreamCreateWithFlags(&peer_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&scored_ev_, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot set up the drafter's session on CUDA" + std::to_string(w->peer);
            return false;
        }
        Carve c((uint8_t*) (((uintptr_t) peer_arena_ + 255) & ~(uintptr_t) 255));
        lay(p_, c, m);
    }
    return true;
}

int Dflash2Hook::slot_of_layer(int l) const {
    if (!w_) return -1;
    const std::vector<int>& t = w_->meta.targets;
    for (size_t k = 0; k < t.size(); ++k)
        if (t[k] + 1 == l) return (int) k;
    return -1;
}

uint16_t* Dflash2Hook::ring(int l, int kv) const {
    const uint64_t one = (uint64_t) qk::kDraftCells * (uint64_t) w_->meta.n_kv * (uint64_t) w_->meta.head_dim;
    return b_.rings + (2 * (uint64_t) l + (uint64_t) kv) * one;
}

void Dflash2Hook::commit(const int32_t* pos3_d, int rows, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    cudaError_t e = cudaEventRecord(fork_ev_, s);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(side_, fork_ev_, 0);
    if (e != cudaSuccess) throw std::runtime_error(std::string("the drafter's commit could not fork: ") + cudaGetErrorString(e));
    commit_rows(pos3_d, rows, side_);
    if ((e = cudaEventRecord(join_ev_, side_)) != cudaSuccess)
        throw std::runtime_error(std::string("the drafter's commit could not be joined: ") + cudaGetErrorString(e));
}

void Dflash2Hook::join(void* stream) {
    if (cudaError_t e = cudaStreamWaitEvent((cudaStream_t) stream, join_ev_, 0); e != cudaSuccess)
        throw std::runtime_error(std::string("the drafter's commit could not be joined on its window: ") + cudaGetErrorString(e));
}

// c = rms(fc tap) * hidden_norm; each layer's keys (normed per head, rotated) and values into its ring at the rows'
// positions
void Dflash2Hook::commit_rows(const int32_t* pos3_d, int rows, cudaStream_t s) {
    const Dflash2Weights& w = *w_;
    const Dflash2Meta& d = w.meta;
    const Dims m = dims_of(d, w.n_embd, w.n_vocab);
    const bk::RopeSpec rope = rope_of(d);
    bk::native_quantize_q8_1(b_.tap, b_.xq_tap, (int) m.K_ctx, rows, s);
    bk::native_q8_0_mmvq(w.fc, b_.xq_tap, b_.ctx, (int) m.K_ctx, (int) m.N, rows, s);
    bk::rms_norm_rows(b_.ctx, w.hidden_norm, b_.ctxn, rows, m.N, d.eps, s);
    bk::native_quantize_q8_1(b_.ctxn, b_.xq_ctx, (int) m.N, rows, s);
    for (int l = 0; l < d.layers; ++l) {
        const Dflash2Layer& L = w.layer[(size_t) l];
        bk::native_q8_0_mmvq(L.k_ctx, b_.xq_ctx, b_.kc, (int) m.N, (int) m.KV, rows, s);
        bk::native_q8_0_mmvq(L.v_ctx, b_.xq_ctx, b_.vc, (int) m.N, (int) m.KV, rows, s);
        bk::attn_qk_prepare(nullptr, b_.kc, b_.vc, nullptr, L.k_norm, d.eps, rope, pos3_d, rows, 0, d.n_kv, nullptr, ring(l, 0),
                            ring(l, 1), 0, s, d.head_dim, false, qk::kDraftCells, pos3_d);
    }
}

void Dflash2Hook::commit_prompt(const Dflash2Context& p, const uint16_t* tap, const int32_t* pos3_d, int rows, void* work,
                                void* stream) {
    const Dflash2Weights& w = *w_;
    const Dflash2Meta& d = w.meta;
    const Dims m = dims_of(d, w.n_embd, w.n_vocab);
    const cudaStream_t s = (cudaStream_t) stream;
    const bk::RopeSpec rope = rope_of(d);
    ContextWork b;
    Carve c(static_cast<uint8_t*>(work));
    lay(b, c, d, m, (uint64_t) rows);
    qk::f16_gemm(tap, nullptr, p.fc, m.K_ctx, {b.ctx, m.N, m.N}, {}, rows, s);
    bk::rms_norm_rows(b.ctx, w.hidden_norm, b.ctxn, rows, m.N, d.eps, s);
    qk::f16_rows(b.ctxn, m.N, rows, b.x, b.scale, s);
    qk::f16_gemm(b.x, b.scale, p.kv, m.N, {b.kv, p.kv.n, p.kv.n}, {}, rows, s);
    for (int l = 0; l < d.layers; ++l) {
        const float* k = b.kv + (int64_t) l * 2 * m.KV;
        bk::attn_qk_prepare(nullptr, k, k + m.KV, nullptr, w.layer[(size_t) l].k_norm, d.eps, rope, pos3_d, rows, 0, d.n_kv, nullptr,
                            ring(l, 0), ring(l, 1), 0, s, d.head_dim, false, qk::kDraftCells, pos3_d, {}, p.kv.n);
    }
}

void Dflash2Hook::note(int64_t pos0, int rows) {
    if (!w_ || rows <= 0) return;
    if (pos0 > hi_ || pos0 + rows < lo_) lo_ = pos0;   // a gap or a jump back: the record starts again at this run
    else lo_ = std::min(lo_, pos0);
    hi_ = pos0 + rows;
}

// The rows up to hi_ and a block after them took the cells of the positions a ring's length before them.
void Dflash2Hook::rewind(int64_t pos) {
    if (hi_ <= pos) return;
    lo_ = std::min(std::max(lo_, hi_ + kDfBlock - (int64_t) qk::kDraftCells), pos);
    hi_ = pos;
}

// The shortlist's logits of the drafts' rows, all in the first card's b_.logits: its places [0, n0) hold ids of the head's
// first part, [n0, width) of the second. The second card stores its rows there itself.
void Dflash2Hook::score(int n0, int width, cudaStream_t s) {
    const DraftHead& h = w_->head;
    const int N = w_->n_embd, low = h.low_rows;
    const auto check = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("the drafter's head: ") + cudaGetErrorString(e));
    };
    qk::w8a8_quantize(b_.xn + N, b_.head_act, N, kDrafts, s);
    if (h.parts == 2) {
        check(cudaEventRecord(fork_ev_, s));
        check(cudaStreamWaitEvent(side_, fork_ev_, 0));
        check(cudaMemcpyAsync(p_.head_act, b_.head_act, qk::w8a8_act_bytes(N, kDrafts), cudaMemcpyDeviceToDevice, side_));
        check(cudaEventRecord(sent_ev_, side_));
        const core::OnDevice on(w_->peer);
        check(cudaStreamWaitEvent(peer_, sent_ev_, 0));
        if (h.bits == 4) {
            qk::w4a8_head_part(h.plane[1], N, h.rows[1], h.rows[1], p_.head_act, kDrafts, b_.logits + h.first[1], width, peer_);
        } else {
            if (low) qk::w8a8_head_part(h.low, N, low, 0, low, p_.head_act, kDrafts, b_.logits, width, peer_);
            qk::w8a8_head_rows(h.plane[1], N, h.rows[1], p_.map, width - n0, p_.head_act, kDrafts, b_.logits + n0, width, peer_);
        }
        check(cudaEventRecord(scored_ev_, peer_));
    }
    if (h.bits == 4) qk::w4a8_head_part(h.plane[0], N, h.rows[0], h.rows[0], b_.head_act, kDrafts, b_.logits, width, s);
    else qk::w8a8_head_rows(h.plane[0], N, h.rows[0], b_.map + low, n0 - low, b_.head_act, kDrafts, b_.logits + low, width, s);
    if (h.parts == 2) check(cudaStreamWaitEvent(s, scored_ev_, 0));
}

// The block's stage k (0 .. layers): what follows the attention of layer k - 1 and its MLP half (k > 0), then layer k's
// attention half (k < layers) or the drafts (k = layers). Everything a stage reads of the block's anchor and position is on
// the device (b_.meta), so it can be captured once and replayed.
void Dflash2Hook::stage(int k, cudaStream_t s) {
    const Dflash2Weights& w = *w_;
    const Dflash2Meta& d = w.meta;
    const Dims m = dims_of(d, w.n_embd, w.n_vocab);
    const int64_t N = m.N, G4 = 4 * m.G;
    uint16_t* const act = static_cast<uint16_t*>(b_.act_a);   // the rows the next product reads
    const auto gemm1 = [&](const void* wt, int64_t rows, const float* scale, float* y, int64_t K, const void* from, int T) {
        wg::Call c;
        c.K = K;
        c.m[0] = mat(wt, rows, scale, y, rows);
        wg::gemm(c, from, T, ws_, s);
    };
    // a half's end: its products' rows convolved into x; then x in the next norm
    const auto next = [&](const float* base, const float* norm) {
        qk::DraftConv c;
        if (base) c = {b_.tmp, b_.dyn + 2 * m.G, base + 2 * N};
        qk::draft_step(c, norm, d.eps, b_.x, b_.xn, act, s);
    };
    // a half's start: the normed rows' kernels, then the rows convolved with the first of them
    const auto conv = [&](const void* kernels, const float* scale, const float* base) {
        gemm1(kernels, G4, scale, b_.dyn, N, act, kDfBlock);
        qk::draft_conv({b_.xn, b_.dyn, base}, act, s);
    };
    if (k == 0) {   // the anchor's row, then the mask's
        cudaMemcpyAsync(b_.x + N, b_.mask_x, (size_t) kDrafts * N * 4, cudaMemcpyDeviceToDevice, s);
        embed_rows(w.embedding, b_.meta, 1, N, b_.x, s);
        next(nullptr, w.layer[0].attn_norm);
    }
    // Only proposals use a shortlist. Target verification scores every row of both shards.
    const int n0 = draft_range(w.head, 0).size();
    const int width = w.head.bits == 4 ? (int) m.V : n0 + (w.head.parts == 2 ? draft_range(w.head, 1).size() : 0);
    if (k == d.layers && w.head.parts == 2 && w.head.bits == 8) {   // the second card's part of the map, beside the last MLP
        if (cudaEventRecord(fork_ev_, s) != cudaSuccess || cudaStreamWaitEvent(side_, fork_ev_, 0) != cudaSuccess ||
            cudaMemcpyAsync(p_.map, b_.map + n0, (size_t) (width - n0) * 4, cudaMemcpyDeviceToDevice, side_) != cudaSuccess)
            throw std::runtime_error("the drafter's row map did not reach the second card");
    }
    if (k > 0) {
        const Dflash2Layer& L = w.layer[(size_t) k - 1];
        const float* sc = L.fp4_scale;
        gemm1(L.mat[3], N, sc + 3, b_.tmp, m.AQ, act, kDfBlock);
        next(L.base_a, L.post_norm);
        // the MLP half: down(silu(gate u) * up u)
        conv(L.mat[8], sc + 8, L.base_f);
        wg::Call gu;
        gu.K = N;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = mat(L.mat[4], m.ff, sc + 4, nullptr, m.ff);
        gu.m[1] = mat(L.mat[5], m.ff, sc + 5, nullptr, m.ff);
        gu.act_out = b_.act_h;
        wg::gemm(gu, act, kDfBlock, ws_, s);
        gemm1(L.mat[6], N, sc + 6, b_.tmp, m.ff, b_.act_h, kDfBlock);
        next(L.base_f, k < d.layers ? w.layer[(size_t) k].attn_norm : w.norm);
    }
    if (k < d.layers) {   // q, k, v; the block's keys and values to the ring; its attention
        const Dflash2Layer& L = w.layer[(size_t) k];
        const float* sc = L.fp4_scale;
        conv(L.mat[7], sc + 7, L.base_a);
        wg::Call qkv;
        qkv.K = N;
        qkv.n = 3;
        qkv.m[0] = mat(L.mat[0], m.AQ, sc + 0, b_.q, m.AQ);
        qkv.m[1] = mat(L.mat[1], m.KV, sc + 1, b_.kb, m.KV);
        qkv.m[2] = mat(L.mat[2], m.KV, sc + 2, b_.vb, m.KV);
        wg::gemm(qkv, act, kDfBlock, ws_, s);
        bk::attn_qk_prepare(b_.q, b_.kb, b_.vb, L.q_norm, L.k_norm, d.eps, rope_of(d), b_.meta + 2, kDfBlock, d.n_head, d.n_kv, b_.qr,
                            ring(k, 0), ring(k, 1), 0, s, d.head_dim, false, qk::kDraftCells, b_.meta + 1);
        qk::draft_attn({b_.qr, ring(k, 0), ring(k, 1), b_.meta + 1, b_.meta + kMetaFloor, act}, b_.att_scr, s);
        return;
    }
    // rows 1 .. 7: the target's head, each row's likeliest; the selector's projection; the choices
    score(n0, width, s);
    gemm1(w.sel, m.rank, w.sel_scale, b_.selh, N, act + N, kDrafts);
    qk::DraftPick p;
    p.logits = b_.logits;
    p.width = width;
    p.map = w.head.bits == 8 ? b_.map : nullptr;
    p.boundary = w.head.bits == 8 ? n0 : width;
    p.offset = w.head.bits == 8 ? w.head.first[1] : 0;
    p.h = b_.selh;
    p.before = w.pred;
    p.after = w.succ;
    p.anchor = b_.meta;
    p.out = choice_h_;
    qk::draft_pick(p, b_.pick_scr, s);
}

// Part p of the block as a graph, captured the first time: its first stage, so that the card starts while the host launches
// the others. False when the stream cannot capture (the stages then run directly, every later block's too).
bool Dflash2Hook::part_graph(int p, cudaStream_t s) {
    cudaGraphExec_t& g = graph_[p];
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        try {
            part(p, s);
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
            granite::log::warn("granite qwen4exp", "drafter: a graph of its block failed (%s); it runs without graphs", cudaGetErrorString(ci));
            return false;
        }
    }
    return cudaGraphLaunch(g, s) == cudaSuccess;
}

void Dflash2Hook::part(int p, cudaStream_t s) {
    for (int k = p; k <= (p ? w_->meta.layers : 0); ++k) stage(k, s);
}

model::Result Dflash2Hook::draft_begin(int32_t anchor, int64_t pos, int n, const float* logits, int rows, void* stream) {
    pending_ = 0;
    if (!w_) return {model::Status::NotImplemented, "qwen4exp: the session has no drafter"};
    // the block reads the context before it: the rings must hold the position before the anchor's
    if (n < 1 || anchor < 0 || pos < 1 || pos > hi_ || pos - 1 < lo_ || pos + kDfBlock > INT32_MAX) return {};
    const Dflash2Meta& d = w_->meta;
    const cudaStream_t s = (cudaStream_t) stream;
    if (!mask_set_) {   // the mask's rows once, from the target's embedding (in place once the start has run)
        for (int t = 0; t < kDrafts; ++t) ids_h_[t] = d.mask_id;
        cudaMemcpyAsync(b_.ids, ids_h_, (size_t) kDrafts * 4, cudaMemcpyHostToDevice, s);
        embed_rows(w_->embedding, b_.ids, kDrafts, w_->n_embd, b_.mask_x, s);
        if (cudaStreamSynchronize(s) != cudaSuccess)
            return {model::Status::Error, std::string("qwen4exp: the drafter's mask rows: ") + cudaGetErrorString(cudaGetLastError())};
        mask_set_ = true;
    }
    meta_h_[0] = anchor;
    meta_h_[1] = (int32_t) pos;
    for (int t = 0; t < kDfBlock; ++t) meta_h_[2 + 3 * t] = meta_h_[3 + 3 * t] = meta_h_[4 + 3 * t] = (int32_t) (pos + t);
    meta_h_[kMetaFloor] = (int32_t) lo_;
    cudaMemcpyAsync(b_.meta, meta_h_, kMetaWords * 4, cudaMemcpyHostToDevice, s);
    try {
        const DraftHead& h = w_->head;
        if (h.bits == 8) {
            for (int p = 0, start = 0; p < h.parts; ++p) {
                const auto range = draft_range(h, p);
                qk::draft_row_map(logits, w_->n_vocab, rows, range, b_.map + start, s);
                start += range.size();
            }
        }
        for (int p = 0; p < 2; ++p) {
            if (graphs_ && part_graph(p, s)) continue;
            graphs_ = false;
            part(p, s);
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("qwen4exp: the drafter: ") + e.what()};
    }
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        return {model::Status::Error, std::string("qwen4exp: the drafter: ") + cudaGetErrorString(e)};
    pending_ = kDrafts;
    return {};
}

model::Result Dflash2Hook::draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream) {
    n = 0;
    if (!w_) return {model::Status::NotImplemented, "qwen4exp: the session has no drafter"};
    if (pending_ == 0) return {};
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess)
        return {model::Status::Error, std::string("qwen4exp: the drafter: ") + cudaGetErrorString(cudaGetLastError())};
    n = std::min(pending_, max_n);
    int32_t id[kDrafts];
    float share[kDrafts];
    qk::draft_path(*choice_h_, id, share);
    std::copy_n(id, n, ids);
    std::copy_n(share, n, conf);
    pending_ = 0;
    return {};
}

}  // namespace granite::models::qwen4exp
