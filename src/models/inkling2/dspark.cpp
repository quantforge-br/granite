// src/models/inkling2/dspark.cpp - Inkling 2's DSpark drafter (see dspark.hpp). The block reuses the shared kernels (RMS
// norms, Q8_0 MMVQ over q8_1 rows, attn_qk_prepare for the rotary heads and the cache writes, gqa_window_attn with the
// block's shared window, the fused SwiGLU quantize, BF16 MMVF); the mixes, the block's inputs, the recurrence, the pick and
// the folds are in kernels/dspark.cu.
//
// The forward follows vLLM's Inkling 2 DSpark draft (vllm/models/inkling2/nvidia/dspark.py, Apache-2.0, Copyright
// contributors to the vLLM project).
#include "models/inkling2/dspark.hpp"

#include "granite/core/diag.hpp"
#include "granite/core/model_file.hpp"
#include "granite/core/on_device.hpp"
#include "granite/kernels/dense_ops.hpp"
#include "granite/kernels/gqa_attn.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/kernels/nvfp4_planes.hpp"
#include "granite/kernels/pdl.hpp"
#include "granite/kernels/window_gemm.hpp"
#include "granite/kernels/bf16_gemv.hpp"
#include "granite/kernels/row_norm.hpp"
#include "granite/log.hpp"
#include "granite/model/flags.hpp"
#include "granite/models/inkling2/dspark_kernels.hpp"
#include "granite/models/inkling2/kernels.hpp"
#include "granite/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace granite::models::inkling2 {
namespace {

namespace bk = granite::kernels;

constexpr int kE = kWidth;
constexpr int kQ = kHeads * kHeadDim;      // 3072
constexpr int kKV = kKvHeads * kHeadDim;   // 1024
constexpr int kHalfHeads = kHeads / 2;     // a full layer split between two cards: each card's query heads
constexpr int kHalfKv = kKvHeads / 2;      // and key/value groups
constexpr int kQh = kQ / 2;
constexpr int kKVh = kKV / 2;
constexpr int kFrRing = 16;                // positions whose Markov context the ring keeps
constexpr int kSlice = 8;                  // rows of one commit step (MMVQ's widest)
constexpr int kRingExtra = 64;             // a sliding-window layer's ring: its window, a block and a window's rows past it
constexpr int kDumpBlocks = 24;            // blocks --diag-dump writes
constexpr int kFp4Mats = 7;                // a layer's block products in NVFP4 planes: q, k, v, o, gate, up, down

uint64_t q8_bytes(uint64_t rows, uint64_t n_in) { return rows * (n_in / 32) * 34; }

int64_t ring_cells(const DsparkGeometry& d) { return (int64_t) d.window + kRingExtra; }
int64_t full_cells(int64_t context) { return context + kDsBlock; }

bk::RopeSpec rope_of(const DsparkGeometry& d) {
    bk::RopeSpec r;
    r.rot = kHeadDim;
    r.theta = d.rope_base;
    r.scaling.freq_base = d.rope_base;
    return r;
}

// The window gemm's split-K scratch for the block's products: q + k + v, o, gate + up, down
void ws_need(const DsparkGeometry& d, size_t& partial, size_t& tickets) {
    namespace wg = bk::wgemm;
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
    need(kE, {kQ, kKV, kKV}, wg::Epilogue::Store);
    need(kQ, {kE}, wg::Epilogue::Add);
    need(kE, {d.n_ff, d.n_ff}, wg::Epilogue::SwiGLU);
    need(d.n_ff, {kE}, wg::Epilogue::Add);
}

uint64_t dspark_ws_bytes(const DsparkGeometry& d) {
    size_t p = 0, t = 0;
    ws_need(d, p, t);
    return (uint64_t) (std::max<size_t>(p, 1) + std::max<size_t>(t, 1)) * 4;
}

}  // namespace

// ---- weights --------------------------------------------------------------------------------------------------------------

DsparkWeights::~DsparkWeights() {
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* DsparkWeights::mapped(size_t bytes, bool& ok) {
    void* h = nullptr;
    void* d = nullptr;
    if (!ok || cudaHostAlloc(&h, std::max<size_t>(bytes, 16), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    pinned_.push_back(h);
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    return d;
}

void* DsparkWeights::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    allocs_.push_back(p);
    bytes_ += bytes;
    return p;
}

model::Result dspark_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<DsparkWeights>& out) {
    out.reset();
    const DsparkGeometry& d = pack.dspark;
    if (!d.present) return {};
    const Geometry& g = pack.geo;
    auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "inkling2: the drafter: " + e}; };
    // the layout the kernels are built for
    if (d.n_layers != kDsMixes - 1 || d.block != kDsBlock || d.n_head != kHeads || d.n_head_kv != kKvHeads ||
        d.head_dim != kHeadDim || d.markov_rank != kDsRank || d.n_ff <= 0 || d.n_ff % 256 || d.window <= 0 ||
        (int) d.swa.size() != d.n_layers || (int) d.targets.size() != kDsTargets || g.n_embd != kE)
        return fail("a DSpark layout this engine does not run (3 layers of 24 query and 8 key/value heads of 128, a block of 8, "
                    "a rank-256 Markov head, 4 target features)");
    for (int k = 0; k + 1 < kDsTargets; ++k)
        if (d.targets[(size_t) k] < 0 || d.targets[(size_t) k] >= (int) g.visits.size() ||
            (k > 0 && d.targets[(size_t) k] <= d.targets[(size_t) k - 1]))
            return fail("its target visits are not in order within the target's visits");
    if (d.targets.back() != (int) g.visits.size()) return fail("its last target is not the target's final normed state");

    auto w = std::make_unique<DsparkWeights>();
    w->geo = d;
    w->n_vocab = g.n_vocab;
    w->logit_softcap = g.logit_softcap;
    bool ok = true;
    std::string err;
    // a tensor of the drafter to the card (or to mapped host memory): its type and size checked (Pack::source), read as it is
    // or rounded to Q8_0 as it loads
    auto load = [&](const std::string& name, Form form, uint64_t values, bool host = false) -> void* {
        if (!ok) return nullptr;
        core::LoadItem it;
        if (!pack.source(name, form, values, file, it, err)) {
            ok = false;
            return nullptr;
        }
        const uint64_t dst_bytes = form == Form::F32 ? values * 4 : form == Form::Bf16 ? values * 2 : values / 32 * 34;
        void* p = host ? w->mapped(dst_bytes, ok) : w->dev(dst_bytes, ok);
        if (!ok) {
            err = std::string("out of ") + (host ? "pinned host" : "device") + " memory for " + name;
            return nullptr;
        }
        if (host) it.host = (uint8_t*) w->pinned_.back();
        else it.dev = p;
        it.device = device;
        reads.add(it);
        return p;
    };
    auto f32 = [&](const std::string& name, uint64_t n) { return (float*) load(name, Form::F32, n); };
    auto bf16 = [&](const std::string& name, uint64_t n) { return (uint16_t*) load(name, Form::Bf16, n); };
    auto q8 = [&](const std::string& name, uint64_t rows, uint64_t n_in) { return load(name, Form::Q8_0, rows * n_in); };
    w->layer.assign((size_t) d.n_layers, DsparkLayer{});
    for (int l = 0; l < d.n_layers; ++l) {
        DsparkLayer& L = w->layer[(size_t) l];
        const std::string b = "dspark.blk." + std::to_string(l) + ".";
        L.local = d.swa[(size_t) l];
        L.wq = q8(b + "attn_q.weight", kQ, kE);
        L.wk = q8(b + "attn_k.weight", kKV, kE);
        L.wv = q8(b + "attn_v.weight", kKV, kE);
        L.wo = q8(b + "attn_output.weight", kE, kQ);
        L.k_ctx = q8(b + "attn_k_ctx.weight", kKV, kE);
        L.v_ctx = q8(b + "attn_v_ctx.weight", kKV, kE);
        L.gate = q8(b + "ffn_gate.weight", (uint64_t) d.n_ff, kE);
        L.up = q8(b + "ffn_up.weight", (uint64_t) d.n_ff, kE);
        L.down = q8(b + "ffn_down.weight", kE, (uint64_t) d.n_ff);
        L.attn_norm = f32(b + "attn_norm.weight", kE);
        L.post_norm = f32(b + "post_attention_norm.weight", kE);
        L.dflare_norm = f32(b + "dflare_norm.weight", kE);
        L.q_norm = f32(b + "attn_q_norm.weight", kHeadDim);
        L.k_norm = f32(b + "attn_k_norm.weight", kHeadDim);
        L.k_ctx_norm = f32(b + "attn_k_ctx_norm.weight", kHeadDim);
        L.fp4_scale = (float*) w->dev(kFp4Mats * 4, ok);
    }
    w->alpha = f32("dspark.fuse_weight", kDsMixes * kDsTargets);   // the raw weights; finish() softmaxes them in place
    w->mask = f32("dspark.mask_embed", kE);
    w->norm = f32("dspark.norm.weight", kE);
    w->markov_norm = f32("dspark.markov.dflare_norm.weight", kE);
    {   // the Markov head's token rows on GPU0 VRAM (103 MB BF16, zero PCIe overhead per draft step)
        const uint64_t n = (uint64_t) g.n_vocab * kDsRank;
        w->w1 = (uint16_t*) load("dspark.markov.w1.weight", Form::Bf16, n, false);
    }
    w->rnn_w = bf16("dspark.markov.rnn.weight", (uint64_t) kDsRnn * (2 * kDsRank + 2 * kE));
    w->rnn_b = f32("dspark.markov.rnn.bias", kDsRnn);
    w->out_w = bf16("dspark.markov.out.weight", (uint64_t) kE * kDsRank);
    w->out_b = f32("dspark.markov.out.bias", kE);
    if (!ok) return fail(err);
    w->w_sp = (uint16_t*) w->dev((size_t) kDsRnn * 2 * kDsRank * 2, ok);
    w->w_h = (uint16_t*) w->dev((size_t) kDsRnn * kE * 2, ok);
    w->w_f = (uint16_t*) w->dev((size_t) kDsRnn * kE * 2, ok);
    w->fold = w->dev(q8_bytes((uint64_t) g.n_vocab, kDsRank), ok);
    w->fold_b = (float*) w->dev((size_t) g.n_vocab * 4, ok);
    w->fold_bp = (float*) w->dev((size_t) dspark_screen_rows(g.n_vocab) * 4, ok);
    w->head_sc = w->dev(dspark_screen_bytes(kE, g.n_vocab), ok);
    w->fold_sc = w->dev(dspark_screen_bytes(kDsRank, g.n_vocab), ok);
    if (!ok) return fail("out of device memory");
    granite::log::info("granite inkling2", "drafter: DSpark, %d layers reading target visits %d, %d, %d, %.2f GiB on CUDA%d (NVFP4 block products, Q8_0 context projections, the screen's copies, "
                      "%.0f MB Markov token rows on CUDA%d)",
                      d.n_layers, d.targets[0], d.targets[1], d.targets[2], (double) w->bytes() / (double) (1ull << 30), device,
                      (double) g.n_vocab * kDsRank * 2 / 1e6, device);
    out = std::move(w);
    return {};
}

model::Result DsparkWeights::finish(const void* head_q8, const void* emb, bool emb_q8, const float* en, void* stream) {
    head = head_q8;
    embedding = emb;
    embed_q8 = emb_q8;
    embed_norm = en;
    if (finished_) return {};
    const cudaStream_t s = (cudaStream_t) stream;
    float raw[kDsMixes * kDsTargets], al[kDsMixes * kDsTargets];
    if (cudaMemcpy(raw, alpha, sizeof(raw), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "inkling2: the drafter's fuse weights cannot be read"};
    for (int j = 0; j < kDsMixes; ++j) {   // softmax over the targets, in double
        double m = raw[j * kDsTargets], z = 0;
        for (int k = 1; k < kDsTargets; ++k) m = std::max(m, (double) raw[j * kDsTargets + k]);
        for (int k = 0; k < kDsTargets; ++k) z += std::exp((double) raw[j * kDsTargets + k] - m);
        for (int k = 0; k < kDsTargets; ++k) al[j * kDsTargets + k] = (float) (std::exp((double) raw[j * kDsTargets + k] - m) / z);
    }
    cudaMemcpyAsync(alpha, al, sizeof(al), cudaMemcpyHostToDevice, s);
    try {
        dspark_split_rnn(rnn_w, w_sp, w_h, w_f, s);
        dspark_fold(head, n_vocab, out_w, out_b, fold, fold_b, s);
        dspark_screen_pack(head, kE, n_vocab, head_sc, s);
        dspark_screen_pack(fold, kDsRank, n_vocab, fold_sc, s);
        dspark_screen_order(fold_b, n_vocab, fold_bp, s);
        // the block's products rounded from their Q8_0 to NVFP4 planes in place (the planes are shorter), through a copy of
        // each: the drafts' precision only, every draft is verified exactly; about half the bytes a block reads
        const uint64_t ff = (uint64_t) geo.n_ff;
        void* tmp = nullptr;
        if (cudaMalloc(&tmp, q8_bytes(ff, kE)) != cudaSuccess) throw std::runtime_error("out of device memory rounding its products");
        for (DsparkLayer& L : layer) {
            const struct { void* w; uint64_t rows, K; } m[kFp4Mats] = {
                {L.wq, kQ, kE}, {L.wk, kKV, kE}, {L.wv, kKV, kE}, {L.wo, kE, kQ}, {L.gate, ff, kE}, {L.up, ff, kE}, {L.down, kE, ff}};
            for (int i = 0; i < kFp4Mats; ++i) {
                cudaMemcpyAsync(tmp, m[i].w, q8_bytes(m[i].rows, m[i].K), cudaMemcpyDeviceToDevice, s);
                bk::nvfp4p::from_q8(tmp, (int64_t) m[i].rows, (int64_t) m[i].K, m[i].w, L.fp4_scale + i, s);
            }
        }
        const cudaError_t e = cudaStreamSynchronize(s);
        cudaFree(tmp);
        if (e != cudaSuccess) throw std::runtime_error("rounding its products failed");
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: the drafter: ") + e.what()};
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) return {model::Status::Error, "inkling2: the drafter's folds failed"};
    // the projection as loaded is no longer read: its split columns are
    allocs_.erase(std::find(allocs_.begin(), allocs_.end(), (void*) rnn_w));
    cudaFree(rnn_w);
    bytes_ -= (uint64_t) kDsRnn * (2 * kDsRank + 2 * kE) * 2;
    rnn_w = nullptr;
    finished_ = true;
    return {};
}

DsHead DsparkWeights::head_args() const {
    DsHead h;
    h.head = head;
    h.fold = fold;
    h.fold_b = fold_b;
    h.fold_bp = fold_bp;
    h.head_sc = head_sc;
    h.fold_sc = fold_sc;
    h.n_vocab = n_vocab;
    h.cap = logit_softcap;
    return h;
}

namespace {

constexpr size_t kSplitStepBytes = 4u << 20;   // the bytes of each half a step of split_cells_down/up stages in host memory

// [0, cells) in steps of at most kSplitStepBytes of a half: f(first cell, cells) until one fails
template<class F> bool split_steps(size_t cell_b, int64_t cells, F f) {
    const int64_t step = (int64_t) std::max<size_t>(1, kSplitStepBytes / cell_b);
    for (int64_t c = 0; c < cells; c += step)
        if (!f(c, std::min(step, cells - c))) return false;
    return true;
}

// The canonical bytes [at, at + n) of cells laid out as a cell_b-byte main-card part then a cell_b-byte peer part, in
// pieces: f(offset into the n bytes, peer part, offset into that part's run, bytes)
template<class F> void split_pieces(size_t cell_b, size_t at, size_t n, F f) {
    for (size_t done = 0; done < n;) {
        const size_t in_cell = (at + done) % (2 * cell_b);
        const bool hi = in_cell >= cell_b;
        const size_t sub = hi ? in_cell - cell_b : in_cell;
        const size_t take = std::min(n - done, cell_b - sub);
        f(done, hi, (at + done) / (2 * cell_b) * cell_b + sub, take);
        done += take;
    }
}

constexpr uint64_t kPeerSpare = 1024ull << 20;   // what a split leaves the peer beyond `peer_keep`: the card spare the
                                                 // model's memory check keeps

// the peer's device bytes of a split drafter: each full layer's second half and that half's attention
uint64_t split_peer_bytes(const DsparkGeometry& d, int64_t context) {
    uint64_t n = (uint64_t) kDsBlock * kQh * 4 +
                 bk::gqa_decode_scratch_floats(std::max(ring_cells(d), full_cells(context)), kDsBlock, kHalfHeads, kHeadDim) * 4;
    for (int l = 0; l < d.n_layers; ++l)
        if (!d.swa[(size_t) l]) n += 2ull * (uint64_t) full_cells(context) * (kKVh + (kKVh / 64) * 2);
    return n;
}

// waits for both streams whatever either returns, so no copy that touches a step's staging outlives the step
bool sync_both(int dev1, cudaStream_t s0, cudaStream_t s1) {
    const bool ok0 = cudaStreamSynchronize(s0) == cudaSuccess;
    core::OnDevice on(dev1);
    const bool ok1 = cudaStreamSynchronize(s1) == cudaSuccess;
    return ok0 && ok1;
}

}  // namespace

bool split_cells_down(const void* d0, const void* d1, int dev1, void* s0, void* s1, size_t cell_b, int64_t cells,
                      core::ConversationBuffer& to) {
    const cudaStream_t st0 = (cudaStream_t) s0, st1 = (cudaStream_t) s1;
    std::vector<uint8_t> h0, h1;
    return split_steps(cell_b, cells, [&](int64_t c0, int64_t nc) {
        const size_t off = (size_t) c0 * cell_b, len = (size_t) nc * cell_b;
        h0.resize(len);
        h1.resize(len);
        bool queued = cudaMemcpyAsync(h0.data(), static_cast<const uint8_t*>(d0) + off, len, cudaMemcpyDeviceToHost, st0) == cudaSuccess;
        if (queued) {
            core::OnDevice on(dev1);
            queued = cudaMemcpyAsync(h1.data(), static_cast<const uint8_t*>(d1) + off, len, cudaMemcpyDeviceToHost, st1) == cudaSuccess;
        }
        // both streams drained even when a copy failed to queue: none may outlive the staging
        const bool done = sync_both(dev1, st0, st1);
        if (!queued || !done) return false;
        return to.visit(2 * off, 2 * len, [&](uint8_t* p, size_t n, size_t at) {
            split_pieces(cell_b, at - 2 * off, n, [&](size_t done, bool hi, size_t from, size_t take) {
                std::memcpy(p + done, (hi ? h1.data() : h0.data()) + from, take);
            });
            return true;
        });
    });
}

bool split_cells_up(void* d0, void* d1, int dev1, void* s0, void* s1, size_t cell_b, int64_t cells,
                    const core::ConversationBuffer& from) {
    const cudaStream_t st0 = (cudaStream_t) s0, st1 = (cudaStream_t) s1;
    std::vector<uint8_t> h0, h1;
    return split_steps(cell_b, cells, [&](int64_t c0, int64_t nc) {
        const size_t off = (size_t) c0 * cell_b, len = (size_t) nc * cell_b;
        h0.resize(len);
        h1.resize(len);
        if (!from.visit(2 * off, 2 * len, [&](const uint8_t* p, size_t n, size_t at) {
                split_pieces(cell_b, at - 2 * off, n, [&](size_t done, bool hi, size_t to, size_t take) {
                    std::memcpy((hi ? h1.data() : h0.data()) + to, p + done, take);
                });
                return true;
            }))
            return false;
        // a copy from pageable memory may return before its bytes land: each half on its card's stream, both synced
        // before the staging is reused or the caller reads the cells
        bool queued = cudaMemcpyAsync(static_cast<uint8_t*>(d0) + off, h0.data(), len, cudaMemcpyHostToDevice, st0) == cudaSuccess;
        if (queued) {
            core::OnDevice on(dev1);
            queued = cudaMemcpyAsync(static_cast<uint8_t*>(d1) + off, h1.data(), len, cudaMemcpyHostToDevice, st1) == cudaSuccess;
        }
        // both streams drained even when a copy failed to queue: none may outlive the staging or land after the call
        const bool done = sync_both(dev1, st0, st1);
        return queued && done;
    });
}

uint64_t dspark_tap_bytes(int tap_rows) { return 4ull * (uint64_t) std::max(tap_rows, kSlice) * kE * 4; }

uint64_t dspark_session_bytes(const Pack& pack, int64_t context) {
    const DsparkGeometry& d = pack.dspark;
    if (!d.present) return 0;
    const uint64_t E = kE, V = (uint64_t) pack.geo.n_vocab, ff = (uint64_t) d.n_ff, R = kDsBlock;
    uint64_t n = 3 * kSlice * E * 4 + kFrRing * E * 4 + 2 * kSlice * kKV * 4 + 64;        // a commit step's rows
    n += bk::native_q8_1_bytes(kE, kSlice);
    for (int l = 0; l < d.n_layers; ++l)                                           // ring layers: fp16; full layers: int8 g64
        n += d.swa[(size_t) l]
                 ? 2ull * (uint64_t) ring_cells(d) * kKV * 2
                 : 2ull * (uint64_t) full_cells(context) * (kKV + (kKV / 64) * 2);
    n += (2 * R * E + 3 * R * kQ) * 4;                                             // the block's rows
    n += 2 * bk::wgemm::act_bytes((int64_t) std::max<uint64_t>(ff, kQ)) + dspark_ws_bytes(d) + 1024;   // the window gemm's
    n += bk::gqa_decode_scratch_floats(std::max(ring_cells(d), full_cells(context)), kDsBlock, kHeads, kHeadDim) * 4;
    n += ((uint64_t) kDsDrafts * dspark_screen_rows((int64_t) V) + (uint64_t) kDsDrafts * kDsRnn + kDsRnn + 3 * kDsRank) * 4;   // the head's
    n += bk::native_q8_1_bytes(kE, kDsDrafts) + bk::native_q8_1_bytes(kDsRank, kDsDrafts) + dspark_head_scratch_bytes((int64_t) V) + 1024;
    return n;
}

// ---- the session's hook ---------------------------------------------------------------------------------------------------

DsparkHook::~DsparkHook() {
    for (cudaGraphExec_t g : g_stage_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaGraphExec_t g : g_head_)
        if (g) cudaGraphExecDestroy(g);
    if (dump_) {
        granite::log::info("granite inkling2", "--diag-dump: %lld drafts, %lld screened picks differ from the exact head's",
                          (long long) dump_drafts_, (long long) dump_differ_);
        std::fclose(dump_);
    }
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    if (q_sent_) cudaEventDestroy(q_sent_);
    if (peer_ >= 0) {
        core::OnDevice on(peer_);
        if (peer_st_) {
            cudaStreamSynchronize(peer_st_);
            cudaStreamDestroy(peer_st_);
        }
        if (o_sent_) cudaEventDestroy(o_sent_);
        for (void* p : peer_allocs_) cudaFree(p);
    }
}

void* DsparkHook::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

void* DsparkHook::peer_dev(size_t bytes, bool& ok) {
    core::OnDevice on(peer_);
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    peer_allocs_.push_back(p);
    return p;
}

bool DsparkHook::init(const DsparkWeights* w, const Geometry& g, int64_t context, int tap_rows, float* tap, const std::string& dump,
                      int peer, uint64_t peer_keep, std::string& err) {
    if (!w) return true;
    const DsparkGeometry& d = w->geo;
    if (peer >= 0) {   // the peer's half only out of what the model's memory check did not set aside on that card
        const uint64_t need = split_peer_bytes(d, context);
        size_t fb = 0, tb = 0;
        {
            core::OnDevice on(peer);
            if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) fb = 0;
        }
        if (need + peer_keep + kPeerSpare > fb) {
            granite::log::info("granite inkling2", "drafter: its full layer stays whole on the first card (the second card has %llu MiB "
                              "free, its half needs %llu MiB beside %llu MiB kept)", (unsigned long long) (fb >> 20),
                              (unsigned long long) (need >> 20), (unsigned long long) ((peer_keep + kPeerSpare) >> 20));
            peer = -1;
        }
    }
    peer_ = peer;
    const size_t E = kE, V = (size_t) w->n_vocab, ff = (size_t) d.n_ff, R = kDsBlock;
    bool ok = true;
    auto f = [&](size_t n) { return (float*) dev(n * 4, ok); };
    tap_rows_ = std::max(tap_rows, kSlice);
    context_ = context;
    slot_.assign(g.visits.size(), -1);
    for (int k = 0; k + 1 < kDsTargets; ++k) slot_[(size_t) d.targets[(size_t) k]] = k;
    tap_ = tap;
    mix_ = f(3 * kSlice * E);
    fr_ = f(kFrRing * E);
    pos3_ = (int32_t*) dev(kSlice * 3 * 4, ok);
    ring_bounds_ = (int32_t*) dev(2 * 4, ok);
    if (ok) {
        const int32_t rb[2] = {0, (int32_t) ring_cells(d)};
        if (cudaMemcpy(ring_bounds_, rb, sizeof(rb), cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }
    kb_ = f(kSlice * kKV);
    vb_ = f(kSlice * kKV);
    act_ = dev(bk::native_q8_1_bytes(kE, kSlice), ok);
    cache_.assign((size_t) d.n_layers, Cache{});
    for (int l = 0; l < d.n_layers; ++l) {
        Cache& c = cache_[(size_t) l];
        c.ring = d.swa[(size_t) l];
        c.cap = c.ring ? ring_cells(d) : full_cells(context);
        if (c.ring) {
            c.k = (uint16_t*) dev((size_t) c.cap * kKV * 2, ok);
            c.v = (uint16_t*) dev((size_t) c.cap * kKV * 2, ok);
        } else if (split(c)) {
            c.q8.k = (int8_t*) dev((size_t) c.cap * kKVh, ok);
            c.q8.v = (int8_t*) dev((size_t) c.cap * kKVh, ok);
            c.q8.ks = (uint16_t*) dev((size_t) c.cap * (kKVh / 64) * 2, ok);
            c.q8.vs = (uint16_t*) dev((size_t) c.cap * (kKVh / 64) * 2, ok);
            c.q8b.k = (int8_t*) peer_dev((size_t) c.cap * kKVh, ok);
            c.q8b.v = (int8_t*) peer_dev((size_t) c.cap * kKVh, ok);
            c.q8b.ks = (uint16_t*) peer_dev((size_t) c.cap * (kKVh / 64) * 2, ok);
            c.q8b.vs = (uint16_t*) peer_dev((size_t) c.cap * (kKVh / 64) * 2, ok);
        } else {
            c.q8.k = (int8_t*) dev((size_t) c.cap * kKV, ok);
            c.q8.v = (int8_t*) dev((size_t) c.cap * kKV, ok);
            c.q8.ks = (uint16_t*) dev((size_t) c.cap * (kKV / 64) * 2, ok);
            c.q8.vs = (uint16_t*) dev((size_t) c.cap * (kKV / 64) * 2, ok);
        }
    }
    x_ = f(R * E);
    h_ = f(R * E);
    q_ = f(R * kQ);
    qr_ = f(R * kQ);
    attn_ = f(R * kQ);
    act_a_ = dev(bk::wgemm::act_bytes(kQ), ok);
    act_h_ = dev(bk::wgemm::act_bytes((int64_t) ff), ok);
    {
        size_t pf = 0, tk = 0;
        ws_need(d, pf, tk);
        ws_.partial = f(std::max<size_t>(pf, 1));
        ws_.tickets = (int32_t*) dev(std::max<size_t>(tk, 1) * 4, ok);   // zeroed by dev()
        ws_.partial_floats = pf;
        ws_.tickets_n = tk;
    }
    pos3b_ = (int32_t*) dev(R * 3 * 4, ok);
    att_cells_ = std::max(ring_cells(d), full_cells(context));
    att_scr_ = f(bk::gqa_decode_scratch_floats(att_cells_, kDsBlock, kHeads, kHeadDim));
    if (peer_ >= 0) {
        hs_ = f(R * (kQ + 2 * kKV));
        att_h_ = f(2 * R * kQh);
        q1_ = (float*) peer_dev(R * kQh * 4, ok);
        att_scr1_ = (float*) peer_dev(bk::gqa_decode_scratch_floats(att_cells_, kDsBlock, kHalfHeads, kHeadDim) * 4, ok);
        if (ok && cudaEventCreateWithFlags(&q_sent_, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (ok) {
            core::OnDevice on(peer_);
            if (cudaStreamCreateWithFlags(&peer_st_, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&o_sent_, cudaEventDisableTiming) != cudaSuccess)
                ok = false;
        }
    }
    approx_ = f((size_t) kDsDrafts * dspark_screen_rows((int64_t) V));
    hq_ = dev(bk::native_q8_1_bytes(kE, kDsDrafts), ok);
    ctx_h_ = f((size_t) kDsDrafts * kDsRnn);
    ctx_f_ = f(kDsRnn);
    state_ = f(2 * kDsRank);
    latent_ = f(kDsRank);
    lat_q_ = dev(bk::native_q8_1_bytes(kDsRank, kDsDrafts), ok);
    head_scr_ = dev(dspark_head_scratch_bytes((int64_t) V), ok);
    prev_ = (int32_t*) dev(4, ok);
    w1_row_ = (uint16_t*) dev(kDsRank * 2, ok);
    ids_d_ = (int32_t*) dev(kDsBlock * 4, ok);
    conf_d_ = f(kDsBlock);
    frc_ = f(E);
    meta_d_ = (int32_t*) dev(2 * 4, ok);
    if (ok && cudaMallocHost((void**) &meta_h_, 2 * 4) != cudaSuccess) ok = false;
    if (meta_h_) pinned_.push_back(meta_h_);
    if (ok && (cudaMallocHost((void**) &ids_h_, kDsBlock * 4) != cudaSuccess ||
               cudaMallocHost((void**) &conf_h_, kDsBlock * 4) != cudaSuccess))
        ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (conf_h_) pinned_.push_back(conf_h_);
    if (!dump.empty()) {
        dump_logits_ = f((size_t) kDsDrafts * V);
        const std::string path = dump + "/dspark.bin";
        dump_ = std::fopen(path.c_str(), "wb");
        if (!dump_) granite::log::warn("granite inkling2", "--diag-dump: cannot write %s", path.c_str());
    }
    if (!ok) {
        err = "out of device memory for the drafter";
        return false;
    }
    w_ = w;
    return true;
}

int DsparkHook::slot_of_visit(int visit) const {
    return w_ && visit >= 0 && visit < (int) slot_.size() ? slot_[(size_t) visit] : -1;
}

void DsparkHook::commit(const int32_t* pos_d, int rows, void* stream, int row0) {
    if (!w_ || rows <= 0) return;
    const DsparkGeometry& d = w_->geo;
    DsMixArgs ma;
    ma.alpha = w_->alpha;
    for (int l = 0; l < d.n_layers; ++l) ma.norm[l] = w_->layer[(size_t) l].dflare_norm;
    ma.norm[kDsMixes - 1] = w_->markov_norm;
    ma.eps = d.rms_eps;
    const bk::RopeSpec rope = rope_of(d);
    for (int r0 = 0; r0 < rows; r0 += kSlice) {
        const int n = std::min(kSlice, rows - r0);
        dspark_mix(tap_ + (size_t) (row0 + r0) * kE, (int64_t) tap_rows_ * kE, n, ma, mix_, (int64_t) kSlice * kE, pos_d + r0, fr_, kFrRing,
                   pos3_, stream);
        for (int l = 0; l < d.n_layers; ++l) {
            const DsparkLayer& L = w_->layer[(size_t) l];
            const Cache& c = cache_[(size_t) l];
            bk::native_quantize_q8_1(mix_ + (size_t) l * kSlice * kE, act_, kE, n, stream);
            bk::native_q8_0_mmvq(L.k_ctx, act_, kb_, kE, kKV, n, stream);
            bk::native_q8_0_mmvq(L.v_ctx, act_, vb_, kE, kKV, n, stream);
            if (split(c)) store_split(c, L.k_ctx_norm, kb_, vb_, hs_, pos3_, n, pos_d + r0, stream);
            else
                bk::attn_qk_prepare(nullptr, kb_, vb_, nullptr, L.k_ctx_norm, d.rms_eps, rope, pos3_, n, 0, kKvHeads, nullptr, c.k, c.v,
                                    0, stream, kHeadDim, false, c.cap, pos_d + r0, c.q8);
        }
    }
}

void DsparkHook::commit_prompt(const int32_t* pos_d, int rows, granite::prefill::mmq::Context& mmq, const PromptScratch& s,
                               void* stream) {
    if (!w_ || rows <= 0) return;
    if (rows <= kSlice) {
        commit(pos_d, rows, stream);
        return;
    }
    namespace pm = granite::prefill::mmq;
    const DsparkGeometry& d = w_->geo;
    DsMixArgs ma;
    ma.alpha = w_->alpha;
    for (int l = 0; l < d.n_layers; ++l) ma.norm[l] = w_->layer[(size_t) l].dflare_norm;
    ma.norm[kDsMixes - 1] = w_->markov_norm;
    ma.eps = d.rms_eps;
    const bk::RopeSpec rope = rope_of(d);
    dspark_mix(tap_, (int64_t) tap_rows_ * kE, rows, ma, s.mix, (int64_t) rows * kE, pos_d, fr_, kFrRing, s.pos3, stream);
    for (int l = 0; l < d.n_layers; ++l) {
        const DsparkLayer& L = w_->layer[(size_t) l];
        const Cache& c = cache_[(size_t) l];
        // A sliding-window layer only keeps its last c.cap cells; older rows of the chunk would be overwritten.
        const int keep = c.ring ? (int) std::min<int64_t>(rows, c.cap) : rows;
        const int r0 = rows - keep;
        const float* mix_l = s.mix + ((size_t) l * rows + r0) * kE;
        pm::quantize(mix_l, nullptr, s.xq, 8, kE, kE, keep, stream);
        pm::Product p;
        p.type = 8;
        p.w_rows = kKV;
        p.w_cols = kE;
        p.expert_bytes = pm::matrix_bytes(8, kKV, kE);
        p.n = 1;
        p.xq = s.xq;
        p.bounds = keep == rows ? s.bounds : ring_bounds_;
        p.ids = s.ident;
        p.total_rows = keep;
        p.max_rows = keep;
        p.ld_dst = kKV;
        p.w = static_cast<const uint8_t*>(L.k_ctx);
        p.dst = s.kb;
        mmq.run(p, stream);
        p.w = static_cast<const uint8_t*>(L.v_ctx);
        p.dst = s.vb;
        mmq.run(p, stream);
        if (split(c)) store_split(c, L.k_ctx_norm, s.kb, s.vb, s.halves, s.pos3 + (size_t) r0 * 3, keep, pos_d + r0, stream);
        else
            bk::attn_qk_prepare(nullptr, s.kb, s.vb, nullptr, L.k_ctx_norm, d.rms_eps, rope, s.pos3 + (size_t) r0 * 3, keep, 0,
                                kKvHeads, nullptr, c.k, c.v, 0, stream, kHeadDim, false, c.cap, pos_d + r0, c.q8);
    }
}

void DsparkHook::store_split(const Cache& c, const float* k_norm, float* kb, float* vb, float* hs, const int32_t* pos3, int n,
                             const int32_t* pos_d, void* stream) {
    const DsparkGeometry& d = w_->geo;
    const size_t half = (size_t) n * kKVh;
    DsHalves h;
    h.n = 2;
    h.whole[0] = kb;
    h.front[0] = hs;
    h.back[0] = hs + half;
    h.width[0] = kKV;
    h.whole[1] = vb;
    h.front[1] = hs + 2 * half;
    h.back[1] = hs + 3 * half;
    h.width[1] = kKV;
    dspark_halves_split(h, n, stream);
    for (int b = 0; b < 2; ++b)
        bk::attn_qk_prepare(nullptr, b ? h.back[0] : h.front[0], b ? h.back[1] : h.front[1], nullptr, k_norm, d.rms_eps, rope_of(d), pos3,
                            n, 0, kHalfKv, nullptr, c.k, c.v, 0, stream, kHeadDim, false, c.cap, pos_d, b ? c.q8b : c.q8);
}

void DsparkHook::note(int64_t pos0, int rows) {
    if (!w_ || rows <= 0) return;
    if (pos0 > hi_ || pos0 + rows < lo_) lo_ = pos0;   // a gap or a jump back: the record starts again at this run
    else lo_ = std::min(lo_, pos0);
    hi_ = pos0 + rows;
    if (dump_) {   // 'C', pos0, rows, then each row's four features
        std::vector<float> h((size_t) kDsTargets * rows * kE), row((size_t) kDsTargets * kE);
        cudaDeviceSynchronize();
        for (int k = 0; k < kDsTargets; ++k)
            cudaMemcpy(h.data() + (size_t) k * rows * kE, tap(k), (size_t) rows * kE * 4, cudaMemcpyDeviceToHost);
        const int32_t n = rows;
        std::fputc('C', dump_);
        std::fwrite(&pos0, 8, 1, dump_);
        std::fwrite(&n, 4, 1, dump_);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < kDsTargets; ++k) std::memcpy(&row[(size_t) k * kE], &h[((size_t) k * rows + r) * kE], kE * 4);
            std::fwrite(row.data(), 4, row.size(), dump_);
        }
    }
}

// The block's stage k (0 .. layers): the post-attention half of layer k - 1 (k > 0), then the pre-attention half of layer k
// (k < layers) or the final norm and the head's `n` drafts (k = layers). Everything a stage reads of the block's anchor and
// position is on the device (meta_d_), so a stage is captured once and replayed.
void DsparkHook::stage(int k, int n, void* stream) {
    bk::PdlScope pdl(true);   // each kernel may start while the one before it finishes: a product stages its first weights
    const DsparkWeights& w = *w_;
    const DsparkGeometry& d = w.geo;
    if (k == 0)
        dspark_block_inputs(w.embedding, w.embed_q8, meta_d_, w.embed_norm, d.rms_eps, w.mask, kDsBlock, x_, pos3b_, prev_, state_, fr_,
                            kFrRing, frc_, w.w1, w1_row_, stream);
    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };
    if (k > 0) {   // x += o attn; x += down(silu(gate z) * up z), z = post_norm(x)
        const DsparkLayer& L = w.layer[(size_t) k - 1];
        const float* sc = L.fp4_scale;
        if (split(cache_[(size_t) k - 1])) {   // the two cards' heads (attend_split) side by side again
            DsHalves h;
            h.n = 1;
            h.whole[0] = attn_;
            h.front[0] = att_h_;
            h.back[0] = att_h_ + (size_t) kDsBlock * kQh;
            h.width[0] = kQ;
            dspark_halves_join(h, kDsBlock, stream);
        }
        wg::pack(attn_, kQ, kQ, kDsBlock, act_a_, stream);
        wg::Call o;
        o.K = kQ;
        o.epi = wg::Epilogue::Add;
        o.m[0] = mat(L.wo, kE, sc + 3, x_, kE);
        wg::gemm(o, act_a_, kDsBlock, ws_, stream);
        wg::norm_pack(x_, L.post_norm, d.rms_eps, kE, kDsBlock, act_a_, stream);
        wg::Call gu;
        gu.K = kE;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
        gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
        gu.act_out = act_h_;
        wg::gemm(gu, act_a_, kDsBlock, ws_, stream);
        wg::Call dn;
        dn.K = d.n_ff;
        dn.epi = wg::Epilogue::Add;
        dn.m[0] = mat(L.down, kE, sc + 6, x_, kE);
        wg::gemm(dn, act_h_, kDsBlock, ws_, stream);
    }
    if (k < d.n_layers) {
        const DsparkLayer& L = w.layer[(size_t) k];
        const Cache& c = cache_[(size_t) k];
        const float* sc = L.fp4_scale;
        wg::norm_pack(x_, L.attn_norm, d.rms_eps, kE, kDsBlock, act_a_, stream);
        wg::Call qkv;
        qkv.K = kE;
        qkv.n = 3;
        qkv.m[0] = mat(L.wq, kQ, sc + 0, q_, kQ);
        qkv.m[1] = mat(L.wk, kKV, sc + 1, kb_, kKV);
        qkv.m[2] = mat(L.wv, kKV, sc + 2, vb_, kKV);
        wg::gemm(qkv, act_a_, kDsBlock, ws_, stream);
        if (!split(c)) {
            bk::attn_qk_prepare(q_, kb_, vb_, L.q_norm, L.k_norm, d.rms_eps, rope_of(d), pos3b_, kDsBlock, kHeads, kKvHeads, qr_, c.k,
                                c.v, 0, stream, kHeadDim, false, c.cap, meta_d_ + 1, c.q8);
            return;
        }
        // the first half of the heads and groups stays here (queries into qr_), the second goes to the peer (q1_, q8b)
        const size_t qh = (size_t) kDsBlock * kQh, kh = (size_t) kDsBlock * kKVh;
        DsHalves h;
        h.n = 3;
        float* const whole[3] = {q_, kb_, vb_};
        float* const front[3] = {hs_, hs_ + 2 * qh, hs_ + 2 * qh + 2 * kh};
        const size_t part[3] = {qh, kh, kh};
        const int width[3] = {kQ, kKV, kKV};
        for (int m = 0; m < 3; ++m) {
            h.whole[m] = whole[m];
            h.front[m] = front[m];
            h.back[m] = front[m] + part[m];
            h.width[m] = width[m];
        }
        dspark_halves_split(h, kDsBlock, stream);
        for (int b = 0; b < 2; ++b) {
            const auto half = [&](int m) { return b ? h.back[m] : h.front[m]; };
            bk::attn_qk_prepare(half(0), half(1), half(2), L.q_norm, L.k_norm, d.rms_eps, rope_of(d), pos3b_, kDsBlock, kHalfHeads, kHalfKv,
                                b ? q1_ : qr_, c.k, c.v, 0, stream, kHeadDim, false, c.cap, meta_d_ + 1, b ? c.q8b : c.q8);
        }
        return;
    }
    bk::rms_norm_rows(x_, w.norm, kDsBlock, kE, d.rms_eps, h_, stream);
    // the head: the screen's head term of the draft rows (block rows 1..n), the recurrence's hidden and context terms
    const float* hd = h_ + kE;
    const DsHead head = w.head_args();
    bk::native_quantize_q8_1(hd, hq_, kE, n, stream);
    dspark_head_base(head, hq_, n, approx_, stream);
    bk::bf16_gemv_fp32_mmvf_multi(hd, kE, w.w_h, ctx_h_, kDsRnn, kE, kDsRnn, n, stream);
    bk::bf16_gemv_fp32_mmvf_multi(frc_, kE, w.w_f, ctx_f_, kDsRnn, kE, kDsRnn, 1, stream);
    for (int i = 0; i < n; ++i) {
        dspark_markov_step(ctx_h_ + (size_t) i * kDsRnn, ctx_f_, w.rnn_b, w.w_sp, w1_row_, state_ + (i & 1) * kDsRank,
                           state_ + ((i + 1) & 1) * kDsRank, latent_, stream);
        void* lq = static_cast<char*>(lat_q_) + (size_t) i * bk::native_q8_1_bytes(kDsRank, 1);
        bk::native_quantize_q8_1(latent_, lq, kDsRank, 1, stream);
        if (dump_ && dumped_ < kDumpBlocks) dspark_head_exact(head, hq_, lq, i, dump_logits_ + (size_t) i * w.n_vocab, stream);
        dspark_head_pick(head, hq_, lq, approx_, i, head_scr_, prev_, ids_d_, conf_d_, w.w1, w1_row_, stream);
    }
    cudaMemcpyAsync(ids_h_, ids_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    cudaMemcpyAsync(conf_h_, conf_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
}

// Stage k as a graph: captured the first time, then launched. False when the stream cannot capture (the stage then ran
// directly, and every later block runs its stages directly).
bool DsparkHook::stage_graph(int k, int n, void* stream) {
    cudaGraphExec_t& g = k < w_->geo.n_layers ? g_stage_[k] : g_head_[n];
    const cudaStream_t st = (cudaStream_t) stream;
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        stage(k, n, stream);
        const cudaError_t ce = cudaStreamEndCapture(st, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            g = nullptr;
            granite::log::warn("granite inkling2", "drafter: a graph of its block failed (%s); it runs without graphs", cudaGetErrorString(ci));
            return false;
        }
    }
    return cudaGraphLaunch(g, st) == cudaSuccess;
}

model::Result DsparkHook::draft_begin(int32_t anchor, int64_t pos, int n, void* stream) {
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    pending_ = 0;
    n = std::min(n, kDsDrafts);
    // the Markov head's context is the row before the anchor's: kept for the last kFrRing positions run
    if (n < 1 || pos < 1 || pos - 1 >= hi_ || pos - 1 < std::max(lo_, hi_ - kFrRing) || pos + kDsBlock > full_cells(context_))
        return {};
    const DsparkGeometry& d = w_->geo;
    meta_h_[0] = anchor;
    meta_h_[1] = (int32_t) pos;
    cudaMemcpyAsync(meta_d_, meta_h_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, (cudaStream_t) stream);
    // the stages captured as graphs (not with --diag-dump, whose head writes more); the attention between them runs
    // directly: its window follows the position
    if (dump_ || !stream) graphs_ = false;
    try {
        for (int k = 0; k <= d.n_layers; ++k) {
            if (k > 0) {
                const Cache& c = cache_[(size_t) k - 1];
                // a sliding-window layer sees its window before the block, the full one every position, and both the block
                const int64_t window = c.ring ? (int64_t) d.window + 1 : pos + kDsBlock;
                // the splits from the cells the block reads, not from the scratch's capacity (this call is not captured): a
                // short context runs few splits; the drafts only shape the speed
                const int64_t cells = std::min(att_cells_, pos + kDsBlock - std::max<int64_t>(0, pos - window + 1) + 64);
                if (split(c)) attend_split(c, pos, window, cells, stream);
                else
                    bk::gqa_window_attn(qr_, c.k, c.v, kHeads, kKvHeads, kHeadDim, pos, kDsBlock, pos + kDsBlock, window, c.cap, att_scr_,
                                        cells, attn_, stream, true, c.q8);
            }
            if (!graphs_ || !stage_graph(k, n, stream)) {
                graphs_ = false;
                stage(k, n, stream);
            }
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: the drafter: ") + e.what()};
    }
    pending_ = n;
    block_pos_ = pos;
    block_anchor_ = anchor;
    return {};
}

void DsparkHook::attend_split(const Cache& c, int64_t pos, int64_t window, int64_t cells, void* stream) {
    const auto ok = [](cudaError_t e, const char* what) {
        if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    };
    const cudaStream_t st = (cudaStream_t) stream;
    ok(cudaEventRecord(q_sent_, st), "the block's queries to the peer");
    {   // the peer's heads first, so the two halves run together
        core::OnDevice on(peer_);
        ok(cudaStreamWaitEvent(peer_st_, q_sent_, 0), "the peer's wait for its queries");
        bk::gqa_window_attn(q1_, c.k, c.v, kHalfHeads, kHalfKv, kHeadDim, pos, kDsBlock, pos + kDsBlock, window, c.cap, att_scr1_, cells,
                            att_h_ + (size_t) kDsBlock * kQh, peer_st_, true, c.q8b);
        ok(cudaEventRecord(o_sent_, peer_st_), "the peer's heads back");
    }
    bk::gqa_window_attn(qr_, c.k, c.v, kHalfHeads, kHalfKv, kHeadDim, pos, kDsBlock, pos + kDsBlock, window, c.cap, att_scr_, cells, att_h_,
                        st, true, c.q8);
    ok(cudaStreamWaitEvent(st, o_sent_, 0), "the wait for the peer's heads");
}

model::Result DsparkHook::draft_end(int32_t* ids, float* conf, int max_n, int& n, const model::ModelSession::DraftNeed&,
                                    void* stream) {
    n = 0;
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (pending_ == 0) return {};
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess)
        return {model::Status::Error, std::string("inkling2: the drafter: ") + cudaGetErrorString(cudaGetLastError())};
    n = std::min(pending_, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ids_h_[i];
        conf[i] = conf_h_[i];
    }
    if (dump_ && dumped_ < kDumpBlocks) {   // 'B', pos, anchor, drafts, the block's final rows, each draft's logits, the drafts and chances
        const size_t V = (size_t) w_->n_vocab;
        const int32_t m = pending_;
        std::vector<float> hf((size_t) kDsBlock * kE), base((size_t) m * V);
        cudaMemcpy(hf.data(), h_, hf.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(base.data(), dump_logits_, base.size() * 4, cudaMemcpyDeviceToHost);
        for (int i = 0; i < m; ++i) {   // the screened pick against the exact head's first argmax
            const float* l = base.data() + (size_t) i * V;
            const size_t best = (size_t) (std::max_element(l, l + V) - l);
            ++dump_drafts_;
            if ((int32_t) best == ids_h_[i]) continue;
            ++dump_differ_;
            double z = 0;
            for (size_t v = 0; v < V; ++v) z += std::exp((double) l[v] - l[best]);
            granite::log::info("granite inkling2", "--diag-dump: block at %lld draft %d: screened %d (logit %.4f), exact %zu (logit %.4f, p %.3f)",
                              (long long) block_pos_, i, ids_h_[i], l[ids_h_[i]], best, l[best], 1.0 / z);
        }
        std::fputc('B', dump_);
        std::fwrite(&block_pos_, 8, 1, dump_);
        std::fwrite(&block_anchor_, 4, 1, dump_);
        std::fwrite(&m, 4, 1, dump_);
        std::fwrite(hf.data(), 4, hf.size(), dump_);
        std::fwrite(base.data(), 4, base.size(), dump_);
        std::fwrite(ids_h_, 4, (size_t) m, dump_);
        std::fwrite(conf_h_, 4, (size_t) m, dump_);
        std::fflush(dump_);
        ++dumped_;
    }
    pending_ = 0;
    return {};
}

size_t DsparkHook::running_bytes() const {
    size_t n = 0;
    for (const Cache& c : cache_)
        if (c.ring) n += 2 * (size_t) c.cap * kKV * 2;
    return n;
}

void DsparkHook::running_regions(core::RunningState& st) const {
    for (const Cache& c : cache_) {
        if (!c.ring) continue;
        st.regions.push_back({c.k, (size_t) c.cap * kKV * 2});
        st.regions.push_back({c.v, (size_t) c.cap * kKV * 2});
    }
}

size_t DsparkHook::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (const Cache& c : cache_)
        if (!c.ring) n += 2 * (size_t) positions * (kKV + (kKV / 64) * 2);
    return n;
}

bool DsparkHook::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions, void* stream) const {
    cudaStreamSynchronize((cudaStream_t) stream);
    for (const Cache& c : cache_) {
        if (c.ring) continue;
        core::ConversationKv k;
        k.format = 4;   // int8 g64 rows, cell-major: codes [cell][kv head][head width], fp16 scales [cell][kv head][head width/64]
        k.page_size = 1;
        k.cells = positions;
        k.heads = kKvHeads;
        k.head_dim = kHeadDim;
        k.k.resize_for_overwrite((size_t) positions * kKV);
        k.v.resize_for_overwrite((size_t) positions * kKV);
        k.k_scale.resize_for_overwrite((size_t) positions * (kKV / 64) * 2);
        k.v_scale.resize_for_overwrite((size_t) positions * (kKV / 64) * 2);
        const auto down = [&](const void* d0, const void* d1, size_t cell_b, core::ConversationBuffer& to) {
            if (split(c)) return split_cells_down(d0, d1, peer_, stream, peer_st_, cell_b / 2, positions, to);
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return cudaMemcpy(p, static_cast<const uint8_t*>(d0) + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        constexpr size_t kScaleCell = (kKV / 64) * 2;
        if (!down(c.q8.k, c.q8b.k, kKV, k.k) || !down(c.q8.v, c.q8b.v, kKV, k.v) || !down(c.q8.ks, c.q8b.ks, kScaleCell, k.k_scale) ||
            !down(c.q8.vs, c.q8b.vs, kScaleCell, k.v_scale))
            return false;
        kv.push_back(std::move(k));
    }
    return true;
}

bool DsparkHook::restore_cells(const std::vector<core::ConversationKv>& kv, size_t& at, int64_t positions, void* stream) {
    cudaStreamSynchronize((cudaStream_t) stream);
    for (const Cache& c : cache_) {
        if (c.ring) continue;
        if (at >= kv.size()) return false;
        const core::ConversationKv& k = kv[at];
        if (k.format != 4 || k.cells != positions || k.heads != kKvHeads || k.head_dim != kHeadDim ||
            k.k.size() != (size_t) positions * kKV || k.v.size() != (size_t) positions * kKV ||
            k.k_scale.size() != (size_t) positions * (kKV / 64) * 2 ||
            k.v_scale.size() != (size_t) positions * (kKV / 64) * 2 || positions > c.cap)
            return false;
        // on the session's stream: a copy from pageable memory may return before its bytes land
        const auto up = [&](void* d0, void* d1, size_t cell_b, const core::ConversationBuffer& from) {
            if (split(c)) return split_cells_up(d0, d1, peer_, stream, peer_st_, cell_b / 2, positions, from);
            return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t off) {
                return cudaMemcpyAsync(static_cast<uint8_t*>(d0) + off, p, n, cudaMemcpyHostToDevice, (cudaStream_t) stream) == cudaSuccess;
            });
        };
        constexpr size_t kScaleCell = (kKV / 64) * 2;
        if (!up(c.q8.k, c.q8b.k, kKV, k.k) || !up(c.q8.v, c.q8b.v, kKV, k.v) || !up(c.q8.ks, c.q8b.ks, kScaleCell, k.k_scale) ||
            !up(c.q8.vs, c.q8b.vs, kScaleCell, k.v_scale))
            return false;
        ++at;
    }
    return cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess;
}

// ---- flags ----------------------------------------------------------------------------------------------------------------

bool dspark_parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o) {
    if (a == "--spec") {
        o.spec = std::atoi(args.next("--spec"));
        o.spec_given = true;
    } else if (a == "--drafter") {
        o.drafter = args.next("--drafter");
    } else if (a == "--draft-log") {
        core::diagnostics().draft_log = args.next("--draft-log");
    } else {
        return false;
    }
    return true;
}

void dspark_finish_flags(program::CommonOptions& o) {
    core::ModelFile file;
    std::string err;
    const core::Json* kv = !o.model.empty() && file.open(o.model, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
    const bool present = !o.drafter.empty() || (kv != nullptr && kv->get("inkling2.dspark.block_count") != nullptr);
    // the drafter offers a whole block (the window policy takes the rows that pay) unless --spec caps it
    if (!o.spec_given) o.spec = present ? kDsBlock : 0;
    if (o.spec >= 2 && !present) {
        granite::log::warn("granite inkling2", "--spec %d off: the model file has no drafter (--drafter FILE gives one)", o.spec);
        o.spec = 0;
    }
}

}  // namespace granite::models::inkling2
