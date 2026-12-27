// src/models/qwen4exp/prompt.cpp - the prompt path (prompt.hpp): a chunk's rows through every layer at once.
#include "models/qwen4exp/prompt.hpp"

#include "models/qwen4exp/carve.hpp"
#include "models/qwen4exp/dflash2.hpp"
#include "models/qwen4exp/dims.hpp"

#include "granite/core/on_device.hpp"
#include "granite/kernels/elementwise.hpp"
#include "granite/models/qwen4exp/kernels/gdn_prompt.hpp"
#include "granite/kernels/rope_scaling.hpp"
#include "granite/models/qwen4exp/kernels/f16_gemm.hpp"
#include "granite/models/qwen4exp/kernels/gr.hpp"
#include "granite/models/qwen4exp/kernels/gsq_prompt.hpp"
#include "granite/models/qwen4exp/kernels/hc_prompt.hpp"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"
#include "granite/models/qwen4exp/kernels/native_moe.hpp"
#include "granite/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "granite/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "granite/models/qwen4exp/kernels/native_router.hpp"
#include "granite/models/qwen4exp/kernels/ple_dev.hpp"
#include "granite/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "granite/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "granite/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "granite/models/qwen4exp/kernels/qsa_select.hpp"
#include "granite/models/qwen4exp/kernels/w4_experts.hpp"
#include "granite/models/qwen4exp/kernels/window_inputs.hpp"
#include "granite/models/qwen4exp/kernels/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace granite::models::qwen4exp {
namespace {

namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;
namespace i8 = granite::models::qwen4exp::kernels::i8;
namespace gp = granite::models::qwen4exp::kernels::gsq_prompt;

constexpr uint64_t kScoreBytes = 64ull << 20;   // the block scores of one batch of the attention's queries
/// On two cards a chunk of at least this many rows runs as two slices, so one slice's parts cross while the other's
/// are computed.
constexpr int kSplitRows = 1024;
constexpr int kSplitPle = 512;   // rows of a slice from which each card runs the n-gram embedding on its own rows

/// A slice of the chunk: rows [off, off + n).
struct Rows {
    int off = 0, n = 0;
};

/// The chunk's device inputs, written by the host in one copy (word offsets).
struct Stage {
    int tok, steps, pos_q, pos_k, pos_i, prev, pos3, grid, words;
};
Stage stage_of(const Geometry& g) {
    const int P = prompt_capacity(kKvHeads / g.n_head_kv);
    Stage s;
    s.tok = 0;
    s.steps = s.tok + P;
    s.pos_q = s.steps + P * qk::kStepCount;
    s.pos_k = s.pos_q + P * g.n_head;
    s.pos_i = s.pos_k + P * g.n_head_kv;
    s.prev = s.pos_i + P * g.idx_heads;
    s.pos3 = s.prev + 2;
    s.grid = s.pos3 + 3 * P + 9;  // room for the previous block's first token
    s.words = s.grid + 3 * P;
    return s;
}

/// A card's buffers: what lives across the chunk, then one region each layer phase reuses.
struct Bufs {
    int32_t* stage = nullptr;
    float *R = nullptr, *inj = nullptr, *inj2 = nullptr;
    uint16_t *mixed = nullptr, *bo = nullptr;   // FP16: what the cards exchange
    void *hc = nullptr, *plane = nullptr;
    uint16_t* tap = nullptr;   // the drafter's rows of the chunk (the first card's, with a drafter), FP16 as mixed's
    uint8_t* tap_work = nullptr;   // its commit's scratch
    // the n-gram embedding (the embedding rows before the first layer)
    float *emb = nullptr, *ple_rows = nullptr, *ple_val = nullptr, *ple_key = nullptr, *ple_qn = nullptr, *ple_gate = nullptr;
    uint16_t* ple_x = nullptr;   // ple_rows as FP16 rows, and their scales
    float* ple_xs = nullptr;
    // Gated DeltaNet
    uint16_t *qkv = nullptr, *z = nullptr;
    float *ab = nullptr, *gate = nullptr, *beta = nullptr;
    void* gdn_work = nullptr;
    // sparse attention
    float *qfull = nullptr, *qcur = nullptr, *kcur = nullptr, *vcur = nullptr, *qidx = nullptr, *raw = nullptr;
    void* topk_scratch = nullptr;
    float *scores = nullptr, *attn_scr = nullptr;
    int32_t* sel = nullptr;
    // feed-forward
    float *rlog = nullptr, *shg = nullptr, *w = nullptr, *gu = nullptr, *h = nullptr, *parts = nullptr;
    float *sgu = nullptr, *hsh = nullptr, *shared = nullptr;
    int32_t *ids = nullptr, *bounds = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr, *ident = nullptr, *map = nullptr;
    void *sort = nullptr, *xq = nullptr, *xt = nullptr;
    int8_t* xq4 = nullptr;       // int4 experts: the activations' codes; h and the shared expert's rows in fp16; the parts
    uint16_t *h4 = nullptr, *shared4 = nullptr;
    qk::w4::Parts parts4;
};

/// The sizes the buffers follow from.
struct Shape {
    Geometry g;
    Dims d;
    int chunk = 0, slice = 0;
    int64_t batch = 0;      // queries a score batch takes
    int64_t tap_rows = 0;   // the drafter's rows of a chunk (0: no drafter on this card)
    int64_t tap_ld = 0;
    uint64_t tap_work = 0;  // the scratch of the drafter's commit
    bool int4 = false;      // the experts' format (Pack::int4)
};

void lay(Bufs& b, uint8_t* base, const Shape& sh, uint64_t& total) {
    const Geometry& g = sh.g;
    const Dims& d = sh.d;
    const qk::QsaShapes s = card_shapes(g);
    const uint64_t N = (uint64_t) g.n_embd, HN = (uint64_t) g.hc * N, C = (uint64_t) g.conv_channels(), V = (uint64_t) g.value_dim();
    const uint64_t HV = (uint64_t) g.ssm_v_heads, HD = (uint64_t) g.n_head * g.head_dim, KVW = (uint64_t) g.n_head_kv * g.head_dim;
    const uint64_t IQ = (uint64_t) g.idx_heads * g.idx_dim, F = (uint64_t) g.n_ff, E = (uint64_t) g.n_expert, K = (uint64_t) g.n_used;
    // Slices use the same compute stream. Only the exchange buffers, the
    // residuals and the initial embeddings need the whole chunk at once.
    const uint64_t P = sh.chunk, R = sh.slice, pairs = R * K, nb = (uint64_t) sh.batch;
    Carve c(base);
    b.stage = c.take<int32_t>((uint64_t) stage_of(g).words);
    b.R = c.take<float>(P * HN);
    b.mixed = c.take<uint16_t>(P * N);
    b.bo = c.take<uint16_t>(P * N);
    b.inj = c.take<float>(P * (uint64_t) g.hc);
    b.inj2 = c.take<float>(P * (uint64_t) g.hc);

    // Input and output projections on a slice consume the quantized plane in stream order.
    b.plane = c.take<uint8_t>(i8::plane_bytes(R, (int64_t) std::max({N, V, HD, F})));
    b.tap = c.take<uint16_t>((uint64_t) sh.tap_rows * (uint64_t) sh.tap_ld);
    b.ident = c.take<int32_t>(pairs);   // written once, at the start
    const uint64_t at = (c.bytes() - 255 + 255) & ~uint64_t(255);
    uint64_t work = 0;
    const auto phase = [&](auto&& f) {
        Carve w(base ? base + at : nullptr);
        f(w);
        work = std::max(work, w.bytes());
    };
    phase([&](Carve& w) {
        b.hc = w.take<uint8_t>(hc_prompt_scratch_bytes(R));
    });
    phase([&](Carve& w) {
        b.emb = w.take<float>(P * N);
    });
    phase([&](Carve& w) {
        b.tap_work = w.take<uint8_t>(sh.tap_work);
    });
    phase([&](Carve& w) {
        b.ple_rows = w.take<float>(R * N);
        b.ple_x = w.take<uint16_t>(R * N);
        b.ple_xs = w.take<float>(R);
        b.ple_val = w.take<float>(R * N);
        b.ple_key = w.take<float>(R * HN);
        b.ple_qn = w.take<float>(R * HN);
        b.ple_gate = w.take<float>(R * (uint64_t) g.hc);
    });
    phase([&](Carve& w) {
        b.qkv = w.take<uint16_t>(R * C);
        b.z = w.take<uint16_t>(R * V);
        b.ab = w.take<float>(R * 2 * HV);
        b.gate = w.take<float>(R * HV);
        b.beta = w.take<float>(R * HV);
        b.gdn_work = w.take<uint8_t>(qk::gdn_work_bytes(R, g.ssm_k_heads, g.ssm_v_heads));
    });
    phase([&](Carve& w) {
        b.qfull = w.take<float>(R * HD * 2);
        b.qcur = w.take<float>(R * HD);
        b.kcur = w.take<float>(R * KVW);
        b.vcur = w.take<float>(R * KVW);
        b.qidx = w.take<float>(R * IQ);
        b.raw = w.take<float>(R * (uint64_t) g.idx_dim);
        b.topk_scratch = w.take<uint8_t>(qk::qsa_topk_scratch_bytes(R));
        b.scores = w.take<float>(nb * (uint64_t) d.max_blocks);
        b.sel = w.take<int32_t>(R * (uint64_t) d.cap);
        // Score batches share a BF16 copy of the completed keys. Attention reuses the space after selection.
        const uint64_t key_bytes = (uint64_t) d.max_blocks * g.idx_dim * sizeof(uint16_t);
        const uint64_t scratch = qk::qsa_prompt_attn_scratch_floats((int64_t) R, d.cap, s);
        b.attn_scr = w.take<float>(std::max(scratch, key_bytes / sizeof(float)));
    });
    phase([&](Carve& w) {
        b.rlog = w.take<float>(R * E);
        b.shg = w.take<float>(R);
        b.w = w.take<float>(R * K);
        b.ids = w.take<int32_t>(R * K);
        b.bounds = w.take<int32_t>(E + 1);
        b.tok = w.take<int32_t>(pairs);
        b.dst = w.take<int32_t>(pairs);
        b.exp = w.take<int32_t>(pairs);
        b.sort = w.take<uint8_t>(gp::sort_scratch((int) pairs, (int) E));
        if (sh.int4) {
            b.map = w.take<int32_t>(qk::w4::map_entries((int64_t) pairs, (int) E));
            b.xq4 = w.take<int8_t>(R * N);
            b.h4 = w.take<uint16_t>(pairs * F);
            b.parts4 = {w.take<int8_t>(pairs * N), w.take<uint16_t>(pairs * N / qk::w4::kPartRun)};
            b.shared4 = w.take<uint16_t>(R * N);
        } else {
            b.map = w.take<int32_t>(gp::map_entries((int64_t) pairs, (int) E));
            b.xq = w.take<uint8_t>(gp::q8_bytes((int64_t) pairs, (int64_t) std::max(N, F)));
            b.xt = w.take<uint8_t>(gp::q8_bytes((int64_t) R, (int64_t) N));
            // The down product starts only after the gate and up result and
            // its activation have both been consumed by the quantizer.
            b.parts = b.gu = w.take<float>(pairs * std::max(3 * F, N));
            b.h = b.gu ? b.gu + pairs * 2 * F : nullptr;
            b.shared = w.take<float>(R * N);
        }
        b.sgu = w.take<float>(R * 2 * F);
        b.hsh = w.take<float>(R * F);
    });
    total = at + work;
}

/// Bytes of a layer's experts' row scales, whole 16-byte words.
uint64_t tops_bytes(const Geometry& g) { return (qk::w4::tops_count(qk::w4::layout(g.n_ff), g.n_expert) * 2 + 15) & ~uint64_t(15); }

/// What the prompt's products read of a layer beside the pack's planes: its BF16 matrices as f16_gemm takes them, and the
/// int4 experts' row scales.
struct LayerExtra {
    qk::F16Matrix mixer;    ///< the GDN's alpha and beta rows, or the indexer's query and key rows
    qk::F16Matrix router;   ///< the router's rows, then the shared expert's gate
    const uint16_t* tops = nullptr;
};
/// The drafter that reads card's rows, or null.
const Dflash2Weights* drafter_of(const QwenModel& m, int card) { return card == 0 ? m.drafter() : nullptr; }

/// Bytes those of every layer, the n-gram embedding's and the drafter's take on a card.
uint64_t extra_bytes(const QwenModel& m, int card) {
    const Geometry& g = m.card_geo();
    const bool int4 = m.pack().int4;
    const int64_t N = g.n_embd;
    uint64_t bytes = qk::f16_matrix_bytes((int64_t) g.hc * N + N, N);
    for (int l = 0; l < g.n_layers; ++l)
        bytes += qk::f16_matrix_bytes(g.is_qsa(l) ? (int64_t) (g.idx_heads + 1) * g.idx_dim : (int64_t) g.ssm_v_heads * 2, N) +
                 qk::f16_matrix_bytes((int64_t) g.n_expert + 1, N) + (int4 ? tops_bytes(g) : 0);
    if (const Dflash2Weights* w = drafter_of(m, card)) bytes += dflash2_context_bytes(*w);
    return bytes;
}

/// Whether the prompt path takes m's layers; why not in `err`.
bool supported(const QwenModel& m, std::string& err) {
    const Geometry& g = m.card_geo();
    const auto rows128 = [](int64_t n) { return n > 0 && n % 128 == 0; };
    if (!qk::gdn_prompt_supported(g.ssm_state, g.ssm_k_heads, g.ssm_v_heads, g.ssm_conv) ||
        !qk::native_router_supported(g.n_expert, g.n_used) || !g.norm_topk ||
        !rows128(g.conv_channels()) || !rows128(g.value_dim()) || !rows128(g.n_head * g.head_dim) ||
        !rows128(g.n_head_kv * g.head_dim) || !rows128(g.n_ff) || !rows128(g.n_embd)) {
        err = "the prompt path does not take this pack's layers";
        return false;
    }
    return true;
}

Shape shape_of(const QwenModel& m, int card, int64_t context) {
    Shape sh;
    sh.g = m.card_geo();
    sh.d = dims_of(sh.g, context);
    sh.int4 = m.pack().int4;
    sh.chunk = prompt_capacity(m.cards());
    sh.slice = m.cards() == 2 ? sh.chunk / 2 : sh.chunk;
    sh.batch = std::clamp<int64_t>((int64_t) (kScoreBytes / ((uint64_t) sh.d.max_blocks * 4)), 1, sh.slice);
    if (const Dflash2Weights* w = drafter_of(m, card)) {
        sh.tap_rows = std::min<int64_t>(sh.chunk, w->meta.window);
        sh.tap_ld = (int64_t) w->meta.targets.size() * w->n_embd;
        sh.tap_work = dflash2_context_work(*w, sh.tap_rows);
    }
    return sh;
}

class Prompt final : public PromptPath {
public:
    explicit Prompt(QwenModel& m) : m_(m), g_(m.card_geo()), d_(dims_of(m.card_geo(), m.context())), n_(m.cards()) {}

    ~Prompt() override {
        for (int c = 0; c < n_; ++c) {
            Card& k = card_[c];
            core::OnDevice on(k.device);
            for (cudaEvent_t e : {k.ready, k.sent[0], k.sent[1], k.gathered[0], k.gathered[1]})
                if (e) cudaEventDestroy(e);
            if (k.copy) cudaStreamDestroy(k.copy);
            if (k.arena) cudaFree(k.arena);
            if (k.weights) cudaFree(k.weights);
        }
        if (host_) cudaFreeHost(host_);
    }

    bool init(std::string& err) {
        const Geometry& g = g_;
        if (!supported(m_, err)) return false;
        const bool int4 = m_.pack().int4;
        std::set<int> formats;   // of the experts gsq_prompt multiplies
        for (int l = 0; l < g.n_layers && !int4; ++l) {
            const auto& layout = m_.layer(l).layout;
            formats.insert(layout.gu_type);
            formats.insert(layout.d_type);
        }
        if (cudaHostAlloc((void**) &host_, (size_t) stage_of(g).words * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "cannot pin the prompt's staging memory";
            return false;
        }
        for (int c = 0; c < n_; ++c) {
            Card& k = card_[c];
            k.device = m_.card_device(c);
            core::OnDevice on(k.device);
            const std::string at = " on CUDA" + std::to_string(k.device);
            for (int type : formats) {
                if (!gp::supported(type)) {
                    err = "the prompt path has no product for expert type " + std::to_string(type) + at;
                    return false;
                }
            }
            k.shape = shape_of(m_, c, m_.context());
            uint64_t bytes = 0;
            lay(k.b, nullptr, k.shape, bytes);
            if (cudaMalloc(&k.arena, bytes + 256) != cudaSuccess) {
                cudaGetLastError();
                err = "out of device memory for the prompt path (" + std::to_string(bytes >> 20) + " MiB)" + at;
                return false;
            }
            lay(k.b, (uint8_t*) (((uintptr_t) k.arena + 255) & ~(uintptr_t) 255), k.shape, bytes);
            if (cudaMalloc(&k.weights, extra_bytes(m_, c)) != cudaSuccess) {
                cudaGetLastError();
                err = "out of device memory for the prompt path's matrices (" + std::to_string(extra_bytes(m_, c) >> 20) + " MiB)" + at;
                return false;
            }
            if (cudaStreamCreateWithFlags(&k.copy, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&k.ready, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&k.sent[0], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&k.sent[1], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&k.gathered[0], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&k.gathered[1], cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create the prompt's streams" + at;
                return false;
            }
            if (!(int4 ? qk::w4::warm() : gp::warm())) {
                err = "cannot ready the experts' prompt kernels" + at;
                return false;
            }
            qk::gdn_prompt_warm();
            gp::iota(k.b.ident, (int64_t) k.shape.slice * g.n_used, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = "the prompt path's setup failed" + at;
                return false;
            }
        }
        rope_.freq_base = g.rope_base;
        for (int l = 0, gi = 0, qi = 0; l < g.n_layers; ++l) of_.push_back(g.is_qsa(l) ? qi++ : gi++);
        return true;
    }

    bool weights(std::string& err) override {
        const Geometry& g = g_;
        const int64_t N = g.n_embd;
        for (int c = 0; c < n_; ++c) {
            Card& k = card_[c];
            core::OnDevice on(k.device);
            uint8_t* at = static_cast<uint8_t*>(k.weights);
            const auto matrix = [&](const uint16_t* w0, int64_t n0, const uint16_t* w1, int64_t n1) {
                const qk::F16Matrix m = qk::f16_matrix(w0, n0, w1, n1, N, at, nullptr);
                at += qk::f16_matrix_bytes(n0 + n1, N);
                return m;
            };
            k.extra.clear();
            for (int l = 0; l < g.n_layers; ++l) {
                const LayerWeights& w = m_.layer(l, c);
                LayerExtra f;
                f.mixer = g.is_qsa(l) ? matrix(w.idx_q, (int64_t) g.idx_heads * g.idx_dim, w.idx_k, g.idx_dim)
                                      : matrix(w.alpha, g.ssm_v_heads, w.beta, g.ssm_v_heads);
                f.router = matrix(w.router, g.n_expert, w.sh_gate_inp, 1);
                if (m_.pack().int4) {
                    auto* tops = reinterpret_cast<uint16_t*>(at);
                    qk::w4::row_tops(w.layout, w.experts, g.n_expert, tops, nullptr);
                    f.tops = tops;
                    at += tops_bytes(g);
                }
                k.extra.push_back(f);
            }
            k.ple = matrix(m_.ple(c).key_bf16, g.hc * N, m_.ple(c).value_bf16, N);
            if (const Dflash2Weights* w = drafter_of(m_, c)) {
                try {
                    k.drafter = dflash2_context(*w, at, nullptr);
                } catch (const std::exception& e) {
                    err = e.what();
                    return false;
                }
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = "the prompt path's matrices failed on CUDA" + std::to_string(k.device);
                return false;
            }
        }
        return true;
    }

    void read(const PromptTarget& t, const int32_t* tokens, int rows, int64_t pos, const int32_t prev[2]) override {
        std::lock_guard<std::mutex> lock(mu_);
        if (rows < 1 || (rows > kPromptChunk && rows != prompt_capacity(n_)) || !tokens)
            throw std::runtime_error("invalid prompt chunk size or token buffer");
        t_ = &t;
        T_ = rows;
        pos_ = pos;
        stage(tokens, prev);
        embed();
        const Geometry& g = g_;
        // Each half runs slice by slice; a slice's parts cross while the next slice is computed, and a slice waits for
        // its parts only when its next half starts. The slices run in row order: the recurrent state, the caches and
        // the n-gram history see the rows as one call would.
        const int ns = n_ > 1 && T_ >= kSplitRows ? 2 : 1;
        const int r0 = ns == 2 ? (T_ / 2) & ~15 : T_;   // the GDN's 16-row chunks start where one call's would
        const Rows slice[2] = {{0, r0}, {r0, T_ - r0}};
        // With two cards each card reads the hyper-connections of its own rows of a slice, from the n-gram embedding's
        // layer on: the rows' inputs cross to the other card before the mixer or the feed-forward, and each card adds
        // only its own rows' parts. The reads before that layer take every row on both cards (the embedding's convolution
        // reaches rows back across the cards' rows). A half whose reads are split reads every slice before any slice's
        // mixer, so a slice's inputs cross while the other slice is read or mixed.
        const int pl = g.ple_layer;
        bool pending = false;
        for (int l = 0; l < g.n_layers; ++l) {
            const bool last = l + 1 == g.n_layers, whole = l < pl;
            // the last layer's output and its feed-forward are read by nothing: the state is what the chunk leaves
            for (int h = 0; h < (last ? 1 : 2); ++h) {
                const bool fold = h == 1 || pending;   // a write waits for the read, or for the n-gram embedding
                const auto pre = [&](int s) {
                    const Rows& r = slice[s];
                    if (fold) receive(s);
                    bool apply = fold;
                    if (h == 0 && l == pl) {
                        ple(r, apply);
                        apply = false;
                    }
                    for (int c = 0; c < n_; ++c) read_hc(c, l, h, whole ? r : own(c, r), apply);
                    if (!whole) share(s, r, h == 0 && l == pl);
                };
                const auto post = [&](int s) {
                    const Rows& r = slice[s];
                    if (!whole) take(s);
                    for (int c = 0; c < n_; ++c) {
                        if (h == 1) ffn(c, l, r);
                        else if (g.is_qsa(l)) attention(c, l, r, last);
                        else gdn(c, l, r, last);
                    }
                    if (h == 0) tap(l, r);
                    if (!last) send(s, r, h == 0 ? whole : l + 1 <= pl);
                };
                if (whole) {
                    for (int s = 0; s < ns; ++s) {
                        pre(s);
                        post(s);
                    }
                } else {
                    for (int s = 0; s < ns; ++s) pre(s);
                    for (int s = 0; s < ns; ++s) post(s);
                }
            }
            pending = true;
        }
        commit_drafter();
        for (int c = n_ - 1; c >= 0; --c) {
            core::OnDevice on(card_[c].device);
            if (cudaError_t e = cudaStreamSynchronize(strm(c)); e != cudaSuccess)
                throw std::runtime_error(std::string("the prompt chunk failed on CUDA") + std::to_string(card_[c].device) + ": " +
                                         cudaGetErrorString(e));
        }
        if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("a prompt launch failed: ") + cudaGetErrorString(e));
    }

private:
    struct Card {
        int device = 0;
        void* arena = nullptr;
        void* weights = nullptr;           // what `extra` and `ple` point into
        std::vector<LayerExtra> extra;     // [layers]
        qk::F16Matrix ple;                 // the n-gram embedding's key rows, then its value rows
        Dflash2Context drafter;            // the drafter's context projections
        Shape shape;
        Bufs b;
        cudaStream_t copy = nullptr;       // the card's parts to the other card
        cudaEvent_t ready = nullptr;       // a slice's part is written
        cudaEvent_t sent[2] = {};          // slice s's part is on the other card
        cudaEvent_t gathered[2] = {};      // slice s's own rows' inputs are on the other card
    };

    cudaStream_t strm(int c) const { return static_cast<cudaStream_t>(t_->card[c].stream); }
    /// Card c's own rows of slice r: the first half of them on the first card, the rest on the second.
    Rows own(int c, const Rows& r) const {
        if (n_ < 2) return r;
        const int h = r.n / 2;
        return c == 0 ? Rows{r.off, h} : Rows{r.off + h, r.n - h};
    }
    const PromptCard& st(int c) const { return t_->card[c]; }

    /// The chunk's tokens, attention steps, rotary positions and the first row's n-gram predecessors on every card.
    void stage(const int32_t* tokens, const int32_t prev[2]) {
        const Geometry& g = g_;
        const Stage S = stage_of(g);
        const qk::QsaShapes s = card_shapes(g);
        int32_t* h = host_;
        int32_t* grid = h + S.grid;
        const bool spatial = t_->image || t_->offset;
        if (spatial && pos_ % 4) std::copy_n(t_->block_start, 3, grid - 3 * (pos_ % 4));
        for (int t = 0; t < T_; ++t) {
            const int64_t p = pos_ + t;
            h[S.tok + t] = tokens[t];
            qk::qsa_step_fill(h + S.steps + t * qk::kStepCount, p, s);
            for (int j = 0; j < g.n_head; ++j) h[S.pos_q + t * g.n_head + j] = (int32_t) p + t_->offset;
            for (int j = 0; j < g.n_head_kv; ++j) h[S.pos_k + t * g.n_head_kv + j] = (int32_t) p + t_->offset;
            for (int j = 0; j < g.idx_heads; ++j) h[S.pos_i + t * g.idx_heads + j] = (int32_t) p + t_->offset;
            // DFlash addresses its ring by physical position. Only target attention uses the image grid.
            for (int j = 0; j < 3; ++j) h[S.pos3 + 3 * t + j] = (int32_t) p;
            if (!spatial) continue;
            int32_t* xyz = grid + 3 * t;
            const int row = t_->image_row + t;
            if (t_->image) {
                xyz[0] = (int32_t) p + t_->offset - row;
                xyz[1] = xyz[0] + row / t_->image_width;
                xyz[2] = xyz[0] + row % t_->image_width;
            } else {
                std::fill_n(xyz, 3, (int32_t) p + t_->offset);
            }
            if (p % 4 == 0) std::copy_n(xyz, 3, t_->block_start);
        }
        if (!spatial) std::fill_n(t_->block_start, 3, (int32_t) ((pos_ + T_ - 1) / 4 * 4));
        h[S.prev] = prev[0];
        h[S.prev + 1] = prev[1];
        for (int c = 0; c < n_; ++c) {
            core::OnDevice on(card_[c].device);
            if (cudaMemcpyAsync(card_[c].b.stage, h, (size_t) (spatial ? S.words : S.grid - 9) * 4, cudaMemcpyHostToDevice, strm(c)) != cudaSuccess)
                throw std::runtime_error("the prompt's inputs did not reach the card");
        }
    }

    void embed() {
        const int N = g_.n_embd;
        const Stage S = stage_of(g_);
        for (int c = 0; c < n_; ++c) {
            const Bufs& b = card_[c].b;
            core::OnDevice on(card_[c].device);
            if (t_->image) {
                if (cudaMemcpyAsync(b.emb, t_->image, (size_t) T_ * N * sizeof(float), cudaMemcpyHostToDevice, strm(c)) != cudaSuccess)
                    throw std::runtime_error("cannot upload image embeddings");
            } else {
                embed_rows(m_.embedding(c), b.stage + S.tok, T_, N, b.emb, strm(c));
            }
            broadcast_streams(b.emb, b.R, N, g_.hc, T_, strm(c));
        }
    }

    /// The n-gram embedding of layer ple_layer for slice r. A card embeds its own rows and those that its convolution and
    /// the history it leaves reach: the second card starts NG_HIST rows early (what it adds to those is never read), the
    /// first ends with the slice's last NG_HIST rows.
    void ple(const Rows& r, bool pending) {
        for (int c = 0; c < n_; ++c) {
            if (n_ < 2 || r.n < kSplitPle) {
                ple(c, r, pending);
                continue;
            }
            const Rows o = own(c, r);
            const int lead = c == 0 ? 0 : NG_HIST;
            ple(c, {o.off - lead, o.n + lead}, pending);
            if (c == 0) ple(c, {r.off + r.n - NG_HIST, NG_HIST}, pending);
        }
    }

    /// The same on card c for rows r, after the pending write of the layer before. Rows whose predecessors the call does
    /// not hold take them from the history, which the call leaves at its last row.
    void ple(int c, const Rows& r, bool pending) {
        const Bufs& b = card_[c].b;
        const PleWeights& w = m_.ple(c);
        const cudaStream_t s = strm(c);
        const int N = g_.n_embd, HN = g_.hc * N, T = r.n;
        const Stage S = stage_of(g_);
        float* R = b.R + (size_t) r.off * HN;
        // a row's two predecessors: the chunk's, or the tokens before the slice
        const int32_t* prev = r.off == 0 ? b.stage + S.prev : b.stage + S.tok + r.off - 2;
        core::OnDevice on(card_[c].device);
        const size_t at = (size_t) r.off * N;
        if (pending) gr_write(R, b.bo + at, n_ > 1 ? b.mixed + at : nullptr, b.inj2 + (size_t) r.off * g_.hc, T, R, s);
        ple_dev_gather(m_.ple_dev(), b.stage + S.tok + r.off, prev, T, b.ple_rows, s);
        qk::f16_rows(b.ple_rows, N, T, b.ple_x, b.ple_xs, s);
        qk::f16_gemm(b.ple_x, b.ple_xs, card_[c].ple, N, {b.ple_key, HN, HN}, {b.ple_val, N, N}, T, s);
        native_ple_postops_batch(b.ple_key, R, b.ple_val, st(c).ple_hist, w, b.ple_qn, b.ple_gate, T, s);
    }

    /// Layer l's hyper-connection read of rows r before its mixer (half 0) or its feed-forward (half 1), folding the
    /// pending write (with two cards, this card's part plus the other's, which arrived in mixed's rows).
    void read_hc(int c, int l, int half, const Rows& r, bool apply) {
        if (r.n == 0) return;
        const Bufs& b = card_[c].b;
        const HcWeights& w = m_.layer(l, c).hc[half];
        const size_t N = (size_t) g_.n_embd, H = (size_t) g_.hc, at = (size_t) r.off;
        core::OnDevice on(card_[c].device);
        HcPromptArgs a;
        a.T = r.n;
        a.R = b.R + at * H * N;
        a.apply = apply;
        a.bo = b.bo + at * N;
        if (apply && n_ > 1) a.bo_peer = b.mixed + at * N;
        // the write folded: layer l's mixer's, or the feed-forward's of the layer before
        if (const LayerWeights* from = half == 1 ? &m_.layer(l, c) : l > 0 ? &m_.layer(l - 1, c) : nullptr; apply && from) {
            a.edit = from->edit;
            a.edit_scale = from->edit_scale;
        }
        a.inj_prev = (half == 0 ? b.inj2 : b.inj) + at * H;
        a.w_norm = w.norm;
        a.down_codes = w.down.codes;
        a.down_scales = w.down.scales;
        a.up_codes = w.up.codes;
        a.up_scales = w.up.scales;
        a.w_inject = w.inject;
        a.eps = g_.eps;
        a.inject_out = (half == 0 ? b.inj : b.inj2) + at * H;
        a.mixed = b.mixed + at * N;
        a.scratch = b.hc;
        hc_prompt_read(a, strm(c));
    }

    /// The first of the chunk's rows the drafter takes (T_: none): the last tap_rows rows, those at draft_from and after.
    int draft_first() const {
        const int64_t first = std::max<int64_t>(T_ - card_[0].shape.tap_rows, t_->draft_from - pos_);
        return (int) std::clamp<int64_t>(first, 0, T_);
    }

    /// The drafter's rows of slice r of layer l's first read, before the other card's next inputs replace them.
    void tap(int l, const Rows& r) {
        Dflash2Hook* df = t_->drafter;
        if (!df) return;
        const int slot = df->slot_of_layer(l), first = draft_first(), from = std::max(first, r.off);
        if (slot < 0 || from >= r.off + r.n) return;
        const Card& k = card_[0];
        const size_t row = (size_t) g_.n_embd * 2;
        core::OnDevice on(k.device);
        if (cudaMemcpy2DAsync(k.b.tap + (size_t) (from - first) * k.shape.tap_ld + (size_t) slot * g_.n_embd,
                              (size_t) k.shape.tap_ld * 2, k.b.mixed + (size_t) from * g_.n_embd, row, row,
                              (size_t) (r.off + r.n - from), cudaMemcpyDeviceToDevice, strm(0)) != cudaSuccess)
            throw std::runtime_error("the drafter's tap failed");
    }

    /// The tapped rows into the drafter's context.
    void commit_drafter() {
        Dflash2Hook* df = t_->drafter;
        const int first = draft_first(), rows = T_ - first;
        if (!df || rows < 1) return;
        const Card& k = card_[0];
        core::OnDevice on(k.device);
        df->commit_prompt(k.drafter, k.b.tap, k.b.stage + stage_of(g_).pos3 + 3 * first, rows, k.b.tap_work, strm(0));
        df->note(pos_ + first, rows);
    }

    /// Each card's own rows of slice r (mixed) to the other card, on the card's copy stream once they are read. A card
    /// next writes these rows after it has added the other card's parts of the next half, which the other card sends
    /// after its mixer or feed-forward has read them. `after_ple`: the other card's n-gram embedding read some of these
    /// rows too, so they land once it has.
    void share(int s, const Rows& r, bool after_ple) {
        if (n_ < 2) return;
        for (int c = 0; c < n_; ++c) {
            core::OnDevice on(card_[c].device);
            if (cudaEventRecord(card_[c].ready, strm(c)) != cudaSuccess) throw std::runtime_error("the prompt's exchange failed");
        }
        for (int c = 0; c < n_; ++c) {
            Card& k = card_[c];
            const Rows o = own(c, r);
            const size_t at = (size_t) o.off * g_.n_embd, bytes = (size_t) o.n * g_.n_embd * 2;
            core::OnDevice on(k.device);
            if (cudaStreamWaitEvent(k.copy, k.ready, 0) != cudaSuccess ||
                (after_ple && cudaStreamWaitEvent(k.copy, card_[1 - c].ready, 0) != cudaSuccess) ||
                (bytes > 0 && cudaMemcpyPeerAsync(card_[1 - c].b.mixed + at, card_[1 - c].device, k.b.mixed + at, k.device,
                                                  bytes, k.copy) != cudaSuccess) ||
                cudaEventRecord(k.gathered[s], k.copy) != cudaSuccess)
                throw std::runtime_error("the prompt's exchange failed");
        }
    }

    /// Each card waits for the other card's own rows of slice s.
    void take(int s) {
        if (n_ < 2) return;
        for (int c = 0; c < n_; ++c) {
            core::OnDevice on(card_[c].device);
            if (cudaStreamWaitEvent(strm(c), card_[1 - c].gathered[s], 0) != cudaSuccess)
                throw std::runtime_error("the prompt's exchange failed");
        }
    }

    /// Exchange the slice's parts after each card has consumed the previous
    /// inputs. The next read encodes the sum before it writes mixed again.
    void send(int s, const Rows& r, bool whole) {
        if (n_ < 2) return;
        for (int c = 0; c < n_; ++c) {
            core::OnDevice on(card_[c].device);
            if (cudaEventRecord(card_[c].ready, strm(c)) != cudaSuccess)
                throw std::runtime_error("the prompt's exchange failed");
        }
        for (int c = 0; c < n_; ++c) {
            Card& k = card_[c];
            Card& peer = card_[1 - c];
            const Rows o = whole ? r : own(1 - c, r);
            const size_t at = (size_t) o.off * g_.n_embd, bytes = (size_t) o.n * g_.n_embd * 2;
            core::OnDevice on(k.device);
            if (cudaStreamWaitEvent(k.copy, k.ready, 0) != cudaSuccess ||
                cudaStreamWaitEvent(k.copy, peer.ready, 0) != cudaSuccess ||
                (bytes > 0 && cudaMemcpyPeerAsync(peer.b.mixed + at, peer.device, k.b.bo + at, k.device, bytes, k.copy) != cudaSuccess) ||
                cudaEventRecord(k.sent[s], k.copy) != cudaSuccess)
                throw std::runtime_error("the prompt's exchange failed");
        }
    }

    /// Each card waits for the other card's parts of slice s, which the read (or the n-gram embedding) adds to its own.
    void receive(int s) {
        if (n_ < 2) return;
        for (int c = 0; c < n_; ++c) {
            const Card& k = card_[c];
            core::OnDevice on(k.device);
            if (cudaStreamWaitEvent(strm(c), card_[1 - c].sent[s], 0) != cudaSuccess || cudaStreamWaitEvent(strm(c), k.sent[s], 0) != cudaSuccess)
                throw std::runtime_error("the prompt's exchange failed");
        }
    }

    void gdn(int c, int l, const Rows& r, bool last) {
        const Bufs& b = card_[c].b;
        const LayerWeights& w = m_.layer(l, c);
        const Geometry& g = g_;
        const cudaStream_t s = strm(c);
        const int N = g.n_embd, C = g.conv_channels(), V = g.value_dim(), HV = g.ssm_v_heads, T = r.n;
        const uint16_t* mixed = b.mixed + (size_t) r.off * N;
        core::OnDevice on(card_[c].device);
        i8::quantize(mixed, i8::In::F16, T, N, N, b.plane, s);
        const i8::Segment proj[2] = {{w.qkv.codes, C, b.qkv, C, w.qkv.scales}, {w.z.codes, V, b.z, V, w.z.scales}};
        i8::gemm_segmented(proj, 2, N, b.plane, T, i8::Epilogue::StoreBF16, s);
        qk::f16_gemm(mixed, nullptr, card_[c].extra[(size_t) l].mixer, N, {b.ab, 2 * HV, 2 * HV}, {}, T, s);
        qk::gdn_gates(b.ab, w.dt_bias, w.ssm_a, b.gate, b.beta, T, HV, s);
        qk::GdnPromptArgs a;
        a.state = st(c).gdn + (size_t) of_[(size_t) l] * d_.gdn_floats;
        a.qkv = b.qkv;
        a.conv_w = w.conv1d;
        a.gate = b.gate;
        a.beta = b.beta;
        a.z = b.z;
        a.gamma = w.ssm_norm;
        a.work = b.gdn_work;
        a.yq = static_cast<int8_t*>(b.plane);
        a.yq_scale = i8::plane_scales(b.plane, T, V);
        a.h_k = g.ssm_k_heads;
        a.h_v = HV;
        a.eps = g.eps;
        qk::gdn_recurrence_bf16(a, T, s);
        if (last) return;
        const i8::Segment out{w.ssm_out.codes, N, b.bo + (size_t) r.off * N, N, w.ssm_out.scales};
        i8::gemm_segmented(&out, 1, V, b.plane, T, i8::Epilogue::StoreF16, s);
    }

    void attention(int c, int l, const Rows& r, bool last) {
        const Bufs& b = card_[c].b;
        const LayerWeights& w = m_.layer(l, c);
        const Geometry& g = g_;
        const PromptCard& sc = st(c);
        const cudaStream_t s = strm(c);
        const qk::QsaShapes shapes = card_shapes(g);
        const Stage S = stage_of(g);
        const int qi = of_[(size_t) l], N = g.n_embd, ID = g.idx_dim, IQ = g.idx_heads * ID;
        const int HD = g.n_head * g.head_dim, Q = 2 * HD, KVW = g.n_head_kv * g.head_dim, T = r.n;
        const int32_t* steps = b.stage + S.steps + (size_t) r.off * qk::kStepCount;
        const uint16_t* mixed = b.mixed + (size_t) r.off * N;
        core::OnDevice on(card_[c].device);
        i8::quantize(mixed, i8::In::F16, T, N, N, b.plane, s);
        const i8::Segment proj[3] = {{w.q.codes, Q, b.qfull, Q, w.q.scales},
                                     {w.k.codes, KVW, b.kcur, KVW, w.k.scales},
                                     {w.v.codes, KVW, b.vcur, KVW, w.v.scales}};
        i8::gemm_segmented(proj, 3, N, b.plane, T, i8::Epilogue::Store, s);
        qk::f16_gemm(mixed, nullptr, card_[c].extra[(size_t) l].mixer, N, {b.qidx, IQ, IQ}, {b.raw, ID, ID}, T, s);
        // the slice's keys and values into their cells, its indexer keys appended: every query below reads them
        qk::QsaDecKvPost kp;
        const int32_t* grid = t_->image || t_->offset ? b.stage + S.grid + 3 * r.off : nullptr;
        kp.grid = t_->image ? grid : nullptr;
        kp.kcur = b.kcur;
        kp.vcur = b.vcur;
        kp.pos_k = b.stage + S.pos_k + (size_t) r.off * g.n_head_kv;
        kp.k_norm = w.k_norm;
        kp.steps = steps;
        kp.max_cells = (int) d_.cells;
        kp.pooled_stride = ID;
        kp.eps = g.eps;
        kp.part = 1;
        const bool paged = sc.kv.basin.paged(pos_ + r.off + T);
        const auto pools = sc.kv.bind(kp, qi, paged);
        qk::qsa_dec_kv_post(kp, T, shapes, rope_, s);
        if (paged) qk::basin_written(sc.kv.basin, qi, steps, T, s);
        const qk::QsaIndexerBuffers x = indexer_of(c, qi);
        qk::native_qsa_indexer_append_batch(b.raw, T, pos_ + r.off, 0, w.idx_k_norm, g.eps, x, shapes, d_.cells, rope_, s, grid);
        if (last) return;
        qk::QsaDecQPost qp;
        qp.grid = kp.grid;
        qp.q_full = b.qfull;
        qp.qcur = b.qcur;
        qp.pos_q = b.stage + S.pos_q + (size_t) r.off * g.n_head;
        qp.q_norm = w.q_norm;
        qp.q_idx = b.qidx;
        qp.pos_i = b.stage + S.pos_i + (size_t) r.off * g.idx_heads;
        qp.idx_q_norm = w.idx_q_norm;
        qp.eps = g.eps;
        qk::qsa_dec_q_post(qp, T, shapes, rope_, s);
        // Score up to the last query's block. Keep full query tiles between batches where they fit.
        const int32_t* slice_last = &host_[S.steps + (r.off + T - 1) * qk::kStepCount];
        const int64_t stride = std::min<int64_t>(d_.max_blocks, ((int64_t) slice_last[qk::kStepNBid] + 32) & ~int64_t(31));
        int64_t nb = std::clamp<int64_t>(card_[c].shape.batch * d_.max_blocks / stride, 1, T);
        if (nb < T && nb >= qk::kScoreQueries) nb -= nb % qk::kScoreQueries;
        auto* packed = reinterpret_cast<uint16_t*>(b.attn_scr);
        if (slice_last[qk::kStepNKv] > slice_last[qk::kStepWidth])
            qk::qsa_pack_keys_bf16(x.pooled, ID, slice_last[qk::kStepNBid], packed, s);
        for (int64_t t0 = 0; t0 < T; t0 += nb) {
            const int64_t n = std::min<int64_t>(nb, T - t0);
            const int32_t* st0 = steps + t0 * qk::kStepCount;
            // the batch's last query reaches the most blocks (they rise with the position)
            const int32_t* last_step = &host_[S.steps + (r.off + t0 + n - 1) * qk::kStepCount];
            const int64_t active = (int64_t) last_step[qk::kStepNBid] + 1;
            // the top-k reads no score while the batch's widest query still selects every cell
            if (last_step[qk::kStepNKv] > last_step[qk::kStepWidth])
                qk::qsa_block_scores_bf16(packed, x.dead, b.qidx + t0 * IQ, st0, n, stride, shapes, b.scores, s, active);
            qk::qsa_block_topk(b.scores, st0, n, stride, d_.cap, shapes, b.sel + t0 * d_.cap, s, active, b.topk_scratch);
        }
        // the slice's rows at once, eight neighbours over the union of their selections, into the output product's rows
        const int prefix = slice_last[qk::kStepNKv];
        auto* codes = static_cast<int8_t*>(b.plane);
        float* scales = i8::plane_scales(b.plane, T, HD);
        for (int off = 0; off < T;) {
            const int rows = paged ? qk::basin_batch(T - off, prefix) : T;
            const int32_t* selection = b.sel + off * d_.cap;
            const int32_t* batch = steps + off * qk::kStepCount;
            const auto view = paged ? qk::basin_gather(sc.kv.basin, qi, pools, selection, batch, (int) d_.cap, rows, s, prefix) : pools;
            qk::qsa_prompt_attn(b.qcur + off * HD, b.qfull + off * Q, view, selection, batch, d_.cap, shapes,
                                b.attn_scr, codes + (size_t) off * HD, scales + off, rows, s, T_ > kPromptChunk ? kPromptChunk / 2 : T);
            off += rows;
        }
        const i8::Segment out{w.o.codes, N, b.bo + (size_t) r.off * N, N, w.o.scales};
        i8::gemm_segmented(&out, 1, HD, b.plane, T, i8::Epilogue::StoreF16, s);
    }

    void ffn(int c, int l, const Rows& r) {
        Card& k = card_[c];
        const Bufs& b = k.b;
        const LayerWeights& w = m_.layer(l, c);
        const Geometry& g = g_;
        const cudaStream_t s = strm(c);
        const int N = g.n_embd, F = g.n_ff, E = g.n_expert, K = g.n_used, T = r.n, pairs = T * K;
        const uint16_t* mixed = b.mixed + (size_t) r.off * N;
        core::OnDevice on(k.device);
        qk::f16_gemm(mixed, nullptr, k.extra[(size_t) l].router, N, {b.rlog, E, E}, {b.shg, 1, 1}, T, s);
        qk::native_router_multi(b.rlog, b.ids, b.w, T, E, K, s, true);
        gp::sort(b.ids, T, K, E, b.sort, b.bounds, b.tok, b.dst, b.exp, s);
        if (m_.pack().int4) {
            // the codes the shared expert's product reads, and the same in the routed ones' order
            qk::w4::quantize(mixed, b.xq4, static_cast<int8_t*>(b.plane), i8::plane_scales(b.plane, T, N), T, s);
            qk::w4::Chunk e;
            e.experts = w.experts;
            e.n_expert = E;
            e.pairs = pairs;
            e.bounds = b.bounds;
            e.tok = b.tok;
            e.dst = b.dst;
            e.xq = b.xq4;
            e.xs = i8::plane_scales(b.plane, T, N);
            e.tops = k.extra[(size_t) l].tops;
            e.h = b.h4;
            e.map = b.map;
            e.parts = b.parts4;
            qk::w4::chunk(w.layout, e, s);
        } else {
            routed_iq(b, w, mixed, T, s);
            i8::quantize(mixed, i8::In::F16, T, N, N, b.plane, s);
        }
        // the shared expert on the int8 tensor cores; its gate is applied in the combine
        const i8::Segment gu[2] = {{w.sh_gate.codes, F, b.sgu, 2 * F, w.sh_gate.scales}, {w.sh_up.codes, F, b.sgu + F, 2 * F, w.sh_up.scales}};
        i8::gemm_segmented(gu, 2, N, b.plane, T, i8::Epilogue::Store, s);
        gp::swiglu(b.sgu, b.hsh, T, F, s);
        i8::quantize(b.hsh, i8::In::F32, T, F, F, b.plane, s);
        const bool int4 = m_.pack().int4;
        const i8::Segment down{w.sh_down.codes, N, int4 ? static_cast<void*>(b.shared4) : b.shared, N, w.sh_down.scales};
        i8::gemm_segmented(&down, 1, F, b.plane, T, int4 ? i8::Epilogue::StoreF16 : i8::Epilogue::Store, s);
        uint16_t* bo = b.bo + (size_t) r.off * N;
        if (int4) {
            qk::w4::combine(b.parts4, b.w, b.shared4, b.shg, bo, T, s);
            return;
        }
        qk::CombineMore more;
        more.shared_gate = b.shg;
        more.half = true;
        qk::native_moe_combine_multi(b.parts, b.w, b.shared, bo, N, K, T, s, more);
    }

    /// The sorted pairs through the IQ experts: gate and up in one product, SwiGLU, down into each pair's row.
    void routed_iq(const Bufs& b, const LayerWeights& w, const uint16_t* mixed, int T, cudaStream_t s) {
        const int N = g_.n_embd, F = g_.n_ff, E = g_.n_expert, pairs = T * g_.n_used;
        // a row is rounded once and its blocks copied to each of its pairs: the bytes rounding it a pair gives
        gp::quantize(mixed, b.xt, N, T, s);
        gp::gather(b.xt, T, b.tok, b.xq, pairs, N, s);
        gp::Product p;
        p.w = w.experts;
        p.type = w.layout.gu_type;
        p.w_rows = 2 * F;
        p.w_cols = N;
        p.expert_bytes = w.layout.bytes;
        p.n_expert = E;
        p.xq = b.xq;
        p.bounds = b.bounds;
        p.ids = b.ident;
        p.total_rows = pairs;
        p.map = b.map;
        p.dst = b.gu;
        p.ld_dst = 2 * F;
        gp::product(p, s);
        gp::swiglu(b.gu, b.h, pairs, F, s);
        gp::quantize(b.h, b.xq, F, pairs, s);
        gp::Product d = p;
        d.w = w.experts + w.layout.down_off;
        d.type = w.layout.d_type;
        d.w_rows = N;
        d.w_cols = F;
        d.ids = b.dst;
        d.dst = b.parts;
        d.ld_dst = N;
        gp::product(d, s);
    }

    qk::QsaIndexerBuffers indexer_of(int c, int qi) const {
        const qk::QsaShapes s = card_shapes(g_);
        const uint64_t ID = (uint64_t) g_.idx_dim;
        const PromptCard& sc = st(c);
        qk::QsaIndexerBuffers x;
        x.tail = sc.tail + qi * (uint64_t) (s.idx_block - 1) * ID;
        x.dead = sc.dead + qi * ID;
        x.pooled = sc.pooled + qi * (uint64_t) d_.pooled_rows * ID;
        x.pooled_stride = (int64_t) ID;
        x.block_pos = sc.block_pos + qi * 4;
        return x;
    }

    QwenModel& m_;
    const Geometry& g_;
    const Dims d_;
    const int n_;
    bk::RopeScaling rope_;
    std::vector<int> of_;   // layer -> its index among the GDN or the sparse-attention layers
    Card card_[2];
    int32_t* host_ = nullptr;   // pinned: the chunk's inputs
    std::mutex mu_;
    // the read in progress
    const PromptTarget* t_ = nullptr;
    int T_ = 0;
    int64_t pos_ = 0;
};

}  // namespace

std::unique_ptr<PromptPath> make_prompt(QwenModel& m, std::string& err) {
    auto p = std::make_unique<Prompt>(m);
    if (!p->init(err)) return nullptr;
    return p;
}

uint64_t prompt_bytes(const QwenModel& m, int card, int64_t context) {
    std::string why;
    if (!supported(m, why)) return 0;
    Bufs b;
    uint64_t bytes = 0;
    lay(b, nullptr, shape_of(m, card, context), bytes);
    return bytes + 256 + extra_bytes(m, card);
}

}  // namespace granite::models::qwen4exp
