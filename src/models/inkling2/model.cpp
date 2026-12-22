// src/models/inkling2/model.cpp - loads an Inkling 2 pack: every weight to the main card, the embedding to mapped host
// memory, then the context sized from what the weights leave.
#include "models/inkling2/model.hpp"

#include "granite/artifact/gguf_reader.hpp"
#include "granite/core/card_pair.hpp"
#include "granite/core/elastic_kv.hpp"
#include "granite/core/expert_cache.hpp"
#include "granite/core/loader.hpp"
#include "granite/core/vmm.hpp"
#include "granite/log.hpp"
#include "granite/models/inkling2/iq_dense.hpp"
#include "granite/models/inkling2/iq_experts.hpp"
#include "granite/models/inkling2/kernels.hpp"
#include "granite/platform/file.hpp"
#include "granite/kernels/iq_kernels.hpp"
#include "granite/prefill/moe_mmq.hpp"
#include "models/inkling2/prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <new>

namespace granite::models::inkling2 {
namespace {
namespace bk = granite::kernels;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ6_K = 14;
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4 = 40;
constexpr uint64_t kQ8Row = (uint64_t) kWidth / 32 * 34;   // bytes of a Q8_0 row of the hidden width
// what the sessions share once (the forward's row buffers and expert scratch, the batch windows' logits), what each one
// needs beside its caches (its logits, its windows' graphs) and what the card keeps free for the kernels' modules and the
// driver
constexpr uint64_t kSharedFixed = 768 * kMiB;
constexpr uint64_t kSessionFixed = 96 * kMiB;
constexpr uint64_t kCardSpare = 1024 * kMiB;

// The fused projection rows of a layer: tensor suffix, first row, rows, needed on a full layer only.
struct ProjPart {
    const char* suffix;
    int row0, rows;
    bool full_only;
};
constexpr ProjPart kProjParts[] = {
    {"attn_q.weight", kOffQ, 3072, false},       {"attn_rel.weight", kOffR, 384, false},
    {"attn_gate.weight", kOffGate, 3072, false}, {"attn_sink.weight", kOffSink, 24, false},
    {"attn_k.weight", kRowK, 1024, false},       {"attn_k_conv_proj.weight", kRowK + kOffTaps, 32, true},
    {"attn_v.weight", kRowV, 1024, false},       {"attn_v_conv_proj.weight", kRowV + kOffTaps, 32, true},
};
// A type of fewer than 8 bits a decode window runs as it is (iq_dense.hpp).
bool narrow(const TensorRef* t) { return t && t->type != kTypeQ8_0 && dense_supported(t->type); }
const char* const kStreamNames[kStreams] = {"q", "k", "v", "ffn"};
// A blob's stride on the card: whole blocks of its gate/up type, of its down type and 16 bytes, so the prompt's MMQ
// products can step from expert to expert in whole blocks of either (and a kernel read each expert's blocks in place).
uint64_t expert_stride(int gu_type, int d_type, uint64_t blob) {
    const auto lcm = [](uint64_t x, uint64_t y) {
        uint64_t a = x, b = y;
        while (b) {
            const uint64_t t = a % b;
            a = b;
            b = t;
        }
        return x / a * y;
    };
    int ge = 0, gb = 1, de = 0, db = 1;
    block_geometry((uint32_t) gu_type, ge, gb);
    block_geometry((uint32_t) d_type, de, db);
    const uint64_t unit = lcm(lcm((uint64_t) gb, (uint64_t) db), 16);
    return (blob + unit - 1) / unit * unit;
}

// Queues bytes [at, at + n) of expert `e`'s blob in layer `l` to `dev` on `device`, or to `host` when `dev` is null.
void read_expert(const Pack& pack, int l, int e, uint64_t at, uint64_t n, int file, uint8_t* dev, int device, uint8_t* host,
                 core::LoadPlan& to) {
    std::vector<BlobSpan> spans;
    pack.expert_spans(l, e, at, n, spans);
    uint64_t done = 0;
    for (const BlobSpan& s : spans) {
        // bytes the pack holds (a GGUF's NVFP4 tails) are there already: RAM takes them now, before a step of the plan
        // reads it (place_down_halves); the loader's copies from memory come after the steps
        if (s.mem && !dev) {
            std::memcpy(host + done, s.mem, s.bytes);
            done += s.bytes;
            continue;
        }
        core::LoadItem it;
        if (s.mem) {
            it.from = s.mem;
        } else {
            it.file = file;
            it.off = s.off;
        }
        it.bytes = s.bytes;
        if (dev) {
            it.dev = dev + done;
            it.device = device;
        } else {
            it.host = host + done;
        }
        to.add(it);
        done += s.bytes;
    }
}
}  // namespace

namespace {
// The cached keys and values of one visit of layer `layer` on one card for `context` positions (sharded across `cards`).
uint64_t visit_cache_bytes(const Geometry& g, int layer, int64_t context, InklingModel::KvMode kv, int cards) {
    const uint64_t heads = (uint64_t) (kKvHeads / cards);
    const uint64_t per_pos = kv == InklingModel::KvMode::Int8
                                 ? 2ull * heads * (kHeadDim + (kHeadDim / 64) * 2)
                                 : 2ull * heads * kHeadDim * (kv == InklingModel::KvMode::Fp8 ? 1 : 2);
    return per_pos * (g.swa[(size_t) layer] ? (uint64_t) g.window + kDecodeRows : (uint64_t) context);
}
}  // namespace

uint64_t session_bytes(const Geometry& g, int64_t context, InklingModel::KvMode kv, int cards) {
    uint64_t caches = 0;
    for (const Visit& v : g.visits) caches += visit_cache_bytes(g, v.layer, context, kv, cards);
    return caches + kSessionFixed + (uint64_t) kDecodeRows * (uint64_t) g.n_vocab * 4;
}

uint64_t shared_bytes(const Geometry& g, bool drafter) {
    return kSharedFixed + prompt_bytes(g) + (drafter ? dspark_tap_bytes(std::max(kDecodeRows, kPromptChunk)) : 0);   // PROMPT, DSPARK HOOKS
}

InklingModel::InklingModel() = default;

InklingModel::~InklingModel() {
    for (void* p : dev_) cudaFree(p);
    for (void* p : copy_)
        if (p) cudaFree(p);
    for (const Range& r : ranges_) {
        if (r.handle) core::vmm::unmap(r.va, r.own, r.handle);
        core::vmm::unmap_only(r.va + r.own, r.bytes - r.own);
        core::vmm::release_range(r.va, r.bytes);
    }
    for (unsigned long long h : staging_) core::vmm::release(h);
    if (spill_host_) cudaFreeHost(spill_host_);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

float* InklingModel::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err,
                           float* dst) {
    core::LoadItem it;
    if (!pack_.source(name, Form::F32, floats, file, it, err)) return nullptr;
    void* p = dst;
    if (!p) {
        if (cudaMalloc(&p, floats * 4) != cudaSuccess) {
            err = "out of device memory loading " + name;
            return nullptr;
        }
        dev_.push_back(p);
    }
    it.dev = p;
    it.device = ldev_;
    reads.add(it);
    return static_cast<float*>(p);
}

uint16_t* InklingModel::small_bf16(const std::string& name, uint64_t values, core::LoadPlan& reads, int file, std::string& err,
                                   uint16_t* dst) {
    core::LoadItem it;
    if (!pack_.source(name, Form::Bf16, values, file, it, err)) return nullptr;
    void* p = dst;
    if (!p) {
        if (cudaMalloc(&p, values * 2) != cudaSuccess) {
            err = "out of device memory loading " + name;
            return nullptr;
        }
        dev_.push_back(p);
    }
    it.dev = p;
    it.device = ldev_;
    reads.add(it);
    return static_cast<uint16_t*>(p);
}

model::Result InklingModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                 std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "inkling2: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "inkling2: " + err};
    if (!req.drafter.empty() && !take_drafter(pack_, req.drafter, err)) return {model::Status::Error, "inkling2: --drafter " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    ldev_ = device_;
    kv_ = req.kv == "int8" ? KvMode::Int8 : req.kv == "fp8" ? KvMode::Fp8 : KvMode::Fp16;
    const Geometry& g = pack_.geo;
    desc_.arch = "inkling2";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "inkling2: cannot open " + path};
    const int file = reads.file_fd(fd_);
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "inkling2: " + e}; };
    auto device_buf = [&](uint64_t bytes) -> uint8_t* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        dev_.push_back(p);
        return static_cast<uint8_t*>(p);
    };
    const uint64_t n_embd = (uint64_t) g.n_embd, n_vocab = (uint64_t) g.n_vocab;

    // the token embedding: BF16 or Q8_0 rows in mapped host memory, gathered by the card (Q6_K rows rounded to Q8_0 as
    // they load)
    {
        const TensorRef* t = pack_.find("token_embd.weight");
        const bool q6k = t && t->type == kTypeQ6_K && t->bytes == n_vocab * n_embd / 256 * 210;
        if (!t || !((t->type == kTypeBF16 && t->bytes == n_vocab * n_embd * 2) || (t->type == kTypeQ8_0 && t->bytes == n_vocab * kQ8Row) || q6k))
            return fail(t ? "token_embd.weight is " + std::string(ggml_type_name((uint32_t) t->type)) + ", not BF16, Q8_0 or Q6_K [n_embd][n_vocab]"
                          : "token_embd.weight is missing");
        core::LoadItem it;
        if (q6k) {
            if (!pack_.source("token_embd.weight", Form::Q8_0, n_vocab * n_embd, file, it, err)) return fail(err);
        } else {
            t->source(file, it);
        }
        embd_type_ = q6k ? kTypeQ8_0 : t->type;
        const uint64_t bytes = q6k ? n_vocab * kQ8Row : t->bytes;
        embd_row_ = (size_t) (bytes / n_vocab);
        if (cudaHostAlloc((void**) &embd_host_, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
            return fail("cannot pin the token embedding's host memory");
        if (cudaHostGetDevicePointer((void**) &embd_dev_, embd_host_, 0) != cudaSuccess) return fail("cannot map the token embedding");
        it.host = embd_host_;
        reads.add(it);
    }
    // the head in Q8_0: the file's, or its BF16 or Q6_K rows rounded as they load
    {
        core::LoadItem it;
        if (!pack_.source("output.weight", Form::Q8_0, n_vocab * n_embd, file, it, err)) return fail(err);
        if (!(head_[0] = device_buf(n_vocab * kQ8Row))) return fail("out of device memory loading the head");
        it.dev = head_[0];
        it.device = device_;
        reads.add(it);
    }
    if (!(embed_norm_[0] = small("token_embd_norm.weight", n_embd, reads, file, err)) ||
        !(output_norm_[0] = small("output_norm.weight", n_embd, reads, file, err)) ||
        !(output_query_[0] = small("output_res_query.weight", n_embd, reads, file, err)))
        return fail(err);

    uint64_t dense = n_vocab * kQ8Row, experts = 0;
    // two cards: tensor parallelism when they can (second_); the second card's dense weights read the file ranges the
    // first card's do, so they land as copies of those
    if (!req.peer_devices.empty()) plan_cards(req);
    core::LoadPlan peer;
    const int peer_file = peer.file_fd(fd_);
    for (int card = 0; card < cards(); ++card)
        if (model::Result r = plan_layers(card, card == 0 ? reads : peer, card == 0 ? file : peer_file, dense); !r.ok()) return r;
    if (n_embd == kWidth && narrow(pack_.find("output.weight")))   // the decode windows' own copy of the head
        for (int card = 0; card < cards(); ++card) {
            ldev_ = card_device(card);
            cudaSetDevice(ldev_);
            const int lo = card == 0 ? 0 : head_lo_, hi = card == 0 && cards() > 1 ? head_lo_ : (int) n_vocab;
            if (!dense_tiles("output.weight", (int) n_vocab, lo, hi - lo, card == 0 ? reads : peer, card == 0 ? file : peer_file, head_tiles_[card], err))
                return fail(err);
            if (card == 0) dense += dense_bytes(head_tiles_[0].type, head_tiles_[0].rows);
        }
    ldev_ = device_;
    cudaSetDevice(device_);
    // DSPARK HOOK: the drafter's weights (none with --spec 1), before the context is sized from what the weights leave
    if (req.spec >= 2) {
        const int drafter_file = pack_.drafter_path.empty() ? file : reads.file(pack_.drafter_path);
        if (model::Result r = drafter_plan(pack_, reads, drafter_file, device_, dspark_); !r.ok()) return r;
    }

    // [vision] the image encoder staged before the context is sized; it keeps none of the card: a request's pictures borrow
    // their region from the experts (lend_room) and give it back (refill). What staging leaves on the card (the encoder's
    // kernels, stream and product handle) comes out of the card's spare, which is there for the kernels' modules. Tensor
    // parallelism has no expert memory to lend: the first card keeps the region free.
    uint64_t vision_modules = 0;
    if (req.vision_encoder) {
        size_t before = 0, after = 0, total_b = 0;
        cudaMemGetInfo(&before, &total_b);
        const core::FileRange projector = req.mmproj.empty() ? pack_.vision : core::FileRange(req.mmproj);
        if (!vis_.stage(projector, g.n_embd, err)) return fail("vision: " + err);
        cudaMemGetInfo(&after, &total_b);
        vision_modules = std::min<uint64_t>(before > after ? before - after : 0, kCardSpare / 4);
        vis_.set_lender({[this](uint64_t bytes, std::string& e) { return lend_room(bytes, e); }, [this] { refill(); }});
        if (cards() > 1)
            granite::log::info("granite inkling2", "image encoder: %.2f GiB staged in page-locked RAM, %.2f GiB of the first card kept "
                              "free for a request's pictures (its kernels' %.0f MiB inside the card's spare)",
                              (double) vis_.weights_bytes() / (double) kGiB, (double) vis_.region_bytes() / (double) kGiB,
                              (double) vision_modules / (double) kMiB);
        else
            granite::log::info("granite inkling2", "image encoder: %.2f GiB staged in page-locked RAM, 0 GiB of the card kept for it (its "
                              "kernels' %.0f MiB inside the card's spare; a request's pictures borrow up to %.2f GiB of expert memory "
                              "and give it back)",
                              (double) vis_.weights_bytes() / (double) kGiB, (double) vision_modules / (double) kMiB,
                              (double) vis_.region_bytes() / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    {
        const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
        if (want < 1024 || (g.context_length > 0 && want > g.context_length))
            return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
        const uint64_t spare = kCardSpare - vision_modules;   // [vision]
        const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
        const auto bytes_at = [&](int64_t c) {   // DSPARK HOOK: a session's drafter beside its caches
            return session_bytes(g, c, kv_, cards()) + (dspark_ ? drafter_session_bytes(pack_, c) : 0);
        };
        const uint64_t shared = shared_bytes(g, dspark_ != nullptr);
        if (cards() > 1) {   // tensor parallelism: each card its half of every expert (no spill), checked once they are placed
            if (model::Result r = load_expert_halves(reads, file, experts); !r.ok()) return r;
            for (int c = 0; c < 2; ++c) {
                cudaSetDevice(card_device(c));
                size_t fb = 0, tb = 0;
                cudaMemGetInfo(&fb, &tb);
                const uint64_t pictures = req.vision_encoder ? vis_.region_bytes() : 0;   // [vision]
                const uint64_t need = (c == 0 ? bytes_at(want) : session_bytes(g, want, kv_, cards())) * n_sess +
                                      (c == 0 ? shared + spare + pictures : shared_bytes(g, false) + kCardSpare);
                if (need > fb) {
                    cudaSetDevice(device_);
                    return fail("tensor parallelism: CUDA" + std::to_string(card_device(c)) + " needs " + std::to_string(need >> 20) +
                                " MiB beside its weights for --max-context " + std::to_string(want) + ", " + std::to_string(fb >> 20) +
                                " MiB are free (" + (kv_ != KvMode::Fp16 ? "a smaller --max-context" : "a smaller --max-context or --kv int8") + ")");
                }
            }
            cudaSetDevice(device_);
            ctx_ = want;
            reads.append_reusing(peer);
        } else {
        // the experts: all on the card when they fit beside the asked context; else the least routed go to RAM, just enough
        // (spill.hpp). --expert-cache N keeps at most N on the card (a diagnostic).
        {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            std::vector<uint64_t> stride;
            for (const LayerWeights& w : layers_[0]) stride.push_back(w.expert_stride);
            uint64_t full = 0;
            for (uint64_t st : stride) full += st * (uint64_t) g.n_expert;
            const uint64_t want_b = full + bytes_at(want) * n_sess + shared + spare;
            // when some must go: a margin for the tables and maps allocated after the plan and the driver's own rounding
            const uint64_t short_b = want_b > free_b ? want_b - free_b + 128 * kMiB : 0;
            const int64_t keep = req.expert_cache > 0 ? req.expert_cache : -1;
            if (short_b > 0 || keep >= 0) {
                if (!core::vmm::supported()) return fail("the experts do not fit beside the context and this card has no virtual memory management");
                std::vector<std::pair<int32_t, int32_t>> rank;
                if (!req.expert_profile.empty()) {
                    uint64_t pb = 0;
                    int64_t slots = 0;
                    if (!platform::file_size(req.expert_profile, pb) ||
                        !core::read_expert_profile(core::FileRange{req.expert_profile, 0, pb}, g.n_layers, g.n_expert, rank, slots, err))
                        return fail("expert profile " + req.expert_profile + ": " + err);
                }
                if (!plan_spill(g.n_layers, g.n_expert, stride, core::vmm::granularity(), rank, short_b, keep, spill_, err))
                    return fail(err + " (--max-context " + std::to_string(want) + ")");
                // the RAM experts, the most routed first (the profile's order; without one, layer by layer)
                for (const auto& [l, e] : rank)
                    if (!spill_.slot[(size_t) l].empty() && spill_.slot[(size_t) l][(size_t) e] >= g.n_expert - spill_.n_spill[(size_t) l])
                        spill_order_.emplace_back(l, e);
                if (rank.empty())
                    for (int l = 0; l < g.n_layers; ++l)
                        for (int e = 0; e < g.n_expert; ++e)
                            if (!on_card(l, e)) spill_order_.emplace_back(l, e);
                elastic_ = keep < 0 && want > core::kElasticKvBase;
                uint64_t ram = 0;
                for (int l = 0; l < g.n_layers; ++l) ram += (uint64_t) spill_.n_spill[(size_t) l] * stride[(size_t) l];
                granite::log::info("granite inkling2",
                                  "experts: %lld of %lld in RAM (%.2f GiB, the least routed%s), %.2f GiB on the card with %.0f MiB of "
                                  "prompt staging, so --max-context %lld fits",
                                  (long long) spill_.spilled, (long long) g.n_layers * g.n_expert, (double) ram / (double) kGiB,
                                  rank.empty() ? ", no profile" : " by the profile", (double) spill_.device / (double) kGiB,
                                  (double) spill_.staging / (double) kMiB, (long long) want);
            }
            if (model::Result r = load_experts(reads, file, experts); !r.ok()) return r;
        }
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const uint64_t avail = free_b > spare + shared ? (free_b - spare - shared) / n_sess : 0;
        const uint64_t need = bytes_at(want);
        if (need > avail) {
            const uint64_t per = bytes_at(2) - bytes_at(1);
            const uint64_t base = bytes_at(0);
            const int64_t fits = avail > base ? (int64_t) ((avail - base) / per) : 0;
            return {model::Status::Error, "inkling2: --max-context " + std::to_string(want) + " needs " +
                                              std::to_string(need / kMiB) + " MiB a session; about " + std::to_string(fits) +
                                              " positions fit" + (kv_ != KvMode::Fp16 ? "" : " (--kv int8 halves a position's bytes)")};
        }
        ctx_ = want;
        }
    }
    granite::log::info("granite inkling2", "weights on the GPU: dense %.2f GiB%s, experts %.2f GiB%s; the embedding in host memory (%.2f GiB)",
                      (double) dense / (double) kGiB, cards() > 1 ? " on each card" : "", (double) experts / (double) kGiB,
                      cards() > 1 ? " between the two" : "", (double) (n_vocab * embd_row_) / (double) kGiB);
    model::Result r;
    for (int i = 0; r.ok() && i < std::max(req.sessions, 1); ++i) {
        std::unique_ptr<model::ModelSession> s = make_session(*this, err);
        if (!s) r = {model::Status::Error, "inkling2: " + err};
        else sessions.push_back(std::move(s));
    }
    return r;
}

model::Result InklingModel::plan_layers(int card, core::LoadPlan& to, int file, uint64_t& dense) {
    const Geometry& g = pack_.geo;
    std::string err;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "inkling2: " + e}; };
    auto device_buf = [&](uint64_t bytes) -> uint8_t* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        dev_.push_back(p);
        return static_cast<uint8_t*>(p);
    };
    const uint64_t n_embd = (uint64_t) g.n_embd;
    ldev_ = card_device(card);
    cudaSetDevice(ldev_);
    if (card > 0 && !(embed_norm_[card] = small("token_embd_norm.weight", n_embd, to, file, err))) return fail(err);
    if (card > 0) {   // the second half of the head's rows, which a window's head runs here (session.cpp's split_head)
        head_lo_ = g.n_vocab / 2;
        const uint64_t bytes = (uint64_t) (g.n_vocab - head_lo_) * kQ8Row;
        if (!(head_[1] = device_buf(bytes))) return fail("out of device memory loading the head");
        core::LoadItem it;
        it.from = head_[0] + (uint64_t) head_lo_ * kQ8Row;
        it.from_device = device_;
        it.bytes = bytes;
        it.dev = head_[1];
        it.device = ldev_;
        it.count = 0;   // the first card's read counts it
        to.add(it);
        if (!(output_norm_[1] = small("output_norm.weight", n_embd, to, file, err)) ||
            !(output_query_[1] = small("output_res_query.weight", n_embd, to, file, err)))
            return fail(err);
    }
    // the loop's message queries of every core layer in one array: a pass's messages are one launch
    const uint64_t msg_floats = (uint64_t) kStreams * n_embd;
    if (!(msg_queries_[card] = reinterpret_cast<float*>(device_buf((uint64_t) (g.loop_end - g.loop_start) * msg_floats * 4))))
        return fail("out of device memory loading the loop's message queries");
    layers_[card].assign((size_t) g.n_layers, LayerWeights{});
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[card][(size_t) l];
        const bool full = !g.swa[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        // the fused projection
        if (!(w.proj = device_buf((uint64_t) kProj * kQ8Row))) return fail("out of device memory loading layer " + std::to_string(l));
        cudaMemset(w.proj, 0, (size_t) kProj * kQ8Row);
        for (const ProjPart& part : kProjParts) {
            if (part.full_only && !full) continue;
            core::LoadItem it;
            if (!pack_.source(b + part.suffix, Form::Q8_0, (uint64_t) part.rows * n_embd, file, it, err)) return fail(err);
            it.dev = w.proj + (uint64_t) part.row0 * kQ8Row;
            it.device = ldev_;
            to.add(it);
        }
        // the decode windows' own copy, when the file has any of the matrix in fewer bits: the card's heads' rows
        bool any = false;
        for (const ProjPart& part : kProjParts) any = any || (n_embd == kWidth && narrow(pack_.find(b + part.suffix)));
        if (any)
            for (const ProjPart& part : kProjParts) {
                if (part.full_only && !full) continue;
                const int n = part.rows / cards();
                DenseTiles d;
                if (!dense_tiles(b + part.suffix, part.rows, card * n, n, to, file, d, err)) return fail(err);
                d.row0 += part.row0;
                w.proj_tiles.push_back(d);
                if (card == 0) dense += dense_bytes(d.type, d.rows);
            }
        {
            const uint64_t want = n_embd * (3072 / 32 * 34);
            core::LoadItem it;
            if (!pack_.source(b + "attn_output.weight", Form::Q8_0, n_embd * 3072, file, it, err)) return fail(err);
            if (!(w.out = device_buf(want))) return fail("out of device memory loading layer " + std::to_string(l));
            it.dev = w.out;
            it.device = ldev_;
            to.add(it);
            if (cards() > 1 && !(w.out_part = device_buf(want / cards())))
                return fail("out of device memory loading layer " + std::to_string(l));
        }
        if (card == 0) dense += (uint64_t) kProj * kQ8Row + n_embd * (3072 / 32 * 34) * (cards() > 1 ? 3 : 2) / 2;
        auto S = [&](const char* suffix, uint64_t floats) { return small(b + suffix, floats, to, file, err); };
        if (full) {
            if (!(w.q_norm = S("attn_q_inp_norm.weight", n_embd)) || !(w.k_norm = S("attn_k_inp_norm.weight", n_embd)) ||
                !(w.v_norm = S("attn_v_inp_norm.weight", n_embd)))
                return fail(err);
        } else if (!(w.attn_norm = S("attn_norm.weight", n_embd))) {
            return fail(err);
        }
        if (!(w.q_clip = S("attn_q_clip.weight", kHeads * kHeadDim)) || !(w.r_clip = S("attn_rel_clip.weight", kHeads * kRel)) ||
            !(w.rel_table = S("attn_rel_bias.weight", kRel * kExtent)) || !(w.k_conv = S("attn_k_conv.weight", 1024 * kConv)) ||
            !(w.v_conv = S("attn_v_conv.weight", 1024 * kConv)) || !(w.attn_post_conv = S("attn_post_conv.weight", n_embd * kConv)) ||
            !(w.ffn_post_conv = S("ffn_post_conv.weight", n_embd * kConv)) || !(w.ffn_query = S("ffn_res_query.weight", n_embd)) ||
            !(w.ffn_norm = S("ffn_norm.weight", n_embd)) ||
            !(w.router = S("ffn_gate_inp.weight", (uint64_t) g.n_expert * n_embd)) ||
            !(w.router_bias = S("exp_probs_b.bias", (uint64_t) g.n_expert)))
            return fail(err);
        if (l > 0 && !(w.attn_query = S("attn_res_query.weight", (full ? 3 : 1) * n_embd))) return fail(err);
        if (g.looped(l)) {
            if (!(w.msg_query = small(b + "loop_msg_query.weight", msg_floats, to, file, err,
                                      msg_queries_[card] + (uint64_t) (l - g.loop_start) * msg_floats)))
                return fail(err);
            const uint64_t rank = (uint64_t) g.gate_rank;
            for (int s = 0; s < kStreams; ++s) {
                const std::string c = b + "loop_" + kStreamNames[s] + "_ctrl_";
                if (!(w.ctrl_down[s] = small_bf16(c + "down.weight", rank * 2 * n_embd, to, file, err))) return fail(err);
                uint16_t* gf = reinterpret_cast<uint16_t*>(device_buf(2 * n_embd * rank * 2));
                if (!gf) return fail("out of device memory loading layer " + std::to_string(l));
                if (!small_bf16(c + "gain.weight", n_embd * rank, to, file, err, gf) ||
                    !small_bf16(c + "forget.weight", n_embd * rank, to, file, err, gf + n_embd * rank))
                    return fail(err);
                w.ctrl_gf[s] = gf;
            }
        }
        // the experts' layout (each card's half of them with two); they load once the context has said how many stay on
        // the card
        const ExpertLayer& el = pack_.experts[(size_t) l];
        w.gu_type = el.gu_type;
        w.d_type = el.d_type;
        w.n_ff = g.n_ff_exp / cards();
        if (!bk::native_expert_supported(el.gu_type, el.d_type, g.n_embd, w.n_ff) || !prefill::mmq::supported(el.gu_type) ||
            !prefill::mmq::supported(el.d_type))
            return fail("layer " + std::to_string(l) + "'s experts are " + ggml_type_name((uint32_t) el.gu_type) + " gate/up and " +
                        ggml_type_name((uint32_t) el.d_type) + " down, which the decode or the prompt kernels do not run");
        if (bk::native_expert_layout(el.gu_type, el.d_type, g.n_embd, g.n_ff_exp).bytes != el.blob_bytes)
            return fail("layer " + std::to_string(l) + "'s expert blobs are not in the kernels' layout");
        w.blob_bytes = cards() > 1 ? bk::native_expert_layout(el.gu_type, el.d_type, g.n_embd, w.n_ff).bytes : el.blob_bytes;
        w.expert_stride = expert_stride(el.gu_type, el.d_type, w.blob_bytes);
    }
    return {};
}

model::Result InklingModel::load_experts(core::LoadPlan& reads, int file, uint64_t& experts) {
    const Geometry& g = pack_.geo;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "inkling2: " + e}; };
    auto device_buf = [&](uint64_t bytes) -> uint8_t* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        dev_.push_back(p);
        return static_cast<uint8_t*>(p);
    };
    const uint64_t gran = spill_.any() ? core::vmm::granularity() : 0;
    if (spill_.any()) {
        copy_.assign((size_t) g.n_layers * g.n_expert, nullptr);
        layer_copies_.assign((size_t) g.n_layers, 0);
    }
    // the RAM copies, every spilled layer's in slot order, and the staging their ranges share
    std::vector<uint64_t> host_at((size_t) g.n_layers, 0);
    if (spill_.any()) {
        uint64_t host = 0;
        for (int l = 0; l < g.n_layers; ++l) {
            host_at[(size_t) l] = host;
            host += (uint64_t) spill_.n_spill[(size_t) l] * layers_[0][(size_t) l].expert_stride;
        }
        if (cudaHostAlloc((void**) &spill_host_, host, cudaHostAllocPortable) != cudaSuccess)
            return fail("cannot pin " + std::to_string(host >> 20) + " MiB of RAM for the experts that leave the card");
        std::memset(spill_host_, 0, host);
        for (uint64_t at = 0; at < spill_.staging; at += gran) {
            const unsigned long long h = core::vmm::create(gran);
            if (!h) return fail("out of device memory for the experts' prompt staging");
            staging_.push_back(h);
        }
    }
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[0][(size_t) l];
        const ExpertLayer& el = pack_.experts[(size_t) l];
        const uint64_t eb = (uint64_t) g.n_expert * w.expert_stride;
        std::vector<unsigned long long> table((size_t) g.n_expert);
        const std::vector<int32_t>& slot = spill_.slot.empty() ? std::vector<int32_t>() : spill_.slot[(size_t) l];
        if (slot.empty()) {
            // the prompt path reads the last expert's down rows (n_ff 1152 columns) on to a multiple of 256 values: zeros there
            const uint64_t past = std::max(prefill::mmq::read_past_bytes(el.gu_type, g.n_embd),
                                           prefill::mmq::read_past_bytes(el.d_type, g.n_ff_exp));
            if (core::vmm::supported()) {   // a range of its own, so that a picture can borrow its memory (lend_room)
                const uint64_t vg = core::vmm::granularity();
                Range r;
                r.bytes = r.own = (eb + past + vg - 1) / vg * vg;
                if (!(r.va = core::vmm::reserve(r.bytes))) return fail("cannot reserve the address range of layer " + std::to_string(l) + "'s experts");
                if (!(r.handle = core::vmm::map(r.va, r.own))) {
                    core::vmm::release_range(r.va, r.bytes);
                    return fail("out of device memory loading layer " + std::to_string(l) + "'s experts");
                }
                ranges_.push_back(r);
                w.experts = r.va;
            } else if (!(w.experts = device_buf(eb + past))) {
                return fail("out of device memory loading layer " + std::to_string(l) + "'s experts");
            }
            if (past) cudaMemset(w.experts + eb, 0, past);
            if (w.expert_stride == el.blob_bytes && pack_.experts_contiguous(l)) {
                core::LoadItem it;
                it.file = file;
                it.off = el.offset;
                it.bytes = eb;
                it.dev = w.experts;
                it.device = device_;
                reads.add(it);
            } else {
                if (w.expert_stride != el.blob_bytes) cudaMemset(w.experts, 0, eb);
                for (int e = 0; e < g.n_expert; ++e)
                    read_expert(pack_, l, e, 0, el.blob_bytes, file, w.experts + (uint64_t) e * w.expert_stride, device_, nullptr, reads);
            }
            experts += eb;
            // the experts' addresses, for the plan
            for (int e = 0; e < g.n_expert; ++e) table[(size_t) e] = (unsigned long long) (w.experts + (uint64_t) e * w.expert_stride);
        } else {
            // the kept experts in their own backing, the RAM ones' slots over the shared staging; their blobs in pinned RAM
            const int keep = g.n_expert - spill_.n_spill[(size_t) l];
            Range r;
            r.bytes = (eb + kSlotGuard + gran - 1) / gran * gran;
            r.own = ((uint64_t) keep * w.expert_stride + gran - 1) / gran * gran;
            if (!(r.va = core::vmm::reserve(r.bytes))) return fail("cannot reserve the address range of layer " + std::to_string(l) + "'s experts");
            if (r.own && !(r.handle = core::vmm::map(r.va, r.own))) {
                core::vmm::release_range(r.va, r.bytes);
                return fail("out of device memory loading layer " + std::to_string(l) + "'s experts");
            }
            for (uint64_t at = r.own; at < r.bytes; at += gran) {
                if (core::vmm::map_handle(r.va + at, gran, staging_[(size_t) ((at - r.own) / gran)])) continue;
                core::vmm::unmap_only(r.va + r.own, at - r.own);
                if (r.handle) core::vmm::unmap(r.va, r.own, r.handle);
                core::vmm::release_range(r.va, r.bytes);
                return fail("cannot map the prompt staging under layer " + std::to_string(l) + "'s experts");
            }
            ranges_.push_back(r);
            w.experts = r.va;
            w.n_spill = spill_.n_spill[(size_t) l];
            uint8_t* host = spill_host_ + host_at[(size_t) l];
            w.spill_host = host;
            if (w.expert_stride != el.blob_bytes && r.own) cudaMemset(w.experts, 0, r.own);
            for (int e = 0; e < g.n_expert; ++e) {
                const int s = slot[(size_t) e];
                if (s < keep) {
                    uint8_t* d = w.experts + (uint64_t) s * w.expert_stride;
                    read_expert(pack_, l, e, 0, el.blob_bytes, file, d, device_, nullptr, reads);
                    table[(size_t) e] = (unsigned long long) d;
                } else {
                    read_expert(pack_, l, e, 0, el.blob_bytes, file, nullptr, 0, host + (uint64_t) (s - keep) * w.expert_stride, reads);
                    table[(size_t) e] = 0;   // the CPU computes it (cpu_experts.hpp)
                }
            }
            experts += (uint64_t) keep * w.expert_stride;
            int32_t* map = reinterpret_cast<int32_t*>(device_buf((uint64_t) g.n_expert * 4));
            if (!map || cudaMemcpy(map, slot.data(), (size_t) g.n_expert * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("out of device memory loading layer " + std::to_string(l) + "'s expert slots");
            w.slot_map = map;
        }
        if (!(w.blob_table = reinterpret_cast<unsigned long long*>(device_buf(table.size() * 8))) ||
            cudaMemcpy(w.blob_table, table.data(), table.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("out of device memory loading layer " + std::to_string(l) + "'s expert table");
    }
    return {};
}



model::Result InklingModel::load_expert_halves(core::LoadPlan& reads, int file, uint64_t& experts) {
    const Geometry& g = pack_.geo;
    const int ne = g.n_expert;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "inkling2: " + e}; };
    // card c reads its gate and up rows straight from the file; the down rows hold both cards' columns side by side, so
    // every expert's whole down rows and tail land in RAM first (place_down_halves)
    std::vector<bk::DownHalves::Layer> halves((size_t) g.n_layers);
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& el = pack_.experts[(size_t) l];
        bk::DownHalves::Layer& y = halves[(size_t) l];
        y.whole = bk::native_expert_layout(el.gu_type, el.d_type, g.n_embd, g.n_ff_exp);
        y.half = bk::native_expert_layout(el.gu_type, el.d_type, g.n_embd, layers_[1][(size_t) l].n_ff);
        y.n_expert = ne;
        if (y.whole.bytes != el.blob_bytes || !bk::expert_halves_split(y.whole, y.half))
            return fail("layer " + std::to_string(l) + "'s experts do not split in two (blob or down row bytes)");
    }
    if (std::string err; !down_halves_.reserve(halves, err)) return fail(err);
    for (int c = 0; c < 2; ++c) {
        const int dev = card_device(c);
        cudaSetDevice(dev);
        for (int l = 0; l < g.n_layers; ++l) {
            LayerWeights& w = layers_[c][(size_t) l];
            const ExpertLayer& el = pack_.experts[(size_t) l];
            const bk::NativeExpertLayout& L = halves[(size_t) l].whole;
            const bk::NativeExpertLayout& H = halves[(size_t) l].half;
            const bk::ExpertHalfRows hr = bk::expert_half_rows(L, c, w.n_ff);
            const uint64_t eb = (uint64_t) ne * w.expert_stride;
            // the prompt path reads the last expert's rows on to a multiple of 256 values: zeros there, at the half's width
            const uint64_t past = std::max(prefill::mmq::read_past_bytes(el.gu_type, g.n_embd), prefill::mmq::read_past_bytes(el.d_type, w.n_ff));
            void* p = nullptr;
            if (cudaMalloc(&p, eb + past) != cudaSuccess) return fail("out of device memory loading layer " + std::to_string(l) + "'s experts on CUDA" + std::to_string(dev));
            dev_.push_back(p);
            w.experts = static_cast<uint8_t*>(p);
            cudaMemset(w.experts, 0, eb + past);
            std::vector<unsigned long long> table((size_t) ne);
            for (int e = 0; e < ne; ++e) {
                uint8_t* h = w.experts + (uint64_t) e * w.expert_stride;
                table[(size_t) e] = (unsigned long long) h;
                read_expert(pack_, l, e, hr.gate_at, hr.gate_bytes, file, h, dev, nullptr, reads);
                read_expert(pack_, l, e, hr.up_at, hr.up_bytes, file, h + H.up_off, dev, nullptr, reads);
                if (c == 0)   // the whole down rows and tail, once
                    read_expert(pack_, l, e, L.down_off, L.bytes - L.down_off, file, nullptr, 0, down_halves_.expert(l, e), reads);
            }
            experts += eb;
            if (!(w.blob_table = reinterpret_cast<unsigned long long*>([&]() -> void* {
                    void* t = nullptr;
                    if (cudaMalloc(&t, table.size() * 8) != cudaSuccess) return nullptr;
                    dev_.push_back(t);
                    return t;
                }())) ||
                cudaMemcpy(w.blob_table, table.data(), table.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("out of device memory loading layer " + std::to_string(l) + "'s expert table");
        }
    }
    cudaSetDevice(device_);
    reads.after_reads([this](std::string& err) { return place_down_halves(err); });
    return {};
}

bool InklingModel::place_down_halves(std::string& err) {
    std::vector<bk::DownHalves::Dest> dest[2];
    for (int c = 0; c < 2; ++c)
        for (const LayerWeights& w : layers_[c]) dest[c].push_back({card_device(c), w.experts, w.expert_stride});
    return down_halves_.place(dest, device_, err);
}

void InklingModel::plan_cards(const model::LoadRequest& req) {
    const int peer = req.peer_devices[0];
    // each card stores into the other's receive buffers, and both must reach the same bits
    std::string why = core::pair_cards(device_, peer);
    if (why.empty() && req.expert_cache > 0) why = "--expert-cache is a one-card diagnostic";
    if (!why.empty()) {
        granite::log::warn("granite inkling2", "CUDA%d idles (%s): CUDA%d runs alone", peer, why.c_str(), device_);
        return;
    }
    second_ = peer;
    granite::log::info("granite inkling2", "tensor parallelism on CUDA%d and CUDA%d: each holds every dense weight and half of every expert",
                      device_, peer);
}

model::Result InklingModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (cards() > 1) {   // each card's columns of the output projections, from the rows that have landed
        const size_t row = 3072 / 32 * 34, part = row / 2;
        for (int c = 0; c < 2; ++c) {
            cudaSetDevice(card_device(c));
            for (const LayerWeights& w : layers_[c])
                if (cudaMemcpy2D(w.out_part, part, w.out + c * part, row, part, (size_t) geo().n_embd, cudaMemcpyDeviceToDevice) !=
                    cudaSuccess) {
                    cudaGetLastError();
                    cudaSetDevice(device_);
                    return {model::Status::Error, "inkling2: cannot split the output projections between the cards"};
                }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError();
                cudaSetDevice(device_);
                return {model::Status::Error, "inkling2: cannot split the output projections between the cards"};
            }
        }
        cudaSetDevice(device_);
    }
    if (model::Result r = tile_dense_rows(); !r.ok()) return r;
    if (model::Result r = tile_experts(); !r.ok()) return r;
    if (dspark_) {   // DSPARK HOOK: the drafter's head folds, once the reads have landed
        if (model::Result r = dspark_->finish(head_[0], embd_dev_, embd_type_ == kTypeQ8_0, embed_norm_[0], nullptr); !r.ok())
            return r;
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    if (elastic_) {   // the caches back only their base yet: the RAM experts come back while the card has room
        const uint64_t moved = promote(held_free(kCardSpare));
        granite::log::info("granite inkling2", "elastic spill: %lld of %lld RAM experts copied back to the card (%.2f GiB); they go back "
                          "to RAM, the least routed first, as a conversation's caches grow",
                          (long long) n_copy_, (long long) spill_.spilled, (double) moved / (double) kGiB);
    }
    return {};
}

bool InklingModel::dense_tiles(const std::string& name, int total, int row0, int rows, core::LoadPlan& to, int file, DenseTiles& out,
                               std::string& err) {
    const TensorRef* t = pack_.find(name);
    core::LoadItem it;
    if (narrow(t) && t->bytes == (uint64_t) total * dense_row_bytes(t->type)) {
        out.type = t->type;
        t->source(file, it);
    } else {
        out.type = kTypeQ8_0;
        if (!pack_.source(name, Form::Q8_0, (uint64_t) total * kWidth, file, it, err)) return false;
    }
    const uint64_t row = it.bytes / (uint64_t) total;
    if (it.from) it.from += (uint64_t) row0 * row;
    else it.off += (uint64_t) row0 * row;
    it.bytes = (uint64_t) rows * row;
    void* p = nullptr;
    const size_t bytes = dense_bytes(out.type, rows);
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "out of device memory loading " + name;
        return false;
    }
    dev_.push_back(p);
    cudaMemset(p, 0, bytes);
    out.row0 = row0;
    out.rows = rows;
    out.w = static_cast<uint8_t*>(p);
    it.dev = p;
    it.device = ldev_;
    it.count = 0;   // the Q8_0 copy's read counts it
    to.add(it);
    return true;
}

model::Result InklingModel::tile_dense_rows() {
    for (int c = 0; c < cards(); ++c) {
        cudaSetDevice(card_device(c));
        for (const LayerWeights& w : layers_[c])
            for (const DenseTiles& d : w.proj_tiles) tile_dense(d.type, d.w, d.rows, nullptr);
        if (head_tiles_[c].w) tile_dense(head_tiles_[c].type, head_tiles_[c].w, head_tiles_[c].rows, nullptr);
        const bool done = cudaDeviceSynchronize() == cudaSuccess;
        cudaSetDevice(device_);
        if (!done) return {model::Status::Error, "inkling2: cannot put the dense rows into tiles"};
    }
    return {};
}

bool InklingModel::tiles(const LayerWeights& w) const {
    const Geometry& g = pack_.geo;
    return !spill_.any()   // the CPU's kernels and the staging read GGUF's own order
        && g.gate_softcap > 0.f && g.up_softcap > 0.f   // the tiled kernels take the softcapped SwiGLU only
        && tiled_supported(w.gu_type, w.d_type, g.n_embd, w.n_ff);
}

model::Result InklingModel::tile_experts() {
    const Geometry& g = pack_.geo;
    for (int c = 0; c < cards(); ++c) {
        cudaSetDevice(card_device(c));
        for (LayerWeights& w : layers_[c]) {
            if (!tiles(w)) continue;
            const TiledExperts L = tiled_layout(w.gu_type, w.d_type, w.n_ff, g.gate_softcap, g.up_softcap);
            if (L.bytes != w.blob_bytes) {
                cudaSetDevice(device_);
                return {model::Status::Error, "inkling2: an expert blob of " + std::to_string(w.blob_bytes) + " bytes, not the tiles' " +
                                                  std::to_string(L.bytes)};
            }
            inkling2::tile_experts(L, w.experts, w.expert_stride, g.n_expert, nullptr);
            w.tiled = true;
        }
        const bool done = cudaDeviceSynchronize() == cudaSuccess;
        cudaSetDevice(device_);
        if (!done) return {model::Status::Error, "inkling2: cannot put the experts into tiles"};
    }
    return {};
}

uint64_t InklingModel::promote(uint64_t keep_free) {
    const int ne = geo().n_expert;
    uint64_t moved = 0;
    for (const auto& [l, e] : spill_order_) {
        const size_t i = (size_t) l * ne + e;
        if (copy_[i]) continue;
        const LayerWeights& w = layers_[0][(size_t) l];
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        if (free_b < keep_free + w.expert_stride) break;
        void* p = nullptr;
        if (cudaMalloc(&p, w.expert_stride) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        const int keep = ne - w.n_spill;
        const uint8_t* src = w.spill_host + (uint64_t) (spill_.slot[(size_t) l][(size_t) e] - keep) * w.expert_stride;
        const unsigned long long at = (unsigned long long) p;
        if (cudaMemcpy(p, src, w.expert_stride, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(w.blob_table + e, &at, 8, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(p);
            break;
        }
        copy_[i] = p;
        ++n_copy_;
        ++layer_copies_[(size_t) l];
        moved += w.expert_stride;
    }
    return moved;
}

bool InklingModel::resize_reserve(uint64_t free_bytes, void* stream) {
    const uint64_t before = reserve_;
    reserve_ = free_bytes;
    if (lent_) return true;   // the wake takes the copies back against this reserve
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const uint64_t want = held_free(kCardSpare);
    if (free_b < want) demote(want - free_b, stream);
    else promote(want);
    cudaMemGetInfo(&free_b, &total_b);
    if (free_b >= want) return true;
    // refused: the reserve before it holds again (the image encoder's room is planned against it), with the copies it allows
    reserve_ = before;
    promote(held_free(kCardSpare));
    return false;
}

void InklingModel::lend(bool low, void* stream) {
    if (low) {
        demote(~0ull, stream);
        lent_ = true;
    } else {
        lent_ = false;
        promote(held_free(kCardSpare));
    }
}

const uint8_t* InklingModel::ram_blob(int l, int e) const {
    const LayerWeights& w = layers_[0][(size_t) l];
    if (w.n_spill == 0 || copy_[(size_t) l * geo().n_expert + e]) return nullptr;
    const int slot = spill_.slot[(size_t) l][(size_t) e] - (geo().n_expert - w.n_spill);
    return slot < 0 ? nullptr : w.spill_host + (uint64_t) slot * w.expert_stride;
}

uint64_t InklingModel::cpu_layers() const {
    uint64_t mask = 0;
    for (size_t l = 0; l < layers_[0].size(); ++l)
        if (layers_[0][l].n_spill > (layer_copies_.empty() ? 0 : layer_copies_[l])) mask |= 1ull << l;
    return mask;
}

bool InklingModel::stage_from_card(int l, void* stream) const {
    const LayerWeights& w = layers_[0][(size_t) l];
    if (copy_.empty() || w.n_spill == 0 || layer_copies_[(size_t) l] < w.n_spill) return false;
    const int ne = geo().n_expert;
    for (int e = 0; e < ne; ++e)
        if (const void* c = copy_[(size_t) l * ne + e])
            cudaMemcpyAsync(w.experts + (uint64_t) spill_.slot[(size_t) l][(size_t) e] * w.expert_stride, c, w.expert_stride,
                            cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    return true;
}

uint64_t InklingModel::demote(uint64_t bytes, void* stream) {
    const int ne = geo().n_expert;
    std::vector<size_t> out;
    uint64_t freed = 0;
    for (auto it = spill_order_.rbegin(); it != spill_order_.rend() && freed < bytes; ++it) {
        const size_t i = (size_t) it->first * ne + it->second;
        if (!copy_[i]) continue;
        cudaMemsetAsync(layers_[0][(size_t) it->first].blob_table + it->second, 0, 8, (cudaStream_t) stream);
        out.push_back(i);
        freed += layers_[0][(size_t) it->first].expert_stride;
    }
    if (out.empty()) return 0;
    cudaStreamSynchronize((cudaStream_t) stream);
    for (size_t i : out) {
        cudaFree(copy_[i]);
        copy_[i] = nullptr;
        --n_copy_;
        --layer_copies_[i / (size_t) ne];
    }
    return freed;
}

// [vision] ENC runs between requests and windows: once every stream is idle, nothing reads the experts until refill.
bool InklingModel::lend_room(uint64_t bytes, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "the card failed before the image encoder";
        return false;
    }
    // the region beside the card's spare and the reserve the card holds now (a reserve it could not meet stays unmet)
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const uint64_t want = bytes + std::min<uint64_t>(held_free(kCardSpare), std::max<uint64_t>(free_b, kCardSpare));
    if (free_b < want && n_copy_ > 0) {
        const int64_t before = n_copy_;
        demote(want - free_b, nullptr);
        lend_copies_ += before - n_copy_;
        cudaMemGetInfo(&free_b, &total_b);
    }
    for (size_t i = ranges_.size(); i-- > 0 && free_b < want;) {
        Range& r = ranges_[i];
        if (!r.handle) continue;
        std::unique_ptr<uint8_t[]> keep(new (std::nothrow) uint8_t[r.own]);
        if (!keep || cudaMemcpy(keep.get(), r.va, r.own, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "no RAM for the experts the image encoder borrows from";
            break;
        }
        if (!core::vmm::unmap(r.va, r.own, r.handle)) {
            err = "cannot lend expert memory to the image encoder";
            break;
        }
        r.handle = 0;
        lent_ranges_.push_back({i, std::move(keep)});
        cudaMemGetInfo(&free_b, &total_b);
    }
    lend_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (free_b >= want) return true;
    refill();
    if (err.empty())
        err = "no device memory for the image encoder (" + std::to_string((unsigned long long) (bytes >> 20)) +
              " MiB) even with the experts' memory lent";
    return false;
}

void InklingModel::refill() {
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t back = 0;
    for (auto it = lent_ranges_.rbegin(); it != lent_ranges_.rend(); ++it) {
        Range& r = ranges_[it->range];
        if (!(r.handle = core::vmm::map(r.va, r.own)) ||
            cudaMemcpy(r.va, it->bytes.get(), r.own, cudaMemcpyHostToDevice) != cudaSuccess) {
            // nothing may run on these experts now: the card is out of memory it just had
            granite::log::error("granite inkling2", "the experts lent to the image encoder cannot come back to the card");
            std::abort();
        }
        back += r.own;
    }
    const size_t layers = lent_ranges_.size();
    lent_ranges_.clear();
    const int64_t copies = n_copy_;
    if (elastic_ && !lent_) promote(held_free(kCardSpare));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (layers > 0 || lend_copies_ > 0)
        granite::log::info("granite inkling2", "image encoder: borrowed %lld expert copies and %zu layers' experts (%.2f GiB) in %.0f ms, "
                          "back in %.0f ms (%lld copies)",
                          (long long) lend_copies_, layers, (double) back / (double) kGiB, lend_ms_, ms, (long long) (n_copy_ - copies));
    lend_ms_ = 0;
    lend_copies_ = 0;
}

}  // namespace granite::models::inkling2
