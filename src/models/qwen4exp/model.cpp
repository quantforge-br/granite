// src/models/qwen4exp/model.cpp - places a Qwen4-35B-A3B pack: the E4M3 hyper-connection matrices and the head as
// the file lays them out, each card's int8 projections and experts (its share's rows, model.hpp), the dense pool
// through its index on each card, the token embedding on each card and the shared n-gram table.
#include "models/qwen4exp/model.hpp"

#include "models/qwen4exp/prompt.hpp"

#include "granite/core/card_pair.hpp"
#include "granite/core/device.hpp"
#include "granite/core/loader.hpp"
#include "granite/core/on_device.hpp"
#include "granite/log.hpp"
#include "granite/models/qwen4exp/kernels/dense_w8a8.hpp"
#include "granite/models/qwen4exp/kernels/gsq_moe.hpp"
#include "granite/models/qwen4exp/kernels/w4_experts.hpp"
#include "granite/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <map>
#include <sstream>

namespace granite::models::qwen4exp {
namespace {

namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
/// What the card keeps free beyond the weights and the sessions: the kernels' modules, cuBLAS-free workspaces and the
/// driver's own rounding.
constexpr uint64_t kCardSpare = 768 * kMiB;

model::Result fail(const std::string& e) { return {model::Status::Error, "qwen4exp: " + e}; }

uint64_t align256(uint64_t n) { return (n + 255) & ~uint64_t(255); }

/// The dense pool's rows another form serves (the int8 copies, the GGUF section's): their index row carries a code
/// width and no destination bytes.
bool shape_only_rows(const core::PackFiles& pack, std::set<std::string>& skip, std::string& err) {
    std::vector<uint8_t> index;
    if (!core::read_range(pack.index, index, err)) return false;
    std::istringstream in(std::string((const char*) index.data(), index.size()));
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream f(line);
        std::string name;
        uint64_t v[9] = {};
        f >> name;
        for (uint64_t& x : v) f >> x;
        if (v[8] != 0 && v[5] == 0) skip.insert(name);
    }
    return true;
}

/// Rows (or columns, or heads) [first, first + count) a card holds, in the order it keeps them.
struct Ranges {
    std::vector<std::pair<int64_t, int64_t>> r;
    void add(int64_t first, int64_t count) {
        if (!r.empty() && r.back().first + r.back().second == first) r.back().second += count;
        else r.emplace_back(first, count);
    }
    int64_t total() const {
        int64_t n = 0;
        for (const auto& x : r) n += x.second;
        return n;
    }
    bool whole(int64_t n) const { return r.size() == 1 && r[0].first == 0 && r[0].second == n; }
};

Ranges all_of(int64_t n) {
    Ranges r;
    r.add(0, n);
    return r;
}

/// Card `card` of `n`'s share of a GDN layer: its key heads [card K / n, + K / n) and the value heads that read them
/// (value head h reads key head h mod K), as qkv and convolution channels, value rows (z's rows, ssm_out's columns) and
/// value heads. Card-local value head j is global head (j / (K / n)) K + card K / n + j mod (K / n): it reads local key
/// head j mod (K / n), as the kernels index it.
struct GdnShare {
    Ranges channels, values, heads;
};
GdnShare gdn_share(const Geometry& g, int card, int n) {
    const int64_t S = g.ssm_state, K = g.ssm_k_heads, rep = g.ssm_v_heads / K, nk = K / n, k0 = card * nk;
    GdnShare s;
    s.channels.add(k0 * S, nk * S);
    s.channels.add((K + k0) * S, nk * S);
    for (int64_t r = 0; r < rep; ++r) {
        s.channels.add(2 * K * S + (r * K + k0) * S, nk * S);
        s.values.add((r * K + k0) * S, nk * S);
        s.heads.add(r * K + k0, nk);
    }
    return s;
}

/// Card `card` of `n`'s share of `count` rows (or columns): the `card`th of n equal runs. A card's FFN rows; its sparse
/// attention's key/value heads and the query heads that read them (a query head's rows are its query, then its gate), and
/// the output's columns those query heads write.
Ranges share(int64_t count, int card, int n) {
    Ranges r;
    r.add((int64_t) card * (count / n), count / n);
    return r;
}

}  // namespace

QwenModel::QwenModel(EditOptions edit) : edit_options_(std::move(edit)) {}

QwenModel::~QwenModel() {
    prompt_.reset();
    for (void* p : dev_) cudaFree(p);
    ple_table_.close();
    if (fd_ >= 0) platform::close_fd(fd_);
}

uint8_t* QwenModel::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return static_cast<uint8_t*>(p);
}

std::string QwenModel::plan_cards(const model::LoadRequest& req) {
    cards_ = 1;
    card_dev_[0] = card_dev_[1] = device_;
    if (req.peer_devices.empty()) return {};
    const int peer = req.peer_devices[0];
    const Geometry& g = pack_.geo;
    // each card stores into the other's receive buffers, and both must reach the same bits
    std::string why = core::pair_cards(device_, peer);
    if (why.empty() && (g.ssm_k_heads % 2 != 0 || g.ssm_v_heads % g.ssm_k_heads != 0 || g.n_head_kv % 2 != 0 ||
                        (g.n_ff / 2) % 256 != 0))
        why = "the GDN heads, the attention heads or the FFN rows do not split in two";
    if (!why.empty()) return "CUDA" + std::to_string(device_) + " and CUDA" + std::to_string(peer) + " cannot run together: " + why;
    cards_ = 2;
    card_dev_[1] = peer;
    granite::log::info("granite qwen4exp",
                       "tensor parallelism on CUDA%d and CUDA%d: each holds half of every GDN layer, attention layer and FFN",
                       device_, peer);
    if (std::string err; !core::measure_pair_link(device_, peer, link_, err))
        granite::log::warn("granite qwen4exp", "the link between CUDA%d and CUDA%d: %s", device_, peer, err.c_str());
    else
        granite::log::info("granite qwen4exp", "link CUDA%d to CUDA%d %.1f GB/s, 8 KiB in %.1f us; back %.1f GB/s, %.1f us", device_,
                           peer, link_.gbps[0], link_.us[0], link_.gbps[1], link_.us[1]);
    return {};
}

model::Result QwenModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                              std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return fail("no model path");
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return fail(err);
    if (!read_edit(pack_, edit_options_, edit_, err)) return fail(err);
    if (!req.kv.empty() && req.kv != "int8" && req.kv != "basinkv")
        return fail("--kv " + req.kv + ": expected int8 or basinkv");
    flags_ = req;
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff;
    desc_.context_length = g.context_length;
    // two named cards that cannot pair stop the start: the model never runs on one card in their place
    if (std::string why = plan_cards(req); !why.empty()) return fail(why);
    card_geo_ = g;
    card_geo_.ssm_k_heads /= cards_;
    card_geo_.ssm_v_heads /= cards_;
    card_geo_.n_head /= cards_;
    card_geo_.n_head_kv /= cards_;
    card_geo_.n_ff /= cards_;
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    const int file = reads.file_fd(fd_);

    const core::PackFiles pf = core::PackFiles::from(pack_.src);
    std::set<std::string> skip;
    if (!shape_only_rows(pf, skip, err)) return fail("dense pool: " + err);
    uint64_t on_card[2] = {};
    for (int c = 0; c < cards_; ++c)
        if (model::Result r = place_card(c, file, reads, skip, on_card[c]); !r.ok()) {
            cudaSetDevice(device_);
            return r;
        }
    if (model::Result r = place_i8(file, reads, on_card); !r.ok()) return r;
    if (model::Result r = place_experts(file, reads, on_card); !r.ok()) return r;
    cudaSetDevice(device_);
    // the drafter on the first card; its int8 head's first rows on the second too (DraftHead)
    if (req.spec >= 2) {
        if (model::Result r = dflash2_plan(pack_, reads, file, device_, drafter_); !r.ok()) return r;
        on_card[0] += drafter_->bytes();
        if (cards_ == 2) {
            drafter_->peer = card_dev_[1];
            if (pack_.head.bits == 8 && head_split() >= 2 * kDraftLowRows) {
                cudaSetDevice(card_dev_[1]);
                const model::Result r = place_head(card_dev_[1], file, reads, 0, kDraftLowRows, draft_head_, on_card[1]);
                cudaSetDevice(device_);
                if (!r.ok()) return r;
            }
        }
    }

    // Read the hash constants now. The table uses the space left after the sessions are allocated.
    if (g.ple_multipliers.size() != NGRAM_SIZE || g.ple_head_rows.size() != PLE_N_HEADS || g.ple_head_offsets.size() != PLE_N_HEADS)
        return fail("the n-gram hash's constants are not the engine's shape");
    for (int i = 0; i < NGRAM_SIZE; ++i) ple_consts_.mult[i] = g.ple_multipliers[(size_t) i];
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        ple_consts_.vocab[h] = g.ple_head_rows[(size_t) h];
        ple_consts_.offset[h] = g.ple_head_offsets[(size_t) h];
    }
    if (g.ple_eos >= 0) ple_consts_.eos = g.ple_eos;
    for (int c = 0; c < cards_; ++c)
        if (!resolve(c, err)) {
            cudaSetDevice(device_);
            return fail(err);
        }
    cudaSetDevice(device_);

    // the image encoder (--vision) staged in page-locked RAM before the context is sized: what staging leaves on the
    // card (its kernels, stream and product handle) is gone from what the context sees, and a request's pictures take
    // a region of the first card that the sessions and the n-gram table leave free
    if (req.vision_encoder) {
        const core::FileRange projector = req.mmproj.empty() ? pack_.file.range("vision/mmproj") : core::FileRange(req.mmproj);
        if (!vis_.stage(projector, g.n_embd, err)) return fail("vision: " + err);
        granite::log::info("granite qwen4exp", "image encoder: %.2f GiB staged in page-locked RAM, %.2f GiB of CUDA%d kept free for a "
                           "request's pictures",
                           (double) vis_.weights_bytes() / (double) kGiB, (double) vis_.region_bytes() / (double) kGiB, device_);
    }

    // the context: what the weights leave on each card, less its spare (and on the first, the pictures' region)
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    for (int c = 0; c < cards_; ++c) {
        const uint64_t drafter = drafter_ ? dflash2_session_bytes(*drafter_, c) : 0;
        const uint64_t pictures = c == 0 ? vis_.region_bytes() : 0;
        const uint64_t need = (session_bytes(card_geo_, want, req.kv == "basinkv") + drafter) * n_sess + prompt_bytes(*this, c, want) +
                              kCardSpare + pictures;
        size_t free_b = 0, total_b = 0;
        cudaSetDevice(card_dev_[c]);
        cudaMemGetInfo(&free_b, &total_b);
        if (need > free_b) {
            cudaSetDevice(device_);
            return fail("--max-context " + std::to_string(want) + " needs " + std::to_string(need / kMiB) + " MiB beside the weights on CUDA" +
                        std::to_string(card_dev_[c]) + (pictures ? " (" + std::to_string(pictures / kMiB) + " MiB of it the pictures' region)" : "") +
                        ", " + std::to_string(free_b / kMiB) + " MiB are free");
        }
    }
    cudaSetDevice(device_);
    ctx_ = want;
    for (int c = 0; c < cards_; ++c)
        granite::log::info("granite qwen4exp", "weights on CUDA%d: %.2f GiB", card_dev_[c], (double) on_card[c] / (double) kGiB);
    if (!edits().empty())
        granite::log::info("granite qwen4exp", "the residual edit of layers %d .. %d (%zu layers)", edits().front().layer,
                           edits().back().layer, edits().size());
    prompt_ = make_prompt(*this, err);
    if (!prompt_) granite::log::warn("granite qwen4exp", "prompts read a window at a time: %s", err.c_str());
    else
        for (int c = 0; c < cards_; ++c)
            granite::log::info("granite qwen4exp", "the prompt path: chunks of %d rows, %.2f GiB on CUDA%d", prompt_capacity(cards_),
                               (double) prompt_bytes(*this, c, ctx_) / (double) kGiB, card_dev_[c]);
    for (uint64_t i = 0; i < n_sess; ++i) {
        std::unique_ptr<model::ModelSession> s = make_session(*this, err);
        if (!s) return fail(err);
        sessions.push_back(std::move(s));
    }
    if (const model::Result r = place_table(file, reads); !r.ok()) return r;
    for (const std::unique_ptr<model::ModelSession>& s : sessions)
        if (!reserve_long_lists(*s, err)) return fail(err);
    return {};
}

model::Result QwenModel::place_table(int file, core::LoadPlan& reads) {
    const GgufTensor& t = pack_.ple_table;
    const uint64_t rows = t.shape[1];
    if (!rows || rows > (uint64_t) UINT32_MAX + 1) return fail("n-gram table row count is out of range");
    const uint64_t width = t.bytes / rows;
    // Reserve the same number of whole rows on each peer after the sessions. Leave space for
    // lazy modules, graphs and staging on top of any explicit reserve, and on the first card the pictures' region.
    std::string err;
    if (cards_ == 2 && width == PLE_Q8_ROW_BYTES) {
        const uint64_t reserve = 2 * kGiB + (uint64_t) std::max(flags_.vram_reserve_mib, 0) * kMiB;
        const uint64_t keep[2] = {reserve + vis_.region_bytes(), reserve};
        constexpr uint64_t step = 256 * kMiB;
        uint64_t budget = (rows / 2 * width + step - 1) / step * step;
        for (int c = 0; c < 2; ++c) {
            uint64_t available, total;
            if (!core::device_memory(card_dev_[c], available, total, err)) return fail(err);
            budget = std::min(budget, available > keep[c] ? available - keep[c] : 0);
        }

        // Memory can change between the query and cudaMalloc. Publish no read until both
        // allocations fit. Release a partial pair before retrying, down to a host-only table.
        const auto release = [](uint8_t* p) { cudaFree(p); };
        for (uint64_t chunks = budget / step; chunks; chunks /= 2) {
            const uint64_t count = std::min(rows / 2, chunks * step / width);
            const uint64_t size = count * width;
            std::unique_ptr<uint8_t, decltype(release)> buffers[2];
            for (int c = 0; c < 2; ++c) {
                const core::OnDevice on(card_dev_[c]);
                uint8_t* p = nullptr;
                const cudaError_t rc = cudaMalloc(&p, size);
                if (rc == cudaErrorMemoryAllocation) {
                    cudaGetLastError();
                    break;
                }
                if (rc != cudaSuccess) return fail(std::string("n-gram allocation: ") + cudaGetErrorString(rc));
                buffers[c].reset(p);
                uint64_t available, total;
                if (!core::device_memory(-1, available, total, err)) return fail(err);
                if (available < keep[c]) {
                    buffers[c].reset();
                    break;
                }
            }
            if (!buffers[1]) {
                granite::log::warn("granite qwen4exp", "less VRAM available, reducing the n-gram share");
                continue;
            }
            ple_rows_per_card_ = count;
            for (int c = 0; c < 2; ++c) {
                dev_.push_back(buffers[c].get());
                ple_cards_[c] = buffers[c].release();
                core::LoadItem item;
                item.file = file;
                item.off = t.offset + c * size;
                item.bytes = size;
                item.dev = ple_cards_[c];
                item.device = card_dev_[c];
                reads.add(item);
            }
            break;
        }
    }
    const uint64_t first = 2 * ple_rows_per_card_;
    if (first < rows && !ple_table_.open(flags_.paths.front(), err, {PleIo::Ram, &reads, first}))
        return fail("n-gram table: " + err);
    if (ple_table_.rows() != rows - first) return fail("n-gram row counts disagree");
    granite::log::info("granite qwen4exp", "n-gram table: %.2f GiB per card, %.2f GiB in host memory",
                       (double) (ple_rows_per_card_ * width) / kGiB, (double) ((rows - first) * width) / kGiB);
    return {};
}

model::Result QwenModel::place_card(int c, int file, core::LoadPlan& reads, const std::set<std::string>& skip, uint64_t& on_card) {
    std::string err;
    const int dev = card_dev_[c];
    cudaSetDevice(dev);
    const std::string on = " on CUDA" + std::to_string(dev);
    // whole sections, one allocation each, read as the file lays them out
    const auto section = [&](const char* name, uint8_t*& base) -> model::Result {
        const core::ModelFile::Section* s = pack_.file.find(name);
        if (!s) return fail(std::string("the pack has no ") + name + " section");
        if (!(base = device_buf(s->bytes))) return fail(std::string("out of device memory for the ") + name + " section" + on);
        core::LoadItem it;
        it.file = file;
        it.off = s->offset;
        it.bytes = s->bytes;
        it.dev = base;
        it.device = dev;
        reads.add(it);
        on_card += s->bytes;
        return {};
    };
    if (model::Result r = section("hc_fp8", fp8_base_[c]); !r.ok()) return r;
    if (!edit_.bytes.empty()) {
        // the runtime edit's bases, copied from host memory: one allocation per card, the same layout as the section
        if (!(edit_base_[c] = device_buf(edit_.bytes.size()))) return fail("out of device memory for the residual edit" + on);
        core::LoadItem it;
        it.from = edit_.bytes.data();
        it.bytes = edit_.bytes.size();
        it.dev = edit_base_[c];
        it.device = dev;
        reads.add(it);
        on_card += edit_.bytes.size();
    } else if (!pack_.edits.empty())
        if (model::Result r = section("residual_edit", edit_base_[c]); !r.ok()) return r;

    // the head: each card scores half the vocabulary from a plane of its rows
    {
        const int V = pack_.head.out, split = head_split();
        if (model::Result r = place_head(dev, file, reads, c == 0 ? 0 : split, c == 0 ? split : V - split, head_[c], on_card); !r.ok())
            return r;
    }

    // the dense pool: every row its index places (the projections' rows are their int8 copies')
    const core::PackFiles pf = core::PackFiles::from(pack_.src);
    uint64_t pool_bytes = 0;
    if (!core::WeightTable::pool_bytes(pf, pool_bytes, err, &skip)) return fail("dense pool: " + err);
    uint8_t* pool_base = device_buf(pool_bytes);
    if (!pool_base) return fail("out of device memory for the dense pool" + on);
    if (!pool_[c].load(pf, pool_base, pool_bytes, err, &skip, true, &reads)) return fail("dense pool: " + err);
    on_card += pool_bytes;

    // the token embedding, Q8_0 rows
    if (!(embd_[c] = device_buf(pack_.token_embd.bytes))) return fail("out of device memory for the token embedding" + on);
    core::LoadItem it;
    it.file = file;
    it.off = pack_.token_embd.offset;
    it.bytes = pack_.token_embd.bytes;
    it.dev = embd_[c];
    it.device = dev;
    reads.add(it);
    on_card += pack_.token_embd.bytes;
    return {};
}

int QwenModel::head_split() const {
    const int V = pack_.head.out;
    return cards_ == 1 ? V : (V / 2 + 255) / 256 * 256;
}

model::Result QwenModel::place_head(int dev, int file, core::LoadPlan& reads, int first, int rows, HeadDev& out, uint64_t& on_card) {
    const HeadMatrix& h = pack_.head;
    const int N = h.in;
    // a plane of the rows [first, first + rows): codes, then scales; the int4 plane keeps its rows in blocks of 32, and a
    // split (a multiple of 256) falls between them
    const bool i4 = h.bits == 4;
    const uint64_t row_codes = i4 ? (uint64_t) N / 2 : (uint64_t) N, row_scales = i4 ? (uint64_t) N / 32 * 2 : 4;
    const uint64_t codes = rows * row_codes, scales = rows * row_scales;
    const uint64_t scales_at = i4 ? codes : (codes + 15) & ~uint64_t(15);
    const size_t plane_bytes = i4 ? qk::w4a8_plane_bytes(rows, N) : qk::w8a8_plane_bytes(rows, N);
    uint8_t* plane = device_buf(plane_bytes);
    if (!plane) return fail("out of device memory for the head on CUDA" + std::to_string(dev));
    const std::pair<uint64_t, uint64_t> parts[2] = {{h.codes + first * row_codes, codes}, {h.scales + first * row_scales, scales}};
    for (int i = 0; i < 2; ++i) {
        core::LoadItem it;
        it.file = file;
        it.off = parts[i].first;
        it.bytes = parts[i].second;
        it.dev = plane + (i == 0 ? 0 : scales_at);
        it.device = dev;
        reads.add(it);
    }
    on_card += plane_bytes;
    out.plane = plane;
    out.in = N;
    out.out = rows;
    out.bits = h.bits;
    return {};
}

model::Result QwenModel::place_i8(int file, core::LoadPlan& reads, uint64_t (&on_card)[2]) {
    const Geometry& g = pack_.geo;
    const int N = g.n_embd;
    // a card's copy of one int8 matrix: its rows `rows` of its columns `cols`, codes then scales as the kernels read them
    struct Want {
        std::string name;
        int in = 0, out = 0;
        Ranges rows, cols;
        I8Dev* dst = nullptr;
    };
    std::map<std::string, const uint8_t*> staged;   // whole codes in RAM, once for both cards, where a card takes columns
    for (int c = 0; c < cards_; ++c) {
        const int dev = card_dev_[c];
        cudaSetDevice(dev);
        layers_[c].assign((size_t) g.n_layers, {});
        std::vector<Want> want;
        const auto add = [&](const std::string& name, int in, int out, Ranges rows, Ranges cols, I8Dev& dst) {
            want.push_back({name, in, out, std::move(rows), std::move(cols), &dst});
        };
        for (int l = 0; l < g.n_layers; ++l) {
            LayerWeights& w = layers_[c][(size_t) l];
            if (g.is_qsa(l)) {
                const int Q = g.n_head * g.head_dim * 2, KV = g.n_head_kv * g.head_dim, O = g.n_head * g.head_dim;
                const int IQ = g.idx_heads * g.idx_dim;
                add(blk(l, "attn_q.weight"), N, Q, share(Q, c, cards_), all_of(N), w.q);
                add(blk(l, "attn_k.weight"), N, KV, share(KV, c, cards_), all_of(N), w.k);
                add(blk(l, "attn_v.weight"), N, KV, share(KV, c, cards_), all_of(N), w.v);
                add(blk(l, "attn_output.weight"), O, N, all_of(N), share(O, c, cards_), w.o);
                add(blk(l, "indexer.q_proj.weight"), N, IQ, all_of(IQ), all_of(N), w.idx_q_i8);
                add(blk(l, "indexer.k_proj.weight"), N, g.idx_dim, all_of(g.idx_dim), all_of(N), w.idx_k_i8);
            } else {
                const int C = g.conv_channels(), V = g.value_dim();
                const GdnShare s = gdn_share(g, c, cards_);
                add(blk(l, "attn_qkv.weight"), N, C, s.channels, all_of(N), w.qkv);
                add(blk(l, "attn_gate.weight"), N, V, s.values, all_of(N), w.z);
                add(blk(l, "ssm_out.weight"), V, N, all_of(N), s.values, w.ssm_out);
            }
            const Ranges f = share(g.n_ff, c, cards_);
            add(blk(l, "ffn_gate_shexp.weight"), N, g.n_ff, f, all_of(N), w.sh_gate);
            add(blk(l, "ffn_up_shexp.weight"), N, g.n_ff, f, all_of(N), w.sh_up);
            add(blk(l, "ffn_down_shexp.weight"), g.n_ff, N, all_of(N), f, w.sh_down);
        }
        uint64_t bytes = 0;
        for (const Want& x : want) bytes = align256(bytes) + (uint64_t) x.cols.total() * x.rows.total() + (uint64_t) x.rows.total() * 4;
        uint8_t* base = device_buf(bytes);
        if (!base) return fail("out of device memory for the int8 projections on CUDA" + std::to_string(dev));
        on_card[c] += bytes;
        uint64_t at = 0;
        for (const Want& x : want) {
            const I8Matrix* m = pack_.i8(x.name);
            if (!m || m->in != x.in || m->out != x.out)
                return fail(x.name + (m ? " is not int8 [" + std::to_string(x.out) + "][" + std::to_string(x.in) + "]" : " has no int8 copy"));
            const uint64_t in_l = (uint64_t) x.cols.total(), out_l = (uint64_t) x.rows.total(), in = (uint64_t) x.in;
            at = align256(at);
            uint8_t* codes = base + at;
            uint8_t* scales = codes + in_l * out_l;
            at += in_l * out_l + out_l * 4;
            x.dst->codes = (const int8_t*) codes;
            x.dst->scales = (const float*) scales;
            x.dst->in = (int) in_l;
            x.dst->out = (int) out_l;
            const auto item = [&](uint64_t off, uint64_t n, uint8_t* to, uint8_t* host) {
                core::LoadItem it;
                it.file = file;
                it.off = off;
                it.bytes = n;
                it.dev = to;
                it.host = host;
                it.device = dev;
                reads.add(it);
            };
            if (x.cols.whole(x.in)) {   // whole rows: each range read straight to the card
                uint64_t r = 0;
                for (const auto& [first, count] : x.rows.r) {
                    item(m->codes + (uint64_t) first * in, (uint64_t) count * in, codes + r * in, nullptr);
                    item(m->scales + (uint64_t) first * 4, (uint64_t) count * 4, scales + r * 4, nullptr);
                    r += (uint64_t) count;
                }
                continue;
            }
            if (!x.rows.whole(x.out)) return fail(x.name + ": a card takes either rows or columns of a matrix");
            const uint8_t*& whole = staged[x.name];
            if (!whole) {
                stage_.emplace_back(new (std::nothrow) uint8_t[in * x.out]);
                if (!stage_.back()) return fail("cannot hold " + x.name + " in RAM to split its columns");
                whole = stage_.back().get();
                item(m->codes, in * x.out, nullptr, stage_.back().get());
            }
            item(m->scales, (uint64_t) x.out * 4, scales, nullptr);   // a row's scale stays the row's
            uint64_t col = 0;
            for (const auto& [first, count] : x.cols.r) {
                gathers_.push_back({dev, codes + col, whole + first, in_l, in, (uint64_t) count, (uint64_t) x.out});
                col += (uint64_t) count;
            }
        }
    }
    return {};
}

kernels::ExpertBlob QwenModel::blob_of(const ExpertLayer& e, int64_t n_ff) const {
    return pack_.int4 ? qk::w4::layout(n_ff) : qk::gsq_layout(e.gu_type, e.d_type, n_ff);
}

bool QwenModel::tile_experts(std::string& err) {
    for (int c = 0; pack_.int4 && c < cards_; ++c) {
        const core::OnDevice on(card_dev_[c]);
        for (const LayerWeights& w : layers_[c]) qk::w4::tile(w.layout, const_cast<uint8_t*>(w.experts), pack_.geo.n_expert, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "cannot put the experts in tiles on CUDA" + std::to_string(card_dev_[c]);
            return false;
        }
    }
    return true;
}

model::Result QwenModel::place_experts(int file, core::LoadPlan& reads, uint64_t (&on_card)[2]) {
    const Geometry& g = pack_.geo;
    const core::ModelFile::Section* s = pack_.file.find("experts");
    if (!s) return fail("the pack has no experts section");
    if (cards_ == 1) {   // the section as the file lays it out
        cudaSetDevice(card_dev_[0]);
        uint8_t* base = device_buf(s->bytes);
        if (!base) return fail("out of device memory for the experts section");
        core::LoadItem it;
        it.file = file;
        it.off = s->offset;
        it.bytes = s->bytes;
        it.dev = base;
        it.device = card_dev_[0];
        reads.add(it);
        on_card[0] += s->bytes;
        for (int l = 0; l < g.n_layers; ++l) {
            const ExpertLayer& e = pack_.experts[(size_t) l];
            layers_[0][(size_t) l].experts = base + (e.offset - s->offset);
            auto& layout = layers_[0][(size_t) l].layout;
            layout = blob_of(e, g.n_ff);
            if (layout.bytes != e.blob_bytes) return fail("expert blob size disagrees with the native layout");
        }
        reads.after_reads([this](std::string& err) { return tile_experts(err); });
        return {};
    }
    // card c reads its gate and up rows straight from the file; the down rows hold both cards' columns side by side, so
    // every expert's whole down rows land in RAM first and each card's are cut from there once the reads are in
    const int ne = g.n_expert;
    std::vector<bk::DownHalves::Layer> halves((size_t) g.n_layers);
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& el = pack_.experts[(size_t) l];
        bk::DownHalves::Layer& y = halves[(size_t) l];
        y.whole = bk::native_expert_layout(el.gu_type, el.d_type, g.n_embd, g.n_ff);
        y.half = bk::native_expert_layout(el.gu_type, el.d_type, g.n_embd, card_geo_.n_ff);
        y.n_expert = ne;
        if (y.whole.bytes != el.blob_bytes || !bk::expert_halves_split(y.whole, y.half))
            return fail("layer " + std::to_string(l) + "'s experts do not split in two (blob or down row bytes)");
    }
    if (std::string err; !down_halves_.reserve(halves, err)) return fail(err);
    for (int c = 0; c < 2; ++c) {
        const int dev = card_dev_[c];
        cudaSetDevice(dev);
        uint64_t bytes = 0;
        for (const bk::DownHalves::Layer& y : halves) bytes += (uint64_t) ne * y.half.bytes;
        uint8_t* base = device_buf(bytes);
        if (!base) return fail("out of device memory for the experts' halves on CUDA" + std::to_string(dev));
        on_card[c] += bytes;
        uint64_t at = 0;
        for (int l = 0; l < g.n_layers; ++l) {
            const ExpertLayer& el = pack_.experts[(size_t) l];
            const bk::NativeExpertLayout &L = halves[(size_t) l].whole, &H = halves[(size_t) l].half;
            const bk::ExpertHalfRows hr = bk::expert_half_rows(L, c, H.n_ff);
            LayerWeights& w = layers_[c][(size_t) l];
            w.experts = base + at;
            w.layout = blob_of(el, card_geo_.n_ff);
            if (w.layout.bytes != H.bytes) return fail("layer " + std::to_string(l) + "'s expert halves disagree with the kernels' layout");
            for (int e = 0; e < ne; ++e) {
                const uint64_t blob = el.offset + (uint64_t) e * el.blob_bytes;
                uint8_t* h = base + at + (uint64_t) e * H.bytes;
                const auto item = [&](uint64_t off, uint64_t n, uint8_t* to, uint8_t* host) {
                    core::LoadItem it;
                    it.file = file;
                    it.off = off;
                    it.bytes = n;
                    it.dev = to;
                    it.host = host;
                    it.device = dev;
                    reads.add(it);
                };
                item(blob + hr.gate_at, hr.gate_bytes, h, nullptr);
                item(blob + hr.up_at, hr.up_bytes, h + H.up_off, nullptr);
                if (c == 0)   // the whole down rows and tail, once
                    item(blob + L.down_off, L.bytes - L.down_off, nullptr, down_halves_.expert(l, e));
            }
            at += (uint64_t) ne * H.bytes;
        }
    }
    reads.after_reads([this](std::string& err) {
        std::vector<bk::DownHalves::Dest> dest[2];
        for (int c = 0; c < 2; ++c)
            for (const LayerWeights& w : layers_[c]) dest[c].push_back({card_dev_[c], const_cast<uint8_t*>(w.experts), w.layout.bytes});
        return down_halves_.place(dest, device_, err) && tile_experts(err);
    });
    return {};
}

bool QwenModel::resolve(int card, std::string& err) {
    const core::OnDevice on(card_dev_[card]);   // the card's own copies of the GDN rows
    const Geometry& g = pack_.geo;
    const core::ModelFile::Section* fps = pack_.file.find("hc_fp8");
    const core::WeightTable& table = pool_[card];
    const auto pool = [&](const std::string& name, uint64_t values, int kind) -> const core::WeightRef* {
        const core::WeightRef* w = table.find(name);
        if (!w || !w->resident || w->data == nullptr || (uint64_t) w->elements != values || (kind >= 0 && (int) w->kind != kind)) {
            if (err.empty()) err = name + (w ? " is not the dense row the kernels read" : " is missing from the dense pool");
            return nullptr;
        }
        return w;
    };
    const int kF32 = (int) core::WeightKind::F32, kBf16 = (int) core::WeightKind::Bf16InF32;
    const auto f32 = [&](const std::string& n, uint64_t v) -> const float* {
        const core::WeightRef* w = pool(n, v, kF32);
        return w ? (const float*) w->data : nullptr;
    };
    const auto bf16 = [&](const std::string& n, uint64_t v) -> const uint16_t* {
        const core::WeightRef* w = pool(n, v, kBf16);
        return w ? (const uint16_t*) w->data : nullptr;
    };
    const auto fp8 = [&](const std::string& n, int rows, int cols) {
        Fp8Dev d;
        const core::HcFp8Copy* c = core::hc_fp8_find(n, rows, cols);
        if (!c) {
            if (err.empty()) err = n + " has no E4M3 copy of [" + std::to_string(rows) + "][" + std::to_string(cols) + "]";
            return d;
        }
        d.codes = fp8_base_[card] + (c->codes - fps->offset);
        d.scales = (const uint16_t*) (fp8_base_[card] + (c->scales - fps->offset));
        d.rows = rows;
        d.cols = cols;
        return d;
    };
    // the card's rows of the GDN vectors the pool holds whole, copied once the pool has landed
    struct Rows {
        std::string name;
        uint64_t values;
        int kind;
        const Ranges* rows;
        uint64_t row_values;
        const void** dst;
    };
    std::vector<Rows> rows;
    std::vector<GdnShare> shares;
    shares.reserve((size_t) g.n_layers);
    const int N = g.n_embd, HN = g.hc * g.n_embd, LR = g.hc_lr;
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[card][(size_t) l];
        const char* site[2] = {"hc_attn_", "hc_ffn_"};
        for (int h = 0; h < 2; ++h) {
            const std::string p = std::string(site[h]);
            w.hc[h].norm = f32(blk(l, (p + "norm.weight").c_str()), (uint64_t) HN);
            w.hc[h].inject = bf16(blk(l, (p + "inject.weight").c_str()), (uint64_t) g.hc * HN);
            w.hc[h].down = fp8(blk(l, (p + "down.weight").c_str()), LR, HN);
            w.hc[h].up = fp8(blk(l, (p + "up.weight").c_str()), HN, LR);
        }
        if (g.is_qsa(l)) {
            w.q_norm = f32(blk(l, "attn_q_norm.weight"), (uint64_t) g.head_dim);
            w.k_norm = f32(blk(l, "attn_k_norm.weight"), (uint64_t) g.head_dim);
            w.idx_q = bf16(blk(l, "indexer.q_proj.weight"), (uint64_t) g.idx_heads * g.idx_dim * N);
            w.idx_k = bf16(blk(l, "indexer.k_proj.weight"), (uint64_t) g.idx_dim * N);
            w.idx_q_norm = f32(blk(l, "indexer.q_norm.weight"), (uint64_t) g.idx_dim);
            w.idx_k_norm = f32(blk(l, "indexer.k_norm.weight"), (uint64_t) g.idx_dim);
        } else {
            const uint64_t C = (uint64_t) g.conv_channels(), HV = (uint64_t) g.ssm_v_heads;
            shares.push_back(gdn_share(g, card, cards_));
            const GdnShare& s = shares.back();
            rows.push_back({blk(l, "ssm_alpha.weight"), HV * N, kBf16, &s.heads, (uint64_t) N, (const void**) &w.alpha});
            rows.push_back({blk(l, "ssm_beta.weight"), HV * N, kBf16, &s.heads, (uint64_t) N, (const void**) &w.beta});
            rows.push_back({blk(l, "ssm_conv1d.weight"), C * g.ssm_conv, kF32, &s.channels, (uint64_t) g.ssm_conv, (const void**) &w.conv1d});
            rows.push_back({blk(l, "ssm_dt.bias"), HV, kF32, &s.heads, 1, (const void**) &w.dt_bias});
            rows.push_back({blk(l, "ssm_a"), HV, kF32, &s.heads, 1, (const void**) &w.ssm_a});
            w.ssm_norm = f32(blk(l, "ssm_norm.weight"), (uint64_t) g.ssm_state);
        }
        w.router = bf16(blk(l, "ffn_gate_inp.weight"), (uint64_t) g.n_expert * N);
        w.sh_gate_inp = bf16(blk(l, "ffn_gate_inp_shexp.weight"), (uint64_t) N);
    }
    uint64_t bytes = 0;
    std::vector<const core::WeightRef*> refs;
    for (const Rows& r : rows) {
        const core::WeightRef* w = pool(r.name, r.values, r.kind);
        if (!w) return false;
        refs.push_back(w);
        bytes = align256(bytes) + (uint64_t) r.rows->total() * r.row_values * (w->bytes / (uint64_t) w->elements);
    }
    uint8_t* base = bytes ? device_buf(bytes) : nullptr;
    if (bytes && !base) {
        err = "out of device memory for the GDN rows on CUDA" + std::to_string(card_dev_[card]);
        return false;
    }
    uint64_t at = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        const Rows& r = rows[i];
        const uint64_t row = r.row_values * (refs[i]->bytes / (uint64_t) refs[i]->elements);
        at = align256(at);
        *r.dst = base + at;
        for (const auto& [first, count] : r.rows->r) {
            gathers_.push_back({card_dev_[card], base + at, (const uint8_t*) refs[i]->data + (uint64_t) first * row, row * count, row * count,
                                row * count, 1});
            at += row * (uint64_t) count;
        }
    }
    if (!edits().empty()) {
        // a runtime edit's bases are relative to its copied bytes; a section's are absolute in the file
        const uint64_t base = edit_.bytes.empty() ? pack_.file.find("residual_edit")->offset : 0;
        for (const ResidualEdit& e : edits()) {
            LayerWeights& w = layers_[card][(size_t) e.layer];
            w.edit = (const float*) (edit_base_[card] + (e.basis - base));
            w.edit_scale = e.scale;
        }
    }
    head_hc_[card].norm = f32("output_hc_norm.weight", (uint64_t) HN);
    head_hc_[card].down = fp8("output_hc_down.weight", LR, HN);
    head_hc_[card].up = fp8("output_hc_up.weight", HN, LR);
    const int P = g.ple_layer;
    PleWeights& pw = ple_[card];
    pw.key_bf16 = bf16(blk(P, "ple_key.weight"), (uint64_t) HN * N);
    pw.value_bf16 = bf16(blk(P, "ple_value.weight"), (uint64_t) N * N);
    pw.norm_query = f32(blk(P, "ple_norm_query.weight"), (uint64_t) HN);
    pw.norm_key = f32(blk(P, "ple_norm_key.weight"), (uint64_t) HN);
    pw.norm_conv = f32(blk(P, "ple_norm_conv.weight"), (uint64_t) HN);
    // F16 taps, two bytes each on the card
    if (const core::WeightRef* c = table.find(blk(P, "ple_conv1d.weight"));
        c && c->resident && (uint64_t) c->elements == (uint64_t) HN * PLE_CONV_KERNEL && c->bytes == (uint64_t) HN * PLE_CONV_KERNEL * 2) {
        pw.conv1d_f16 = (const uint16_t*) c->data;
    } else if (err.empty()) {
        err = blk(P, "ple_conv1d.weight") + " is not the F16 row the kernels read";
    }
    return err.empty();
}

bool QwenModel::run_gathers(std::string& err) {
    for (const Gather& x : gathers_) {
        cudaSetDevice(x.device);
        if (cudaMemcpy2D(x.dst, x.dpitch, x.src, x.spitch, x.width, x.height, cudaMemcpyDefault) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot place a card's rows of the GDN layers or the shared expert";
            break;
        }
    }
    for (int c = 0; c < cards_ && err.empty(); ++c) {
        cudaSetDevice(card_dev_[c]);
        if (cudaDeviceSynchronize() != cudaSuccess) err = "the load left CUDA" + std::to_string(card_dev_[c]) + " in an error";
    }
    cudaSetDevice(device_);
    gathers_.clear();
    stage_.clear();
    return err.empty();
}

model::Result QwenModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    // The loader has filled both card ranges and pinned any rows left in host memory.
    std::string err;
    if (!run_gathers(err)) return fail(err);
    if (prompt_ && !prompt_->weights(err)) return fail(err);
    PleHostView v;
    std::string why;
    if (ple_table_.rows()) {
        if (!ple_table_.host_view(v) || !ple_dev_get(v, ple_consts_, ple_dev_, why))
            return fail("the card cannot read the n-gram table in host memory" + (why.empty() ? std::string() : ": " + why));
    } else {
        ple_dev_.consts = ple_consts_;
        ple_dev_.row_bytes = PLE_Q8_ROW_BYTES;
    }
    ple_dev_.per_card = ple_rows_per_card_;
    ple_dev_.n_rows = pack_.ple_table.shape[1];
    for (int c = 0; c < 2; ++c) ple_dev_.card[c] = ple_cards_[c];
    if (drafter_) {   // the drafter reads the target's head (each card its part) and embedding
        DraftHead h;
        h.bits = head_[0].bits;
        h.plane[0] = head_[0].plane;
        h.rows[0] = head_[0].out;
        h.parts = 1;
        if (cards_ == 2) {
            h.plane[1] = head_[1].plane;
            h.first[1] = head_split();
            h.rows[1] = head_[1].out;
            h.low = draft_head_.plane;
            h.low_rows = draft_head_.out;
            h.parts = 2;
        }
        const core::OnDevice on(device_);
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return fail("cannot make a stream to finish the drafter");
        const model::Result r = drafter_->finish(h, embd_[0], s);
        cudaStreamDestroy(s);
        if (!r.ok()) return r;
    }
    return {};
}

}  // namespace granite::models::qwen4exp
