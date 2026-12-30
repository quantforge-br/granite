#include "granite/platform/file.hpp"
#include <cstring>
#include "models/mistral5/model.hpp"
#include "models/mistral5/dflash2.hpp"
#include "granite/core/card_pair.hpp"
#include "granite/core/load_progress.hpp"
#include "granite/log.hpp"
#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>

namespace granite::models::mistral5 {
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp8 = 46;
constexpr int kTypeMxfp6 = kMxfp6Type;

bool mx_type(int type) { return type == kTypeMxfp8 || type == kTypeMxfp6; }
uint64_t mx_bytes(int type, int64_t rows, int64_t K) {
    return (uint64_t) rows * (uint64_t) (K / 128) * (type == kTypeMxfp6 ? 100 : 132);
}

// The parts of `t` (units of `unit` bytes along its leading dimension) one after another in the card's memory.
void* Mistral5Model::part(Card& c, const core::PackTensor& t, uint64_t unit, const Parts& parts, core::LoadPlan& reads, int file) {
    const Parts whole{{0, (int64_t) (t.bytes / unit)}};
    const Parts& ps = parts.empty() ? whole : parts;
    uint64_t bytes = 0;
    for (const auto& [first, count] : ps) bytes += (uint64_t) count * unit;
    check(cudaSetDevice(c.id));
    auto* p = static_cast<uint8_t*>(c.alloc(bytes));
    uint64_t at = 0;
    for (const auto& [first, count] : ps) {
        core::LoadItem it;
        it.file = file;
        it.off = t.offset + (uint64_t) first * unit;
        it.bytes = (uint64_t) count * unit;
        it.dev = p + at;
        it.device = c.id;
        reads.add(it);
        at += it.bytes;
    }
    return p;
}

float* Mistral5Model::small(Card& c, const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err,
                            uint64_t unit, const Parts& parts) {
    return small(c, pack_.find(name), name, floats, reads, file, err, unit, parts);
}

float* Mistral5Model::small(Card& c, const core::PackTensor* t, const std::string& name, uint64_t floats, core::LoadPlan& reads,
                            int file, std::string& err, uint64_t unit, const Parts& parts) {
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    return static_cast<float*>(part(c, *t, unit * 4, parts, reads, file));
}

bool Mistral5Model::mx(Card& c, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx& m,
                        std::string& err, const Parts& parts) {
    return mx(c, pack_.find(name), name, rows, K, reads, file, m, err, parts);
}

bool Mistral5Model::mx(Card& c, const core::PackTensor* t, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads,
                        int file, Mx& m, std::string& err, const Parts& parts) {
    if (!t || t->shape != std::vector<uint64_t>{(uint64_t)K,(uint64_t)rows} || !mx_type(t->type) || K % 128 || rows % 16 || t->bytes != mx_bytes(t->type, rows, K)) {
        err = name + (t ? " is not MXFP8 or MXFP6 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    int64_t n = parts.empty() ? rows : 0;
    for (const auto& [first, count] : parts) n += count;
    if (n % 16) { err = name + ": a card's rows are not whole blocks"; return false; }
    m = {static_cast<const uint8_t*>(part(c, *t, mx_bytes(t->type, 1, K), parts, reads, file)), n, K, t->type == kTypeMxfp6};
    if (m.six) c.six.push_back(m);
    return true;
}

// A half of every row's columns: a row's blocks of 128 values are whole in it.
bool Mistral5Model::mx_cols(Card& c, int of, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, Mx& m,
                            std::string& err) {
    const core::PackTensor* const t = pack_.find(name);
    if (!t || t->shape != std::vector<uint64_t>{(uint64_t)K,(uint64_t)rows} || !mx_type(t->type) || K % 256 || rows % 16 || t->bytes != mx_bytes(t->type, rows, K)) {
        err = name + (t ? " is not MXFP8 or MXFP6 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    const uint64_t bytes = t->bytes / 2;
    check(cudaSetDevice(c.id));
    auto* p = static_cast<uint8_t*>(c.alloc(bytes));
    c.columns.push_back({t, p, of, rows});
    reads.counts(c.id, bytes);
    m = {p, rows, K / 2, t->type == kTypeMxfp6};
    if (m.six) c.six.push_back(m);
    return true;
}

bool Mistral5Model::bf16(Card& c, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
                         std::string& err, const Parts& parts) {
    return bf16(c, pack_.find(name), name, rows, K, reads, file, m, err, parts);
}

bool Mistral5Model::bf16(Card& c, const core::PackTensor* t, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads,
                         int file, Bf16& m, std::string& err, const Parts& parts) {
    if (!t || t->shape != std::vector<uint64_t>{(uint64_t)K,(uint64_t)rows} || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    int64_t n = parts.empty() ? rows : 0;
    for (const auto& [first, count] : parts) n += count;
    m = {static_cast<const uint16_t*>(part(c, *t, (uint64_t) K * 2, parts, reads, file)), n, K};
    return true;
}

bool Mistral5Model::ports(Card& c, const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err) {
    const std::string n = b + port;
    return (p.read = small(c, n + "_read", kStreams, reads, file, err)) && (p.write = small(c, n + "_write", kStreams, reads, file, err)) &&
           (p.retain = small(c, n + "_retain", kStreams, reads, file, err));
}

// The card's query heads' rows, then the key's and the value's (both cards hold the one key and value head).
bool Mistral5Model::sdsa(Card& c, const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim, hq = qd / 2;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return mx(c, b + "attn_qkv", qd + 2 * g.head_dim, E, reads, file, w.qkv, err, {{c.index * hq, hq}, {qd, 2 * g.head_dim}}) &&
           mx_cols(c, c.index, b + "attn_out", E, qd, reads, w.out, err) &&
           mx(c, b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
           bf16(c, b + "idx_kw", kw_rows, E, reads, file, w.idx_kw, err) &&
           (w.q_norm = small(c, b + "idx_q_norm", (uint64_t) E, reads, file, err)) &&
           (w.q_norm_b = small(c, b + "idx_q_norm_b", (uint64_t) E, reads, file, err)) &&
           (w.k_norm = small(c, b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, err)) &&
           (w.k_norm_b = small(c, b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, err));
}

// The router, the projections into and out of the latent and both halves of the shared expert.
bool Mistral5Model::moe(Card& c, const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const core::PackTensor* up = pack_.find(b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    if (sf <= 0 || sf > 32768 || sf % 256) { err = "invalid shared expert width"; return false; }
    const auto int8 = [&](std::initializer_list<std::pair<const char*, int64_t>> parts, int64_t K, Int8& m) {
        int64_t rows = 0;
        for (const auto& [name, n] : parts) rows += n;
        auto* w = (uint8_t*) c.alloc(w8_bytes((int) K, rows));
        m = {w, rows, K};
        for (const auto& [name, n] : parts) {
            const core::PackTensor* const t = pack_.find(b + name);
            if (!t || t->type != kTypeBF16 || t->shape != std::vector<uint64_t>{(uint64_t) K, (uint64_t) n} || t->bytes != (uint64_t) K * n * 2 || K % 128 || n % 16) {
                err = b + name + (t ? " is not BF16 [" + std::to_string(n) + "][" + std::to_string(K) + "]" : " is missing");
                return false;
            }
            c.rounded.push_back({t, w, n, K});
            reads.counts(c.id, w8_bytes((int) K, n));
            w += w8_bytes((int) K, n);
        }
        return true;
    };
    return (w.norm = small(c, b + "moe_norm", (uint64_t) E, reads, file, err)) &&
           (w.bias = small(c, b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, err)) &&
           (w.lat_norm = small(c, b + "moe_lat_norm", (uint64_t) LT, reads, file, err)) &&
           int8({{"moe_router", g.n_expert}, {"moe_lat_down", LT}}, E, w.route) && int8({{"moe_lat_up", E}}, LT, w.lat_up) &&
           mlp(c, b + "shexp_up", b + "shexp_down", sf, reads, file, w.sh_up, w.sh_down, err);
}

// An MLP of n_ff hidden rows as the cards' halves: half its up rows and half its down columns each.
bool Mistral5Model::mlp(Card& c, const std::string& up, const std::string& down, int64_t n_ff, core::LoadPlan& reads, int file,
                        Mx (&ups)[2], Mx (&downs)[2], std::string& err) {
    const int64_t E = pack_.geo.n_embd;
    for (int i : {0, 1})
        if (!mx(c, up, n_ff, E, reads, file, ups[i], err, {{i * n_ff / 2, n_ff / 2}}) || !mx_cols(c, i, down, E, n_ff, reads, downs[i], err))
            return false;
    return true;
}

// A card's share of the head and of every block.
bool Mistral5Model::trunk(Card& c, core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, V = g.n_vocab, i = c.index;
    if (!mx(c, "output", V, E, reads, file, c.head, err, {{i * V / 2, V / 2}}) ||
        !(c.output_norm = small(c, "output_norm", (uint64_t) E, reads, file, err)) ||
        !(c.readout = small(c, "readout", kStreams, reads, file, err)))
        return false;
    const GdpShape& gs = g.gdp;
    const int64_t H = gs.heads, h0 = i * H / 2, hn = H / 2, N = gs.n;
    // a card's heads of the DeltaProduct's vectors: q, each step's k, each step's v, then the gate
    const Parts conv_parts{{h0 * kGdpK, hn * kGdpK}, {gs.q_cols() + h0 * N * kGdpK, hn * N * kGdpK},
                           {gs.q_cols() + gs.k_cols() + h0 * N * kGdpV, hn * N * kGdpV}};
    Parts in_parts = conv_parts;
    in_parts.push_back({gs.conv_cols() + h0 * kGdpV, hn * kGdpV});
    int n_gdp = 0, n_sdsa = 0;
    c.blocks.assign(g.blocks.size(), BlockWeights{});
    for (size_t k = 0; k < g.blocks.size(); ++k) {
        BlockWeights& w = c.blocks[k];
        w.b = g.blocks[k];
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        auto S = [&](const std::string& n, uint64_t f) { return small(c, b + n, f, reads, file, err); };
        if (w.b.kind == Kind::Mlp) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(c, b, "ffn", reads, file, w.ffn, err) ||
                !mlp(c, b + "ffn_up", b + "ffn_down", g.n_ff, reads, file, w.up, w.down, err))
                return false;
            continue;
        }
        if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(c, b, "attn", reads, file, w.attn, err)) return false;
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            GdpWeights& d = w.gdp;
            const int64_t in_rows = gs.conv_cols() + gs.out_cols();
            if (!mx(c, b + "gdp_in", in_rows, E, reads, file, d.in, err, in_parts) ||
                !mx_cols(c, c.index, b + "gdp_out", E, gs.out_cols(), reads, d.out, err) ||
                !bf16(c, b + "gdp_ab", H * (1 + N), E, reads, file, d.ab[0], err, {{0, hn}, {H, hn * N}}) ||
                !bf16(c, b + "gdp_ab", H * (1 + N), E, reads, file, d.ab[1], err, {{hn, hn}, {H + hn * N, hn * N}}) ||
                !(d.conv = small(c, b + "gdp_conv", (uint64_t) gs.conv_cols() * gs.conv, reads, file, err, gs.conv, conv_parts)) ||
                !(d.a_log = small(c, b + "gdp_a_log", (uint64_t) H, reads, file, err, 1, {{h0, hn}})) ||
                !(d.dt_bias = small(c, b + "gdp_dt_bias", (uint64_t) H, reads, file, err, 1, {{h0, hn}})) ||
                !(d.norm = small(c, b + "gdp_norm", (uint64_t) gs.out_cols(), reads, file, err, kGdpV, {{h0, hn}})))
                return false;
        } else {
            w.state = n_sdsa++;
            if (!sdsa(c, b, reads, file, w.sdsa, err)) return false;
        }
        if (w.b.moe >= 0) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(c, b, "ffn", reads, file, w.ffn, err) ||
                !(w.moe.read = S("moe_read", kStreams)) || !moe(c, b, w.b.moe, reads, file, w.moe, err))
                return false;
        }
    }
    return true;
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>& sessions) try {
    if (req.paths.empty()) return {model::Status::Error, "mistral5: no model path"};
    std::string err;
    path_ = req.paths.front();
    const std::string& path = path_;
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};
    if (!read_edit(pack_, edit_options_, edit_, err)) return {model::Status::Error, "mistral5: " + err};

    if (req.sessions != 1 || req.peer_devices.size() != 1)
        return {model::Status::Error, "mistral5 requires two GPUs and one session"};
    if (req.spec > 1 && req.drafter.empty())
        return {model::Status::Error, "mistral5: --spec above 1 takes the drafter's file (--drafter)"};
    ctx_ = req.max_context > 0 ? req.max_context : 32768;
    if (ctx_ > pack_.geo.context_length) return {model::Status::Error, "context exceeds model limit"};
    check(cudaGetDevice(&device_));
    cards[0].id = device_;
    cards[1].id = req.peer_devices[0];
    cards[1].index = 1;
    if (const std::string why = core::pair_cards(cards[0].id, cards[1].id); !why.empty())
        return {model::Status::Error, "mistral5: the two cards cannot run tensor parallel: " + why};
    for (int i : {1,0}) {
        auto& c = cards[i];
        check(cudaSetDevice(c.id));
        check(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&c.routed, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&c.link, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&c.ready, &c.ahead, &c.routed_sums, &c.inputs, &c.sides, &c.routes, &c.part})
            check(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    }
    pack_.experts.resize(pack_.geo.n_moe);   // nothing reads the MTP block's experts
    for (const ExpertLayer& e : pack_.experts)
        if (e.up_type == kTypeMxfp4)
            return model::Result{model::Status::Error, "mistral5: the routed experts are MXFP4; write the pack "
                                                       "with tools/migrations/mistral5_iq3.py"};
    kv_ = req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    basin_ = req.kv == "basinkv";
    tp_check_ = req.diag_tp_check;
    const Geometry& g = pack_.geo;
    if (!edit_.data.empty()) {
        for (Card& c : cards) {
            check(cudaSetDevice(c.id));
            c.edit = static_cast<float*>(c.alloc(edit_.data.size() * sizeof(float)));
            check(cudaMemcpy(c.edit, edit_.data.data(), edit_.data.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (g.gdp.heads % 2 || g.n_head % 2 || g.n_vocab % 32 || g.n_ff % 256 || g.n_embd % 64)
        return fail("the heads, the vocabulary or the widths do not split over two cards");
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.context_length = g.context_length;

    const int file = reads.file(path);
    const int64_t E = g.n_embd, V = g.n_vocab;

    const core::PackTensor* embd = pack_.find("token_embd");
    if (!embd || embd->type != kTypeBF16 || embd->bytes != (uint64_t) V * E * 2)
        return fail("token_embd is not BF16 [n_vocab][n_embd]");
    if (tp_) {
        this->embd.split = (int) (V / 2);
        for (Card& c : cards)
            this->embd.part[c.index] = static_cast<const uint16_t*>(part(c, *embd, E * 2, {{c.index * V / 2, V / 2}}, reads, file));
    } else {
        core::LoadItem it;
        it.file = file;
        it.off = embd->offset;
        it.bytes = embd->bytes;
        it.host = static_cast<uint8_t*>(pin(it.bytes));
        this->embd = {{reinterpret_cast<const uint16_t*>(it.host)}, (int) V};
        reads.add(it);
    }
    for (Card& c : cards)
        if (!trunk(c, reads, file, err)) return fail(err);
    if (req.spec > 1) {
        if (!load_drafter(*this, req.drafter, reads, err)) return fail("--drafter: " + err);
        spec_ = req.spec;
    }
    check(cudaSetDevice(cards[0].id));
    images_ = req.vision;
    if (req.vision && !g.vision && !image_tokens(pack_, err)) return fail(err);
    if (req.vision_encoder) {
        if (!req.mmproj.empty()) {
            if (!encoder.stage(req.mmproj, (int) E, err)) return fail("--mmproj " + req.mmproj + ": " + err);
        } else {
            if (!g.vision)
                return fail("--vision: the pack carries no image encoder (mistral5.vision.*); --mmproj FILE gives one");
            struct File {
                int fd;
                ~File(){ if(fd>=0) platform::close_fd(fd); }
            } f{platform::open_fd_utf8(path)};
            if (f.fd < 0) return fail("--vision: cannot open " + path);
            if (!encoder.stage(pack_, f.fd, err)) return fail("--vision: " + err);
        }
        log::info("granite mistral5", "Pixtral from %s: %zu MiB pinned", req.mmproj.empty() ? "the pack" : req.mmproj.c_str(),
                  encoder.weights_bytes() >> 20);
    } else if (req.vision) {
        log::info("granite mistral5", "--vision-external: image rows come from outside, no encoder staged");
    }
    // Size placement from the space left by the actual session, including both caches and the prompt scratch.
    sessions.push_back(make_session(*this));
    if (encoder.staged())
        log::info("granite mistral5", "an image encode works in the session's %zu MiB of forward buffers and up to %zu MiB more",
                  image_lend_ >> 20, (size_t) encoder.region_bytes(image_lend_) >> 20);
    place(reads, file, req.vram_reserve_mib);
    reads.after_reads([this](std::string& e) { return place_split(e); });
    check(cudaSetDevice(cards[0].id));
    return {};
} catch (const std::exception& e) { return {model::Status::Error,e.what()}; }

// The experts are in memory: their blocks go into the kernels' order.
model::Result Mistral5Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) try {
    for (Card& c : cards) {
        check(cudaSetDevice(c.id));
        for (const ExpertRange& r : c.experts) {
            const ExpertLayer& layer = pack_.experts[r.layer];
            const int part = tp_ ? 2 : 1;
            const int64_t up = (int64_t) layer.up_bytes() / part, unit = (int64_t) layer.blob_bytes / part;
            const int latent = pack_.geo.n_latent, hidden = pack_.geo.n_ff_exp / part;
            expert_order(r.first, unit, r.n, hidden, latent, layer.up_type, c.stream);
            expert_order(r.first + up, unit, r.n, latent, hidden, layer.down_type, c.stream);
        }
    }
    for (Card& c : cards) {
        check(cudaSetDevice(c.id));
        std::vector<Bf16> rows;
        for (const BlockWeights& w : c.blocks)
            for (const Bf16& m : {w.sdsa.idx_kw, w.gdp.ab[0], w.gdp.ab[1]})
                if (m.w) rows.push_back(m);
        if (draft_ && c.index) rows.push_back(draft_->selector);
        if (draft_)
            for (const DraftLayer& l : draft_->sides[c.index].layers) rows.insert(rows.end(), {l.attn_conv, l.ffn_conv});
        constexpr int64_t kSlice = 2048;
        size_t room = 0;   // of a matrix's slice of rows
        for (const Mx& m : c.six) room = std::max<size_t>(room, mx_bytes(kTypeMxfp6, std::min(kSlice, m.rows), m.K));
        for (const Bf16& m : rows) room = std::max<size_t>(room, std::min(kSlice, m.rows) * m.K * 2);
        for (const Rounded& m : c.rounded) room = std::max<size_t>(room, m.from->bytes);
        void* scratch = nullptr;
        check(cudaMalloc(&scratch, room));
        for (const Mx& m : c.six)
            for (int64_t r = 0; r < m.rows; r += kSlice)
                mx6_order(const_cast<uint8_t*>(m.w) + mx_bytes(kTypeMxfp6, r, m.K), (int) m.K, std::min(kSlice, m.rows - r), scratch, c.stream);
        for (const Bf16& m : rows)
            for (int64_t r = 0; r < m.rows; r += kSlice)
                bf16_order(const_cast<uint16_t*>(m.w) + r * m.K, (int) m.K, std::min(kSlice, m.rows - r), scratch, c.stream);
        for (const Rounded& m : c.rounded) {
            std::string err;
            check(cudaStreamSynchronize(c.stream));   // the copy before is done with the buffer
            staged_.resize(m.from->bytes);
            if (!core::read_range_at(core::FileRange(path_, m.from->offset, m.from->bytes), 0, staged_.data(), staged_.size(), err))
                return {model::Status::Error, err};
            check(cudaMemcpyAsync(scratch, staged_.data(), staged_.size(), cudaMemcpyHostToDevice, c.stream));
            w8_order(static_cast<const uint16_t*>(scratch), m.w, (int) m.K, m.rows, c.stream);
            core::LoadProgress::placed_on(core::LoadProgress::cuda(c.id), w8_bytes((int) m.K, m.rows));
        }
        if (draft_ && draft_->sides[c.index].signs) draft_signs(c.head.w, (int) c.head.rows, draft_->sides[c.index].signs, c.stream);
        check(cudaStreamSynchronize(c.stream));
        staged_ = {};
        check(cudaFree(scratch));
    }
    check(cudaSetDevice(cards[0].id));
    return {};
} catch (const std::exception& e) { return {model::Status::Error, e.what()}; }

void* Mistral5Model::Card::alloc(size_t n) {
    void* p;
    check(cudaMalloc(&p,std::max<size_t>(1,n)));
    allocations.push_back(p);
    return p;
}
Mistral5Model::Card::~Card() {
    if (id < 0) return;
    cudaSetDevice(id);
    if (stream) cudaStreamSynchronize(stream);
    if (routed) cudaStreamSynchronize(routed);
    if (link) cudaStreamSynchronize(link);
    for (cudaEvent_t e : {ready, ahead, routed_sums, inputs, sides, routes, part}) if (e) cudaEventDestroy(e);
    if (routed) cudaStreamDestroy(routed);
    if (link) cudaStreamDestroy(link);
    for (auto p:allocations) cudaFree(p);
    if (stream) cudaStreamDestroy(stream);
}
void* Mistral5Model::pin(size_t bytes) {
    void* p;
    check(cudaHostAlloc(&p,bytes,cudaHostAllocPortable|cudaHostAllocMapped));
    pinned.push_back(p);
    return p;
}
Mistral5Model::~Mistral5Model() {
    for(auto& c: cards) if(c.stream) {
        cudaSetDevice(c.id);
        cudaStreamSynchronize(c.stream);
        if(c.routed) cudaStreamSynchronize(c.routed);
        if(c.link) cudaStreamSynchronize(c.link);
    }
    for(auto p:pinned) cudaFreeHost(p);
}

void Mistral5Model::place(core::LoadPlan& reads, int file, int reserve) {
    constexpr size_t MiB = 1<<20;
    const auto& layers=pack_.experts;
    size_t budget[2], host=0, missing=0;
    size_t half=0;   // tp: a card's part of every expert
    if(tp_) for(const auto& layer:layers) half+=512*(layer.blob_bytes/2);
    for(int i:{1,0}) {
        check(cudaSetDevice(cards[i].id));
        size_t free,total;
        check(cudaMemGetInfo(&free,&total));
        size_t need=std::max(reserve,256)*MiB;
        if(!i) need+=encoder.region_bytes(image_lend_);
        if(free<=need+half) missing=std::max(missing,need+half-free+1);
        budget[i]=free>need?free-need:0;
    }
    if(missing) {
        const std::string context="--max-context "+std::to_string(ctx_), more=std::to_string((missing+MiB-1)/MiB)+" MiB more on a card";
        if(!tp_) throw std::runtime_error("mistral5: "+context+" needs "+more+": lower it");
        throw std::runtime_error("mistral5: "+context+" and half of every expert need "+more+": lower the context"+
                                 (budget[0]&&budget[1]?", or give --expert-mode peer, which keeps in RAM the experts the cards have no room for":""));
    }
    // Peer assigns whole experts. TP partitions up by row and down by blocks of columns.
    std::vector<unsigned long long> table[2];
    for(auto& t:table)t.resize(layers.size()*512);
    if(tp_) {
        log::info("granite mistral5","token embedding: %zu MiB per device",size_t(desc_.n_vocab*desc_.n_embd)/MiB);
    }
    for(size_t l=0;l<layers.size();++l) {
        const auto& layer=layers[l];
        size_t unit=layer.blob_bytes/(tp_?2:1);
        const int n0=tp_?512:std::min<int>(256,budget[0]/((layers.size()-l)*unit));
        for(int i:{0,1}) {
            auto& c=cards[i];
            check(cudaSetDevice(c.id));
            const int base=tp_||!i?0:n0, count=tp_?512:i?512-n0:n0;
            const int on=tp_?count:std::min<int>(count,budget[i]/((layers.size()-l)*unit));
            for(int start=0;start<count;) {
                const bool gpu=start<on;
                int n=(gpu?on:count)-start;
                size_t bytes=n*unit;
                auto* dest=(uint8_t*)(gpu?c.alloc(bytes):pin(bytes));
                if(gpu){c.bytes+=bytes; budget[i]-=bytes;} else host+=bytes;
                c.experts.push_back({(int)l,n,dest});
                for(int j=0;j<n;++j)table[i][l*512+base+start+j]=(unsigned long long)(dest+j*unit);
                if(!tp_) {
                    core::LoadItem item;
                    item.file=file;item.off=pack_.experts_range.offset+layer.offset+(base+start)*layer.blob_bytes;item.bytes=bytes;
                    if(gpu){item.dev=dest;item.device=c.id;}else item.host=dest;
                    reads.add(item);
                } else reads.counts(c.id,bytes);   // place_split
                start+=n;
            }
        }
    }
    for(int i:{1,0}) {
        auto& c=cards[i];check(cudaSetDevice(c.id));
        size_t bytes=table[i].size()*8;
        c.table=(unsigned long long*)c.alloc(bytes);
        check(cudaMemcpy(c.table,table[i].data(),bytes,cudaMemcpyHostToDevice));
    }
    log::info("granite mistral5","%s experts: %zu + %zu MiB device, %zu MiB mapped host",tp_?"tp":"peer",
              cards[0].bytes/MiB,cards[1].bytes/MiB,host/MiB);
}

namespace {
/// A thread of place_split(): per card a copy stream and two page-locked buffers, filled in turn.
struct SplitStaging {
    cudaStream_t stream[2] = {};
    uint8_t* half[2][2] = {};       ///< [turn][card]
    cudaEvent_t copied[2][2] = {};  ///< the last copy out of that buffer
    void make(const int (&ids)[2], size_t bytes) {
        for (int c = 0; c < 2; ++c) {
            check(cudaSetDevice(ids[c]));
            check(cudaStreamCreateWithFlags(&stream[c], cudaStreamNonBlocking));
            for (int t = 0; t < 2; ++t) {
                check(cudaEventCreateWithFlags(&copied[t][c], cudaEventDisableTiming));
                check(cudaHostAlloc((void**) &half[t][c], bytes, cudaHostAllocPortable));
            }
        }
    }
    ~SplitStaging() {   // no copy reads a buffer once its stream is done
        for (int c = 0; c < 2; ++c) {
            if (stream[c]) { cudaStreamSynchronize(stream[c]); cudaStreamDestroy(stream[c]); }
            for (int t = 0; t < 2; ++t) {
                if (copied[t][c]) cudaEventDestroy(copied[t][c]);
                if (half[t][c]) cudaFreeHost(half[t][c]);
            }
        }
    }
};
} // namespace

bool Mistral5Model::place_split(std::string& err) try {
    std::vector<uint8_t> whole, part;
    const auto put = [&](const Card& c, uint8_t* to, size_t bytes) {
        check(cudaSetDevice(c.id));
        check(cudaMemcpy(to, part.data(), bytes, cudaMemcpyHostToDevice));
        core::LoadProgress::placed_on(core::LoadProgress::cuda(c.id), bytes);
    };
    for (const Card& c : cards) {
        core::LoadProgress::into(core::LoadProgress::cuda(c.id));
        for (const Columns& m : c.columns) {
            const size_t row = m.from->bytes / m.rows, half = row / 2;
            whole.resize(m.from->bytes);
            part.resize(m.rows * half);
            if (!core::read_range_at(core::FileRange(path_, m.from->offset, m.from->bytes), 0, whole.data(), whole.size(), err)) return false;
            for (int64_t r = 0; r < m.rows; ++r) std::memcpy(part.data() + r * half, whole.data() + r * row + m.of * half, half);
            put(c, m.to, part.size());
        }
    }
    if (!tp_) return true;
    // a card's half of the up rows, then its half of the blocks of every down row; both cards' from one read. The drive,
    // the cut and the copies overlap: each thread takes the next batch of experts, and its reads do not wait for its copies.
    constexpr int kThreads = 8, kBatch = 8;
    const int batches = pack_.geo.n_expert / kBatch, down_rows = pack_.geo.n_latent;
    uint64_t most = 0;
    for (const ExpertLayer& layer : pack_.experts) most = std::max(most, layer.blob_bytes);
    core::LoadProgress::into(core::LoadProgress::cuda(cards[0].id));
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex fail_mu;
    std::exception_ptr failure;   // the first
    const auto work = [&] {
        SplitStaging staging;
        try {
            staging.make({cards[0].id, cards[1].id}, kBatch * (most / 2));
            std::vector<uint8_t> blobs(kBatch * most);
            for (int turn = 0; !failed.load(); turn ^= 1) {
                const size_t i = next.fetch_add(1), l = i / batches, e = i % batches * kBatch;
                if (l >= pack_.experts.size()) break;
                const ExpertLayer& layer = pack_.experts[l];
                const size_t blob = layer.blob_bytes, unit = blob / 2, up = layer.up_bytes() / 2, half = (unit - up) / down_rows;
                std::string why;
                if (!core::read_range_at(pack_.experts_range, layer.offset + e * blob, blobs.data(), kBatch * blob, why))
                    throw std::runtime_error(why);
                for (const Card& c : cards) {
                    uint8_t* const cut = staging.half[turn][c.index];
                    check(cudaSetDevice(c.id));
                    check(cudaEventSynchronize(staging.copied[turn][c.index]));
                    for (int j = 0; j < kBatch; ++j) {
                        const uint8_t* const from = blobs.data() + j * blob;
                        uint8_t* const to = cut + j * unit;
                        std::memcpy(to, from + c.index * up, up);
                        for (int r = 0; r < down_rows; ++r)
                            std::memcpy(to + up + r * half, from + 2 * up + (2 * r + c.index) * half, half);
                    }
                    check(cudaMemcpyAsync(c.experts[l].first + e * unit, cut, kBatch * unit, cudaMemcpyHostToDevice,
                                          staging.stream[c.index]));
                    check(cudaEventRecord(staging.copied[turn][c.index], staging.stream[c.index]));
                    core::LoadProgress::placed_on(core::LoadProgress::cuda(c.id), kBatch * unit);
                }
            }
            for (cudaStream_t s : staging.stream) check(cudaStreamSynchronize(s));
        } catch (...) {
            std::lock_guard<std::mutex> lock(fail_mu);
            if (!failed.exchange(true)) failure = std::current_exception();
        }
    };
    {
        std::vector<std::jthread> pool;
        try {
            for (int i = 0; i < kThreads; ++i) pool.emplace_back(work);
        } catch (...) {
            failed = true;   // the threads that did start stop
            throw;
        }
    }
    if (failure) std::rethrow_exception(failure);
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}
} // namespace granite::models::mistral5
