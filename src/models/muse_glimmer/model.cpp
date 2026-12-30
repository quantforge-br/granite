// src/models/muse_glimmer/model.cpp - loads the pack: every tensor is read straight into the card that runs it.
#include "models/muse_glimmer/model.hpp"

#include "models/muse_glimmer/dflash2.hpp"

#include "granite/core/card_pair.hpp"
#include "granite/kernels/pair_sum.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/log.hpp"

#include <algorithm>

namespace granite::models::muse_glimmer {

// Bytes [off, off + bytes) of the tensor `name` of `whole` bytes to `dev` in the card's memory, or to `host`; it throws
// when the pack holds another type, shape or size.
void MuseModel::range(const Card& c, const std::string& name, int type, uint64_t whole, std::vector<uint64_t> shape,
                      uint64_t off, uint64_t bytes, void* dev, uint8_t* host, core::LoadPlan& reads, int file) {
    const core::PackTensor* t = pack_.find(name);
    if (!t) throw std::runtime_error(name + " is missing");
    if (t->type != type || t->bytes != whole || t->shape != shape || off + bytes > whole)
        throw std::runtime_error(name + " is not the tensor this engine reads (type " + std::to_string(t->type) + ", " +
                                 std::to_string(t->bytes) + " bytes)");
    core::LoadItem it;
    it.file = file;
    it.off = t->offset + off;
    it.bytes = bytes;
    it.dev = dev;
    it.host = host;
    it.device = c.id;
    reads.add(it);
}

// The tensor `name` whole in the card's memory, or at `into` of it.
void* MuseModel::read(Card& c, const std::string& name, int type, uint64_t bytes, std::vector<uint64_t> shape,
                      core::LoadPlan& reads, int file, void* into) {
    check(cudaSetDevice(c.id));
    void* p = into ? into : c.alloc(bytes);
    range(c, name, type, bytes, std::move(shape), 0, bytes, p, nullptr, reads, file);
    if (!into) c.bytes += bytes;
    return p;
}

// The card's share `name` of a projection: `rows` by `K`, its codes and the words of its scales and offsets.
Fq4 MuseModel::share(Card& c, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file) {
    if (rows <= 0 || rows % 16 || K <= 0 || K % kWGroup) throw std::runtime_error(name + ": not whole tiles and groups");
    const uint64_t r = (uint64_t) rows, k = (uint64_t) K;
    Fq4 m;
    m.w = static_cast<const uint32_t*>(read(c, name, kTypeFragCodes, r * k / 2, {k, r}, reads, file));
    m.s = static_cast<const uint32_t*>(read(c, name + ".s", kTypeFragScales, r * (k / kWGroup) * 4, {k / kWGroup, r}, reads, file));
    m.rows = rows;
    m.K = K;
    return m;
}

// Rows [first, first + rows) of a projection as one: a tile's codes and words are together, the tiles in the rows' order.
static Fq4 part(const Fq4& m, int64_t first, int64_t rows) {
    Fq4 p;
    p.w = m.w + first * m.K / 8;
    p.s = m.s + first * (m.K / kWGroup);
    p.rows = rows;
    p.K = m.K;
    return p;
}

// The key and value rows of a layer's input projection, its last, as a projection over the same input.
static Weight key_rows(const Weight& w) {
    constexpr int64_t rows = 2 * kHeadDim;
    Weight x = w;
    x.rows = rows;
    if (!w.parts) {
        x.fq4 = part(w.fq4, w.fq4.rows - rows, rows);
        return x;
    }
    x.parts = 2;   // a GGUF's keys and values are its last two tensors
    for (int i = 0; i < 2; ++i) x.part[i] = w.part[w.parts - 2 + i];
    return x;
}

// A projection of `rows` by `K` in the card's memory, to be filled.
static Fq4 blank(MuseModel::Card& c, int64_t rows, int64_t K) {
    if (rows <= 0 || rows % 16 || K <= 0 || K % kWGroup) throw std::runtime_error("a projection that is not whole tiles and groups");
    Fq4 m;
    m.rows = rows;
    m.K = K;
    const uint64_t codes = (uint64_t) rows * (uint64_t) K / 2, words = (uint64_t) rows * (uint64_t) (K / kWGroup) * 4;
    check(cudaSetDevice(c.id));
    m.w = static_cast<const uint32_t*>(c.alloc(codes));
    m.s = static_cast<const uint32_t*>(c.alloc(words));
    c.bytes += codes + words;
    return m;
}

// The projections `prefix` + a part's name, of the part's rows by `K`, as one projection of all their rows in the
// parts' order: one product then runs them.
Fq4 MuseModel::joined(Card& c, const std::string& prefix, std::initializer_list<std::pair<const char*, int64_t>> parts,
                      int64_t K, core::LoadPlan& reads, int file) {
    if (K <= 0 || K % kWGroup) throw std::runtime_error(prefix + ": not whole groups");
    int64_t rows = 0;
    for (const auto& p : parts) {
        if (p.second <= 0 || p.second % 16) throw std::runtime_error(prefix + p.first + ": not whole tiles");
        rows += p.second;
    }
    const Fq4 m = blank(c, rows, K);
    const uint64_t k = (uint64_t) K, groups = k / kWGroup;
    int64_t first = 0;
    for (const auto& p : parts) {
        const Fq4 at = part(m, first, p.second);
        const uint64_t r = (uint64_t) p.second;
        read(c, prefix + p.first, kTypeFragCodes, r * k / 2, {k, r}, reads, file, const_cast<uint32_t*>(at.w));
        read(c, prefix + p.first + ".s", kTypeFragScales, r * groups * 4, {groups, r}, reads, file, const_cast<uint32_t*>(at.s));
        first += p.second;
    }
    return m;
}

size_t Input::bytes(bool gguf, int64_t T, int64_t K) {
    if (gguf) return iq_frag_bytes(T, K) + iq_rec_bytes(T, K) + iq_sums_bytes(T, K) + iq_apart_bytes(iq_act_tokens(T));
    return act_frag_bytes(T, K) + act_sum_bytes(T, K) + (size_t) act_tokens(T) * 4;
}
Input Input::at(bool gguf, void* p, int64_t T, int64_t K) {
    uint8_t* b = static_cast<uint8_t*>(p);
    Input a;
    a.gguf = gguf;
    if (gguf) {
        a.iq.frag = reinterpret_cast<uint32_t*>(b);
        a.iq.rec = reinterpret_cast<uint32_t*>(b + iq_frag_bytes(T, K));
        a.iq.sums = reinterpret_cast<int16_t*>(b + iq_frag_bytes(T, K) + iq_rec_bytes(T, K));
        a.iq.apart = reinterpret_cast<uint16_t*>(b + iq_frag_bytes(T, K) + iq_rec_bytes(T, K) + iq_sums_bytes(T, K));
    } else {
        a.act.frag = reinterpret_cast<uint32_t*>(b);
        a.act.sum = reinterpret_cast<float*>(b + act_frag_bytes(T, K));
        a.act.scale = reinterpret_cast<float*>(b + act_frag_bytes(T, K) + act_sum_bytes(T, K));
    }
    return a;
}

void product(const Weight& w, const Input& a, int64_t T, float* y, int64_t ld, void* stream, float mult, float cap, void* peer) {
    if (!w.parts) return fq4_rows(w.fq4, a.act, T, y, ld, stream, mult, cap, peer);
    iq_rows(w.part, w.parts, a.iq, T, y, ld, stream, mult, cap);
}

void residual_input(float* h, const float* upd, const float* post_gain, float post_eps, const float* gain, float eps, int64_t T,
                    int64_t E, const Input& a, void* stream, const uint16_t* map, const float* edit, float edit_s, const float* other,
                    const PeerPart& link, void* meet) {
    if (!a.gguf) return residual_norm_quant(h, upd, post_gain, post_eps, gain, eps, T, E, a.act, stream, edit, edit_s, other, link, meet);
    if (other) granite::kernels::pair_sum_half_local(const_cast<float*>(upd), other, T * E, stream);
    iq_residual(h, upd, post_gain, post_eps, gain, eps, T, E, a.iq, stream, edit, edit_s, map);
}

// The memory on the card of what a projection's products read of its columns apart, for settle_apart() to fill.
static void blank_apart(MuseModel::Card& c, Weight& w) {
    const size_t map = (size_t) w.part[0].K / 8 * 2;
    w.map = static_cast<const uint16_t*>(c.alloc(map));
    c.bytes += map;
    for (int i = 0; i < w.parts; ++i) {
        const size_t bytes = iq_apart_bytes(w.part[i].rows);
        w.part[i].apart = static_cast<const uint16_t*>(c.alloc(bytes));
        c.bytes += bytes;
    }
}

// A share of the projections `parts` over one input: the release's one matrix `whole`, or a GGUF's tensors, the numbers
// of whose columns apart the tensor `columns` has.
Weight MuseModel::weight(Card& c, const std::string& prefix, const char* whole,
                         std::initializer_list<std::pair<const char*, int64_t>> parts, int64_t K, core::LoadPlan& reads, int file,
                         const std::string& columns) {
    const std::string card = "." + std::to_string(c.index);
    Weight w;
    for (const auto& p : parts) w.rows += p.second;
    if (!pack_.geo.gguf) {
        w.fq4 = share(c, prefix + whole + card, w.rows, K, reads, file);
        return w;
    }
    if (K <= 0 || K % kWGroup || K / kWGroup > kIqGroups || parts.size() > std::size(w.part))
        throw std::runtime_error(prefix + whole + ": a width the engine does not run");
    for (const auto& p : parts) {
        const std::string name = prefix + p.first + card;
        const core::PackTensor* t = pack_.find(name);
        Iq& m = w.part[w.parts++];
        m.type = t ? t->type - kTypeGguf : -1;
        m.rows = p.second;
        m.K = K;
        const size_t bytes = iq_bytes(m.type, m.rows, K);
        if (!bytes || m.rows % 16) throw std::runtime_error(name + ": no GGUF tensor of a type this engine runs");
        m.w = static_cast<const uint8_t*>(read(c, name, t->type, bytes, {(uint64_t) K, (uint64_t) m.rows}, reads, file));
    }
    if (pack_.geo.apart && !columns.empty()) {
        w.columns = std::make_shared<std::vector<int32_t>>((size_t) kIqApart);
        range(c, columns, kTypeI32, kIqApart * 4, {(uint64_t) kIqApart}, 0, kIqApart * 4, nullptr,
              reinterpret_cast<uint8_t*>(w.columns->data()), reads, file);
        blank_apart(c, w);
    }
    return w;
}

void MuseModel::trunk(Card& c, core::LoadPlan& reads, int file) {
    const Geometry& g = pack_.geo;
    const uint64_t E = (uint64_t) g.n_embd, V = (uint64_t) g.n_vocab;
    const int64_t qd = (int64_t) g.n_head / 2 * kHeadDim, hf = g.n_ff / 2;
    auto gain = [&](const std::string& name) {
        return static_cast<const float*>(read(c, name, kTypeF32, E * 4, {E}, reads, file));
    };
    if (g.gguf) {
        c.embd.bf16 = static_cast<const uint16_t*>(read(c, "token_embd", kTypeBf16, V * E * 2, {E, V}, reads, file));
    } else {
        c.embd.codes = static_cast<const uint8_t*>(read(c, "token_embd", kTypeRowCodes, V * E / 2, {E, V}, reads, file));
        c.embd.scale = static_cast<const uint16_t*>(read(c, "token_embd.scale", kTypeF16, V * (E / kWGroup) * 2, {E / kWGroup, V}, reads, file));
        c.embd.offset = static_cast<const uint16_t*>(read(c, "token_embd.offset", kTypeF16, V * (E / kWGroup) * 2, {E / kWGroup, V}, reads, file));
    }
    c.layers.assign((size_t) g.n_layers, LayerWeights{});
    int n_window = 0, n_global = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = c.layers[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.sliding = g.sliding[(size_t) l];
        w.state = w.sliding ? n_window++ : n_global++;
        w.attn_norm = gain(b + "attn_norm");
        w.attn_post_norm = gain(b + "attn_post_norm");
        w.ffn_norm = gain(b + "ffn_norm");
        w.ffn_post_norm = gain(b + "ffn_post_norm");
        w.attn_in = weight(c, b, "attn_in", {{"attn_q", qd}, {"attn_gate", qd}, {"attn_k", kHeadDim}, {"attn_v", kHeadDim}},
                           g.n_embd, reads, file, b + "attn_in.apart");
        w.attn_kv = key_rows(w.attn_in);
        w.attn_kv.columns.reset();   // attn_in's are settled for both
        w.attn_out = weight(c, b, "attn_out", {{"attn_out", g.n_embd}}, qd, reads, file, b + "attn_out.apart." + std::to_string(c.index));
        w.ffn_in = weight(c, b, "ffn_in", {{"ffn_gate", hf}, {"ffn_up", hf}}, g.n_embd, reads, file, b + "ffn_in.apart");
        w.ffn_out = weight(c, b, "ffn_out", {{"ffn_down", g.n_embd}}, hf, reads, file);
    }
    c.output_norm = gain("output_norm");
    c.head = weight(c, "", "output", {{"output", g.n_vocab / 2}}, g.n_embd, reads, file);
}

// The layers each card runs whole in a long prompt: all of them, or the second card the first half and the first card,
// the drafter's, the rest.
void MuseModel::split(bool turns) {
    const Geometry& g = pack_.geo;
    turns_ = turns;
    cards[0].first = turns ? 0 : g.n_layers / 2;
    cards[1].last = turns ? g.n_layers : g.n_layers / 2;
    cards[0].last = g.n_layers;
    for (Card& c : cards) {
        c.window_first = c.windows = c.global_first = c.globals = 0;
        for (int l = 0; l < c.last; ++l) {
            const bool sliding = g.sliding[(size_t) l];
            if (l < c.first) (sliding ? c.window_first : c.global_first)++;
            else (sliding ? c.windows : c.globals)++;
        }
    }
}

// What stage() places on card `c`.
uint64_t MuseModel::stage_bytes(const Card& c, const Card& other) const {
    const auto share = [](const Weight& w) {
        if (!w.parts) return (uint64_t) w.fq4.rows * (uint64_t) (w.fq4.K / 2 + w.fq4.K / kWGroup * 4);
        uint64_t n = w.columns ? (uint64_t) w.part[0].K / 8 * 2 : 0;
        for (int i = 0; i < w.parts; ++i)
            n += iq_bytes(w.part[i].type, w.part[i].rows, w.part[i].K) + (w.columns ? iq_apart_bytes(w.part[i].rows) : 0);
        return n;
    };
    const auto mlp = [&](const LayerWeights& o) { return share(o.ffn_in) + share(o.ffn_out); };
    uint64_t n = c.first > 0 ? mlp(other.layers[(size_t) c.first - 1]) : 0;
    for (int l = c.first; l < c.last; ++l) {
        const LayerWeights& o = other.layers[(size_t) l];
        n += keys_only(l) ? share(key_rows(o.attn_in)) : share(o.attn_in) + share(o.attn_out) + mlp(o);
    }
    const uint64_t E = (uint64_t) pack_.geo.n_embd;
    return n + (c.index ? (uint64_t) early_taps() * E * (E / 2 + E / kWGroup * 4) : 0);
}

// The other card's shares of the layers card `c` runs whole, copied from that card once the pack's reads placed them, and
// on the second card the drafter's projections of those layers.
void MuseModel::stage(Card& c, const Card& other, core::LoadPlan& reads) {
    check(cudaSetDevice(c.id));
    auto copy = [&](const void* from, uint64_t bytes) {
        void* p = c.alloc(bytes);
        core::LoadItem it;
        it.from = static_cast<const uint8_t*>(from);
        it.from_device = other.id;
        it.bytes = bytes;
        it.dev = p;
        it.device = c.id;
        reads.add(it);
        c.bytes += bytes;
        return p;
    };
    auto codes = [&](Fq4 m) {
        m.w = static_cast<const uint32_t*>(copy(m.w, (uint64_t) m.rows * (uint64_t) m.K / 2));
        m.s = static_cast<const uint32_t*>(copy(m.s, (uint64_t) m.rows * (uint64_t) (m.K / kWGroup) * 4));
        return m;
    };
    auto share = [&](const Weight& w) {
        Weight x = w;
        for (int i = 0; i < w.parts; ++i)
            x.part[i].w = static_cast<const uint8_t*>(copy(w.part[i].w, iq_bytes(w.part[i].type, w.part[i].rows, w.part[i].K)));
        if (w.columns) blank_apart(c, x);
        if (!w.parts) x.fq4 = codes(w.fq4);
        return x;
    };
    c.whole.assign((size_t) (c.last - c.first), LayerWeights{});
    for (int l = c.first; l < c.last; ++l) {
        const LayerWeights& o = other.layers[(size_t) l];
        LayerWeights& w = c.whole[(size_t) (l - c.first)];
        if (keys_only(l)) {
            w.attn_kv = share(key_rows(o.attn_in));
            continue;
        }
        w.attn_in = share(o.attn_in);
        w.attn_out = share(o.attn_out);
        w.ffn_in = share(o.ffn_in);
        w.ffn_out = share(o.ffn_out);
    }
    if (c.first > 0) {
        const LayerWeights& o = other.layers[(size_t) c.first - 1];
        c.seam.ffn_in = share(o.ffn_in);
        c.seam.ffn_out = share(o.ffn_out);
    }
    for (int k = 0; c.index && k < early_taps(); ++k) draft_->early.push_back(codes(draft_->fc[(size_t) k]));
}

// The pack's drafter on the first card, and on the second its part of each layer's MLP.
void MuseModel::drafter(core::LoadPlan& reads, int file) {
    Card& c = cards[0];
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    const uint64_t E = (uint64_t) g.n_embd, V = (uint64_t) g.n_vocab, R = (uint64_t) d.rank;
    const uint64_t G4 = 4 * (E / (uint64_t) d.conv_group);
    const int64_t Q = (int64_t) d.n_head * kHeadDim, KV = (int64_t) d.n_kv * kHeadDim;
    auto count = [](const std::vector<uint64_t>& shape) {
        uint64_t n = 1;
        for (const uint64_t v : shape) n *= v;
        return n;
    };
    auto f32 = [&](const std::string& name, std::vector<uint64_t> shape) {
        const uint64_t n = count(shape);
        return static_cast<const float*>(read(c, name, kTypeF32, n * 4, std::move(shape), reads, file));
    };
    auto bf16 = [&](const std::string& name, std::vector<uint64_t> shape) {
        const uint64_t n = count(shape);
        return static_cast<const uint16_t*>(read(c, name, kTypeBf16, n * 2, std::move(shape), reads, file));
    };
    draft_ = std::make_unique<DraftWeights>();
    DraftWeights& w = *draft_;
    const int64_t F = d.n_ff;
    w.ff[1] = draft_peer_ff(d);
    w.ff[0] = d.n_ff - w.ff[1];
    if (F % kWGroup || w.ff[0] <= 0 || w.ff[1] <= 0) throw std::runtime_error("dflash2: an MLP that does not split in groups");
    // rows [first, first + rows) of the projection `name`, `all` rows by the destination's columns in the pack, to the
    // destination's rows from `at`: a tile's codes and words are together, the tiles in the rows' order
    auto rows_of = [&](Card& card, const std::string& name, int64_t all, int64_t first, int64_t rows, const Fq4& to, int64_t at) {
        const uint64_t k = (uint64_t) to.K, groups = k / kWGroup, a = (uint64_t) all;
        const Fq4 dst = part(to, at, rows);
        range(card, name, kTypeFragCodes, a * k / 2, {k, a}, (uint64_t) first * k / 2, (uint64_t) rows * k / 2,
              const_cast<uint32_t*>(dst.w), nullptr, reads, file);
        range(card, name + ".s", kTypeFragScales, a * groups * 4, {groups, a}, (uint64_t) first * groups * 4,
              (uint64_t) rows * groups * 4, const_cast<uint32_t*>(dst.s), nullptr, reads, file);
    };
    draft_host_.assign(2 * (size_t) d.layers, {});
    for (size_t k = 0; k < d.targets.size(); ++k) {
        const std::string name = "dflash2.fc." + std::to_string(k);
        w.fc.push_back(share(c, name, g.n_embd, g.n_embd, reads, file));
    }
    w.layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w.layers[(size_t) l];
        const std::string b = "dflash2.blk." + std::to_string(l) + ".";
        L.qkv = joined(c, b, {{"q", Q}, {"k", KV}, {"v", KV}}, g.n_embd, reads, file);
        L.kv = part(L.qkv, Q, 2 * KV);
        L.o = share(c, b + "o", g.n_embd, Q, reads, file);
        // the MLP's hidden rows in two parts: of ffn_in a part's gate rows and its up rows, of ffn_out its columns
        for (int i = 0; i < 2; ++i) {
            const int64_t n = w.ff[i], first = i ? w.ff[0] : 0;
            L.ffn_in[i] = blank(cards[i], 2 * n, g.n_embd);
            rows_of(cards[i], b + "ffn_in", 2 * F, first, n, L.ffn_in[i], 0);
            rows_of(cards[i], b + "ffn_in", 2 * F, F + first, n, L.ffn_in[i], n);
            L.ffn_out[i] = blank(cards[i], g.n_embd, n);
        }
        std::vector<uint8_t>&codes = draft_host_[2 * (size_t) l], &words = draft_host_[2 * (size_t) l + 1];
        const uint64_t f = (uint64_t) F, groups = f / kWGroup;
        codes.resize(E * f / 2);
        words.resize(E * groups * 4);
        range(c, b + "ffn_out", kTypeFragCodes, E * f / 2, {f, E}, 0, E * f / 2, nullptr, codes.data(), reads, file);
        range(c, b + "ffn_out.s", kTypeFragScales, E * groups * 4, {groups, E}, 0, E * groups * 4, nullptr, words.data(), reads, file);
        L.attn_conv = reinterpret_cast<const uint32_t*>(bf16(b + "attn_conv", {E, G4}));
        L.ffn_conv = reinterpret_cast<const uint32_t*>(bf16(b + "ffn_conv", {E, G4}));
        L.attn_base = f32(b + "attn_conv.base", {E, 2, 2});
        L.ffn_base = f32(b + "ffn_conv.base", {E, 2, 2});
        L.attn_norm = f32(b + "attn_norm", {E});
        L.ffn_norm = f32(b + "ffn_norm", {E});
        L.q_norm = f32(b + "q_norm", {(uint64_t) kHeadDim});
        L.k_norm = f32(b + "k_norm", {(uint64_t) kHeadDim});
    }
    w.kv = blank(c, 2 * KV * d.layers, g.n_embd);
    w.hidden_norm = f32("dflash2.hidden_norm", {E});
    w.output_norm = f32("dflash2.output_norm", {E});
    w.selector = reinterpret_cast<const uint32_t*>(bf16("dflash2.selector", {E, R}));
    w.pred = bf16("dflash2.selector.pred", {R, V});
    w.succ = bf16("dflash2.selector.succ", {R, V});
}

int MuseModel::early_taps() const {
    int n = 0;
    if (spec_)
        for (const int l : pack_.geo.draft.targets) n += turns_ || l + 1 < cards[1].last;
    return n;
}

uint64_t MuseModel::session_bytes(const Card& c) const {
    const Geometry& g = pack_.geo;
    const uint64_t E = (uint64_t) g.n_embd, qd = (uint64_t) g.n_head / 2 * kHeadDim, hf = (uint64_t) g.n_ff / 2;
    const uint64_t proj = 2 * qd + 2 * kHeadDim;
    // a chunk's rows: the residual, the update and both receive buffers, the projections, the heads, the activations
    const uint64_t rows = (4 * E + proj + 2 * qd + 2 * hf) * 4 + (E + qd + hf) * (g.gguf ? 19 : 18) / 16 +
                          (g.gguf ? 3 * iq_apart_bytes(1) : 0);
    // what the second stream of a prompt's stage writes: a piece's activations; each stream's partial sums of the
    // attention; and two pieces of the second card's part of the drafter's features
    const uint64_t beside = (uint64_t) kPiece * ((qd + hf) * (g.gguf ? 19 : 18) / 16 + (g.gguf ? 2 * iq_apart_bytes(1) : 0)) +
                            2 * attn_scratch_floats() * 4 + (early_taps() ? 2 * (uint64_t) kPiece * E * 4 : 0);
    // the card's head of every layer, and the other card's of its stage's layers
    const uint64_t ring = 2 * (uint64_t) ring_cap(g.window) * kHeadDim * 2;
    return rows * kChunk + beside + (uint64_t) (g.window_layers() + c.windows) * ring +
           (uint64_t) (g.global_layers() + (far_copy_ ? 0 : c.globals)) * (uint64_t) kv_cell(g.kv_bits) * (uint64_t) ctx_ +
           (far_copy_ ? BasinStage::bytes(g.kv_bits) : 0) +
           (uint64_t) kRows * (uint64_t) g.n_vocab * 4 * 2 + meet_bytes() + (uint64_t) (kChunk + kPiece) * 4 +
           (uint64_t) kRows * 64 * 64 * 8;   // a window's candidate lists: at most 64 a row of 64 entries
}

model::Result MuseModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                              std::vector<std::unique_ptr<model::ModelSession>>&) try {
    if (req.paths.empty()) return {model::Status::Error, "muse_glimmer: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "muse_glimmer: " + err};
    if (!read_edit(pack_, edit_options_, edit_, err)) return {model::Status::Error, "muse_glimmer: " + err};
    if (req.sessions != 1 || req.peer_devices.size() != 1)
        return {model::Status::Error, "muse_glimmer requires two GPUs and one session"};
    const Geometry& g = pack_.geo;
    if (req.spec >= 2 && g.draft.layers == 0) return {model::Status::Error, "muse_glimmer: --spec: the pack has no drafter"};
    if (req.vision && g.image_token < 0)
        return {model::Status::Error, "muse_glimmer: pictures need the <|patch|> token, which the pack's vocabulary lacks"};
    const core::FileRange projector = req.mmproj.empty() ? pack_.vision : core::FileRange(req.mmproj);
    if (req.vision_encoder && projector.empty())
        return {model::Status::Error, "muse_glimmer: --vision: " + path + " has no vision/mmproj section; give the "
                                      "projector GGUF with --mmproj FILE (mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)"};
    spec_ = req.spec >= 2 ? std::min(req.spec, g.draft.block) : 0;
    ctx_ = req.max_context > 0 ? req.max_context : 32768;
    far_copy_ = req.kv == "basinkv";
    if (ctx_ > g.context_length) return {model::Status::Error, "muse_glimmer: the context exceeds the model's limit"};
    check(cudaGetDevice(&cards[0].id));
    cards[1].id = req.peer_devices[0];
    cards[1].index = 1;
    if (const std::string why = core::pair_cards(cards[0].id, cards[1].id); !why.empty())
        return {model::Status::Error, "muse_glimmer: the two cards cannot run tensor parallel: " + why};
    for (int i : {1, 0}) {
        Card& c = cards[i];
        check(cudaSetDevice(c.id));
        check(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&c.ready, cudaEventDisableTiming));
    }
    tp_check_ = req.diag_tp_check;
    desc_.arch = "muse_glimmer";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.context_length = g.context_length;

    const int file = reads.file(path);
    constexpr uint64_t MiB = 1 << 20;
    const uint64_t reserve = (uint64_t) std::max(req.vram_reserve_mib, 256) * MiB;
    // what must stay free on a card for every layer to be whole on both: the graphs of a session's windows and what the
    // runtime allocates itself come out of it later
    constexpr uint64_t kTurnsFree = 1792 * MiB;
    for (int i : {1, 0}) trunk(cards[i], reads, file);
    // A card's own copy of the edit: a layer's two vectors, each at a multiple of its width, so the kernels that read
    // several values at a time find them aligned.
    const auto edit_of = [&](const Card& c, int layer, LayerWeights& w) {
        const float* const file = edit_.data.data() + (size_t) layer * kEditStride;
        w.edit_attn = c.edit + (size_t) layer * 2 * kEditWidth;
        w.edit_attn_s = file[kEditWidth];
        w.edit_mlp = w.edit_attn + kEditWidth;
        w.edit_mlp_s = file[2 * kEditWidth + 1];
    };
    if (!edit_.data.empty()) {
        std::vector<float> vectors((size_t) g.n_layers * 2 * kEditWidth);
        for (size_t v = 0; v < (size_t) g.n_layers * 2; ++v)
            std::copy_n(edit_.data.data() + v * (kEditWidth + 1), kEditWidth, vectors.data() + v * kEditWidth);
        for (Card& c : cards) {
            check(cudaSetDevice(c.id));
            c.edit = static_cast<float*>(c.alloc(vectors.size() * sizeof(float)));
            check(cudaMemcpy(c.edit, vectors.data(), vectors.size() * sizeof(float), cudaMemcpyHostToDevice));
            for (int layer = 0; layer < g.n_layers; ++layer) edit_of(c, layer, c.layers[(size_t) layer]);
        }
    }
    const uint64_t before[2] = {cards[0].bytes, cards[1].bytes};
    if (spec_) drafter(reads, file);
    const uint64_t drafter_bytes[2] = {cards[0].bytes - before[0], cards[1].bytes - before[1]};
    if (req.vision_encoder) {
        check(cudaSetDevice(cards[0].id));
        if (!encoder.stage(projector, g.n_embd, g.rms_eps, req.diag_dump, err))
            return {model::Status::Error, "muse_glimmer: --vision: " + (req.mmproj.empty() ? path : req.mmproj) + ": " + err};
    }
    // on the stream the session draws on, and before what is left is counted
    check(cudaSetDevice(cards[0].id));
    if (!granite::kernels::sampler_wide_reserve(g.n_vocab, cards[0].stream))
        return {model::Status::Error, "muse_glimmer: no memory for the sampler's long lists"};
    // what each card has free, and what goes there beside the copies of the other card's shares
    uint64_t room[2] = {};
    for (int i : {1, 0}) {
        size_t free_b = 0, total_b = 0;
        check(cudaSetDevice(cards[i].id));
        check(cudaMemGetInfo(&free_b, &total_b));
        room[i] = free_b;
    }
    const auto beside = [&](int i) {
        return session_bytes(cards[i]) + (spec_ ? (i == 0 ? Drafter::session_bytes(g) : Drafter::peer_bytes(g)) : 0) +
               (i == 0 ? encoder.region_bytes() : 0);
    };
    split(true);
    int64_t left = INT64_MAX;
    for (int i : {1, 0})
        left = std::min(left, (int64_t) room[i] - (int64_t) (stage_bytes(cards[i], cards[1 - i]) + beside(i)));
    if (far_copy_ || g.gguf || left < (int64_t) std::max(reserve, kTurnsFree)) split(false);
    if (turns_)
        log::info("granite muse_glimmer", "long prompts: every layer whole on both cards, which take the pieces in turn; %lld MiB stay free",
                  (long long) left / (int64_t) MiB);
    else if (far_copy_ || g.gguf)
        log::info("granite muse_glimmer", "long prompts: a stage of the layers on each card (%s)", far_copy_ ? "--kv basinkv" : "a GGUF pack");
    else
        log::info("granite muse_glimmer", "long prompts: a stage of the layers on each card; every layer on both would leave %lld MiB "
                  "free, where %llu are kept", (long long) left / (int64_t) MiB, (unsigned long long) (std::max(reserve, kTurnsFree) / MiB));
    for (int i : {1, 0}) stage(cards[i], cards[1 - i], reads);
    // `stage` copies the projection weights from the peer card, including the
    // LayerWeights metadata by value.  Residual-edit pointers must instead
    // refer to the edit buffer resident on the card executing the whole layer.
    // Rebind them after staging to avoid dereferencing peer-device addresses.
    if (!edit_.data.empty())
        for (Card& c : cards)
            for (int layer = c.first; layer < c.last; ++layer) edit_of(c, layer, c.whole[(size_t) (layer - c.first)]);
    if (req.vision_encoder) {
        // what the region costs the context: the first card's cells of a position, both heads' where it holds them
        const uint64_t cell = (uint64_t) (g.global_layers() + cards[0].globals) * (uint64_t) kv_cell(g.kv_bits);
        log::info("granite muse_glimmer", "image encoder: %llu MiB staged in page-locked RAM, %llu MiB of the first card kept "
                  "for a picture (the cells of %llu positions)", (unsigned long long) (encoder.weights_bytes() / MiB),
                  (unsigned long long) (encoder.region_bytes() / MiB), (unsigned long long) (encoder.region_bytes() / cell));
    }
    for (int i : {1, 0}) {
        Card& c = cards[i];
        const uint64_t session = beside(i) + reserve;
        check(cudaSetDevice(c.id));
        size_t free_b = 0, total_b = 0;
        check(cudaMemGetInfo(&free_b, &total_b));
        if (free_b < session)
            return {model::Status::Error, "muse_glimmer: card " + std::to_string(c.id) + " has " + std::to_string(free_b / MiB) +
                                              " MiB left for " + std::to_string(ctx_) + " positions, which take " +
                                              std::to_string(session / MiB) + " MiB"};
        if (i == 0 && spec_)
            log::info("granite muse_glimmer", "drafter: DFlash 2, %d layers over blocks of %d rows reading the model's layers "
                      "%d .. %d, %llu MiB on the first card and %llu on the second",
                      g.draft.layers, g.draft.block, g.draft.targets.front(), g.draft.targets.back(),
                      (unsigned long long) (drafter_bytes[0] / MiB), (unsigned long long) (drafter_bytes[1] / MiB));
    }
    log::info("granite muse_glimmer", "tensor parallel: %llu + %llu MiB of weights, %llu + %llu MiB for %lld positions",
              (unsigned long long) (cards[0].bytes / MiB), (unsigned long long) (cards[1].bytes / MiB),
              (unsigned long long) (session_bytes(cards[0]) / MiB), (unsigned long long) (session_bytes(cards[1]) / MiB),
              (long long) ctx_);
    check(cudaSetDevice(cards[0].id));
    return {};
} catch (const std::exception& e) {
    return {model::Status::Error, std::string("muse_glimmer: ") + e.what()};
}

// What the drafter's weights need once the pack is read. Each ffn_out's columns to the cards' parts: a tile of 16 rows
// holds its columns in order, codes and words. The BF16 projections, which the pack holds as rows, into the order
// their product reads them (bf16_pack): in place, through a scratch of the widest of them.
void MuseModel::settle_drafter() {
    DraftWeights& w = *draft_;
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, G4 = 4 * (E / g.draft.conv_group), R = g.draft.rank, F = g.draft.n_ff;
    for (size_t l = 0; l < w.layers.size(); ++l)
        for (int i = 0; i < 2; ++i) {
            const Fq4& m = w.layers[l].ffn_out[i];
            const size_t first = i ? (size_t) w.ff[0] : 0, n = (size_t) w.ff[i], tiles = (size_t) E / 16;
            check(cudaSetDevice(cards[i].id));
            // a tile: 8 bytes of codes a column, 64 bytes of words a group of columns
            check(cudaMemcpy2D(const_cast<uint32_t*>(m.w), 8 * n, draft_host_[2 * l].data() + 8 * first, 8 * (size_t) F, 8 * n, tiles,
                               cudaMemcpyHostToDevice));
            check(cudaMemcpy2D(const_cast<uint32_t*>(m.s), n / kWGroup * 64, draft_host_[2 * l + 1].data() + first / kWGroup * 64,
                               (size_t) F / kWGroup * 64, n / kWGroup * 64, tiles, cudaMemcpyHostToDevice));
        }
    draft_host_ = {};
    Card& c = cards[0];
    check(cudaSetDevice(c.id));
    struct Scratch {
        void* p = nullptr;
        ~Scratch() { cudaFree(p); }
    } tmp;
    check(cudaMalloc(&tmp.p, (size_t) std::max(G4, R) * (size_t) E * 2));
    auto pack = [&](const uint32_t* rows, int64_t n) {
        check(cudaMemcpyAsync(tmp.p, rows, (size_t) n * (size_t) E * 2, cudaMemcpyDeviceToDevice, c.stream));
        bf16_pack(static_cast<const uint16_t*>(tmp.p), n, E, const_cast<uint32_t*>(rows), c.stream);
    };
    for (const DraftLayer& L : w.layers) {
        pack(L.attn_conv, G4);
        pack(L.ffn_conv, G4);
    }
    pack(w.selector, R);
    for (size_t l = 0; l < w.layers.size(); ++l) {
        const Fq4 &from = w.layers[l].kv, to = part(w.kv, (int64_t) l * from.rows, from.rows);
        const size_t codes = (size_t) (from.rows * from.K / 2);
        check(cudaMemcpyAsync(const_cast<uint32_t*>(to.w), from.w, codes, cudaMemcpyDeviceToDevice, c.stream));
        check(cudaMemcpyAsync(const_cast<uint32_t*>(to.s), from.s, codes / (kWGroup / 8), cudaMemcpyDeviceToDevice, c.stream));
    }
    check(cudaStreamSynchronize(c.stream));
    w.packed = true;
}

// Each projection's columns apart, on the card that runs it, out of its own blocks there.
void MuseModel::settle_apart() {
    for (int i : {1, 0}) {
        Card& c = cards[i];
        check(cudaSetDevice(c.id));
        const auto settle = [&](LayerWeights& l) {
            for (Weight* w : {&l.attn_in, &l.attn_kv, &l.attn_out, &l.ffn_in}) {
                if (!w->columns) continue;
                const std::vector<uint16_t> map = iq_apart_map(w->columns->data(), w->part[0].K);
                check(cudaMemcpyAsync(const_cast<uint16_t*>(w->map), map.data(), map.size() * 2, cudaMemcpyHostToDevice, c.stream));
                iq_apart_fill(w->part, w->parts, w->columns->data(), c.stream);   // it waits for the stream
                w->columns.reset();
            }
        };
        for (std::vector<LayerWeights>* layers : {&c.layers, &c.whole})
            for (LayerWeights& l : *layers) settle(l);
        settle(c.seam);
    }
}

model::Result MuseModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) try {
    if (draft_ && !draft_->packed) settle_drafter();
    settle_apart();
    sessions.push_back(make_session(*this));
    return {};
} catch (const std::exception& e) {
    return {model::Status::Error, std::string("muse_glimmer: ") + e.what()};
}

void* MuseModel::Card::alloc(size_t n) {
    void* p = nullptr;
    check(cudaMalloc(&p, std::max<size_t>(1, n)));
    allocations.push_back(p);
    return p;
}

MuseModel::Card::~Card() {
    if (id < 0) return;
    cudaSetDevice(id);
    if (stream) cudaStreamSynchronize(stream);
    for (void* p : allocations) cudaFree(p);
    if (ready) cudaEventDestroy(ready);
    if (stream) cudaStreamDestroy(stream);
}

MuseModel::~MuseModel() {
    for (Card& c : cards)
        if (c.stream) {
            cudaSetDevice(c.id);
            cudaStreamSynchronize(c.stream);
        }
}

}  // namespace granite::models::muse_glimmer
