// src/models/mistral5/dflash2.cpp - NemoChonk Nano's DFlash 2 drafter (see dflash2.hpp). The projections run on the
// model's own products over BF16 rows; attn_qk_prepare rotates the heads and writes the rings, draft_attn reads
// them; row_logprobs and candidate_path are the shared kernels.
#include "models/mistral5/dflash2.hpp"

#include "granite/kernels/dense_ops.hpp"
#include "granite/kernels/elementwise.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/row_norm.hpp"

#include <algorithm>
#include <climits>

namespace granite::models::mistral5 {
namespace {

namespace bk = granite::kernels;

// A ring's cells: a layer's window and a block, to whole 128.
int64_t ring_cells(const DraftGeometry& d, int l) { return ((int64_t) d.windows[(size_t) l] + d.block + 127) / 128 * 128; }

bk::RopeSpec rope_of(const DraftGeometry& d, int l) {
    bk::RopeSpec r;
    r.rot = d.rope[(size_t) l] ? kDraftHeadDim : 0;
    r.theta = d.theta;
    r.scaling.freq_base = d.theta;
    return r;
}

// Rows [first, first + n) of w, whole blocks of 16.
Mx rows_of(const Mx& w, int64_t first, int64_t n) { return {w.w + (uint64_t) first * (uint64_t) (w.K / 128) * (w.six ? 100 : 132), n, w.K, w.six}; }

// The device `id` current until the end of the scope, then `back`.
struct OnCard {
    int back;
    OnCard(int id, int back_) : back(back_) { check(cudaSetDevice(id)); }
    ~OnCard() { cudaSetDevice(back); }
};

}  // namespace

bool load_drafter(Mistral5Model& m, const std::string& path, core::LoadPlan& reads, std::string& err) {
    core::ModelFile f;
    if (!f.open(path, err) || !f.load_meta(err)) return false;
    const core::Json& meta = f.meta();
    const core::Json *arch = meta.get("arch"), *dj = meta.get("dflash2"), *tj = meta.get("tensors");
    if (!arch || !arch->is_string() || arch->s != "mistral5.dflash2" || !dj || !dj->is_object() || !tj || !tj->is_object()) {
        err = path + ": not a Mistral 5 DFlash 2 drafter file";
        return false;
    }
    std::map<std::string, TensorRef> tensors;
    if (!read_tensors(f, *tj, "dflash2", tensors, err)) return false;
    auto num = [&](const char* k) {
        const core::Json* j = dj->get(k);
        return j && j->is_number() ? j->num() : 0.0;
    };
    auto list = [&](const char* k) {
        std::vector<int> v;
        if (const core::Json* j = dj->get(k); j && j->is_array())
            for (const core::Json& e : j->items) v.push_back((int) e.num());
        return v;
    };
    auto w = std::make_unique<DraftWeights>();
    DraftGeometry& d = w->geo;
    d.layers = (int) num("layers");
    d.block = (int) num("block");
    d.causal = num("causal") != 0;
    d.mask_id = (int) num("mask_id");
    d.n_head = (int) num("n_head");
    d.n_kv = (int) num("n_kv");
    d.n_ff = (int) num("n_ff");
    d.conv_group = (int) num("conv_group");
    d.rank = (int) num("rank");
    d.top_k = (int) num("top_k");
    d.eps = (float) num("eps");
    d.theta = (float) num("rope_theta");
    d.targets = list("targets");
    d.windows = list("windows");
    d.rope = list("rope");
    const Geometry& g = m.pack_.geo;
    const int64_t E = g.n_embd, V = g.n_vocab;
    const int mixers = g.gdp_layers() + g.sdsa_layers();
    bool ok = (int64_t) num("n_embd") == E && (int64_t) num("n_vocab") == V && (int) num("head_dim") == kDraftHeadDim &&
              (int) num("conv_taps") == kDraftTaps && (int) num("target_layers") == mixers && d.block == kRows &&
              d.layers >= 1 && d.layers <= 16 && (int) d.windows.size() == d.layers && (int) d.rope.size() == d.layers &&
              d.n_kv >= 2 && d.n_kv % 2 == 0 && d.n_head % d.n_kv == 0 && d.n_head / d.n_kv <= 8 && d.n_head <= 64 &&
              d.n_ff > 0 && d.n_ff % 512 == 0 && d.n_ff <= 8192 && d.conv_group >= 4 && d.conv_group % 4 == 0 && E % (2 * d.conv_group) == 0 &&
              (kDraftTaps * (E / d.conv_group)) % 16 == 0 && d.rank >= 32 && d.rank % 32 == 0 && d.rank <= 1024 &&
              d.top_k >= 1 && d.mask_id >= 0 && d.mask_id < V && d.eps > 0 && d.theta > 0 && !d.targets.empty() &&
              d.targets.size() <= 8 && d.targets.front() >= 0 && d.targets.back() == mixers - 1;
    for (size_t k = 1; ok && k < d.targets.size(); ++k) ok = d.targets[k] > d.targets[k - 1];
    for (int l = 0; ok && l < d.layers; ++l) ok = d.windows[(size_t) l] >= 1 && d.windows[(size_t) l] + d.block <= kDraftCells;
    if (!ok) {
        err = path + ": a drafter this engine does not run";
        return false;
    }
    const int file = reads.file(path);
    Mistral5Model::Card& c1 = m.cards[1];
    auto find = [&](const std::string& n) -> const TensorRef* {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    };
    using Parts = Mistral5Model::Parts;
    auto B16 = [&](Mistral5Model::Card& c, const std::string& n, int64_t rows, int64_t K, Bf16& x, const Parts& parts = {}) {
        return m.bf16(c, find(n), n, rows, K, reads, file, x, err, parts);
    };
    const int64_t Q = (int64_t) d.n_head * kDraftHeadDim, KV = (int64_t) d.n_kv * kDraftHeadDim, FF = d.n_ff;
    const int64_t G = E / d.conv_group, S = (int64_t) d.targets.size();
    Bf16 pred, succ;
    if (!B16(c1, "selector", d.rank, E, w->selector) || !B16(c1, "selector_pred", V, d.rank, pred) || !B16(c1, "selector_succ", V, d.rank, succ))
        return false;
    w->pred = pred.w;
    w->succ = succ.w;
    for (Mistral5Model::Card& c : m.cards) {
        const int i = c.index;
        const auto half = [&](int64_t first, int64_t n) { return std::pair<int64_t, int64_t>{first + i * n / 2, n / 2}; };   // the card's of n rows
        auto F32 = [&](const std::string& n, uint64_t floats) { return m.small(c, find(n), n, floats, reads, file, err); };
        auto MX = [&](const std::string& n, int64_t rows, int64_t K, Mx& x, const Parts& parts) {
            return m.mx(c, find(n), n, rows, K, reads, file, x, err, parts);
        };
        Parts kernels;   // of each side and tap, the groups of the card's half
        for (int k = 0; k < 2 * kDraftTaps; ++k) kernels.push_back(half(k * G, G));
        DraftWeights::Side& own = w->sides[i];
        if (!MX("fc", E, S * E, own.fc, {}) || !(own.hidden_norm = F32("hidden_norm", (uint64_t) E)) || !(own.norm = F32("norm", (uint64_t) E)))
            return false;
        own.layers.resize((size_t) d.layers);
        for (int l = 0; l < d.layers; ++l) {
            DraftLayer& L = own.layers[(size_t) l];
            const std::string b = "blk." + std::to_string(l) + ".";
            if (!(L.attn_norm = F32(b + "attn_norm", (uint64_t) E)) || !(L.ffn_norm = F32(b + "ffn_norm", (uint64_t) E)) ||
                !(L.q_norm = F32(b + "q_norm", kDraftHeadDim)) || !(L.k_norm = F32(b + "k_norm", kDraftHeadDim)) ||
                !(L.attn_base = F32(b + "attn_base", (uint64_t) (2 * kDraftTaps * E))) ||
                !(L.ffn_base = F32(b + "ffn_base", (uint64_t) (2 * kDraftTaps * E))) ||
                !MX(b + "attn_qkv", Q + 2 * KV, E, L.qkv, {half(0, Q), half(Q, KV), half(Q + KV, KV)}) || !MX(b + "attn_out", E, Q, L.out, {half(0, E)}) ||
                !MX(b + "ffn_gate_up", 2 * FF, E, L.gate_up, {half(0, FF), half(FF, FF)}) || !MX(b + "ffn_down", E, FF, L.down, {half(0, E)}) ||
                !B16(c, b + "attn_conv", 2 * kDraftTaps * G, E, L.attn_conv, kernels) || !B16(c, b + "ffn_conv", 2 * kDraftTaps * G, E, L.ffn_conv, kernels))
                return false;
            L.kv = rows_of(L.qkv, Q / 2, KV);
            if (L.kv.six != own.layers[0].kv.six) {
                err = path + ": the drafter's keys and values are not in one format";
                return false;
            }
        }
        check(cudaSetDevice(c.id));
        if (c.head.six && draft_screen_takes(c.head.rows, c.head.K)) own.signs = c.alloc(draft_signs_bytes((int) c.head.rows));
    }
    check(cudaSetDevice(m.cards[0].id));
    m.draft_ = std::move(w);
    return true;
}

Drafter::Drafter(Mistral5Model& m, cudaStream_t s0, cudaStream_t s1, uint32_t* abort0, uint32_t* abort1)
    : m_(m), d_(m.draft_->geo), w_(*m.draft_), E_(m.pack_.geo.n_embd), Q_(d_.n_head * kDraftHeadDim), KV_(d_.n_kv * kDraftHeadDim),
      F_(d_.n_ff), C_(2 * kDraftTaps * (E_ / d_.conv_group)), V_(m.pack_.geo.n_vocab), S_((int) d_.targets.size()) {
    const size_t B = (size_t) d_.block;
    n_ = std::clamp(m_.spec_ - 1, 1, d_.block - 1);
    rows_ = d_.causal ? n_ + 1 : d_.block;
    screens_ = w_.sides[0].signs && w_.sides[1].signs;
    top_ = std::min(d_.top_k, screens_ ? kDraftPicks : bk::kLogprobMaxTop);
    stride_ = screens_ ? 2 + 2 * top_ : bk::kLogprobStride;   // the screen's rows, or the log probabilities'
    const size_t D = (size_t) n_, wide = (size_t) std::max({E_, Q_, F_}), meta = 4 * B + (size_t) d_.layers, taps = (size_t) kChunk * S_ * E_;
    auto floats = [&](Mistral5Model::Card& card, size_t n) { return static_cast<float*>(card.alloc(n * 4)); };
    auto halves = [&](Mistral5Model::Card& card, size_t n) { return static_cast<uint16_t*>(card.alloc(n * 2)); };
    auto ints = [&](Mistral5Model::Card& card, size_t n) { return static_cast<int32_t*>(card.alloc(n * 4)); };
    int64_t cap_max = 0;
    for (int l = 0; l < d_.layers; ++l) {
        cap_.push_back(ring_cells(d_, l));
        cap_max = std::max(cap_max, cap_.back());
        reach_ = std::max<int64_t>(reach_, d_.windows[(size_t) l]);
    }
    sides_[0].s = s0, sides_[0].abort = abort0, sides_[1].s = s1, sides_[1].abort = abort1;
    each([&](Side& d) {
        d.own = &d - sides_;
        d.c = &m_.cards[d.own];
        d.w = &w_.sides[d.own];
        const auto zeros = [&](size_t bytes) {
            void* const p = d.c->alloc(bytes);
            check(cudaMemsetAsync(p, 0, bytes, d.s));
            return p;
        };
        for (int l = 0; l < d_.layers; ++l)
            for (int kv = 0; kv < 2; ++kv) d.rings.push_back(static_cast<uint16_t*>(zeros((size_t) cap_[(size_t) l] * (size_t) KV_)));
        for (uint32_t*& w : d.words) w = static_cast<uint32_t*>(zeros(B * (size_t) draft_share_words((int64_t) wide) * 4));
        d.taps = Act(halves(*d.c, d.w->fc.six ? (taps + taps / 32 + 1) / 2 : taps), kChunk, S_ * E_).of(d.w->fc);
        d.pos = ints(*d.c, (size_t) kChunk * 3);
        d.meta = ints(*d.c, meta);
        d.resid = floats(*d.c, B * E_);
        d.x = floats(*d.c, B * E_);
        d.y = floats(*d.c, B * E_);
        d.dyn = floats(*d.c, B * C_ / 2);
        d.qkv = floats(*d.c, B * (Q_ / 2 + KV_));
        d.q = floats(*d.c, B * Q_ / 2);
        d.gu = floats(*d.c, B * F_);
        d.attn = d.c->alloc(draft_attn_scratch_bytes(d_.block, d_.n_head / 2, d_.n_kv / 2, (int) cap_max));
        d.in = halves(*d.c, B * wide);
        d.head = halves(*d.c, B * E_);
        if (screens_) {
            d.passed = static_cast<DraftPick*>(d.c->alloc(D * kDraftPassed * sizeof(DraftPick)));
            d.screen = d.c->alloc(draft_screen_scratch_bytes((int) d.c->head.rows));
        } else {
            d.logits = floats(*d.c, D * (size_t) (d.own ? V_ - V_ / 2 : V_));
            d.lp = floats(*d.c, bk::row_logprobs_scratch_floats((int) D, V_) + (d.own ? 0 : D * bk::kLogprobStride));
        }
        check(cudaStreamSynchronize(d.s));   // the other card writes the words on its own stream
    });
    Mistral5Model::Card &c = m_.cards[0], &c1 = m_.cards[1];
    if (!screens_) {
        picks_ = ints(c, B);
        check(cudaMemsetAsync(picks_, 0, B * 4, s0));
    }
    ids0_ = ints(c, D);
    q_ids_ = ints(c, D * (size_t) top_);
    q_p_ = floats(c, D * (size_t) top_);
    check(cudaEventCreateWithFlags(&sent_, cudaEventDisableTiming));
    // pinned: the block's tokens, positions and floors, the drafts and their chances
    check(cudaMallocHost(reinterpret_cast<void**>(&meta_h_), (meta + 2 * B) * 4));
    ids_h_ = meta_h_ + meta;
    conf_h_ = reinterpret_cast<float*>(ids_h_ + B);
    pos_h_.resize(3 * (size_t) kChunk);
    const OnCard on(c1.id, c.id);
    if (screens_) others1_ = static_cast<DraftPick*>(c1.alloc(D * kDraftPicks * sizeof(DraftPick)));
    rows1_ = floats(c1, D * (size_t) stride_);
    selh_ = floats(c1, D * (size_t) d_.rank);
    conf_ = floats(c1, B);
    q_ids1_ = ints(c1, D * (size_t) top_);
    q_p1_ = floats(c1, D * (size_t) top_);
    ids_ = ints(c1, B);
    check(cudaEventCreateWithFlags(&back_, cudaEventDisableTiming));
}

Drafter::~Drafter() {
    if (back_) {
        cudaSetDevice(m_.cards[1].id);
        cudaEventDestroy(back_);
        cudaSetDevice(m_.cards[0].id);
    }
    if (sent_) cudaEventDestroy(sent_);
    if (meta_h_) cudaFreeHost(meta_h_);
}

int Drafter::slot_before(int mixer) const {
    for (int k = 0; k + 1 < S_; ++k)
        if (d_.targets[(size_t) k] + 1 == mixer) return k;
    return -1;
}

DraftRows Drafter::rows_to(Side& d, const Act& to, int width) {
    const int turn = d.turn++ & 1;
    return {to.b, to.i, width, d.own, {sides_[!d.own].words[turn], d.words[turn], d.abort}};
}

void Drafter::tap(int card, int slot, const uint16_t* x, const I8Rows& xi, int rows, int at) {
    const Side& d = sides_[card];
    const int64_t to = (int64_t) at * S_ + slot;   // in rows of n_embd values
    const auto copy = [&](void* dst, const void* src, size_t row) {
        check(cudaMemcpy2DAsync(dst, S_ * row, src, row, row, (size_t) rows, cudaMemcpyDeviceToDevice, d.s));
    };
    if (d.taps.b) return copy(d.taps.b + to * E_, x, (size_t) E_ * 2);
    const I8Rows dst = d.taps.i.from(to, E_);
    copy(dst.q, xi.q, (size_t) E_);
    copy(dst.s, xi.s, (size_t) E_ / 32);
}

void Drafter::commit(int64_t pos0, int rows, const Scratch (&room)[2]) {
    for (int t = 0; t < rows; ++t) pos_h_[3 * t] = pos_h_[3 * t + 1] = pos_h_[3 * t + 2] = (int32_t) (pos0 + t);
    each([&](Side& d) {
        const Scratch& x = room[d.own];
        const Mx& kv = d.w->layers[0].kv;
        check(cudaMemcpyAsync(d.pos, pos_h_.data(), (size_t) rows * 12, cudaMemcpyHostToDevice, d.s));
        if (rows <= d_.block) {   // half of the rows' values on each card
            d.turn = 1;   // begin() starts at 0
            product(rows_of(d.w->fc, d.own * E_ / 2, E_ / 2), d.taps, rows, x.wide + d.own * E_ / 2, d.s, E_);
            draft_conv_out({}, nullptr, x.wide, d.w->hidden_norm, d_.eps, nullptr, rows_to(d, x.in.of(kv), E_), rows, d.s);
        } else {
            product(d.w->fc, d.taps, rows, x.wide, d.s);
            bk::rms_norm_rows(x.wide, d.w->hidden_norm, rows, E_, d_.eps, x.normed, d.s);
            round_rows(kv, x.normed, x.in, rows, d.s);
        }
    });
    each([&](Side& d) {
        const Scratch& x = room[d.own];
        for (int l = 0; l < d_.layers; ++l) {
            const DraftLayer& L = d.w->layers[(size_t) l];
            product(L.kv, x.in.of(L.kv), rows, x.kv, d.s);
            bk::attn_qk_prepare(nullptr, x.kv, x.kv + KV_ / 2, nullptr, L.k_norm, d_.eps, rope_of(d_, l), d.pos, rows, 0, d_.n_kv / 2, nullptr,
                                d.ring(l, 0), d.ring(l, 1), pos0, d.s, kDraftHeadDim, false, cap_[(size_t) l], nullptr, {}, KV_);
        }
    });
}

void Drafter::note(int64_t pos0, int rows) {
    if (rows <= 0) return;
    if (pos0 > hi_ || pos0 + rows < lo_) lo_ = peak_ = pos0;   // a gap or a jump back: the record starts again at this run
    else lo_ = std::min(lo_, pos0);
    hi_ = pos0 + rows;
    peak_ = std::max(peak_, hi_);
}

// The first position layer l's ring still holds: the rows up to peak_ took the cells of the positions a ring before them.
int64_t Drafter::floor_of(int l) const { return std::max<int64_t>({lo_, peak_ - cap_[(size_t) l], 0}); }

void Drafter::rewind(int64_t pos) {
    if (hi_ <= pos) return;
    hi_ = pos;
    lo_ = std::min(lo_, pos);
    for (int l = 0; l < d_.layers; ++l)
        if (floor_of(l) >= pos) {   // a ring lost the context before `pos`: the record starts again there
            forget(pos);
            return;
        }
}

void Drafter::forget(int64_t pos) {
    lo_ = hi_ = peak_ = pos;
    pending_ = 0;
}

// Layer l's attention half over the block: x and in hold the rows normed for it; it leaves them normed for the MLP half.
void Drafter::attention(int l) {
    const int B = rows_;
    const auto layer = [&](const Side& d) -> const DraftLayer& { return d.w->layers[(size_t) l]; };
    each([&](Side& d) {
        const DraftLayer& L = layer(d);
        bf16_mmv(L.attn_conv.w, d.in, d.dyn, E_, C_ / 2, B, d.s);
        draft_conv_in({L.attn_base, d.dyn, C_ / 2, d_.conv_group}, d.x, rows_to(d, block_rows(d, E_).of(L.qkv), E_), B, d.s);
    });
    each([&](Side& d) {
        const DraftLayer& L = layer(d);
        const int Q = Q_ / 2, KV = KV_ / 2;
        product(L.qkv, block_rows(d, E_).of(L.qkv), B, d.qkv, d.s);
        bk::attn_qk_prepare(d.qkv, d.qkv + Q, d.qkv + Q + KV, L.q_norm, L.k_norm, d_.eps, rope_of(d_, l), d.meta + B, B, d_.n_head / 2, d_.n_kv / 2, d.q,
                            d.ring(l, 0), d.ring(l, 1), 0, d.s, kDraftHeadDim, false, cap_[(size_t) l], d.meta + B, {}, (int64_t) Q + KV_);
        DraftAttn a;   // a row reads its window back, stopped at the first position the ring holds
        a.q = d.q;
        a.k = d.ring(l, 0);
        a.v = d.ring(l, 1);
        a.pos = d.meta + B;
        a.floor = d.meta + 4 * B + l;
        a.rows = B;
        a.heads = d_.n_head / 2;
        a.kv_heads = d_.n_kv / 2;
        a.cells = (int) cap_[(size_t) l];
        a.window = d_.windows[(size_t) l];
        a.causal = d_.causal;
        a.out = rows_to(d, block_rows(d, Q_).of(L.out), Q_);
        draft_attn(a, d.attn, d.s);
    });
    each([&](Side& d) {
        const DraftLayer& L = layer(d);
        add_half(d, L.out, block_rows(d, Q_), L.attn_base, L.ffn_norm, d.in);
    });
}

// Layer l's MLP half; it leaves the rows normed for the next layer, or for the head.
void Drafter::mlp(int l) {
    const int B = rows_;
    const auto layer = [&](const Side& d) -> const DraftLayer& { return d.w->layers[(size_t) l]; };
    each([&](Side& d) {
        const DraftLayer& L = layer(d);
        bf16_mmv(L.ffn_conv.w, d.in, d.dyn, E_, C_ / 2, B, d.s);
        draft_conv_in({L.ffn_base, d.dyn, C_ / 2, d_.conv_group}, d.x, rows_to(d, block_rows(d, E_).of(L.gate_up), E_), B, d.s);
    });
    each([&](Side& d) {
        const DraftLayer& L = layer(d);
        product(L.gate_up, block_rows(d, E_).of(L.gate_up), B, d.gu, d.s);
        draft_swiglu(d.gu, rows_to(d, block_rows(d, F_).of(L.down), F_), B, d.s);
    });
    each([&](Side& d) {
        const DraftLayer& L = layer(d);
        const bool last = l + 1 == d_.layers;
        add_half(d, L.down, block_rows(d, F_), L.ffn_base, last ? d.w->norm : d.w->layers[(size_t) l + 1].attn_norm, last ? d.head : d.in);
    });
}

// A half's way back: w's product of `from` convolved into the residual, whose rows leave normed as BF16 in `to`.
void Drafter::add_half(Side& d, const Mx& w, const Act& from, const float* base, const float* norm, uint16_t* to) {
    product(w, from.of(w), rows_, d.y + d.own * E_ / 2, d.s, E_);
    Act half;
    half.b = to;
    draft_conv_out({base + (size_t) kDraftTaps * E_, d.dyn + C_ / 4, C_ / 2, d_.conv_group}, d.y, d.resid, norm, d_.eps, d.x, rows_to(d, half, E_), rows_, d.s);
}

void Drafter::block() {
    each([&](Side& d) {
        d.turn = 0;
        embed_rows(m_.embd, d.meta, rows_, E_, d.resid, d.s);
        Act half;
        half.b = d.in;
        draft_conv_out({}, nullptr, d.resid, d.w->layers[0].attn_norm, d_.eps, d.x, rows_to(d, half, E_), rows_, d.s);
    });
    for (int l = 0; l < d_.layers; ++l) {
        attention(l);
        mlp(l);
    }
    each([&](Side& d) {
        const uint16_t* const rows = d.head + E_;   // the drafts'
        if (d.own) bf16_mmv(w_.selector.w, rows, selh_, E_, d_.rank, n_, d.s);
        if (!screens_) return;
        const Act in = block_rows(d, E_);
        i8_from_bf16(rows, in.i, n_, E_, d.s);
        draft_screen({d.w->signs, d.c->head.w, (int) d.c->head.rows, d.own * (V_ / 2)}, in.i, n_, d.passed, d.screen, d.s);
    });
}

// Each draft's likeliest tokens, on the second card: each card has screened its half of the vocabulary, the first leaves its best
// at the second, which picks among them and its own.
void Drafter::pick() {
    const Side &d = sides_[0], &d1 = sides_[1];
    draft_pick(d.passed, nullptr, n_, kDraftPicks, others1_, kDraftPicks, d.s);
    check(cudaEventRecord(sent_, d.s));
    const OnCard on(d1.c->id, d.c->id);
    check(cudaStreamWaitEvent(d1.s, sent_));
    draft_pick(d1.passed, others1_, n_, top_, reinterpret_cast<DraftPick*>(rows1_ + 2), stride_ / 2, d1.s);
}

// The same from the head's whole product, for one that no screen takes: each card runs its half of the vocabulary: the second
// reads the first's input of the head and ranks the chunks of its half (row_logprobs' chunks are the whole row's), then sends
// their scratch and its tokens of the chunk the halves meet in, which the first card ranks with its own before it merges.
void Drafter::rank() {
    const Side &d = sides_[0], &d1 = sides_[1];
    const int D = n_;
    const int64_t half = V_ / 2, rest = V_ - half;
    const int nc = bk::row_logprobs_chunks(V_);
    const int c_low = (int) (half / bk::kLogprobChunk), c_high = (int) ((half + bk::kLogprobChunk - 1) / bk::kLogprobChunk);
    const size_t part = (size_t) bk::kLogprobPart * 4;
    const auto logits = [&](const Side& of, int64_t ld) {
        const Mx& w = of.c->head;
        Act in = block_rows(of, E_).of(w);
        if (w.six) i8_from_bf16(of.head + E_, in.i, D, E_, of.s);
        else in.b = of.head + E_;
        product(w, in, D, of.logits, of.s, ld);
    };
    {
        const OnCard on(d1.c->id, d.c->id);
        logits(d1, rest);
        bk::row_logprobs_chunks_at(d1.logits, (size_t) rest, (int) half, D, V_, c_high, nc, top_, d1.lp, d1.s);
        if (c_high < nc)
            check(cudaMemcpy2DAsync(d.lp + (size_t) c_high * bk::kLogprobPart, (size_t) nc * part,
                                    d1.lp + (size_t) c_high * bk::kLogprobPart, (size_t) nc * part, (size_t) (nc - c_high) * part,
                                    (size_t) D, cudaMemcpyDefault, d1.s));
        if (c_low < c_high)
            check(cudaMemcpy2DAsync(d.logits + half, (size_t) V_ * 4, d1.logits, (size_t) rest * 4,
                                    (size_t) (std::min<int64_t>((int64_t) c_high * bk::kLogprobChunk, V_) - half) * 4, (size_t) D,
                                    cudaMemcpyDefault, d1.s));
        check(cudaEventRecord(back_, d1.s));
    }
    logits(d, V_);
    bk::row_logprobs_chunks_at(d.logits, (size_t) V_, 0, D, V_, 0, c_low, top_, d.lp, d.s);
    check(cudaStreamWaitEvent(d.s, back_));
    bk::row_logprobs_chunks_at(d.logits, (size_t) V_, 0, D, V_, c_low, c_high, top_, d.lp, d.s);
    float* const rows = d.lp + bk::row_logprobs_scratch_floats(D, V_);
    bk::row_logprobs_merge(d.logits, D, V_, picks_, top_, rows, d.lp, d.s);
    check(cudaMemcpyPeerAsync(rows1_, d1.c->id, rows, d.c->id, (size_t) D * bk::kLogprobStride * 4, d.s));
    check(cudaEventRecord(sent_, d.s));
    const OnCard on(d1.c->id, d.c->id);
    check(cudaStreamWaitEvent(d1.s, sent_));
}

// The drafts' likeliest tokens, then one path through them, which the second card walks: it holds the selector.
void Drafter::walk() {
    const Mistral5Model::Card &c = m_.cards[0], &c1 = m_.cards[1];
    const cudaStream_t s = sides_[1].s;
    const int D = n_;
    screens_ ? pick() : rank();
    const OnCard on(c1.id, c.id);
    // a draw follows the request; each block draws at its own indices of the draft stream
    bk::CandidateDraw draw;
    drawn_ = draw_temp_ > 0.0f;
    if (drawn_) {
        draw.temperature = draw_temp_;
        draw.seed = draw_seed_;
        draw.pos0 = (int64_t) draw_at_;
        draw_at_ += (uint64_t) D;
        draw.q_ids = q_ids1_;
        draw.q_p = q_p1_;
    }
    bk::candidate_path(rows1_, stride_, top_, selh_, w_.pred, w_.succ, d_.rank, sides_[1].meta, D, ids_, conf_, draw, s);
    if (drawn_) {
        const size_t q = (size_t) D * (size_t) top_ * 4;
        check(cudaMemcpyPeerAsync(ids0_, c.id, ids_, c1.id, (size_t) D * 4, s));
        check(cudaMemcpyPeerAsync(q_ids_, c.id, q_ids1_, c1.id, q, s));
        check(cudaMemcpyPeerAsync(q_p_, c.id, q_p1_, c1.id, q, s));
    }
    check(cudaMemcpyAsync(ids_h_, ids_, (size_t) D * 4, cudaMemcpyDeviceToHost, s));
    check(cudaMemcpyAsync(conf_h_, conf_, (size_t) D * 4, cudaMemcpyDeviceToHost, s));
}

bool Drafter::begin(int32_t anchor, int64_t pos, int n) {
    pending_ = 0;
    const int B = rows_;
    // the block reads the context before it: the rings must hold the position before the anchor's
    if (n < 1 || pos < 1 || pos > hi_ || pos - 1 < lo_ || pos + B > INT32_MAX || anchor < 0 || anchor >= V_) return false;
    peak_ = std::max(peak_, pos + B);   // the block's own keys and values take the cells from its anchor on
    for (int l = 0; l < d_.layers; ++l) {
        if (floor_of(l) >= pos) return false;
        meta_h_[4 * B + l] = (int32_t) floor_of(l);
    }
    for (int t = 0; t < B; ++t) {
        meta_h_[t] = t ? d_.mask_id : anchor;
        meta_h_[B + 3 * t] = meta_h_[B + 3 * t + 1] = meta_h_[B + 3 * t + 2] = (int32_t) (pos + t);
    }
    each([&](Side& d) { check(cudaMemcpyAsync(d.meta, meta_h_, (size_t) (4 * B + d_.layers) * 4, cudaMemcpyHostToDevice, d.s)); });
    pending_ = std::min(n, n_);
    return true;
}

void Drafter::end(int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (pending_ == 0) return;
    each([&](Side& d) { check(cudaStreamSynchronize(d.s)); });
    n = std::min(pending_, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ids_h_[i];
        conf[i] = conf_h_[i];
    }
    pending_ = 0;
}

}  // namespace granite::models::mistral5
