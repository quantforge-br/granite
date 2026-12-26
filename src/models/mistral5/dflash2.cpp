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
using model::Result;
using model::Status;

// A ring's cells: a layer's window and a block, to whole 128.
int64_t ring_cells(const DraftGeometry& d, int l) { return ((int64_t) d.windows[(size_t) l] + d.block + 127) / 128 * 128; }

bk::RopeSpec rope_of(const DraftGeometry& d, int l) {
    bk::RopeSpec r;
    r.rot = d.rope[(size_t) l] ? kDraftHeadDim : 0;
    r.theta = d.theta;
    r.scaling.freq_base = d.theta;
    return r;
}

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
              d.n_kv >= 1 && d.n_head >= d.n_kv && d.n_head % d.n_kv == 0 && d.n_head / d.n_kv <= 8 && d.n_head <= 64 &&
              d.n_ff > 0 && d.n_ff % 512 == 0 && d.n_ff <= 65536 && d.conv_group >= 4 && d.conv_group % 4 == 0 && E % d.conv_group == 0 &&
              (2 * kDraftTaps * (E / d.conv_group)) % 16 == 0 && d.rank >= 32 && d.rank % 32 == 0 && d.rank <= 1024 &&
              d.top_k >= 1 && d.mask_id >= 0 && d.mask_id < V && d.eps > 0 && d.theta > 0 && !d.targets.empty() &&
              d.targets.size() <= 8 && d.targets.front() >= 0 && d.targets.back() == mixers - 1;
    for (size_t k = 1; ok && k < d.targets.size(); ++k) ok = d.targets[k] > d.targets[k - 1];
    for (int l = 0; ok && l < d.layers; ++l) ok = d.windows[(size_t) l] >= 1 && d.windows[(size_t) l] + d.block <= kDraftCells;
    if (!ok) {
        err = path + ": a drafter this engine does not run";
        return false;
    }
    const int file = reads.file(path);
    Mistral5Model::Card &c0 = m.cards[0], &c1 = m.cards[1];
    auto find = [&](const std::string& n) -> const TensorRef* {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    };
    auto F32 = [&](const std::string& n, uint64_t floats) { return m.small(c0, find(n), n, floats, reads, file, err); };
    auto B16 = [&](Mistral5Model::Card& c, const std::string& n, int64_t rows, int64_t K, Bf16& x) {
        return m.bf16(c, find(n), n, rows, K, reads, file, x, err);
    };
    const int64_t Q = (int64_t) d.n_head * kDraftHeadDim, KV = (int64_t) d.n_kv * kDraftHeadDim, FF = d.n_ff, H = FF / 2;
    const int64_t C = 2 * kDraftTaps * (E / d.conv_group), S = (int64_t) d.targets.size();
    Bf16 pred, succ;
    if (!m.mx(c0, find("fc"), "fc", E, S * E, reads, file, w->fc, err) || !(w->hidden_norm = F32("hidden_norm", (uint64_t) E)) ||
        !(w->norm = F32("norm", (uint64_t) E)) || !B16(c1, "selector", d.rank, E, w->selector) ||
        !B16(c1, "selector_pred", V, d.rank, pred) || !B16(c1, "selector_succ", V, d.rank, succ))
        return false;
    w->pred = pred.w;
    w->succ = succ.w;
    w->layers.resize((size_t) d.layers);
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        if (!(L.attn_norm = F32(b + "attn_norm", (uint64_t) E)) || !(L.ffn_norm = F32(b + "ffn_norm", (uint64_t) E)) ||
            !(L.q_norm = F32(b + "q_norm", kDraftHeadDim)) || !(L.k_norm = F32(b + "k_norm", kDraftHeadDim)) ||
            !(L.attn_base = F32(b + "attn_base", (uint64_t) (2 * kDraftTaps * E))) ||
            !(L.ffn_base = F32(b + "ffn_base", (uint64_t) (2 * kDraftTaps * E))) ||
            !m.mx(c0, find(b + "attn_qkv"), b + "attn_qkv", Q + 2 * KV, E, reads, file, L.qkv, err) ||
            !m.mx(c0, find(b + "attn_out"), b + "attn_out", E, Q, reads, file, L.out, err) ||
            !B16(c0, b + "attn_conv", C, E, L.attn_conv) || !B16(c0, b + "ffn_conv", C, E, L.ffn_conv))
            return false;
        if (Q % 16) {
            err = path + ": the drafter's query rows are not whole blocks";
            return false;
        }
        L.kv = {L.qkv.w + (uint64_t) Q * (uint64_t) (E / 128) * (L.qkv.six ? 100 : 132), 2 * KV, E, L.qkv.six};
        for (int i : {0, 1}) {
            Mistral5Model::Card& c = i ? c1 : c0;
            if (!m.mx(c, find(b + "ffn_gate_up"), b + "ffn_gate_up", 2 * FF, E, reads, file, L.gate_up[i], err,
                      {{i * H, H}, {FF + i * H, H}}) ||
                !m.mx_cols(c, find(b + "ffn_down"), path, b + "ffn_down", E, FF, L.down[i], err))
                return false;
        }
    }
    for (Mistral5Model::Card* c : {&c1, &c0}) {
        check(cudaSetDevice(c->id));
        if (c->head.six && draft_screen_takes(c->head.rows, c->head.K)) w->signs[c->index] = c->alloc(draft_signs_bytes((int) c->head.rows));
    }
    m.draft_ = std::move(w);
    return true;
}

Drafter::Drafter(Mistral5Model& m, cudaStream_t s0, cudaStream_t s1)
    : m_(m), d_(m.draft_->geo), w_(*m.draft_), E_(m.pack_.geo.n_embd), Q_(d_.n_head * kDraftHeadDim),
      KV_(d_.n_kv * kDraftHeadDim), F_(d_.n_ff / 2), C_(2 * kDraftTaps * (E_ / d_.conv_group)), V_(m.pack_.geo.n_vocab),
      S_((int) d_.targets.size()), s0_(s0), s1_(s1) {
    Mistral5Model::Card &c = m_.cards[0], &c1 = m_.cards[1];
    const size_t B = (size_t) d_.block;
    n_ = std::clamp(m_.spec_ - 1, 1, d_.block - 1);
    rows_ = d_.causal ? n_ + 1 : d_.block;
    screens_ = w_.signs[0] && w_.signs[1];
    top_ = std::min(d_.top_k, screens_ ? kDraftPicks : bk::kLogprobMaxTop);
    stride_ = screens_ ? 2 + 2 * top_ : bk::kLogprobStride;   // the screen's rows, or the log probabilities'
    const size_t D = (size_t) n_;
    auto floats = [&](Mistral5Model::Card& card, size_t n) { return static_cast<float*>(card.alloc(n * 4)); };
    auto halves = [&](Mistral5Model::Card& card, size_t n) { return static_cast<uint16_t*>(card.alloc(n * 2)); };
    auto ints = [&](size_t n) { return static_cast<int32_t*>(c.alloc(n * 4)); };
    int64_t cap_max = 0;
    for (int l = 0; l < d_.layers; ++l) {
        cap_.push_back(ring_cells(d_, l));
        cap_max = std::max(cap_max, cap_.back());
        reach_ = std::max<int64_t>(reach_, d_.windows[(size_t) l]);
        for (int kv = 0; kv < 2; ++kv) {
            const size_t bytes = (size_t) cap_.back() * (size_t) KV_ * 2;
            rings_.push_back(static_cast<uint16_t*>(c.alloc(bytes)));
            check(cudaMemsetAsync(rings_.back(), 0, bytes, s0_));
        }
    }
    const size_t taps = (size_t) kChunk * S_ * E_, wide = (size_t) std::max({E_, Q_, F_});
    taps_ = Act(static_cast<uint16_t*>(c.alloc(w_.fc.six ? taps + taps / 32 : taps * 2)), kChunk, S_ * E_).of(w_.fc);
    pos_ = ints((size_t) kChunk * 3);
    meta_ = ints(4 * B + (size_t) d_.layers);
    resid_ = floats(c, B * E_);
    x_ = floats(c, B * E_);
    dyn_ = floats(c, B * C_);
    qkv_ = floats(c, B * (Q_ + 2 * KV_));
    q_ = floats(c, B * Q_);
    y_ = floats(c, B * E_);
    y_peer_ = floats(c, B * E_);
    gu_ = floats(c, B * 2 * F_);
    att_scr_ = c.alloc(draft_attn_scratch_bytes(d_.block, d_.n_head, d_.n_kv, (int) cap_max));
    xb_ = halves(c, B * wide);
    in_ = Act(xb_, (int64_t) B, (int) wide);
    hb_ = halves(c, B * E_);
    if (screens_) {
        passed_ = static_cast<DraftPick*>(c.alloc(D * kDraftPassed * sizeof(DraftPick)));
        screen_scr_ = c.alloc(draft_screen_scratch_bytes((int) c.head.rows));
    } else {
        logits_ = floats(c, D * V_);
        lp_ = floats(c, bk::row_logprobs_scratch_floats((int) D, V_) + D * bk::kLogprobStride);
        picks_ = ints(B);
        check(cudaMemsetAsync(picks_, 0, B * 4, s0_));
    }
    ids0_ = ints(D);
    q_ids_ = ints(D * (size_t) top_);
    q_p_ = floats(c, D * (size_t) top_);
    check(cudaEventCreateWithFlags(&sent_, cudaEventDisableTiming));
    // pinned: the block's tokens, positions and floors, the drafts and their chances
    const size_t meta = 4 * B + (size_t) d_.layers;
    check(cudaMallocHost(reinterpret_cast<void**>(&meta_h_), (meta + 2 * B) * 4));
    ids_h_ = meta_h_ + meta;
    conf_h_ = reinterpret_cast<float*>(ids_h_ + B);
    pos_h_.resize(3 * (size_t) kChunk);
    const OnCard on(c1.id, c.id);
    in1_ = Act(halves(c1, B * wide), (int64_t) B, (int) wide);
    hb1_ = halves(c1, D * E_);
    gu1_ = floats(c1, B * 2 * F_);
    y1_ = floats(c1, B * E_);
    if (screens_) {
        passed1_ = static_cast<DraftPick*>(c1.alloc(D * kDraftPassed * sizeof(DraftPick)));
        others1_ = static_cast<DraftPick*>(c1.alloc(D * kDraftPicks * sizeof(DraftPick)));
        screen_scr1_ = c1.alloc(draft_screen_scratch_bytes((int) c1.head.rows));
    } else {
        logits1_ = floats(c1, D * (size_t) (V_ - V_ / 2));
        lp1_ = floats(c1, bk::row_logprobs_scratch_floats((int) D, V_));
    }
    rows1_ = floats(c1, D * (size_t) stride_);
    selh_ = floats(c1, D * (size_t) d_.rank);
    conf_ = floats(c1, B);
    q_ids1_ = static_cast<int32_t*>(c1.alloc(D * (size_t) top_ * 4));
    q_p1_ = floats(c1, D * (size_t) top_);
    ids_ = static_cast<int32_t*>(c1.alloc(B * 4));
    anchor1_ = static_cast<int32_t*>(c1.alloc(4));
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

void Drafter::mx(const Mx& w, uint16_t* x, const Act& room, int rows, float* y, cudaStream_t s, int64_t ld) {
    Act a = room;
    if (w.six) i8_from_bf16(x, a.i, rows, (int) w.K, s);
    else a.b = x;
    product(w, a, rows, y, s, ld);
}

void Drafter::tap(int slot, const uint16_t* x, const I8Rows& xi, int rows, int at) {
    const int64_t to = (int64_t) at * S_ + slot;   // in rows of n_embd values
    const auto copy = [&](void* dst, const void* src, size_t row) {
        check(cudaMemcpy2DAsync(dst, S_ * row, src, row, row, (size_t) rows, cudaMemcpyDeviceToDevice, s0_));
    };
    if (taps_.b) return copy(taps_.b + to * E_, x, (size_t) E_ * 2);
    const I8Rows dst = taps_.i.from(to, E_);
    copy(dst.q, xi.q, (size_t) E_);
    copy(dst.s, xi.s, (size_t) E_ / 32);
}

void Drafter::commit(int64_t pos0, int rows, const Scratch& x) {
    for (int t = 0; t < rows; ++t) pos_h_[3 * t] = pos_h_[3 * t + 1] = pos_h_[3 * t + 2] = (int32_t) (pos0 + t);
    check(cudaMemcpyAsync(pos_, pos_h_.data(), (size_t) rows * 12, cudaMemcpyHostToDevice, s0_));
    product(w_.fc, taps_, rows, x.wide, s0_);
    bk::rms_norm_rows(x.wide, w_.hidden_norm, rows, E_, d_.eps, x.normed, s0_);
    for (int l = 0; l < d_.layers; ++l) {
        const DraftLayer& L = w_.layers[(size_t) l];
        if (l == 0 || L.kv.six != w_.layers[(size_t) l - 1].kv.six) round_rows(L.kv, x.normed, x.in, rows, s0_);
        product(L.kv, x.in, rows, x.kv, s0_);
        bk::attn_qk_prepare(nullptr, x.kv, x.kv + KV_, nullptr, L.k_norm, d_.eps, rope_of(d_, l), pos_, rows, 0, d_.n_kv, nullptr,
                            ring(l, 0), ring(l, 1), pos0, s0_, kDraftHeadDim, false, cap_[(size_t) l], nullptr, {}, {},
                            2 * (int64_t) KV_);
    }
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

// Layer l's attention half over the block: x_ and xb_ hold the rows normed for it; it leaves them normed for the MLP half.
void Drafter::attention(int l) {
    const DraftLayer& L = w_.layers[(size_t) l];
    const int B = rows_;
    bf16_mmv(L.attn_conv.w, xb_, dyn_, E_, C_, B, s0_);
    const Act in = room(in_, E_).of(L.qkv);
    draft_conv_in({L.attn_base, dyn_, C_, d_.conv_group}, x_, in.b, in.i, B, E_, s0_);
    product(L.qkv, in, B, qkv_, s0_);
    bk::attn_qk_prepare(qkv_, qkv_ + Q_, qkv_ + Q_ + KV_, L.q_norm, L.k_norm, d_.eps, rope_of(d_, l), meta_ + B, B, d_.n_head,
                        d_.n_kv, q_, ring(l, 0), ring(l, 1), 0, s0_, kDraftHeadDim, false, cap_[(size_t) l], meta_ + B, {}, {},
                        (int64_t) Q_ + 2 * KV_);
    const Act heads = room(in_, Q_).of(L.out);
    DraftAttn a;   // a row reads its window back, stopped at the first position the ring holds
    a.q = q_;
    a.k = ring(l, 0);
    a.v = ring(l, 1);
    a.pos = meta_ + B;
    a.floor = meta_ + 4 * B + l;
    a.rows = B;
    a.heads = d_.n_head;
    a.kv_heads = d_.n_kv;
    a.cells = (int) cap_[(size_t) l];
    a.window = d_.windows[(size_t) l];
    a.causal = d_.causal;
    a.half = heads.b;
    a.ints = heads.i;
    draft_attn(a, att_scr_, s0_);
    product(L.out, heads, B, y_, s0_);
    draft_conv_out({L.attn_base + (size_t) kDraftTaps * E_, dyn_ + C_ / 2, C_, d_.conv_group}, y_, nullptr, resid_, L.ffn_norm, d_.eps, x_, xb_, B, E_, s0_);
}

// Layer l's MLP half: each card its hidden rows of down(silu(gate u) * up u), the second card's output rows added to
// the first's. It leaves x_ and xb_ normed for the next layer, or for the head.
void Drafter::mlp(int l) {
    const DraftLayer& L = w_.layers[(size_t) l];
    const Mistral5Model::Card &c = m_.cards[0], &c1 = m_.cards[1];
    const int B = rows_;
    bf16_mmv(L.ffn_conv.w, xb_, dyn_, E_, C_, B, s0_);
    const Act in = room(in_, E_).of(L.gate_up[0]), in1 = room(in1_, E_).of(L.gate_up[0]), hidden = room(in_, F_).of(L.down[0]),
              hidden1 = room(in1_, F_).of(L.down[0]);
    draft_conv_in({L.ffn_base, dyn_, C_, d_.conv_group}, x_, in.b, in.i, B, E_, s0_);
    if (in.b) check(cudaMemcpyPeerAsync(in1.b, c1.id, in.b, c.id, (size_t) B * E_ * 2, s0_));
    else check(cudaMemcpyPeerAsync(in1.i.q, c1.id, in.i.q, c.id, (size_t) B * (E_ + E_ / 32), s0_));   // the scales follow the rows
    check(cudaEventRecord(sent_, s0_));
    {
        const OnCard on(c1.id, c.id);
        check(cudaStreamWaitEvent(s1_, sent_));
        product(L.gate_up[1], in1, B, gu1_, s1_);
        draft_swiglu(gu1_, hidden1.b, hidden1.i, B, F_, s1_);
        product(L.down[1], hidden1, B, y1_, s1_);
        check(cudaMemcpyPeerAsync(y_peer_, c.id, y1_, c1.id, (size_t) B * E_ * 4, s1_));
        check(cudaEventRecord(back_, s1_));
    }
    product(L.gate_up[0], in, B, gu_, s0_);
    draft_swiglu(gu_, hidden.b, hidden.i, B, F_, s0_);
    product(L.down[0], hidden, B, y_, s0_);
    check(cudaStreamWaitEvent(s0_, back_));
    const bool last = l + 1 == d_.layers;
    draft_conv_out({L.ffn_base + (size_t) kDraftTaps * E_, dyn_ + C_ / 2, C_, d_.conv_group}, y_, y_peer_, resid_,
                   last ? w_.norm : w_.layers[(size_t) l + 1].attn_norm, d_.eps, x_, last ? hb_ : xb_, B, E_, s0_);
}

// Each draft's likeliest tokens, on the second card, by a screen of the head (draft_screen): each card takes its half of the
// vocabulary, the first leaves its best at the second, which picks among them and its own.
void Drafter::screen() {
    const Mistral5Model::Card &c = m_.cards[0], &c1 = m_.cards[1];
    const int D = n_;
    const uint16_t* const rows0 = hb_ + E_;   // the drafts'
    check(cudaMemcpyPeerAsync(hb1_, c1.id, rows0, c.id, (size_t) D * E_ * 2, s0_));
    check(cudaEventRecord(sent_, s0_));
    {
        const OnCard on(c1.id, c.id);
        check(cudaStreamWaitEvent(s1_, sent_));
        bf16_mmv(w_.selector.w, hb1_, selh_, E_, d_.rank, D, s1_);
        i8_from_bf16(hb1_, in1_.i, D, E_, s1_);
        draft_screen({w_.signs[1], c1.head.w, (int) c1.head.rows, V_ / 2}, in1_.i, D, passed1_, screen_scr1_, s1_);
    }
    i8_from_bf16(rows0, in_.i, D, E_, s0_);
    draft_screen({w_.signs[0], c.head.w, (int) c.head.rows, 0}, in_.i, D, passed_, screen_scr_, s0_);
    draft_pick(passed_, nullptr, D, kDraftPicks, others1_, kDraftPicks, s0_);
    check(cudaEventRecord(sent_, s0_));
    const OnCard on(c1.id, c.id);
    check(cudaStreamWaitEvent(s1_, sent_));
    draft_pick(passed1_, others1_, D, top_, reinterpret_cast<DraftPick*>(rows1_ + 2), stride_ / 2, s1_);
}

// The same from the head's whole product, for one that no screen takes: each card runs its half of the vocabulary: the second
// reads the first's input of the head and ranks the chunks of its half (row_logprobs' chunks are the whole row's), then sends
// their scratch and its tokens of the chunk the halves meet in, which the first card ranks with its own before it merges.
void Drafter::rank() {
    const Mistral5Model::Card &c = m_.cards[0], &c1 = m_.cards[1];
    const int D = n_;
    const int64_t half = V_ / 2, rest = V_ - half;
    const int nc = bk::row_logprobs_chunks(V_);
    const int c_low = (int) (half / bk::kLogprobChunk), c_high = (int) ((half + bk::kLogprobChunk - 1) / bk::kLogprobChunk);
    const size_t part = (size_t) bk::kLogprobPart * 4;
    uint16_t* const rows0 = hb_ + E_;   // the drafts'
    check(cudaMemcpyPeerAsync(hb1_, c1.id, rows0, c.id, (size_t) D * E_ * 2, s0_));
    check(cudaEventRecord(sent_, s0_));
    {
        const OnCard on(c1.id, c.id);
        check(cudaStreamWaitEvent(s1_, sent_));
        bf16_mmv(w_.selector.w, hb1_, selh_, E_, d_.rank, D, s1_);
        mx(c1.head, hb1_, in1_, D, logits1_, s1_, rest);
        bk::row_logprobs_chunks_at(logits1_, (size_t) rest, (int) half, D, V_, c_high, nc, top_, lp1_, s1_);
        if (c_high < nc)
            check(cudaMemcpy2DAsync(lp_ + (size_t) c_high * bk::kLogprobPart, (size_t) nc * part,
                                    lp1_ + (size_t) c_high * bk::kLogprobPart, (size_t) nc * part, (size_t) (nc - c_high) * part,
                                    (size_t) D, cudaMemcpyDefault, s1_));
        if (c_low < c_high)
            check(cudaMemcpy2DAsync(logits_ + half, (size_t) V_ * 4, logits1_, (size_t) rest * 4,
                                    (size_t) (std::min<int64_t>((int64_t) c_high * bk::kLogprobChunk, V_) - half) * 4, (size_t) D,
                                    cudaMemcpyDefault, s1_));
        check(cudaEventRecord(back_, s1_));
    }
    mx(c.head, rows0, in_, D, logits_, s0_, V_);
    bk::row_logprobs_chunks_at(logits_, (size_t) V_, 0, D, V_, 0, c_low, top_, lp_, s0_);
    check(cudaStreamWaitEvent(s0_, back_));
    bk::row_logprobs_chunks_at(logits_, (size_t) V_, 0, D, V_, c_low, c_high, top_, lp_, s0_);
    const float* rows = lp_ + bk::row_logprobs_scratch_floats(D, V_);
    bk::row_logprobs_merge(logits_, D, V_, picks_, top_, lp_ + bk::row_logprobs_scratch_floats(D, V_), lp_, s0_);
    check(cudaMemcpyPeerAsync(rows1_, c1.id, rows, c.id, (size_t) D * bk::kLogprobStride * 4, s0_));
    check(cudaEventRecord(sent_, s0_));
    const OnCard on(c1.id, c.id);
    check(cudaStreamWaitEvent(s1_, sent_));
}

// The drafts' likeliest tokens, then one path through them, which the second card walks: it holds the selector.
void Drafter::head() {
    const Mistral5Model::Card &c = m_.cards[0], &c1 = m_.cards[1];
    const int D = n_;
    screens_ ? screen() : rank();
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
    bk::candidate_path(rows1_, stride_, top_, selh_, w_.pred, w_.succ, d_.rank, anchor1_, D, ids_, conf_, draw, s1_);
    if (drawn_) {
        const size_t q = (size_t) D * (size_t) top_ * 4;
        check(cudaMemcpyPeerAsync(ids0_, c.id, ids_, c1.id, (size_t) D * 4, s1_));
        check(cudaMemcpyPeerAsync(q_ids_, c.id, q_ids1_, c1.id, q, s1_));
        check(cudaMemcpyPeerAsync(q_p_, c.id, q_p1_, c1.id, q, s1_));
    }
    check(cudaMemcpyAsync(ids_h_, ids_, (size_t) D * 4, cudaMemcpyDeviceToHost, s1_));
    check(cudaMemcpyAsync(conf_h_, conf_, (size_t) D * 4, cudaMemcpyDeviceToHost, s1_));
}

Result Drafter::begin(int32_t anchor, int64_t pos, int n) try {
    pending_ = 0;
    const int B = rows_;
    // the block reads the context before it: the rings must hold the position before the anchor's
    if (n < 1 || pos < 1 || pos > hi_ || pos - 1 < lo_ || pos + B > INT32_MAX || anchor < 0 || anchor >= V_) return {};
    peak_ = std::max(peak_, pos + B);   // the block's own keys and values take the cells from its anchor on
    for (int l = 0; l < d_.layers; ++l) {
        if (floor_of(l) >= pos) return {};
        meta_h_[4 * B + l] = (int32_t) floor_of(l);
    }
    for (int t = 0; t < B; ++t) {
        meta_h_[t] = t ? d_.mask_id : anchor;
        meta_h_[B + 3 * t] = meta_h_[B + 3 * t + 1] = meta_h_[B + 3 * t + 2] = (int32_t) (pos + t);
    }
    check(cudaMemcpyAsync(meta_, meta_h_, (size_t) (4 * B + d_.layers) * 4, cudaMemcpyHostToDevice, s0_));
    {
        const OnCard on(m_.cards[1].id, m_.cards[0].id);
        check(cudaMemcpyAsync(anchor1_, meta_h_, 4, cudaMemcpyHostToDevice, s1_));
    }
    embed_rows(m_.cards[0].embd, meta_, B, E_, resid_, s0_);
    draft_conv_out({}, nullptr, nullptr, resid_, w_.layers[0].attn_norm, d_.eps, x_, xb_, B, E_, s0_);
    for (int l = 0; l < d_.layers; ++l) {
        attention(l);
        mlp(l);
    }
    head();
    check(cudaGetLastError());
    pending_ = std::min(n, n_);
    return {};
} catch (const std::exception& e) {
    return {Status::Error, std::string("mistral5: the drafter: ") + e.what()};
}

Result Drafter::end(int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (pending_ == 0) return {};
    cudaError_t e = cudaStreamSynchronize(s0_);
    if (e == cudaSuccess) {   // the path ends on the second card
        cudaSetDevice(m_.cards[1].id);
        e = cudaStreamSynchronize(s1_);
        cudaSetDevice(m_.cards[0].id);
    }
    if (e != cudaSuccess) return {Status::Error, std::string("mistral5: the drafter: ") + cudaGetErrorString(e)};
    n = std::min(pending_, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ids_h_[i];
        conf[i] = conf_h_[i];
    }
    pending_ = 0;
    return {};
}

}  // namespace granite::models::mistral5
