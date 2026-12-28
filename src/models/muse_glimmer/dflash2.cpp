// src/models/muse_glimmer/dflash2.cpp - Muse Glimmer's DFlash 2 drafter (see dflash2.hpp). The 4-bit products run on
// fq4_rows over 16-bit rows; bf16_rows takes the small BF16 projections; attn_qk_prepare rotates the heads and
// writes the rings, block_attn reads them; dyn_conv2, row_logprobs, candidate_path and candidate_tree are the
// shared kernels.
#include "models/muse_glimmer/dflash2.hpp"

#include "granite/kernels/dense_ops.hpp"
#include "granite/kernels/elementwise.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/log.hpp"

#include <algorithm>
#include <string>

namespace granite::models::muse_glimmer {
namespace {

namespace bk = granite::kernels;
using model::Result;
using model::Status;

constexpr int kRingExtra = 64;   // a ring's cells past its window: a block's rows and a window's

int64_t ring_cells(const DraftGeometry& d) { return (int64_t) d.window + kRingExtra; }

bk::RopeSpec rope_of(const DraftGeometry& d) {
    bk::RopeSpec r;
    r.rot = kHeadDim;
    r.theta = d.theta;
    r.scaling.freq_base = d.theta;
    return r;
}

size_t act_bytes(int64_t T, int64_t K, bool wide) {
    return act_frag_bytes(T, K) * (wide ? 2 : 1) + act_sum_bytes(T, K) + (size_t) act_tokens(T) * 4;
}

}  // namespace

uint64_t Drafter::session_bytes(const Geometry& g) {
    const DraftGeometry& d = g.draft;
    const uint64_t E = (uint64_t) g.n_embd, Q = (uint64_t) d.n_head * kHeadDim, KV = (uint64_t) d.n_kv * kHeadDim;
    const uint64_t F = (uint64_t) (d.n_ff - draft_peer_ff(d)), B = (uint64_t) d.block, V = (uint64_t) g.n_vocab;
    const uint64_t context = (uint64_t) kChunk * (2 * E + 2 * KV + 3) * 4 + act_bytes(kChunk, (int64_t) E, true);
    const uint64_t rings = (uint64_t) d.layers * 2 * (uint64_t) ring_cells(d) * KV * 2;
    const uint64_t block = B * (6 * E + 4 * (E / (uint64_t) d.conv_group) + 3 * Q + 2 * KV + 2 * F) * 4 + E * 32 +
                           block_attn_scratch_floats(d.block, d.n_head) * 4 + d.targets.size() * kRows * E * 4 +
                           act_bytes(d.block, (int64_t) E, true) + act_bytes(d.block, (int64_t) Q, true) +
                           act_bytes(d.block, (int64_t) F, true) + Input::bytes(g.gguf, d.block, (int64_t) E);
    const uint64_t drafts = B * V * 4 + (bk::row_logprobs_scratch_floats(d.block, g.n_vocab) + B * bk::kLogprobStride) * 4 +
                            B * (uint64_t) d.rank * 4 + B * (uint64_t) d.top_k * 8;
    return context + rings + block + drafts + (1u << 20);
}

uint64_t Drafter::peer_bytes(const Geometry& g) {
    const DraftGeometry& d = g.draft;
    const uint64_t B = (uint64_t) d.block, D = B - 1, V = (uint64_t) g.n_vocab, E = (uint64_t) g.n_embd;
    const uint64_t F = (uint64_t) draft_peer_ff(d);
    const uint64_t mlp = act_bytes(d.block, (int64_t) E, true) + act_bytes(d.block, (int64_t) F, true) + B * (2 * F + E) * 4;
    const uint64_t early = act_bytes(kPiece, (int64_t) E, true) + (uint64_t) kPiece * E * 4;
    return Input::bytes(g.gguf, d.block, (int64_t) g.n_embd) + D * (V - V / 2) * 4 +
           bk::row_logprobs_scratch_floats(d.block, g.n_vocab) * 4 + mlp + early + (1u << 20);
}

Drafter::Drafter(MuseModel& m, cudaStream_t peer)
    : m_(m), g_(m.pack_.geo), d_(g_.draft), w_(*m.draft_), E_(g_.n_embd), Q_(d_.n_head * kHeadDim), KV_(d_.n_kv * kHeadDim),
      F0_(w_.ff[0]), F1_(w_.ff[1]), G_(g_.n_embd / d_.conv_group), V_(g_.n_vocab), cap_(ring_cells(d_)), peer_(peer) {
    MuseModel::Card& c = m_.cards[0];
    const size_t B = (size_t) d_.block, D = B - 1;
    auto floats = [&](size_t n) { return static_cast<float*>(c.alloc(n * 4)); };
    auto ints = [&](size_t n) { return static_cast<int32_t*>(c.alloc(n * 4)); };
    auto act = [&](int64_t T, int64_t K, bool wide) {
        Act a;
        a.frag = static_cast<uint32_t*>(c.alloc(act_frag_bytes(T, K)));
        a.sum = static_cast<float*>(c.alloc(act_sum_bytes(T, K)));
        a.scale = floats((size_t) act_tokens(T));
        if (wide) a.low = static_cast<uint32_t*>(c.alloc(act_frag_bytes(T, K)));
        return a;
    };
    const size_t ring_bytes = (size_t) d_.layers * 2 * (size_t) cap_ * (size_t) KV_ * 2;
    rings_ = static_cast<uint16_t*>(c.alloc(ring_bytes));
    check(cudaMemsetAsync(rings_, 0, ring_bytes, c.stream));
    ctx_ = floats((size_t) kChunk * E_);
    tmp_ = floats((size_t) kChunk * E_);
    kvc_ = floats((size_t) kChunk * 2 * KV_);
    pos_ = ints((size_t) kChunk * 3);
    act_c_ = act(kChunk, E_, true);
    meta_ = ints(2 + 3 * B);
    x_ = floats(B * E_);
    xn_ = floats(B * E_);
    u_ = floats(B * E_);
    out_ = floats(B * E_);
    dyn_ = floats(B * 4 * G_);
    bf_ = static_cast<uint32_t*>(c.alloc((size_t) E_ * 32));
    mask_x_ = floats(D * E_);
    qkv_ = floats(B * (Q_ + 2 * KV_));
    qr_ = floats(B * Q_);
    attn_ = floats(B * Q_);
    att_scr_ = floats(block_attn_scratch_floats(d_.block, d_.n_head));
    taps_ = floats(d_.targets.size() * kRows * E_);
    gu_ = floats(B * 2 * F0_);
    out_peer_ = c.alloc(window_bytes(d_.block, E_));
    // a layer's input of its products in one piece: the MLP's crosses to the second card whole
    const size_t mlp_frag = act_frag_bytes(d_.block, E_), mlp_sum = act_sum_bytes(d_.block, E_);
    mlp_bytes_ = 2 * mlp_frag + mlp_sum + (size_t) act_tokens(d_.block) * 4;
    auto mlp_act = [&](MuseModel::Card& card) {
        uint8_t* p = static_cast<uint8_t*>(card.alloc(mlp_bytes_));
        Act a;
        a.frag = reinterpret_cast<uint32_t*>(p);
        a.low = reinterpret_cast<uint32_t*>(p + mlp_frag);
        a.sum = reinterpret_cast<float*>(p + 2 * mlp_frag);
        a.scale = reinterpret_cast<float*>(p + 2 * mlp_frag + mlp_sum);
        return a;
    };
    act_e_ = mlp_act(c);
    act_o_ = act(d_.block, Q_, true);
    act_h_ = act(d_.block, F0_, true);
    // the head's input in one piece: it crosses to the second card whole
    head_bytes_ = Input::bytes(g_.gguf, d_.block, E_);
    auto head_act = [&](MuseModel::Card& card) { return Input::at(g_.gguf, card.alloc(head_bytes_), d_.block, E_); };
    act_head_ = head_act(c);
    logits_ = floats(D * V_);
    lp_ = floats(bk::row_logprobs_scratch_floats((int) D, V_) + D * bk::kLogprobStride);
    selh_ = floats(D * (size_t) d_.rank);
    conf_ = floats(B);
    picks_ = ints(B);
    ids_ = ints(B);
    q_ids_ = ints(D * (size_t) d_.top_k);
    q_p_ = floats(D * (size_t) d_.top_k);
    check(cudaMemsetAsync(picks_, 0, B * 4, c.stream));
    tree_ = static_cast<bk::DraftTree*>(c.alloc(sizeof(bk::DraftTree)));
    tree_nodes_ = std::min({d_.block, kRows, m_.spec_, bk::kDraftTreeNodes});
    check(cudaMallocHost(reinterpret_cast<void**>(&tree_h_), sizeof(bk::DraftTree)));
    // pinned: the block's words, the drafts and their chances
    const size_t words = 2 + 3 * B;
    check(cudaMallocHost(reinterpret_cast<void**>(&meta_h_), (words + 2 * B) * 4));
    ids_h_ = meta_h_ + words;
    conf_h_ = reinterpret_cast<float*>(ids_h_ + B);
    pos_h_.resize(3 * (size_t) kChunk);
    graph_.assign(3 * ((size_t) d_.layers + 1), nullptr);
    for (cudaEvent_t* e : {&sent_, &read_, &turn_, &grown_}) check(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    for (cudaStream_t* s : {&side_, &over_}) check(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
    // the second card's half of the head over the drafts' rows
    MuseModel::Card& c1 = m_.cards[1];
    check(cudaSetDevice(c1.id));
    act_peer_ = head_act(c1);
    logits_peer_ = static_cast<float*>(c1.alloc(D * (size_t) (V_ - V_ / 2) * 4));
    lp_peer_ = static_cast<float*>(c1.alloc(bk::row_logprobs_scratch_floats((int) D, V_) * 4));
    if (!w_.early.empty()) {
        act_early_.frag = static_cast<uint32_t*>(c1.alloc(act_frag_bytes(kPiece, E_)));
        act_early_.low = static_cast<uint32_t*>(c1.alloc(act_frag_bytes(kPiece, E_)));
        act_early_.sum = static_cast<float*>(c1.alloc(act_sum_bytes(kPiece, E_)));
        act_early_.scale = static_cast<float*>(c1.alloc((size_t) act_tokens(kPiece) * 4));
        tmp_early_ = static_cast<float*>(c1.alloc((size_t) kPiece * (size_t) E_ * 4));
    }
    // and its part of a layer's MLP over the block
    act_e_peer_ = mlp_act(c1);
    act_h1_.frag = static_cast<uint32_t*>(c1.alloc(act_frag_bytes(d_.block, F1_)));
    act_h1_.low = static_cast<uint32_t*>(c1.alloc(act_frag_bytes(d_.block, F1_)));
    act_h1_.sum = static_cast<float*>(c1.alloc(act_sum_bytes(d_.block, F1_)));
    act_h1_.scale = static_cast<float*>(c1.alloc((size_t) act_tokens(d_.block) * 4));
    gu1_ = static_cast<float*>(c1.alloc(B * 2 * (size_t) F1_ * 4));
    out1_ = static_cast<float*>(c1.alloc(B * (size_t) E_ * 4));
    check(cudaEventCreateWithFlags(&ranked_, cudaEventDisableTiming));
    check(cudaSetDevice(c.id));
}

Drafter::~Drafter() {
    if (ranked_) {
        cudaSetDevice(m_.cards[1].id);
        cudaEventDestroy(ranked_);
        cudaSetDevice(m_.cards[0].id);
    }
    for (cudaStream_t s : {side_, over_})
        if (s) {
            cudaStreamSynchronize(s);
            cudaStreamDestroy(s);
        }
    for (cudaEvent_t e : {sent_, read_, turn_, grown_})
        if (e) cudaEventDestroy(e);
    for (cudaGraphExec_t g : graph_)
        if (g) cudaGraphExecDestroy(g);
    if (meta_h_) cudaFreeHost(meta_h_);
    if (tree_h_) cudaFreeHost(tree_h_);
}

int Drafter::slot_of(int l) const {
    for (size_t k = 0; k < d_.targets.size(); ++k)
        if (d_.targets[k] == l) return (int) k;
    return -1;
}

uint16_t* Drafter::ring(int l, int kv) const {
    return rings_ + (2 * (size_t) l + (size_t) kv) * (size_t) cap_ * (size_t) KV_;
}

// A window's rows are read beside the layers that follow: `s` only copies them, and side_ does the rest while the model
// goes on. A chunk's are read where they are, on `s`. Each waits for what the other holds of the rows before.
void Drafter::tap(int slot, const float* h, int rows, cudaStream_t s) {
    if (slot == 0) check(cudaStreamWaitEvent(s, read_));
    context_ = s;
    if (rows <= kRows) {
        float* const own = taps_ + (size_t) slot * kRows * E_;
        check(cudaMemcpyAsync(own, h, (size_t) rows * E_ * 4, cudaMemcpyDeviceToDevice, s));
        after(s, side_);
        h = own;
        context_ = side_;
    }
    wide_rows(h, E_, rows, E_, act_c_, context_);
    fq4_rows(w_.fc[(size_t) slot], act_c_, rows, slot == 0 ? ctx_ : tmp_, 0, context_);
    if (slot > 0) bk::add_inplace(ctx_, tmp_, (int64_t) rows * E_, context_);
    check(cudaEventRecord(read_, context_));
}

// The features are the slots' products added in the slots' order, so the first of them can be another card's sum.
void Drafter::tap_early(int slot, const float* h, int rows, float* sum, cudaStream_t s) {
    wide_rows(h, E_, rows, E_, act_early_, s);
    fq4_rows(w_.early[(size_t) slot], act_early_, rows, slot == 0 ? sum : tmp_early_, 0, s);
    if (slot > 0) bk::add_inplace(sum, tmp_early_, (int64_t) rows * E_, s);
}

void Drafter::take_early(const float* sum, int rows, cudaStream_t s) {
    check(cudaStreamWaitEvent(s, read_));
    context_ = s;
    check(cudaMemcpyAsync(ctx_, sum, (size_t) rows * E_ * 4, cudaMemcpyDeviceToDevice, s));
    check(cudaEventRecord(read_, s));
}

void Drafter::after(cudaStream_t s, cudaStream_t next) {
    check(cudaEventRecord(turn_, s));
    check(cudaStreamWaitEvent(next, turn_));
}

void Drafter::keep(const int32_t* row, int n) {
    for (int k = 0; k < n; ++k)
        if (row[k] != k)
            check(cudaMemcpyAsync(ctx_ + (size_t) k * E_, ctx_ + (size_t) row[k] * E_, (size_t) E_ * 4, cudaMemcpyDeviceToDevice, context_));
}

void Drafter::commit(int64_t pos0, int rows) {
    const cudaStream_t s = context_;
    end_ = pos0 + rows;
    for (int t = 0; t < rows; ++t) pos_h_[3 * t] = pos_h_[3 * t + 1] = pos_h_[3 * t + 2] = (int32_t) (pos0 + t);
    check(cudaMemcpyAsync(pos_, pos_h_.data(), (size_t) rows * 12, cudaMemcpyHostToDevice, s));
    const bk::RopeSpec rope = rope_of(d_);
    bk::rms_norm_rows(ctx_, w_.hidden_norm, tmp_, rows, E_, d_.eps, s);
    wide_rows(tmp_, E_, rows, E_, act_c_, s);
    // the keys and values of every layer are one product where their buffer holds them: one layer's have too few rows to keep
    // the card busy
    const bool one = (int64_t) rows * d_.layers <= kChunk;
    const int64_t ld = (one ? d_.layers : 1) * 2 * (int64_t) KV_;
    if (one) fq4_rows(w_.kv, act_c_, rows, kvc_, 0, s);
    for (int l = 0; l < d_.layers; ++l) {
        const DraftLayer& L = w_.layers[(size_t) l];
        const float* kv = kvc_ + (one ? (size_t) l * 2 * KV_ : 0);
        if (!one) fq4_rows(L.kv, act_c_, rows, kvc_, 0, s);
        bk::attn_qk_prepare(nullptr, kv, kv + KV_, nullptr, L.k_norm, d_.eps, rope, pos_, rows, 0, d_.n_kv, nullptr,
                            ring(l, 0), ring(l, 1), pos0, s, kHeadDim, false, cap_, nullptr, {}, ld);
    }
    check(cudaEventRecord(read_, s));
}

void Drafter::note(int64_t pos0, int rows) {
    if (rows <= 0) return;
    if (pos0 > hi_ || pos0 + rows < lo_) lo_ = pos0;   // a gap or a jump back: the record starts again at this run
    else lo_ = std::min(lo_, pos0);
    hi_ = pos0 + rows;
}

// The rows up to hi_ and a block after them took the cells of the positions a ring's length before them.
void Drafter::rewind(int64_t pos) {
    if (hi_ <= pos) return;
    lo_ = std::min(std::max(lo_, hi_ + d_.block - cap_), pos);
    hi_ = pos;
}

void Drafter::forget(int64_t pos) {
    lo_ = hi_ = pos;
    pending_ = 0;
}

// The block's stage k (0 .. layers): the half after the attention of layer k - 1 and its MLP half (k > 0), then the half
// before the attention of layer k (k < layers) or the drafts' rows (k = layers): the head's input and the selector's
// projection. A stage after the first is three pieces, each the first card's alone: up to the MLP's input (0), which
// then crosses to the second card (mlp_peer); this card's part of the MLP (1), run while the second card runs its own;
// and the rest (2), from the sum of the two parts' output on. Everything a piece reads of the block's anchor and
// position is on the device (meta_), so a piece is captured once and replayed.
void Drafter::stage(int k, int piece, cudaStream_t s) {
    const MuseModel::Card& c = m_.cards[0];
    const int B = d_.block, D = B - 1, group = d_.conv_group;
    const int64_t G4 = 4 * (int64_t) G_;
    if (piece < 2) {
        const DraftLayer& L = w_.layers[(size_t) k - 1];
        if (piece == 0) {
            // x += dconv(o attn, the attention half's second kernels)
            wide_rows(attn_, Q_, B, Q_, act_o_, s);
            fq4_rows(L.o, act_o_, B, out_, 0, s);
            bk::dyn_conv2_add(out_, dyn_ + 2 * G_, G4, L.attn_base + 2 * E_, x_, B, E_, group, s);
            // the MLP half's input: u = dconv(norm(x), its first kernels)
            bk::rms_norm_rows(x_, L.ffn_norm, xn_, B, E_, d_.eps, s);
            bf16_rows(xn_, E_, B, E_, L.ffn_conv, G4, dyn_, G4, bf_, s);
            bk::dyn_conv2(xn_, dyn_, G4, L.ffn_base, u_, B, E_, group, s);
            wide_rows(u_, E_, B, E_, act_e_, s);
        } else {   // this card's hidden rows of down(silu(gate u) * up u)
            fq4_rows(L.ffn_in[0], act_e_, B, gu_, 0, s);
            swiglu_wide(gu_, 2 * (int64_t) F0_, B, F0_, act_h_, s);
            fq4_rows(L.ffn_out[0], act_h_, B, out_, 0, s);
        }
        return;
    }
    if (k == 0) {   // the anchor's row, then the mask's
        check(cudaMemcpyAsync(x_ + E_, mask_x_, (size_t) D * E_ * 4, cudaMemcpyDeviceToDevice, s));
        c.embd.rows(meta_, 1, E_, d_.eps, x_, s, false);
    } else {   // x += dconv(the two parts' output, the MLP half's second kernels)
        const DraftLayer& L = w_.layers[(size_t) k - 1];
        add_part(out_, E_, B, out_peer_, s);
        bk::dyn_conv2_add(out_, dyn_ + 2 * G_, G4, L.ffn_base + 2 * E_, x_, B, E_, group, s);
    }
    if (k < d_.layers) {   // u = dconv(norm(x), the first kernels); q, k, v of u; the block's keys and values to the ring
        const DraftLayer& L = w_.layers[(size_t) k];
        bk::rms_norm_rows(x_, L.attn_norm, xn_, B, E_, d_.eps, s);
        bf16_rows(xn_, E_, B, E_, L.attn_conv, G4, dyn_, G4, bf_, s);
        bk::dyn_conv2(xn_, dyn_, G4, L.attn_base, u_, B, E_, group, s);
        wide_rows(u_, E_, B, E_, act_e_, s);
        fq4_rows(L.qkv, act_e_, B, qkv_, 0, s);
        bk::attn_qk_prepare(qkv_, qkv_ + Q_, qkv_ + Q_ + KV_, L.q_norm, L.k_norm, d_.eps, rope_of(d_), meta_ + 2, B, d_.n_head,
                            d_.n_kv, qr_, ring(k, 0), ring(k, 1), 0, s, kHeadDim, false, cap_, meta_ + 1, {},
                            (int64_t) Q_ + 2 * KV_);
        return;
    }
    // the rows after the anchor: the input of the model's head, which head() runs; the selector's projection
    float* xd = x_ + E_;
    bk::rms_norm_rows(xd, w_.output_norm, xn_, D, E_, d_.eps, s);
    residual_input(xd, nullptr, nullptr, 0.0f, w_.output_norm, d_.eps, D, E_, act_head_, s, nullptr);
    bf16_rows(xn_, E_, D, E_, w_.selector, d_.rank, selh_, d_.rank, bf_, s);
}

namespace {
// The device `id` current until the end of the scope, then `back`.
struct OnCard {
    int back;
    OnCard(int id, int back_) : back(back_) { check(cudaSetDevice(id)); }
    ~OnCard() { cudaSetDevice(back); }
};
}  // namespace

// The second card's part of layer l's MLP, outside the graphs (a graph is one card's): it reads the first card's input
// of the MLP, rounds its own hidden rows by their own largest, and its output rows cross back from their product, as FP16,
// for the first card's sum. The input crosses on a stream of its own, so the first card's part starts at once: it is the
// larger one (draft_peer_ff).
void Drafter::mlp_peer(int l, cudaStream_t s) {
    const MuseModel::Card &c = m_.cards[0], &c1 = m_.cards[1];
    const DraftLayer& L = w_.layers[(size_t) l];
    const int B = d_.block;
    after(s, over_);
    check(cudaMemcpyPeerAsync(act_e_peer_.frag, c1.id, act_e_.frag, c.id, mlp_bytes_, over_));
    check(cudaEventRecord(sent_, over_));
    const OnCard on(c1.id, c.id);
    check(cudaStreamWaitEvent(peer_, sent_));
    fq4_rows(L.ffn_in[1], act_e_peer_, B, gu1_, 0, peer_);
    swiglu_wide(gu1_, 2 * (int64_t) F1_, B, F1_, act_h1_, peer_);
    fq4_rows(L.ffn_out[1], act_h1_, B, out1_, 0, peer_, 1.0f, 0.0f, out_peer_);
    check(cudaEventRecord(ranked_, peer_));
}

// The drafts' rows through the model's head over every token, then each row's likeliest. Each card runs its half of
// the vocabulary: the second reads the first's input of the head and ranks the chunks of its half (row_logprobs'
// chunks are the whole row's), then sends their scratch and its tokens of the chunk the halves meet in, which the first
// card ranks with its own before it merges. The values are one card's over the whole rows, bit for bit. Outside the
// graphs: a graph is one card's.
void Drafter::head(cudaStream_t s) {
    const MuseModel::Card &c = m_.cards[0], &c1 = m_.cards[1];
    const int D = d_.block - 1, top = d_.top_k;
    const int64_t half = V_ / 2, rest = V_ - half;
    const int nc = bk::row_logprobs_chunks(V_);
    const int c_low = (int) (half / bk::kLogprobChunk), c_high = (int) ((half + bk::kLogprobChunk - 1) / bk::kLogprobChunk);
    const size_t part = (size_t) bk::kLogprobPart * 4;
    after(s, over_);
    check(cudaMemcpyPeerAsync(act_peer_.data(), c1.id, act_head_.data(), c.id, head_bytes_, over_));
    check(cudaEventRecord(sent_, over_));
    {
        const OnCard on(c1.id, c.id);
        check(cudaStreamWaitEvent(peer_, sent_));
        product(c1.head, act_peer_, D, logits_peer_, rest, peer_);
        bk::row_logprobs_chunks_at(logits_peer_, (size_t) rest, (int) half, D, V_, c_high, nc, top, lp_peer_, peer_);
        if (c_high < nc)
            check(cudaMemcpy2DAsync(lp_ + (size_t) c_high * bk::kLogprobPart, (size_t) nc * part,
                                    lp_peer_ + (size_t) c_high * bk::kLogprobPart, (size_t) nc * part, (size_t) (nc - c_high) * part,
                                    (size_t) D, cudaMemcpyDefault, peer_));
        if (c_low < c_high)
            check(cudaMemcpy2DAsync(logits_ + half, (size_t) V_ * 4, logits_peer_, (size_t) rest * 4,
                                    (size_t) (std::min<int64_t>((int64_t) c_high * bk::kLogprobChunk, V_) - half) * 4, (size_t) D,
                                    cudaMemcpyDefault, peer_));
        check(cudaEventRecord(ranked_, peer_));
    }
    product(c.head, act_head_, D, logits_, V_, s);
    bk::row_logprobs_chunks_at(logits_, (size_t) V_, 0, D, V_, 0, c_low, top, lp_, s);
    check(cudaStreamWaitEvent(s, ranked_));
    bk::row_logprobs_chunks_at(logits_, (size_t) V_, 0, D, V_, c_low, c_high, top, lp_, s);
    bk::row_logprobs_merge(logits_, D, V_, picks_, top, lp_ + bk::row_logprobs_scratch_floats(D, V_), lp_, s);
}

// One path through the rows' candidates, outside the graphs: a draw follows the request. Each block draws at its own
// indices of the draft stream: the window policy sizes a window by every draft of its block, the ones it leaves out
// too, so a draw made again for the same position would not be independent of where the next block starts.
void Drafter::path(cudaStream_t s) {
    const int D = d_.block - 1;
    bk::CandidateDraw draw;
    drawn_ = draw_temp_ > 0.0f;
    if (drawn_) {
        draw.temperature = draw_temp_;
        draw.seed = draw_seed_;
        draw.pos0 = (int64_t) draw_at_;
        draw_at_ += (uint64_t) D;
        draw.q_ids = q_ids_;
        draw.q_p = q_p_;
    }
    const float* rows = lp_ + bk::row_logprobs_scratch_floats(D, V_);
    const bool grows = tree_nodes_ > 2;
    if (grows) {
        // the same candidates as a tree of best guesses, for a window that tests more than one continuation. A block that
        // draws its path leaves it too: no draw moves it, so it is what a round may be chosen by. The path and the tree are
        // a block each: they run side by side
        after(s, side_);
        bk::candidate_tree(rows, bk::kLogprobStride, d_.top_k, selh_, w_.pred, w_.succ, d_.rank, meta_, D, tree_nodes_, tree_scale_,
                           tree_, side_);
        check(cudaMemcpyAsync(tree_h_, tree_, sizeof(bk::DraftTree), cudaMemcpyDeviceToHost, side_));
        check(cudaEventRecord(grown_, side_));
        tree_pos_ = meta_h_[1];
        tree_anchor_ = meta_h_[0];
    }
    bk::candidate_path(rows, bk::kLogprobStride, d_.top_k, selh_, w_.pred, w_.succ, d_.rank, meta_, D, ids_, conf_, draw, s);
    check(cudaMemcpyAsync(ids_h_, ids_, (size_t) D * 4, cudaMemcpyDeviceToHost, s));
    check(cudaMemcpyAsync(conf_h_, conf_, (size_t) D * 4, cudaMemcpyDeviceToHost, s));
    if (grows) check(cudaStreamWaitEvent(s, grown_));
}

const bk::DraftTree* Drafter::tree(int32_t anchor, int64_t pos) const {
    return tree_pos_ >= 0 && tree_pos_ == pos && tree_anchor_ == anchor ? tree_h_ : nullptr;
}

// A piece of stage k as a graph: captured the first time, then launched. False when the stream cannot capture (the
// piece then runs directly, and every later one too).
bool Drafter::stage_graph(int k, int piece, cudaStream_t s) {
    cudaGraphExec_t& g = graph_[3 * (size_t) k + (size_t) piece];
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        try {
            stage(k, piece, s);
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
            log::warn("granite muse_glimmer", "drafter: a graph of its block failed (%s); it runs without graphs", cudaGetErrorString(ci));
            return false;
        }
    }
    return cudaGraphLaunch(g, s) == cudaSuccess;
}

void Drafter::run(int k, int piece, cudaStream_t s) {
    if (graphs_ && stage_graph(k, piece, s)) return;
    graphs_ = false;
    stage(k, piece, s);
}

Result Drafter::begin(int32_t anchor, int64_t pos, int n, cudaStream_t s) try {
    pending_ = 0;
    tree_pos_ = -1;
    const int B = d_.block, D = B - 1;
    // the block reads the context before it: the rings must hold the position before the anchor's
    if (n < 1 || pos < 1 || pos > hi_ || pos - 1 < lo_ || pos + B > INT32_MAX || anchor < 0 || anchor >= V_) return {};
    const MuseModel::Card& c = m_.cards[0];
    if (!mask_set_) {   // the mask's rows once
        for (int t = 0; t < D; ++t) ids_h_[t] = d_.mask_id;
        check(cudaMemcpyAsync(ids_, ids_h_, (size_t) D * 4, cudaMemcpyHostToDevice, s));
        c.embd.rows(ids_, D, E_, d_.eps, mask_x_, s, false);
        check(cudaStreamSynchronize(s));
        mask_set_ = true;
    }
    meta_h_[0] = anchor;
    meta_h_[1] = (int32_t) pos;
    for (int t = 0; t < B; ++t) meta_h_[2 + 3 * t] = meta_h_[3 + 3 * t] = meta_h_[4 + 3 * t] = (int32_t) (pos + t);
    check(cudaMemcpyAsync(meta_, meta_h_, (size_t) (2 + 3 * B) * 4, cudaMemcpyHostToDevice, s));
    // The block's first attention waits for the context before it, and its first keys and values too where they take the
    // cells of rows that the last window tested and left. The stages are captured as graphs; the attention between them
    // runs directly: its window follows the position, and starts at the first position the rings hold.
    const int first = end_ > pos ? 0 : 1;
    for (int k = 0; k <= d_.layers; ++k) {
        if (k == first) check(cudaStreamWaitEvent(s, read_));
        if (k > 0) {
            block_attn(qr_, {ring(k - 1, 0), ring(k - 1, 1), cap_}, d_.n_head, d_.n_kv, lo_, pos, B, d_.window, att_scr_, attn_, s);
            run(k, 0, s);
            mlp_peer(k - 1, s);
            run(k, 1, s);
            check(cudaStreamWaitEvent(s, ranked_));
        }
        run(k, 2, s);
    }
    head(s);
    path(s);
    check(cudaGetLastError());
    pending_ = std::min(n, D);
    return {};
} catch (const std::exception& e) {
    return {Status::Error, std::string("muse_glimmer: the drafter: ") + e.what()};
}

Result Drafter::end(int32_t* ids, float* conf, int max_n, int& n, cudaStream_t s) {
    n = 0;
    if (pending_ == 0) return {};
    if (cudaStreamSynchronize(s) != cudaSuccess)
        return {Status::Error, std::string("muse_glimmer: the drafter: ") + cudaGetErrorString(cudaGetLastError())};
    n = std::min(pending_, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ids_h_[i];
        conf[i] = conf_h_[i];
    }
    pending_ = 0;
    return {};
}

}  // namespace granite::models::muse_glimmer
