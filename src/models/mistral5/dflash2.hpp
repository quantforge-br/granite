// src/models/mistral5/dflash2.hpp - NemoChonk Nano's DFlash 2 drafter (the --drafter file's tensors): layers over a block
// of the anchor and mask rows, which read context keys and values made from the model's residual after some of its
// blocks, then the model's head and a candidate selector that walks one path through each row's likeliest tokens. The
// reference is TensorFold's runtime of the release.
//
//   taps      slot k reads the residual after the block of mixer targets[k] as the next mixer reads it: its read of the
//             streams, normed (the last slot: the head's input). Both are the rows the model's products take, BF16.
//   context   position p's features f = fc [h_0 | h_1 | ...]; c = rms(f) * hidden_norm; in layer l: key =
//             rope(rms_head(k_l c) * k_norm_l, p) (not rotated in a layer without rope), value = v_l c, into the layer's
//             ring at cell p % cap.
//   block     the anchor (the model's pick, not yet run) at position p, rows p .. p + block - 1: the anchor's embedding
//             row, then the mask token's. Each layer, around its attention and again around its MLP: y = rms(x) * norm;
//             d = conv y ([2 sides][taps][groups] a row); u = dconv(y, d[0], base[0]); the half's products of u;
//             x += dconv(out, d[1], base[1]), with dconv(z, e, b)[t] = sum over taps o of (b_o + e_o[t]) z[t - o] by
//             channel group (z before the block's first row is 0). The attention: q, k and v, q and k normed per head and
//             rotated; the block's keys and values go to the ring; row t attends positions [p + t - window + 1, p + block):
//             the context and the whole block. The MLP: down(silu(gate) * up).
//   drafts    the rows after the anchor: h = rms(x) * norm; each row's likeliest tokens by the model's head, estimated
//             from the signs of its weights and scored by the exact products of the best estimates (draft_screen; a head
//             that is not MXFP6 runs whole); s = selector h; candidate_path walks one token a row from the anchor, each
//             candidate scored by its logit plus pred[prev] . s[row] * succ[cand]. The path takes each row's best
//             candidate, or for a sampled request a draw from the softmax of the row's scores at the request's
//             temperature: the window then keeps each draft by that proposal (speculative sampling, sampler.hpp).
//
// The head is the model's, half of the vocabulary on each card, and a layer's MLP is half of its hidden rows on each:
// the second card reads the first's input, runs its part and sends back what the first needs. The selector's tables and
// the walk are the second card's. The rest is the first card's alone. Numerics: the projections are MXFP6 or MXFP8 like
// the model's own; norms, convolutions and attention are fp32 over FP16 rings. A draft only changes the speed: the model
// verifies every row.
#pragma once

#include "models/mistral5/model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace granite::models::mistral5 {

constexpr int kDraftHeadDim = 128;   ///< the drafter's head width
constexpr int kDraftTaps = 4;        ///< its convolutions' taps

/// Opens the drafter's file at `path` and plans its weights onto the cards (m.draft_). False with `err` when the file is
/// not this model's drafter or has a shape the engine does not run.
bool load_drafter(Mistral5Model& m, const std::string& path, core::LoadPlan& reads, std::string& err);

/// What a session holds of the drafter: the rings of the context's keys and values, the block's rows. Every call runs
/// with the first card's device current.
class Drafter {
public:
    /// `s0`, `s1`: the first and the second card's streams.
    Drafter(Mistral5Model& m, cudaStream_t s0, cudaStream_t s1);
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;

    /// The drafts a block leaves at most.
    int drafts() const { return n_; }
    /// The positions before a block that its layers read at most.
    int64_t reach() const { return reach_; }
    /// The slot that reads the input of mixer `mixer` (from 0), or -1; the last slot reads the head's input.
    int slot_before(int mixer) const;
    int slots() const { return S_; }
    /// `rows` rows (n_embd apart, BF16 and int8) a slot reads, the first the forward's tapped row `at`. A forward's slots
    /// each take the same rows; commit() follows the last.
    void tap(int slot, const uint16_t* x, const I8Rows& xi, int rows, int at);
    /// Rows of scratch commit() may write: n_embd floats twice and as activations, and 2 kv_cols() floats a row.
    struct Scratch {
        float *wide = nullptr, *normed = nullptr;
        Act in;
        float* kv = nullptr;
    };
    int kv_cols() const { return KV_; }
    /// The tapped rows' keys and values into the rings, the first row at position pos0.
    void commit(int64_t pos0, int rows, const Scratch& x);
    /// The host's record of the same rows.
    void note(int64_t pos0, int rows);
    /// The record ends at `pos`: the session went back there.
    void rewind(int64_t pos);
    /// The record starts again at `pos`: the session took another conversation's state, which keeps no rings.
    void forget(int64_t pos);

    /// Queues the block after `anchor` at position `pos` when the rings hold the context before it (n drafts wanted).
    model::Result begin(int32_t anchor, int64_t pos, int n);
    /// The block's drafts and each one's chance, at most `max_n`, once the streams have run.
    model::Result end(int32_t* ids, float* conf, int max_n, int& n);
    /// How the blocks queued from now on pick each row's draft: its best candidate (temperature 0), or a draw from the
    /// softmax of the row's scores at `temperature`, on the draft stream of `seed` at indices no other block draws at.
    void set_draw(float temperature, uint64_t seed) {
        draw_temp_ = temperature;
        draw_seed_ = seed;
    }
    /// Whether the last block's drafts were drawn; then, on the first card: its drafts in order, and each one's row of
    /// candidates ([drafts()][candidates()]) with the distribution the draft was drawn from.
    bool drawn() const { return drawn_; }
    const int32_t* draft_ids() const { return ids0_; }
    const int32_t* proposal_ids() const { return q_ids_; }
    const float* proposal() const { return q_p_; }
    int candidates() const { return top_; }

private:
    /// w's product of BF16 rows, through the card's `room` where w takes int8.
    static void mx(const Mx& w, uint16_t* x, const Act& room, int rows, float* y, cudaStream_t s, int64_t ld = 0);
    void attention(int l);
    void mlp(int l);
    void head();
    void screen();
    void rank();
    int64_t floor_of(int l) const;
    /// The block's rows of `width` values in the memory of `a`.
    Act room(const Act& a, int width) const { return Act((uint16_t*) a.i.q, rows_, width); }
    uint16_t* ring(int l, int kv) const { return rings_[2 * (size_t) l + (size_t) kv]; }

    Mistral5Model& m_;
    const DraftGeometry& d_;
    const DraftWeights& w_;
    const int E_, Q_, KV_, F_, C_, V_, S_;   ///< F_: a card's hidden rows of the MLP; C_: a kernel projection's rows
    int n_ = 0, top_ = 0, stride_ = 0;   ///< the drafts; a draft's candidates, and the floats of its row of them
    bool screens_ = false;            ///< whether the head is screened for them
    int rows_ = 0;                    ///< the block's rows a layer runs: those after the drafts feed none of a causal drafter's
    int64_t reach_ = 0;
    cudaStream_t s0_ = nullptr, s1_ = nullptr;
    std::vector<int64_t> cap_;        ///< a layer's ring cells
    std::vector<uint16_t*> rings_;    ///< fp16 [layers][key, value][cap][kv heads][128]
    // the context of a forward's rows
    Act taps_;                        ///< [rows][slots * n_embd], as fc's products read them
    int32_t* pos_ = nullptr;
    // the block
    int32_t* meta_ = nullptr;         ///< the block's tokens [block], its rows' positions [block][3], the first one each layer's ring holds
    float *resid_ = nullptr, *x_ = nullptr, *dyn_ = nullptr, *qkv_ = nullptr, *q_ = nullptr;
    float *y_ = nullptr, *y_peer_ = nullptr, *gu_ = nullptr;
    void* att_scr_ = nullptr;
    uint16_t *xb_ = nullptr, *hb_ = nullptr;
    Act in_;                          ///< a product's activations: the block's rows in xb_'s memory
    // the second card's part of an MLP and of the head
    uint16_t* hb1_ = nullptr;
    Act in1_;
    float *gu1_ = nullptr, *y1_ = nullptr, *logits1_ = nullptr, *lp1_ = nullptr;
    cudaEvent_t sent_ = nullptr, back_ = nullptr;
    // the drafts: the rows' likeliest on the first card, the path through them on the second
    DraftPick *passed_ = nullptr, *passed1_ = nullptr, *others1_ = nullptr;   ///< draft_screen's, a card each; the first's best
    void *screen_scr_ = nullptr, *screen_scr1_ = nullptr;
    float *logits_ = nullptr, *lp_ = nullptr;   ///< the whole product's
    int32_t* picks_ = nullptr;
    float *rows1_ = nullptr, *selh_ = nullptr, *conf_ = nullptr;
    int32_t *anchor1_ = nullptr, *ids_ = nullptr;
    int32_t *meta_h_ = nullptr, *ids_h_ = nullptr;   ///< pinned
    std::vector<int32_t> pos_h_;   ///< a forward's positions, pageable: a copy has read them when it returns
    float* conf_h_ = nullptr;
    int64_t lo_ = 0, hi_ = 0;         ///< positions [lo_, hi_) have their context in the rings ...
    int64_t peak_ = 0;                ///< ... but for a ring's cells that positions up to this one took again
    int pending_ = 0;                 ///< drafts of the block in flight
    // a drawn block: its proposal on the second card, then with its drafts on the first, whose sampler reads them
    int32_t *q_ids1_ = nullptr, *q_ids_ = nullptr, *ids0_ = nullptr;
    float *q_p1_ = nullptr, *q_p_ = nullptr;
    float draw_temp_ = 0.0f;
    uint64_t draw_seed_ = 0;
    uint64_t draw_at_ = 0;            ///< the draft stream's next index
    bool drawn_ = false;
};

}  // namespace granite::models::mistral5
