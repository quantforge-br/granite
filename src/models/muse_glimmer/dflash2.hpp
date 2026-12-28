// src/models/muse_glimmer/dflash2.hpp - Muse Glimmer's DFlash 2 drafter (the pack's dflash2.* tensors) on the first card:
// layers over a block of the anchor and mask rows, which read context keys and values made from the model's residual
// after some of its layers, then the model's head and a candidate selector that walks one path through each row's
// likeliest tokens. The reference is vLLM's qwen3_dflash2 model.
//
// The head is the model's, half of the vocabulary on each card: the second card reads the first's input of the head,
// runs its half over the drafts' rows while the first runs its own, and sends back what the first needs to rank the
// rows (head()). A layer's MLP is two parts of its hidden rows the same way: the second card reads the MLP's input,
// runs its part and sends its rows of the output, which the first adds to its own (mlp_peer()). The rest of the block
// is the first card's alone.
//
//   context   position p's features f = sum over slots k of fc_k h_k, h_k the residual's row after the slot's layer.
//             c = rms(f) * hidden_norm; in layer l: key = rope(rms_head(k_l c) * k_norm_l, p), value = v_l c, into the
//             layer's ring at cell p % cap.
//   block     the anchor (the model's pick, not yet run) at position p, rows p .. p + block - 1: the anchor's embedding
//             row as the model holds it (not normed), then the mask token's. Each layer, around its attention and again
//             around its MLP: y = rms(x) * norm; d = conv y (four groups-wide columns a row);
//             u = dconv(y, d[0 : 2g], base[0]); the half's products of u; x += dconv(out, d[2g : 4g], base[1]), with
//             dconv(z, e, b)[t] = (b0 + e0[t]) z[t] + (b1 + e1[t]) z[t - 1] by channel group (z[-1] = 0). The attention:
//             q, k and v, q and k normed per head and rotated; the block's keys and values go to the ring; row t attends
//             positions [p + t - window + 1, p + block): the context and the whole block. The MLP: down(silu(gate) * up).
//   drafts    the rows after the anchor: h = rms(x) * norm; the model's head over every token, each row's likeliest;
//             s = selector h; draft_walk picks one token a row from the anchor on, each candidate scored by its logit
//             (as good as its log probability: only differences count) plus pred[prev] . s[row] * succ[cand], which
//             draft_rows makes for every candidate after every candidate of the row before. A row's draft is its best
//             candidate, or for a sampled request a draw from the softmax of the row's scores at the request's
//             temperature: the window then keeps each draft by that proposal (speculative sampling, sampler.hpp).
//   tree      beside a path of best candidates, draft_walk grows the block's likeliest nodes over the same rows and
//             scores: a window of them tests several continuations of a token at once (session.cpp).
//
// Numerics: the drafter's 4-bit projections were trained over floating point rows, so their inputs are rounded to 16
// bits (wide_rows) and the products are exact from there; the kernel projections and the selector's are BF16 over fp32
// rows; the head reads int8 rows as it does for the model; norms, convolutions and attention are fp32 over FP16 rings.
// A draft only changes the speed: the model verifies every row.
#pragma once

#include "models/muse_glimmer/model.hpp"

#include <cstdint>
#include <vector>

namespace granite::models::muse_glimmer {

/// What a session holds of the drafter: the rings of the context's keys and values, the block's rows. Every call runs
/// with the first card's device current.
class Drafter {
public:
    /// `peer`: the second card's stream, which a block's head queues on.
    Drafter(MuseModel& m, cudaStream_t peer);
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;

    /// The device bytes a session's drafter takes on the first card, and on the second.
    static uint64_t session_bytes(const Geometry& g);
    static uint64_t peer_bytes(const Geometry& g);

    /// The rows a block holds: the anchor and its drafts.
    int block() const { return d_.block; }
    /// The slot the residual after layer `l` fills, or -1.
    int slot_of(int l) const;
    int slots() const { return (int) d_.targets.size(); }
    /// `rows` rows of the residual after a slot's layer (n_embd floats apart) into the rows' features. A forward's
    /// slots come in order, each over the same rows; commit() follows the last.
    /// At most kRows rows are read on a stream of the drafter's own: `s` is then free to go on over h.
    void tap(int slot, const float* h, int rows, cudaStream_t s);
    /// The same of a prompt's piece of at most kPiece rows whose first layers the second card runs: with that card current,
    /// a slot of its layers into `sum`, the features so far; then, on the first card, whose copy of them the later taps go on from.
    void tap_early(int slot, const float* h, int rows, float* sum, cudaStream_t s);
    void take_early(const float* sum, int rows, cudaStream_t s);
    /// The tapped rows' keys and values into the rings, the first row at position pos0. The block that reads them waits.
    void commit(int64_t pos0, int rows);
    /// The host's record of the same rows.
    void note(int64_t pos0, int rows);
    /// The record ends at `pos`: the session went back there.
    void rewind(int64_t pos);
    /// The record starts again at `pos`: the session took another conversation's state, which keeps no rings.
    void forget(int64_t pos);
    /// The tapped rows row[k] (rising, row[k] >= k) to rows k < n: commit() then reads those.
    void keep(const int32_t* row, int n);

    /// How the blocks queued from now on pick each row's draft: its best candidate (temperature 0), or a draw from the
    /// softmax of the row's scores at `temperature`, on the draft stream of `seed` at indices no other block draws at.
    void set_draw(float temperature, uint64_t seed) {
        draw_temp_ = temperature;
        draw_seed_ = seed;
    }
    /// Whether the last block's drafts were drawn; then, on the device: its drafts in order, and each one's row of
    /// candidates ([block - 1][candidates()]) with the distribution the draft was drawn from.
    bool drawn() const { return drawn_; }
    const int32_t* drafts() const { return picks_->ids; }
    const int32_t* proposal_ids() const { return q_ids_; }
    const float* proposal() const { return q_p_; }
    int candidates() const { return d_.top_k; }

    /// Queues the block after `anchor` at position `pos` when the rings hold the context before it (n drafts wanted).
    model::Result begin(int32_t anchor, int64_t pos, int n, cudaStream_t s);
    /// The block's drafts and each one's chance, at most `max_n`, once `s` has run.
    model::Result end(int32_t* ids, float* conf, int max_n, int& n, cudaStream_t s);
    /// The last block as a tree of best candidates (its nodes at most the rows a window holds), once its stream has run:
    /// the block that followed `anchor` at `pos`, whether its path was drawn or not. Null otherwise.
    const kernels::DraftTree* tree(int32_t anchor, int64_t pos) const;
    /// The same tree, of whichever block came last.
    const kernels::DraftTree* last_tree() const { return tree_pos_ >= 0 ? &picks_h_->tree : nullptr; }

private:
    void after(cudaStream_t s, cudaStream_t next);   ///< what `next` runs from now on follows what `s` holds
    void stage(int k, int piece, cudaStream_t s);
    void run(int k, int piece, cudaStream_t s);
    void mlp_peer(int l, cudaStream_t s);
    void head(cudaStream_t s);
    void path(cudaStream_t s);
    bool stage_graph(int k, int piece, cudaStream_t s);
    uint16_t* ring(int l, int kv) const;

    MuseModel& m_;
    const Geometry& g_;
    const DraftGeometry& d_;
    const DraftWeights& w_;
    const int E_, Q_, KV_, F0_, F1_, G_, V_;   ///< F0_, F1_: the MLP's hidden rows on the first card and on the second
    int64_t cap_ = 0;
    uint16_t* rings_ = nullptr;   ///< fp16 [layers][key, value][cap][kv heads][128]
    // the context of a forward's rows
    float *ctx_ = nullptr, *tmp_ = nullptr, *kvc_ = nullptr;   ///< kvc_ [rows][keys | values]
    int32_t* pos_ = nullptr;
    Act act_c_, act_early_;          ///< act_early_, tmp_early_: the second card's, of a prompt's piece
    float* tmp_early_ = nullptr;
    float* taps_ = nullptr;          ///< a window's rows of each slot, [slots][kRows][n_embd]
    cudaStream_t context_ = nullptr; ///< the stream the tapped rows are read on: side_ a window's, the caller's a chunk's
    // the first card's streams beside the caller's: the context; the copies to the second card
    cudaStream_t side_ = nullptr, over_ = nullptr;
    cudaEvent_t read_ = nullptr, turn_ = nullptr;   ///< the context so far is in; after()
    // the block
    int32_t* meta_ = nullptr;     ///< the anchor, the block's first position, its rows' positions [block][3]
    float *x_ = nullptr, *xn_ = nullptr, *u_ = nullptr, *out_ = nullptr, *dyn_ = nullptr, *mask_x_ = nullptr;
    void* out_peer_ = nullptr;    ///< the second card's part of an MLP's output rows, as fq4_rows sends it
    uint32_t* bf_ = nullptr;      ///< bf16_rows' scratch: a projection's rows rounded once
    float *qkv_ = nullptr;        ///< the block's rows of a layer's queries, keys and values [block][q | k | v]
    float *qr_ = nullptr, *attn_ = nullptr, *att_scr_ = nullptr, *gu_ = nullptr;
    Act act_e_, act_o_, act_h_;   ///< act_e_ in one piece (mlp_bytes_): it crosses to the second card
    Input act_head_;              ///< the model's head reads it
    // the drafts
    float *logits_ = nullptr, *selh_ = nullptr;
    int32_t* lists_ = nullptr;    ///< each row's likeliest tokens by span of the vocabulary, both cards'
    DraftRow* rows_ = nullptr;    ///< the drafts' rows: their candidates and the scores
    DraftPicks *picks_ = nullptr, *picks_h_ = nullptr;   ///< the last block's path and tree: device, pinned
    // the second card's half of the head: the first's input of it (head_bytes_ in one piece on both), its logits
    // [block - 1][its half] and its chunks' scratch; what the cards wait for of each other
    cudaStream_t peer_ = nullptr;
    size_t head_bytes_ = 0, mlp_bytes_ = 0;
    Input act_peer_;
    // the second card's part of an MLP: its input, the part's gate and up rows, their product's rows and its output
    Act act_e_peer_, act_h1_;
    float *gu1_ = nullptr, *out1_ = nullptr;
    float* logits_peer_ = nullptr;
    int32_t* lists_peer_ = nullptr;
    cudaEvent_t sent_ = nullptr, ranked_ = nullptr;
    int32_t* q_ids_ = nullptr;
    float* q_p_ = nullptr;        ///< with q_ids_: [block - 1][top_k], the proposal a drawn block's drafts came from
    float draw_temp_ = 0.0f;
    uint64_t draw_seed_ = 0;
    uint64_t draw_at_ = 0;        ///< the draft stream's next index
    bool drawn_ = false;
    int32_t* meta_h_ = nullptr;    ///< pinned
    std::vector<int32_t> pos_h_;   ///< a forward's positions, pageable: a copy has read them when it returns
    std::vector<cudaGraphExec_t> graph_;
    bool graphs_ = true, mask_set_ = false;
    int64_t lo_ = 0, hi_ = 0;     ///< positions [lo_, hi_) have their context in the rings
    int64_t end_ = 0;             ///< the end of the rows whose context went to the rings last
    int pending_ = 0;             ///< drafts of the block in flight
    int tree_nodes_ = 0;          ///< the nodes a tree holds; under 3 no tree is made
    float tree_scale_ = 0.6f;     ///< the tree's scale of the candidates' scores: under 1 it grows wider than deep
    int64_t tree_pos_ = -1;       ///< the block the tree is of: its anchor's position (-1: none) and its anchor
    int32_t tree_anchor_ = -1;
};

}  // namespace granite::models::muse_glimmer
