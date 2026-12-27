// src/models/qwen4exp/dflash2.hpp - Qwen4-35B-A3B's DFlash 2 drafter (the pack's dflash2 section): five dense layers over a
// block of the anchor and seven mask rows, reading context keys and values made from five of the target's layer inputs,
// then the target's head and a candidate selector that walks one path through each row's likeliest tokens. The reference
// is Basalt main 27f1d111 (src/models/qwen4exp/decode/dflash2.cpp).
//
// What the target leaves (the tap): for every row of every forward, accepted or not, the rows the first hyper-connection
// read of layer targets[k] + 1 mixes, slot k of the row. A block overwrites the cells of the positions it covers, so a
// rejected row's are never read.
//
//   context   c = rms(fc [slot 0 .. slot 4]) * hidden_norm. Position p's keys and values in layer l: k = rope(rms_head(k_l c)
//             * k_norm_l, p), v = v_l c, into the layer's ring at cell p % (window + 64).
//   block     anchor `a` (the target's pick, not yet run) at position p, rows p .. p + 7: embed(a), then embed(mask) seven
//             times. Each layer, around its attention and again around its MLP: y = rms(x) * norm; d = conv y (four
//             groups-wide columns a row); u = dconv(y, d[0 : 2g], base[0]); the half's products of u; x += dconv(out,
//             d[2g : 4g], base[1]), dconv(z, e, b)[t] = (b0 + e0[t]) z[t] + (b1 + e1[t]) z[t - 1] by channel group (z[-1] = 0).
//             The attention: q, k and v, q and k normed per head and rotated (NeoX, theta from the meta); the block's keys
//             and values go to the ring; row t attends [p + t - window + 1, p + t]. The MLP: down(silu(gate) * up).
//   drafts    rows 1 .. 7: h = rms(x) * norm; the target's head, each row's 16 likeliest tokens; s = sel h (rank 256); one
//             token a row from the anchor on, each candidate scored by its logit plus pred[prev] . s[row] * succ[cand].
//
// Numerics: the block's products (q, k, v, o, gate, up, down, both convolutions' kernel projections, the selector's) are
// the pack's Q8_0 or BF16 rounded to Q8_0 as they load, then to NVFP4 planes, run on the window gemm over bf16 rows; the
// context's fc, k and v stay Q8_0 over q8_1 rows; the head is the target's own (int4 or int8 rows, every token); norms,
// convolutions, attention and the selector are fp32. A draft only changes the speed: the target verifies every row.
#pragma once

#include "granite/core/loader.hpp"
#include "granite/kernels/window_gemm.hpp"
#include "granite/model/adapter.hpp"
#include "granite/models/qwen4exp/kernels/draft_block.hpp"
#include "granite/models/qwen4exp/kernels/f16_gemm.hpp"
#include "models/qwen4exp/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace granite::models::qwen4exp {

constexpr int kDfBlock = 8;          ///< rows of a block: the anchor and seven drafts
constexpr int kDfTapRows = 8;        ///< the most rows one forward leaves in the tap (a window)
constexpr int kDfMats = 9;           ///< a layer's block products in NVFP4 planes: q k v o gate up down conv_a conv_f

struct Dflash2Layer {
    void* mat[kDfMats] = {};           ///< NVFP4 planes (Q8_0 until finish()), in kDfMats' order
    float* fp4_scale = nullptr;        ///< the planes' FP32 scales [kDfMats]
    void *k_ctx = nullptr, *v_ctx = nullptr;   ///< Q8_0: the context's keys and values
    float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    float *base_a = nullptr, *base_f = nullptr;   ///< [2][2][n_embd]: each convolution's two taps
};

/// The target's head as the drafts read it: a plane a card (`parts` of them), each on its own card and of the vocabulary
/// rows [first, first + rows). The int8 head's first rows lie on the first card and a block scores more of them than of the
/// rest, so on two cards the second scores the first `low_rows` from a copy.
struct DraftHead {
    const void* plane[2] = {};
    int first[2] = {}, rows[2] = {};
    const void* low = nullptr;
    int low_rows = 0;
    int parts = 0, bits = 4;
};
constexpr int kDraftLowRows = 14336;   ///< with these the two cards end the int8 head together

/// The drafter's weights on the main card, and what it reads of the target's.
class Dflash2Weights {
public:
    ~Dflash2Weights();
    /// After the start's reads have landed: the block's products rounded to NVFP4 planes; the target's head and Q8_0
    /// embedding (device rows) noted.
    model::Result finish(const DraftHead& head, const void* embedding, void* stream);

    Dflash2Meta meta;
    int n_embd = 0, n_vocab = 0;
    std::vector<Dflash2Layer> layer;
    void* fc = nullptr;                  ///< Q8_0 [n_embd][targets * n_embd]
    float *hidden_norm = nullptr, *norm = nullptr;
    void* sel = nullptr;                 ///< NVFP4 planes [rank][n_embd] (Q8_0 until finish())
    float* sel_scale = nullptr;
    uint16_t *pred = nullptr, *succ = nullptr;   ///< BF16 [n_vocab][rank]
    DraftHead head;
    int peer = -1;                       ///< the second card's device, or -1
    uint64_t bytes() const { return bytes_; }
    const void* embedding = nullptr;     ///< the target's Q8_0 embedding rows

private:
    friend model::Result dflash2_plan(const Pack&, core::LoadPlan&, int, int, std::unique_ptr<Dflash2Weights>&);
    void* dev(uint64_t bytes, bool& ok);
    std::vector<void*> allocs_;
    uint64_t bytes_ = 0;
    bool finished_ = false;
};

/// The pack's drafter queued onto `reads` (file `file`, device `device`, the current one). An error when the pack has no
/// drafter or one this engine does not run.
model::Result dflash2_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<Dflash2Weights>& out);

/// The context's projections as a prompt's rows read them, many at once: the Q8_0 matrices' values in FP16.
struct Dflash2Context {
    kernels::F16Matrix fc;               ///< [n_embd][targets * n_embd]
    kernels::F16Matrix kv;               ///< each layer's key rows, then its value rows, of n_embd values
};
/// The bytes they take; made at `at` (16-byte aligned) once the weights are on the current device. Throws on failure.
uint64_t dflash2_context_bytes(const Dflash2Weights& w);
Dflash2Context dflash2_context(const Dflash2Weights& w, void* at, void* stream);
/// The scratch commit_prompt takes for `rows` rows.
uint64_t dflash2_context_work(const Dflash2Weights& w, int64_t rows);

/// A session's device buffers for the drafter, in one allocation.
struct Dflash2Bufs {
    int32_t* meta = nullptr;             ///< the block's anchor, its first position, its positions [block][3], the first one the rings hold
    // the tap and the context
    float* tap = nullptr;                ///< [kDfTapRows][targets][n_embd]
    void *xq_tap = nullptr, *xq_ctx = nullptr;   ///< q8_1 rows of the tap and of the normed context
    float *ctx = nullptr, *ctxn = nullptr, *kc = nullptr, *vc = nullptr;
    uint16_t* rings = nullptr;           ///< fp16 [layers][k, v][cells][kv heads][head width]
    // the block
    float *x = nullptr, *xn = nullptr, *tmp = nullptr, *dyn = nullptr, *mask_x = nullptr;
    float *q = nullptr, *qr = nullptr, *kb = nullptr, *vb = nullptr;
    void *att_scr = nullptr, *act_a = nullptr, *act_h = nullptr;   ///< the window gemm's bf16 rows: a product's input, SwiGLU's output
    float* ws_partial = nullptr;
    int32_t* ws_tickets = nullptr;
    // the drafts
    void* head_act = nullptr;            ///< the head's input rows in int8
    float *logits = nullptr, *selh = nullptr;
    void* pick_scr = nullptr;
    int32_t *map = nullptr, *ids = nullptr;
};
/// The second card's copies of what its rows of the head read.
struct Dflash2PeerBufs {
    void* head_act = nullptr;
    int32_t* map = nullptr;
};

/// What a session holds of the drafter: the tap the target fills, the rings of the context's keys and values, the
/// block's scratch. Everything runs on the main card but the second card's rows of the head.
class Dflash2Hook {
public:
    ~Dflash2Hook();
    /// On the main card (the current device), before the start's reads land: the mask rows are made by the first block.
    bool init(const Dflash2Weights* w, std::string& err);
    /// The tap slot layer `l`'s first read fills, or -1.
    int slot_of_layer(int l) const;
    /// The layer whose first read fills the last slot: the context's commit follows it.
    int last_tap_layer() const { return w_->meta.targets.back() + 1; }
    /// The tap: row t's slot k at tap() + t * tap_ld() + k * n_embd.
    float* tap() const { return b_.tap; }
    int64_t tap_ld() const { return (int64_t) w_->meta.targets.size() * w_->n_embd; }
    /// Forks the context's keys and values of the forward's `rows` rows (from the tap, rotary positions pos3_d [rows][3]
    /// on the device, the first row's position its first word) off `stream` onto the drafter's own; join() takes them back.
    /// Only fixed addresses: a captured forward holds both.
    void commit(const int32_t* pos3_d, int rows, void* stream);
    void join(void* stream);
    /// commit() of a prompt's rows on `stream` itself, up to the drafter's window of them at once: tap FP16
    /// [rows][targets][n_embd], work dflash2_context_work(rows) bytes, 16-byte aligned.
    void commit_prompt(const Dflash2Context& m, const uint16_t* tap, const int32_t* pos3_d, int rows, void* work, void* stream);
    /// The host's record of the same rows (positions pos0 .. pos0 + rows).
    void note(int64_t pos0, int rows);
    /// The record ends at `pos` (a checkpoint restored there): the positions the rows past it overwrote in the rings
    /// leave it too.
    void rewind(int64_t pos);
    /// Queue the block after `anchor` at position `pos` if the rings cover its context. The last target
    /// window's scores (rows may be zero) help select the int8 head rows used to propose drafts.
    model::Result draft_begin(int32_t anchor, int64_t pos, int n, const float* logits, int rows, void* stream);
    /// The block's drafts, at most `max_n`, once `stream` has run.
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream);

private:
    void commit_rows(const int32_t* pos3_d, int rows, cudaStream_t s);
    void stage(int k, cudaStream_t s);
    void score(int n0, int width, cudaStream_t s);
    void part(int p, cudaStream_t s);
    bool part_graph(int p, cudaStream_t s);
    uint16_t* ring(int l, int kv) const;
    const Dflash2Weights* w_ = nullptr;
    void *arena_ = nullptr, *peer_arena_ = nullptr;
    Dflash2Bufs b_;
    Dflash2PeerBufs p_;
    granite::kernels::wgemm::Workspace ws_;
    kernels::DraftChoice* choice_h_ = nullptr;       ///< pinned: the drafts' choices, written by the card
    int32_t *meta_h_ = nullptr, *ids_h_ = nullptr;   ///< after them: meta's words, the mask's ids
    cudaStream_t side_ = nullptr, peer_ = nullptr;     ///< the drafter's own on each card
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr, sent_ev_ = nullptr, scored_ev_ = nullptr;
    cudaGraphExec_t graph_[2] = {};
    bool graphs_ = true, mask_set_ = false;
    int64_t lo_ = 0, hi_ = 0;            ///< positions [lo_, hi_) have their context in the rings
    int pending_ = 0;                    ///< drafts of the block in flight
};

/// The device bytes a session's drafter takes on card `card`.
uint64_t dflash2_session_bytes(const Dflash2Weights& w, int card);

}  // namespace granite::models::qwen4exp
