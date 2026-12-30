// src/models/muse_glimmer/session.cpp - a Muse Glimmer conversation on two cards in tensor parallel.
//
// Each card runs every layer on the same rows: the residual and the norms whole, and its share of each projection
// (model.hpp LayerWeights): its query heads over its own key and value head, its half of the MLP's hidden rows, its half
// of the vocabulary. A projection back to the residual is each card's part of the rows; pair_sum_half adds the two, each
// rounded to FP16, on both cards before the norm that reads the sum, so both hold the same bits of the residual. The
// input of such a projection is a row of which a card holds half, and the card rounds its half to int8 by that half's
// own largest magnitude: a step no coarser than the whole row's, and nothing to exchange before the product.
//
// A card keeps its own head of the attention's state. A window layer's keys and values are a ring of the last positions,
// which a checkpoint carries (running_state); a global layer's are 4-bit cells by position (save_cells). The rings hold
// more positions than a window reads, so the rows of the last windows can be dropped and read again.
//
// A long prompt is read in pieces, each through whole layers on one card: both cards' shares of each projection side by
// side on two streams and their parts summed as the link would have left them, so the residual holds the bits tensor
// parallelism gives it and nothing crosses the link inside a layer. A card then writes both heads' keys and values, the
// other card's into a copy that card's head is read from. Which layers a piece finds on a card depends on the memory and
// the pack (MuseModel::turns_), and the bits do not (Deal):
// - All of them on both cards, which take the pieces in turn (in_turns()). A piece attends to the rows of the one before,
//   which the other card is working on a step ahead, so the keys and values of each layer cross the link once they are
//   made: a kilobyte a row, and nothing else but the drafter's features.
// - Half of them on each (stages()). The second card runs the first half on a piece, whose residual goes to the first
//   card, which runs the rest while the second card is on the next piece. The MLP of the layer between them is divided by
//   rows (seam_rows). The cards trade the other head's keys and values when the prompt ends.
//
// Rows read with no logits stop at the last layer's keys and values (MuseModel::keys_only): nothing reads what that layer
// adds to their residual.
//
// With a GGUF pack or --kv basinkv the cards have stages. With basinkv a stage's cells of the other card's head lie in
// pinned host memory and cross the link in segments as the stage reads them (basinkv.hpp). Nothing else changes: a decode
// window reads the card's own head alone.
//
// A start that drafts keeps the pack's drafter on the first card (dflash2.hpp): a forward leaves it the residual's rows
// after the layers it reads, a decode window all of its rows and a prompt the last ones a drafter's window reaches.
//
// A window of drafts is a path, each row the draft after the row before, or the first nodes of the drafter's tree
// (tree_window): several drafts may then follow one row, and the path the picks keep is longer on average.
#include "models/muse_glimmer/dflash2.hpp"
#include "models/muse_glimmer/model.hpp"

#include "granite/core/card_pair.hpp"
#include "granite/core/checkpoint_regions.hpp"
#include "granite/core/conversation_cache.hpp"
#include "granite/core/conversation_store.hpp"
#include "granite/core/diag.hpp"
#include "granite/core/stage_clock.hpp"
#include "granite/kernels/dense_ops.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/pair_sum.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/log.hpp"
#include "granite/platform/memory.hpp"
#include "granite/program/expert_spill.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace granite::models::muse_glimmer {
namespace bk = granite::kernels;
namespace {
using model::Result;
using model::Status;
using Card = MuseModel::Card;

// --profile: the stages a forward's stamps close on each card. A wait stage holds the time a card's stream stands still
// for the other card.
enum Stage { kEmbed, kAttnIn, kAttend, kAttnOut, kFfnIn, kFfnOut, kNorm, kExchange, kHead, kContext, kStages };
const std::vector<std::string> kStageNames{"embed", "attn-in", "attend", "attn-out", "ffn-in", "ffn-out", "norm", "exchange", "head",
                                           "draft-context"};
const std::vector<bool> kStageWaits{false, false, false, false, false, false, false, true, false, false};
constexpr int kStamps = 2048, kDecodeEvery = 200, kChunkEvery = 16;
// A long prompt's rows cross the stages in pieces, the second card's stage a piece ahead of the first's; a prompt
// shorter than stages_from() rows is sooner read in tensor parallel than through a pipeline it barely fills. Small pieces
// fill the pipeline sooner, large ones launch less for a row. A piece is a whole number of 128 rows, which is what the
// products of a chunk and the SwiGLU at their end take (fq4_swiglu). A GGUF pack's products have other blocks and gain
// nothing from small pieces.
constexpr int stages_from(bool gguf) { return gguf ? 1024 : 256; }
constexpr int piece_rows(bool gguf, int total) { return gguf || total >= 1536 ? 384 : total >= 640 ? 256 : 128; }
// The rows of a piece whose MLP of its last layer the second card's stage runs; the first card's runs the other rows',
// which leaves both stages the same work: the second card has that layer's attention besides. They are rounded with the
// whole piece, and a chunk and a window round to forms of their own: a part no wider than a window is left to the first card.
constexpr int seam_rows(int n) {
    const int s = n * 5 / 8 & ~7;
    return s > kRows ? s : 0;
}
static_assert([] {
    for (int n = 1; n <= kPiece; ++n)
        if (const int s = seam_rows(n); s > 0 && (s > kRows) != (n > kRows)) return false;
    return true;
}());
// The cards take a prompt's pieces in turn from this many rows on: tensor parallelism reads fewer of them faster.
constexpr int kTurnsFrom = 48;
// A row's attention sums the positions in an order that hangs on how many rows it is launched with (attn_splits). Rows
// that the cards take in turn keep the order that they have where the cards have stages, or tensor parallelism in a
// prompt too short for those and in a picture: they are dealt in pieces of `piece` from position `from` on, whatever pieces
// the cards take, and every row holds the same bits either way.
struct Deal {
    int64_t from = 0;
    int total = 0, piece = 0;   // no rows: a launch's own
    int64_t end(int64_t p) const { return std::min(from + total, from + ((p - from) / piece + 1) * piece); }
    int splits(int64_t p, bool cells) const {
        const int64_t last = end(p);
        return attn_splits(last - (from + (p - from) / piece * piece), cells ? last : 0);
    }
};
// The rows of those pieces, by pair: the first card's, then the second's. A product takes its time by tiles of 128 rows, so
// up to 32 rows beyond whole tiles on both cards are nobody's: tensor parallelism reads them in less time than a tile more
// on each card takes. A window's width of them or fewer runs as a window, whose splits are its own: only where the rows
// are a piece of the deal, `piece` rows each, by themselves.
using TurnPair = std::pair<int, int>;
std::vector<TurnPair> turn_pairs(int total, int piece) {
    constexpr int kTiles = 2 * 128, kMost = 2 * kPiece;
    int rest = total < kTiles || total % kTiles > 32 ? 0 : total % kTiles;
    if (rest <= kRows && total % piece != rest) rest = 0;
    std::vector<TurnPair> pairs;
    for (int left = total - rest, n; left > 0; left -= n) {
        n = left <= kMost ? left : left < kMost + kTiles ? kMost - kTiles : kMost;
        pairs.emplace_back((n + 1) / 2, n / 2);
    }
    return pairs;
}
constexpr int kCellFormat = 560;   // a parked conversation's cells: a card's cell a global layer, by position

// A card's side of the conversation: its buffers and its head of the attention's state.
struct Lane {
    Card* c = nullptr;
    cudaStream_t st = nullptr;
    float *h = nullptr, *upd = nullptr, *proj = nullptr, *q = nullptr, *att = nullptr, *gu = nullptr;
    float *logits = nullptr, *inv_freq = nullptr, *part = nullptr;
    Input act_e, act_o, act_d;   // the inputs of the projections that read the residual, the heads and the hidden rows
    float* recv[2] = {};       // the other card's parts, by the exchange's parity
    int32_t* tokens = nullptr;
    // a window's own words, which its kernels read when they run: its first position, the card's exchanges before it, its
    // tokens. What else a window's layers are launched with is the same at every position, so they are graphs, one a
    // number of rows, a path's or a tree's, and a stop (Session::stops), captured when first run
    int32_t* turn = nullptr;
    std::vector<cudaGraphExec_t> graphs;
    unsigned before = 0;   // the exchanges before the window
    uint16_t* ring = nullptr;  // [window layers][key, value][cap][128]
    uint8_t* cells = nullptr;  // [positions][global layers][cell]
    // the other card's head of the layers of this card's stage: [its window layers][key, value][cap][128] and
    // [positions][its global layers][cell]
    uint16_t* ring2 = nullptr;
    uint8_t* cells2 = nullptr;
    int32_t* tree = nullptr;     // a tree window's rows: [kRows][kTreeSlots], then their depths [kRows]
    int32_t* lists = nullptr;    // a window's candidates by span of the vocabulary (sample_part): the first card's hold
                                 // every list of a row, the second card's its own
    uint32_t* peak = nullptr;    // a chunk's tokens' largest hidden value, between its two steps (fq4_swiglu)
    void* meet = nullptr;        // where the blocks of a window's row meet (meet_bytes)
    float* early = nullptr;      // the drafter's features of a prompt's rows as far as the second card's stage makes them
    unsigned exchanges = 0;
    // --kv basinkv: `cells2` is not there; the other head's cells of the stage's layers are here, mapped host memory,
    // [its global layers][far_ctx][cell].
    uint8_t* far2 = nullptr;
    BasinStage stage;            // what a prompt's segments of them go through
    // While the cards take a prompt's pieces in turn: the stream has put the piece's keys and values of a layer in place,
    // which it records, and those of the piece before, the other card's, are there too, which it waits for.
    cudaEvent_t stored = nullptr, due = nullptr;
};

// A second stream of a card in a prompt's stage: the other card's share of a projection runs on it beside the card's
// own, so the last blocks of one share's launch leave no processor idle. Its lane is the card's but for the stream and
// the rows the two would both write, which are the card's own buffers past a piece's.
struct Twin {
    Lane lane;
    cudaEvent_t fork = nullptr, join = nullptr;   // the input of both shares is there; the other share's part is
};

// The residual of a long prompt's pieces on its way from the second card's stage to the first's: it crosses on a stream
// of its own while the second card is on the next piece. Both cards hold two pieces' rows, by the piece's parity: the
// second card in its Lane::h, the first in its recv[1], where its stage works on them.
struct Handoff {
    cudaStream_t st = nullptr;
    cudaEvent_t made[2] = {}, landed[2] = {};   // the second card's stage of the piece is done; its rows are over
};

// What the cards wait for when each has every layer whole and they take a prompt's pieces in turn, by card.
struct Turns {
    cudaStream_t over[2] = {};            // a card's rows on their way to the other one
    cudaEvent_t stored[2][2] = {};        // a share's keys and values of the piece's layer are on its card
    std::vector<cudaEvent_t> passed[2];   // by layer: both shares' of the card's last piece are on the other card
    cudaEvent_t ended[2][2] = {};         // the card's piece of a pair is done, by the pair's parity
    // the drafter's features of the second card's piece: made; on the first card, by the pair's parity; read there
    cudaEvent_t made = nullptr, landed[2] = {}, taken[2] = {};
};

class Session final : public model::ModelSession {
    MuseModel& m;
    const Geometry& g;
    Lane lanes[2];
    Lane& a;   // the first card's: the logits and the draws
    Twin twins[2];
    Handoff handoff;
    Turns turns;
    cudaStream_t st;
    core::PairWords words;
    const int E, nh, qd, hf, V;
    const int64_t cap, slack;
    size_t ring_bytes, cell_stride;
    const size_t cell;    // a global layer's bytes of a position on a card
    size_t layer_ring;    // a window layer's bytes of a ring
    int64_t copied = 0;   // each card's copy of the other head holds the positions below this: its cells all of them,
    int64_t copied_from = 0;   // its rings those from here on
    float *logits = nullptr, *bias = nullptr, *mask = nullptr, *lp = nullptr;
    int* picks = nullptr;
    int* history = nullptr;
    int hist_len = 0, heads = 0;
    int skipped = 0;   // the last window's rows before those the draws read
    int64_t at = 0;
    int64_t far_ctx = 0;   // --kv basinkv: the positions of a layer in far2
    void* history_ram[2] = {};
    int64_t hw = 0;    // the rings have been written up to here: a position they hold the window of is not below hw - slack
    bk::SamplerParams sampling;
    bool biased = false;
    std::unique_ptr<Drafter> draft;   // a start that drafts
    std::vector<int> stops;           // a window's layers go in runs up to these: the drafter reads the residual there
    bool graphs = true;   // a run of them is a graph of its card
    double once = 0;      // ms of the last decode_window that went into making graphs
    int64_t tap_from = 0;             // the drafter reads a forward's rows from this position on
    bool far_ahead = false;           // the layer's cells of the other head are on their way (basin_prompt_ahead)
    bool tree_rows = false;           // the forward's rows are a tree's nodes: the lanes' tables say how
    std::vector<int32_t> tree_h;      // the tables' host copy
    TreePath kept{};                  // the last tree window's kept path while its logits' rows are where they were read
    // A window whose picks need no whole row of logits (lists_ok) draws from each card's lists of its half of the
    // vocabulary: the second card's half of the logits then stays on it, `apart` rows of them, until a row is read whole.
    int apart = 0;
    int row_lists = 0, list_len = 0;  // the lists a row has over both halves; the entries of the last window's
    std::vector<uint8_t> seen[2];   // --diag-tp-check: a card's bytes read back
    core::StageClock clocks[2];     // decode windows, prompt chunks
    Deal deal;                      // of the prompt that the cards take in turn
    core::StageClock* clock = nullptr;

    // Each card in turn, its device current; the first card's is current after.
    template <class Fn>
    void each(Fn&& f) {
        for (int i : {1, 0}) {
            check(cudaSetDevice(lanes[i].c->id));
            f(lanes[i]);
        }
    }
    void mark(Lane& l, int stage) {
        if (clock) clock->stamp(l.c->index, stage, l.st);
    }
    WindowCache ring(const Lane& l, int state) const {
        uint16_t* k = l.ring + (size_t) state * 2 * (size_t) cap * kHeadDim;
        return {k, k + (size_t) cap * kHeadDim, cap};
    }
    CellCache cells(const Lane& l, int state) const {
        return {l.cells + (size_t) state * cell, (int64_t) cell_stride, g.kv_bits};
    }
    // Layer j of the stage's global ones in the pinned copy of the other card's head.
    uint8_t* far_layer(const Lane& l, int j) const { return l.far2 + (size_t) j * (size_t) far_ctx * cell; }
    // The other card's head of a layer of the card's stage.
    WindowCache ring2(const Lane& l, int state) const {
        uint16_t* k = l.ring2 + (size_t) (state - l.c->window_first) * 2 * (size_t) cap * kHeadDim;
        return {k, k + (size_t) cap * kHeadDim, cap};
    }
    CellCache cells2(const Lane& l, int state) const {
        if (l.far2) return {far_layer(l, state - l.c->global_first), (int64_t) cell, g.kv_bits, true};
        return {l.cells2 + (size_t) (state - l.c->global_first) * cell, (int64_t) (l.c->globals * cell), g.kv_bits};
    }
    // Where the product that makes a card's part of the next exchange sends it, on the other card: a window's part over the
    // release's weights. Null for the others, which exchange() sends.
    float* there(const Lane& l, int n) const {
        return g.gguf || n > kRows ? nullptr : lanes[1 - l.c->index].recv[l.exchanges & 1];
    }
    // y's `n` rows summed with the other card's part of them, on both cards, each part rounded to FP16 before the sum, so
    // half the bytes cross the link. A part that there() sent is returned instead, for the norm that adds it.
    PeerPart exchange(Lane& l, float* y, int n) {
        const int i = l.c->index;
        const bool sent = there(l, n) != nullptr;
        const unsigned parity = l.exchanges++ & 1;
        if (sent) return {l.recv[parity], words.of(i), words.sent(i), l.exchanges - l.before, reinterpret_cast<uint32_t*>(l.turn) + 1};
        bk::PairSum x;
        x.y = y;
        x.recv = l.recv[parity];
        x.peer_recv = lanes[1 - i].recv[parity];
        x.n = (int64_t) n * E;
        x.x = words.of(i);
        x.sent = words.sent(i);
        x.arrivals = words.arrivals(i);
        bk::pair_sum_half(x, l.st);
        mark(l, kExchange);
        return {};
    }
    // A share's heads of a layer's attention at `pos`: they read l.act_e and the head's keys and values (a ring or
    // cells, which take the rows' own first), and their part of the residual's update goes to `out`, and to `peer`. With
    // `now` the kernels read the position there. `made`: the heads are in l.proj already (step), here and in hidden().
    void attend(Lane& l, const LayerWeights& w, const WindowCache* r, const CellCache* c, int n, int64_t pos, float* out,
                float* peer = nullptr, const int32_t* now = nullptr, bool fp16 = false, bool made = false) {
        const int64_t ld = w.attn_in.rows;
        if (!made) product(w.attn_in, l.act_e, n, l.proj, 0, l.st);
        mark(l, kAttnIn);
        const int32_t* tree = tree_rows ? l.tree : nullptr;
        attn_prepare(l.proj, ld, n, nh, pos, g.rms_eps, g.qk_scale, r ? l.inv_freq : nullptr, l.q, r, c, l.st, tree, now);
        if (l.due) {
            check(cudaEventRecord(l.stored, l.st));
            mark(l, kAttend);
            check(cudaStreamWaitEvent(l.st, l.due));
            mark(l, kExchange);
        }
        if (c && c->host) basin_prompt_attn(l.stage, c->cells, l.q, nh, pos, n, l.part, l.att, l.st, far_ahead);
        else
            for (int i = 0, m = n; i < n; i += m, m = n - i) {   // a launch for the rows of the same splits
                const int splits = deal.total ? deal.splits(pos + i, c) : 0;
                if (splits)
                    for (m = 0; m < n - i && deal.splits(pos + i + m, c) == splits;)
                        m = (int) std::min<int64_t>(deal.end(pos + i + m) - (pos + i), n - i);
                const float* const q = l.q + (size_t) i * qd;
                float* const out = l.att + (size_t) i * qd;
                if (r) window_attn(q, *r, nh, pos + i, m, g.window, l.part, out, l.st, tree, now, splits);
                else cell_attn(q, *c, nh, pos + i, m, l.part, out, l.st, tree, now, splits);
            }
        mark(l, kAttend);
        if (g.gguf) iq_gate(l.att, l.proj + qd, ld, n, qd, l.act_o.iq, l.st, w.attn_out.map);
        else gate_quant(l.att, l.proj + qd, ld, n, qd, l.act_o.act, l.st, l.meet);
        if (fp16) fq4_halves(w.attn_out.fq4, l.act_o.act, n, reinterpret_cast<uint16_t*>(out), l.st);
        else product(w.attn_out, l.act_o, n, out, 0, l.st, 1.0f, 0.0f, peer);
        mark(l, kAttnOut);
    }
    // A share's keys and values of a layer alone, into its ring or its cells: all that rows read with no logits need of
    // the last layer.
    void keys(Lane& l, const LayerWeights& w, const WindowCache* r, const CellCache* c, int n, int64_t pos) {
        product(w.attn_kv, l.act_e, n, l.proj, 0, l.st);
        mark(l, kAttnIn);
        attn_prepare(l.proj, w.attn_kv.rows, n, 0, pos, g.rms_eps, g.qk_scale, r ? l.inv_freq : nullptr, nullptr, r, c, l.st);
        if (l.due) check(cudaEventRecord(l.stored, l.st));
        mark(l, kAttend);
    }
    // A share's hidden rows of a layer's MLP over l.act_e, and their part of the update, to `out` and to `peer`.
    void hidden(Lane& l, const LayerWeights& w, int n, float* out, float* peer = nullptr, bool fp16 = false, bool made = false) {
        if (!g.gguf && n > kRows && fq4_swiglu(w.ffn_in.fq4, l.act_e.act, n, l.gu, l.peak, l.st)) {
            peak_quant(l.gu, n, hf, l.peak, l.act_d.act, l.st);
        } else {
            if (!made) product(w.ffn_in, l.act_e, n, l.gu, 0, l.st);
            if (g.gguf) iq_swiglu(l.gu, w.ffn_in.rows, n, hf, l.act_d.iq, l.st);
            else swiglu_quant(l.gu, w.ffn_in.rows, n, hf, l.act_d.act, l.st, l.meet);
        }
        mark(l, kFfnIn);
        if (fp16) fq4_halves(w.ffn_out.fq4, l.act_d.act, n, reinterpret_cast<uint16_t*>(out), l.st);
        else product(w.ffn_out, l.act_d, n, out, 0, l.st, 1.0f, 0.0f, peer);
        mark(l, kFfnOut);
    }
    // The norm a layer's MLP ends on: the next layer's read of the residual, or the head's.
    const float* next_norm(const Lane& l, int k) const {
        return k + 1 < g.n_layers ? l.c->layers[(size_t) k + 1].attn_norm : l.c->output_norm;
    }
    // The columns that read takes apart: the head's none.
    const uint16_t* next_map(const Lane& l, int k) const {
        return k + 1 < g.n_layers ? l.c->layers[(size_t) k + 1].attn_in.map : nullptr;
    }
    // The residual takes the cards' sum of l.upd, and l.act_e the read of them by the product `next`. In a window's
    // run of layers (y not null) the two are one launch where the card has it, true, and the product's rows are at y.
    bool step(Lane& l, const float* post_gain, const float* gain, int n, const uint16_t* map, const float* edit, float edit_s,
              const Weight& next, float* y) {
        const PeerPart part = exchange(l, l.upd, n);
        const bool made = y && !g.gguf && !edit && norm_rows(l.h, l.upd, post_gain, g.post_eps, gain, g.rms_eps, n, E, l.act_e.act, part,
                                                           l.meet, next.fq4, y, l.st);
        if (!made) residual_input(l.h, l.upd, post_gain, g.post_eps, gain, g.rms_eps, n, E, l.act_e, l.st, map, edit, edit_s, nullptr, part, l.meet);
        mark(l, kNorm);
        return made;
    }
    // The attention of layer k: the card's heads read l.act_e, and the residual takes the cards' sum. `made`: what the step
    // before it says. With `run` its own step may make the MLP's first product, and says so.
    bool attention(Lane& l, int k, int n, bool made = false, bool run = false) {
        const LayerWeights& w = l.c->layers[(size_t) k];
        const int32_t* now = n <= kRows ? l.turn : nullptr;
        if (w.sliding) {
            const WindowCache r = ring(l, w.state);
            attend(l, w, &r, nullptr, n, at, l.upd, there(l, n), now, false, made);
        } else {
            const CellCache c = cells(l, w.state);
            attend(l, w, nullptr, &c, n, at, l.upd, there(l, n), now, false, made);
        }
        return step(l, w.attn_post_norm, w.ffn_norm, n, w.ffn_in.map, w.edit_attn, w.edit_attn_s, w.ffn_in, run ? l.gu : nullptr);
    }
    // The MLP of layer k, and the read of the residual that follows it; `run`: by the next layer, whose first product it may make.
    bool mlp(Lane& l, int k, int n, bool made = false, bool run = false) {
        const LayerWeights& w = l.c->layers[(size_t) k];
        hidden(l, w, n, l.upd, there(l, n), false, made);
        return step(l, w.ffn_post_norm, next_norm(l, k), n, next_map(l, k), w.edit_mlp, w.edit_mlp_s,
                    run ? l.c->layers[(size_t) k + 1].attn_in : w.ffn_in, run ? l.proj : nullptr);
    }
    // The window's layers up to stop s, from the one before it.
    void run(Lane& l, size_t s, int n) {
        bool made = false;
        for (int k = s ? stops[s - 1] : 0; k < stops[s]; ++k) {
            made = attention(l, k, n, made, true);
            made = mlp(l, k, n, made, k + 1 < stops[s]);
        }
    }
    // The same as a graph of the card, captured the first time. False when the card makes none: every window's layers are
    // then launched one by one.
    bool run_graph(Lane& l, size_t s, int n) {
        cudaGraphExec_t& exec = l.graphs[((tree_rows ? kRows : 0) + (size_t) n - 1) * stops.size() + s];
        const unsigned exchanges = l.exchanges;
        if (!exec) {
            const auto from = std::chrono::steady_clock::now();
            cudaGraph_t graph = nullptr;
            cudaError_t made = cudaStreamBeginCapture(l.st, cudaStreamCaptureModeRelaxed);
            if (made == cudaSuccess) {
                try {
                    run(l, s, n);
                } catch (const std::exception&) {   // the stream must not stay in capture
                    made = cudaErrorUnknown;
                }
                l.exchanges = exchanges;
                const cudaError_t ended = cudaStreamEndCapture(l.st, &graph);
                if (made == cudaSuccess) made = ended == cudaSuccess ? cudaGraphInstantiateWithFlags(&exec, graph, 0) : ended;
                if (graph) cudaGraphDestroy(graph);
            }
            once += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
            if (made != cudaSuccess) {
                (void) cudaGetLastError();
                exec = nullptr;
                log::warn("granite muse_glimmer", "a graph of a window's layers failed (%s); windows run without graphs", cudaGetErrorString(made));
                return false;
            }
        }
        check(cudaGraphLaunch(exec, l.st));
        l.exchanges = exchanges + 2 * (unsigned) (stops[s] - (s ? stops[s - 1] : 0));
        return true;
    }
    // The drafter's read of `rows` rows of the residual after one of its layers, the first at position p; after its last
    // layer it reads their keys and values, a tree's once its kept rows are known. The first card's device is current.
    void tap_rows(int slot, const float* h, int64_t p, int rows) {
        draft->tap(slot, h, rows, a.st);
        if (slot == draft->slots() - 1 && !tree_rows) draft->commit(p, rows);
        mark(a, kContext);
    }
    // The first card's rows h after layer k of `n` at `pos`: those from tap_from on.
    void tap(int k, const float* h, int n, int64_t pos) {
        const int slot = draft->slot_of(k);
        const int first = (int) std::clamp<int64_t>(tap_from - pos, 0, n);
        if (slot < 0 || first == n) return;
        tap_rows(slot, h + (size_t) first * E, pos + first, n - first);
    }

    // ---- a long prompt: pieces of its rows, each through whole layers on one card ------------------------------------------
    // The lane of the other card's share, from here to rejoin(). --profile runs the shares one after the other, on one
    // stream, whose stamps say what each stage took.
    Lane& beside(Lane& l) {
        if (clock) return l;
        Twin& t = twins[l.c->index];
        check(cudaEventRecord(t.fork, l.st));
        check(cudaStreamWaitEvent(t.lane.st, t.fork));
        return t.lane;
    }
    void rejoin(Lane& l) {
        if (clock) return;
        Twin& t = twins[l.c->index];
        check(cudaEventRecord(t.join, t.lane.st));
        check(cudaStreamWaitEvent(l.st, t.join));
    }
    // Both cards' parts of a layer's rows on one card, in Lane::upd and recv[0], are FP16 where the products write it.
    bool halves(int n) const { return !g.gguf && halves_rows(n); }
    void both_parts(Lane& l, float* h, const float* post_gain, const float* gain, int n, const uint16_t* map, const float* edit,
                    float edit_s) {
        if (halves(n))
            residual_sum_quant(h, reinterpret_cast<const uint16_t*>(l.upd), reinterpret_cast<const uint16_t*>(l.recv[0]), post_gain,
                               g.post_eps, gain, g.rms_eps, n, E, l.act_e.act, l.st, edit, edit_s);
        else
            residual_input(h, l.upd, post_gain, g.post_eps, gain, g.rms_eps, n, E, l.act_e, l.st, map, edit, edit_s, l.recv[0]);
    }
    // Layer k whole on one card over the residual's rows at h, its MLP over the first `rows` of them: both cards' shares
    // of each projection side by side, each over the head's own keys and values, and the sum of their parts as the two
    // cards hold it in tensor parallel.
    void whole_layer(Lane& l, int k, float* h, int n, int64_t pos, int rows) {
        const LayerWeights& w = l.c->layers[(size_t) k];
        const LayerWeights& o = l.c->whole[(size_t) (k - l.c->first)];
        Lane& b = beside(l);
        if (w.sliding) {
            const WindowCache r = ring(l, w.state), r2 = ring2(l, w.state);
            if (m.keys_only(k)) {
                keys(l, w, &r, nullptr, n, pos);
                keys(b, o, &r2, nullptr, n, pos);
                return rejoin(l);
            }
            attend(l, w, &r, nullptr, n, pos, l.upd, nullptr, nullptr, halves(n));
            attend(b, o, &r2, nullptr, n, pos, l.recv[0], nullptr, nullptr, halves(n));
        } else {
            const CellCache c = cells(l, w.state), c2 = cells2(l, w.state);
            if (m.keys_only(k)) {
                keys(l, w, nullptr, &c, n, pos);
                keys(b, o, nullptr, &c2, n, pos);
                return rejoin(l);
            }
            // the other head's first segment crosses the link while the card runs its own head
            far_ahead = l.far2 && basin_prompt_ahead(l.stage, c2.cells, pos);
            attend(l, w, nullptr, &c, n, pos, l.upd, nullptr, nullptr, halves(n));
            attend(b, o, nullptr, &c2, n, pos, l.recv[0], nullptr, nullptr, halves(n));
            far_ahead = false;
        }
        rejoin(l);
        both_parts(l, h, w.attn_post_norm, w.ffn_norm, n, w.ffn_in.map, w.edit_attn, w.edit_attn_s);
        mark(l, kNorm);
        whole_mlp(l, k, o, h, rows);
    }
    // The MLP of layer k over the `n` rows of the residual at h, which l.act_e holds; `o` has the other card's share.
    void whole_mlp(Lane& l, int k, const LayerWeights& o, float* h, int n) {
        if (n <= 0) return;
        const LayerWeights& w = l.c->layers[(size_t) k];
        Lane& b = beside(l);
        hidden(l, w, n, l.upd, nullptr, halves(n));
        hidden(b, o, n, l.recv[0], nullptr, halves(n));
        rejoin(l);
        both_parts(l, h, w.ffn_post_norm, next_norm(l, k), n, next_map(l, k), w.edit_mlp, w.edit_mlp_s);
        mark(l, kNorm);
    }
    // The rows of the piece of parity `turn` in a buffer of a chunk's.
    float* half_of(float* rows, int turn) const { return rows + (size_t) turn * kPiece * (size_t) g.n_embd; }
    // The second card's stage of a piece: its layers, then the residual's rows on their way to the first card, with what
    // the drafter makes of this stage's layers. The first card is done with the piece two before, whose place these rows
    // take there.
    void lower(const int32_t* ids, int n, int64_t pos, int turn) {
        Lane& l = lanes[1];
        const Card& c = *l.c;
        float* const h = half_of(l.h, turn);
        const int first = (int) std::clamp<int64_t>(tap_from - pos, 0, n);
        const size_t tapped = draft ? (size_t) (n - first) * E * 4 : 0;
        check(cudaSetDevice(c.id));
        mark(l, -1);
        check(cudaMemcpyAsync(l.tokens, ids, (size_t) n * 4, cudaMemcpyHostToDevice, l.st));
        check(cudaStreamWaitEvent(l.st, handoff.landed[turn]));
        c.embd.rows(l.tokens, n, E, g.rms_eps, h, l.st);
        residual_input(h, nullptr, nullptr, 0.f, c.layers[0].attn_norm, g.rms_eps, n, E, l.act_e, l.st, c.layers[0].attn_in.map);
        mark(l, kEmbed);
        for (int k = c.first; k < c.last; ++k) {
            whole_layer(l, k, h, n, pos, k + 1 < c.last ? n : seam_rows(n));
            if (tapped && k + 1 < c.last && draft->slot_of(k) >= 0) {
                draft->tap_early(draft->slot_of(k), h + (size_t) first * E, n - first, half_of(l.early, turn), l.st);
                mark(l, kContext);
            }
        }
        check(cudaEventRecord(handoff.made[turn], l.st));
        const cudaStream_t over = handoff.st;
        check(cudaStreamWaitEvent(over, handoff.made[turn]));
        if (tapped && l.early) check(cudaMemcpyPeerAsync(half_of(a.early, turn), a.c->id, half_of(l.early, turn), c.id, tapped, over));
        check(cudaMemcpyPeerAsync(half_of(a.recv[1], turn), a.c->id, h, c.id, (size_t) n * E * 4, over));
        check(cudaEventRecord(handoff.landed[turn], over));
        mark(l, kExchange);
    }
    // The first card's stage of the piece: the second card's residual through the rest of the layers, the drafter reading
    // both stages' rows.
    void upper(int n, int64_t pos, int turn) {
        Lane& l = a;
        const Card& c = *l.c;
        float* const h = half_of(l.recv[1], turn);
        const int first = (int) std::clamp<int64_t>(tap_from - pos, 0, n);
        check(cudaSetDevice(c.id));
        mark(l, -1);
        check(cudaStreamWaitEvent(l.st, handoff.landed[turn]));
        mark(l, kExchange);
        if (draft && first < n && l.early) {
            draft->take_early(half_of(l.early, turn), n - first, l.st);
            mark(l, kContext);
        }
        // the rows whose MLP of the second card's last layer it left to this one
        const LayerWeights& s = c.layers[(size_t) c.first - 1];
        float* const rest = h + (size_t) seam_rows(n) * E;
        residual_input(rest, nullptr, nullptr, 0.f, s.ffn_norm, g.rms_eps, n - seam_rows(n), E, l.act_e, l.st, s.ffn_in.map);
        whole_mlp(l, c.first - 1, c.seam, rest, n - seam_rows(n));
        if (draft) tap(c.first - 1, h, n, pos);
        residual_input(h, nullptr, nullptr, 0.f, c.layers[(size_t) c.first].attn_norm, g.rms_eps, n, E, l.act_e, l.st,
                       c.layers[(size_t) c.first].attn_in.map);
        mark(l, kNorm);
        for (int k = c.first; k < c.last; ++k) {
            whole_layer(l, k, h, n, pos, n);
            if (draft) tap(k, h, n, pos);
        }
    }
    // Positions [from, to) of a stage's window layers from one card's rings into the other's, by the card that `s` is of:
    // the last `cap` of them, which is all a ring holds.
    void ring_rows(const uint16_t* src, uint16_t* dst, int layers, int64_t from, int64_t to, cudaStream_t s) const {
        const int64_t row = kHeadDim * 2;
        for (int64_t p = std::max(from, to - cap), n; p < to; p += n) {
            const int64_t slot = p % cap;
            n = std::min(to - p, cap - slot);
            cells_copy(reinterpret_cast<const uint8_t*>(src) + slot * row, cap * row, reinterpret_cast<uint8_t*>(dst) + slot * row,
                       cap * row, n * row, 2 * layers, s);
        }
    }
    uint16_t* stage_rings(const Lane& own, const Lane& l) const {   // of a card's rings, the layers of the other card's stage
        return own.ring + (size_t) l.c->window_first * 2 * (size_t) cap * kHeadDim;
    }
    // Each card's copy of the other card's head, for its stage's layers, up to position p: the positions the copy lacks,
    // of the rings those a row from p on still reads, from the card that owns the head.
    void copies(int64_t p) {
        const int64_t reads = std::max<int64_t>(0, p - g.window);
        const bool kept = copied_from <= reads && reads <= copied;
        if (!kept) copied_from = reads;
        if (p > 0)
            for (int i : {1, 0}) {
                Lane& l = lanes[i];
                Lane& own = lanes[1 - i];
                check(cudaSetDevice(own.c->id));
                ring_rows(stage_rings(own, l), l.ring2, l.c->windows, kept ? copied : reads, p, own.st);
                if (l.far2) {
                    for (int j = 0; j < l.c->globals; ++j)
                        cells_copy(cells(own, l.c->global_first + j).cells + (size_t) copied * cell_stride, (int64_t) cell_stride,
                                   far_layer(l, j) + (size_t) copied * cell, (int64_t) cell, (int64_t) cell, p - copied, own.st);
                    continue;
                }
                const size_t stride = (size_t) l.c->globals * cell;
                cells_copy(own.cells + (size_t) copied * cell_stride + (size_t) l.c->global_first * cell, (int64_t) cell_stride,
                           l.cells2 + (size_t) copied * stride, (int64_t) stride, (int64_t) stride, p - copied, own.st);
            }
        each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
        copied = p;
    }
    // The other card's head of each stage's layers to the card that owns it: the positions [from, to).
    void hand_over(int64_t from, int64_t to) {
        for (int i : {1, 0}) {
            Lane& l = lanes[i];
            Lane& own = lanes[1 - i];
            check(cudaSetDevice(l.c->id));
            ring_rows(l.ring2, stage_rings(own, l), l.c->windows, from, to, l.st);
            if (l.far2) continue;
            const size_t stride = (size_t) l.c->globals * cell;
            cells_copy(l.cells2 + (size_t) from * stride, (int64_t) stride,
                       own.cells + (size_t) from * cell_stride + (size_t) l.c->global_first * cell, (int64_t) cell_stride,
                       (int64_t) stride, to - from, l.st);
        }
        each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
        if (m.far_copy_)
            each([&](Lane& own) {
                const Lane& l = lanes[1 - own.c->index];
                for (int j = 0; j < l.c->globals; ++j)
                    cells_copy(far_layer(l, j) + (size_t) from * cell, (int64_t) cell,
                               cells(own, l.c->global_first + j).cells + (size_t) from * cell_stride, (int64_t) cell_stride, (int64_t) cell,
                               to - from, own.st);
                check(cudaStreamSynchronize(own.st));
            });
    }
    // A prompt's rows from the session's position, in pieces through the two stages. --profile runs a piece's stages one
    // after the other: its stamps are read before the next piece's.
    void stages(const model::PrefillRequest& r) {
        const int32_t* ids = r.tokens;
        const int total = r.n_tokens;
        const int64_t p0 = at;
        copies(p0);
        clock = clocks[1].on() ? &clocks[1] : nullptr;
        const auto rows = [&, piece = piece_rows(g.gguf, total)](int i) { return std::min(piece, total - i); };
        int queued = 0, done = 0, sent = 0, read = 0;   // rows, and pieces
        const auto ahead = [&] {
            const int n = rows(queued);
            if (clock) clock->record(n);
            lower(ids + queued, n, p0 + queued, sent++ & 1);
            queued += n;
        };
        if (!clock) ahead();
        while (done < total) {
            const int n = rows(done);
            const int64_t pos = p0 + done;
            if (clock) ahead();
            upper(n, pos, read++ & 1);
            if (!clock && queued < total) ahead();
            check(cudaSetDevice(a.c->id));
            check(cudaStreamSynchronize(a.st));
            if (clock) {
                each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
                clock->collect(n, n, "granite muse_glimmer", kChunkEvery);
            }
            if (const int64_t from = std::max(tap_from, pos); draft && from < pos + n) draft->note(from, (int) (pos + n - from));
            done += n;
            if (r.progress) r.progress(done);
            if (r.stop && r.stop()) break;
        }
        each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
        check(cudaStreamSynchronize(handoff.st));
        hand_over(p0, p0 + done);
        at = copied = p0 + done;
        hw = std::max(hw, p0 + queued);
        copied_from = std::max(copied_from, p0 + queued - cap);
    }

    // The events of `turns` that card i records.
    template <class Fn>
    void turn_events(int i, Fn&& f) {
        for (cudaEvent_t& e : turns.stored[i]) f(e);
        for (cudaEvent_t& e : turns.passed[i]) f(e);
        for (auto& pair : turns.ended) f(pair[i]);
        if (i) f(turns.made);
        for (cudaEvent_t& e : i ? turns.landed : turns.taken) f(e);
    }
    // Layer k of a card's piece while the cards take the pieces in turn: its rows on the card, then their keys and values,
    // both shares', on the other one, whose next piece attends to them. A ring has the room: what the rows of a piece and of
    // the next take there, at most 2 * kPiece, no row of either reads. The drafter reads the layer where the piece is, and
    // its sum over the second card's follows.
    void turn_layer(Lane& l, int k, int n, int64_t pos, int parity) {
        const int i = l.c->index;
        const Lane& o = lanes[1 - i];
        const cudaStream_t over = turns.over[i];
        check(cudaSetDevice(l.c->id));
        l.due = twins[i].lane.due = turns.passed[1 - i][(size_t) k];
        whole_layer(l, k, l.h, n, pos, n);
        for (const cudaEvent_t e : turns.stored[i]) check(cudaStreamWaitEvent(over, e));
        const LayerWeights& w = l.c->layers[(size_t) k];
        if (w.sliding) {
            const size_t state = (size_t) w.state * 2 * (size_t) cap * kHeadDim;
            ring_rows(l.ring + state, o.ring2 + state, 1, pos, pos + n, over);
            ring_rows(l.ring2 + state, o.ring + state, 1, pos, pos + n, over);
        } else {
            const size_t row = (size_t) pos * cell_stride + (size_t) w.state * cell;
            const int64_t stride = (int64_t) cell_stride;
            cells_copy(l.cells + row, stride, o.cells2 + row, stride, (int64_t) cell, n, over);
            cells_copy(l.cells2 + row, stride, o.cells + row, stride, (int64_t) cell, n, over);
        }
        check(cudaEventRecord(turns.passed[i][(size_t) k], over));
        if (!draft) return;
        if (!i) return tap(k, l.h, n, pos);
        const int slot = draft->slot_of(k), first = (int) std::clamp<int64_t>(tap_from - pos, 0, n);
        if (slot < 0 || first == n) return;
        draft->tap_early(slot, l.h + (size_t) first * E, n - first, half_of(l.early, parity), l.st);
        mark(l, kContext);
        if (slot + 1 < draft->slots()) return;
        check(cudaEventRecord(turns.made, l.st));
        check(cudaStreamWaitEvent(over, turns.made));
        check(cudaStreamWaitEvent(over, turns.taken[parity]));   // the pair two before
        check(cudaMemcpyPeerAsync(half_of(a.early, parity), a.c->id, half_of(l.early, parity), l.c->id, (size_t) (n - first) * E * 4, over));
        check(cudaEventRecord(turns.landed[parity], over));
    }
    // A pair of pieces from position `pos` on: the first `n[0]` rows on the first card, the `n[1]` after them on the second.
    void turn_pair(const int32_t* ids, const float* image, const int (&n)[2], int64_t pos, int parity) {
        for (int i : {0, 1}) {
            Lane& l = lanes[i];
            const Card& c = *l.c;
            const size_t from = i ? (size_t) n[0] : 0;
            check(cudaSetDevice(c.id));
            mark(l, -1);
            if (image) {
                check(cudaMemcpyAsync(l.h, image + from * E, (size_t) n[i] * E * 4, cudaMemcpyHostToDevice, l.st));
            } else {
                check(cudaMemcpyAsync(l.tokens, ids + from, (size_t) n[i] * 4, cudaMemcpyHostToDevice, l.st));
                c.embd.rows(l.tokens, n[i], E, g.rms_eps, l.h, l.st);
            }
            residual_input(l.h, nullptr, nullptr, 0.f, c.layers[0].attn_norm, g.rms_eps, n[i], E, l.act_e, l.st, c.layers[0].attn_in.map);
            mark(l, kEmbed);
        }
        for (int k = 0; k < g.n_layers; ++k)
            for (int i : {0, 1}) turn_layer(lanes[i], k, n[i], i ? pos + n[0] : pos, parity);
        // the first card's stream holds the drafter's context, whose rows go in order
        const int64_t from = std::max(tap_from, pos + n[0]), to = pos + n[0] + n[1];
        check(cudaSetDevice(a.c->id));
        if (draft && from < to) {
            check(cudaStreamWaitEvent(a.st, turns.landed[parity]));
            draft->take_early(half_of(a.early, parity), (int) (to - from), a.st);
            draft->commit(from, (int) (to - from));
            check(cudaEventRecord(turns.taken[parity], a.st));
            mark(a, kContext);
        }
        for (int i : {0, 1}) {
            check(cudaSetDevice(lanes[i].c->id));
            check(cudaEventRecord(turns.ended[parity][i], lanes[i].st));
        }
        check(cudaSetDevice(a.c->id));
    }
    // A prompt's rows from the session's position, or a picture's (`image`, as forward() takes them), in pieces that the
    // cards take in turn, a pair ahead of the one that is waited for; --profile runs them pair by pair.
    void in_turns(const model::PrefillRequest& r, const float* image = nullptr) {
        struct Order {   // the lanes' events, for these rows alone
            Session& s;
            explicit Order(Session& session) : s(session) {
                for (int i : {0, 1}) s.lanes[i].stored = s.turns.stored[i][0], s.twins[i].lane.stored = s.turns.stored[i][1];
            }
            ~Order() {
                for (int i : {0, 1})
                    for (Lane* l : {&s.lanes[i], &s.twins[i].lane}) l->stored = l->due = nullptr;
            }
        };
        const int64_t p0 = at;
        copies(p0);
        clock = clocks[1].on() ? &clocks[1] : nullptr;
        const int total = r.n_tokens;
        const struct Dealt {
            Deal& deal;
            ~Dealt() { deal = {}; }
        } dealt{deal};
        deal = {p0, total, image || total < stages_from(false) ? kChunk : piece_rows(false, total)};
        const std::vector<TurnPair> pairs = turn_pairs(total, deal.piece);
        const auto note = [&](int64_t pos, int n) {
            if (const int64_t from = std::max(tap_from, pos); draft && from < pos + n) draft->note(from, (int) (pos + n - from));
        };
        int queued = 0, done = 0;
        bool stopped = false;
        {
            const Order order(*this);
            const size_t ahead = clock ? 0 : 1;
            for (size_t p = 0; done < queued || p < pairs.size(); ++p) {
                if (p < pairs.size()) {
                    const int n[2] = {pairs[p].first, pairs[p].second};
                    if (clock) clock->record(n[0] + n[1]);
                    turn_pair(r.tokens + queued, image ? image + (size_t) queued * E : nullptr, n, p0 + queued, (int) (p & 1));
                    queued += n[0] + n[1];
                }
                if (p < ahead) continue;
                const TurnPair& q = pairs[p - ahead];
                const int n = q.first + q.second;
                for (const cudaEvent_t e : turns.ended[(p - ahead) & 1]) check(cudaEventSynchronize(e));
                if (clock) {
                    each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
                    clock->collect(n, n, "granite muse_glimmer", kChunkEvery);
                }
                note(p0 + done, n);
                done += n;
                if (r.progress) r.progress(done);
                if ((stopped = r.stop && r.stop())) break;
            }
        }
        each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
        for (const cudaStream_t s : turns.over) check(cudaStreamSynchronize(s));
        at = copied = p0 + done;
        hw = std::max(hw, p0 + queued);
        copied_from = std::max(copied_from, p0 + queued - cap);
        if (draft && done < queued) {   // the pair ahead of a stop is in the drafter's context too
            note(p0 + done, queued - done);
            draft->rewind(p0 + done);
        }
        if (stopped || done == r.n_tokens) return;
        forward(r.tokens + done, r.n_tokens - done, false, nullptr, image ? image + (size_t) done * E : nullptr);
        if (r.progress) r.progress(r.n_tokens);
    }

    // `n` rows at the session's position; with `head`, the logits of every row of the window (n <= kRows). With `lists`,
    // the request's draws, each card leaves its half's candidates for them instead and the second card's go to the first:
    // a few hundred bytes a row over the link, where its half of the logits is 400 KB. With `image`, host rows [n][E]
    // stand in for the tokens' embeddings, as the release scatters a picture's rows over its normed token embeddings.
    void forward(const int32_t* ids, int n, bool head, const bk::SamplerParams* lists = nullptr, const float* image = nullptr) {
        clock = clocks[n > kRows].on() ? &clocks[n > kRows] : nullptr;
        if (clock) clock->record(n);
        each([&](Lane& l) {
            const Card& c = *l.c;
            mark(l, -1);
            int32_t* tokens = l.tokens;
            if (n <= kRows) {
                int32_t turn[2 + kRows] = {(int32_t) at, (int32_t) (l.before = l.exchanges)};   // pageable: read when the copy returns
                std::copy_n(ids, n, turn + 2);
                check(cudaMemcpyAsync(l.turn, turn, (size_t) (2 + n) * 4, cudaMemcpyHostToDevice, l.st));
                tokens = l.turn + 2;
            } else {
                check(cudaMemcpyAsync(tokens, ids, (size_t) n * 4, cudaMemcpyHostToDevice, l.st));
            }
            if (tree_rows) check(cudaMemcpyAsync(l.tree, tree_h.data(), tree_h.size() * 4, cudaMemcpyHostToDevice, l.st));
            if (image) check(cudaMemcpyAsync(l.h, image, (size_t) n * E * 4, cudaMemcpyHostToDevice, l.st));
            else c.embd.rows(tokens, n, E, g.rms_eps, l.h, l.st);
            residual_input(l.h, nullptr, nullptr, 0.f, c.layers[0].attn_norm, g.rms_eps, n, E, l.act_e, l.st, c.layers[0].attn_in.map);
            mark(l, kEmbed);
        });
        // the exchanges' buffers go by turns: a graph holds those of a window that starts at the first
        const bool window = head && n <= kRows && !clock && !((a.exchanges | lanes[1].exchanges) & 1);
        for (size_t s = 0; window && s < stops.size(); ++s) {
            each([&](Lane& l) {
                if (graphs && (graphs = run_graph(l, s, n))) return;
                run(l, s, n);
            });
            if (draft) tap(stops[s] - 1, a.h, n, at);
        }
        for (int k = 0; !window && k < g.n_layers; ++k) {
            if (!head && m.keys_only(k)) {
                each([&](Lane& l) {
                    const LayerWeights& w = l.c->layers[(size_t) k];
                    const WindowCache r = w.sliding ? ring(l, w.state) : WindowCache{};
                    const CellCache c = w.sliding ? CellCache{} : cells(l, w.state);
                    keys(l, w, w.sliding ? &r : nullptr, w.sliding ? nullptr : &c, n, at);
                });
                continue;
            }
            each([&](Lane& l) { attention(l, k, n); });
            each([&](Lane& l) { mlp(l, k, n); });
            if (draft) tap(k, a.h, n, at);
        }
        // the second card's half of the vocabulary lands in the first card's logits before the first card's stream ends,
        // or its lists in the first card's
        const int64_t half = V / 2;
        apart = 0;
        if (head) {
            const int own = bk::sampler_part_lists(V - (int) half);   // the second card's lists, after the first's
            list_len = lists ? bk::sampler_part_entries(*lists, V) : 0;
            const size_t entry = (size_t) list_len * 8;   // a list's bytes
            each([&](Lane& l) {
                product(l.c->head, l.act_e, n, l.logits, l.c->index ? half : V, l.st, g.output_mult, g.softcap);
                if (lists) {
                    if (l.c->index) bk::sample_part(l.logits, (size_t) half, n, V - (int) half, (int) half, V, *lists, l.lists, own, 0, l.st);
                    else bk::sample_part(l.logits, (size_t) V, n, (int) half, 0, V, *lists, l.lists, row_lists, 0, l.st);
                }
                if (l.c->index) {
                    if (lists)
                        check(cudaMemcpy2DAsync(a.lists + (size_t) (row_lists - own) * list_len * 2, (size_t) row_lists * entry, l.lists,
                                                (size_t) own * entry, (size_t) own * entry, (size_t) n, cudaMemcpyDefault, l.st));
                    else
                        check(cudaMemcpy2DAsync(logits + half, (size_t) V * 4, l.logits, (size_t) half * 4, (size_t) half * 4,
                                                (size_t) n, cudaMemcpyDefault, l.st));
                    check(cudaEventRecord(l.c->ready, l.st));
                } else {
                    check(cudaStreamWaitEvent(l.st, lanes[1].c->ready));
                }
                mark(l, kHead);
            });
            if (lists) apart = n;
        }
        if (const int64_t from = std::max(tap_from, at); draft && !tree_rows && from < at + n)
            draft->note(from, (int) (at + n - from));
        at += n;
        hw = std::max(hw, at);
        each([&](Lane& l) { check(cudaStreamSynchronize(l.st)); });
        if (words.aborted()) throw std::runtime_error("an exchange between the cards timed out");
        if (clock) clock->collect(n, n, "granite muse_glimmer", n > kRows ? kChunkEvery : kDecodeEvery);
        if (m.tp_check_) cards_agree(n);
    }
    // Whether a window's picks can come from the cards' lists (sampler.hpp, sample_part): a greedy request or a narrow
    // list, with no bias and no penalty, whose caller reads no row of logits with the picks. `sp` is then what the lists
    // are made by.
    bool lists_ok(const model::DecodeRequest& r, bk::SamplerParams& sp) const {
        if (biased || r.logits || (r.history && r.history_len > 0)) return false;
        sp = r.sampling ? *r.sampling : bk::SamplerParams{};
        if (!r.sampling) {
            sp.greedy = true;
            sp.temperature = 0;
        }
        sp.logit_bias = nullptr;
        return bk::sampler_parts_ok(sp, V);
    }
    // The picks of `n` rows of the last forward from its row `first`, by `sampling`.
    void pick_rows(int first, int n, int hist) {
        if (apart > 0)
            bk::sample_parts(a.lists + (size_t) first * row_lists * list_len * 2, row_lists, n, V, sampling, picks, st);
        else
            bk::sample_tokens(row(first), n, V, hist ? history : nullptr, hist, sampling, picks, st);
    }
    // A window's draws from its row `first` on, and how the drafter's next blocks pick their drafts. Speculative sampling
    // (sampler.hpp): for a sampled request on the narrow lists that gives no seed the drafter draws its drafts from its
    // own distribution, and a window of them keeps each by min(1, p / q), else draws the residual: the tokens are
    // distributed as the model's, and more drafts are kept than where the row's own draw must be the drafter's best
    // guess. Greedy requests, the wide lists and a request with its own seed keep the best guesses and the plain draws.
    // True when the request's drafts are drawn.
    bool draws_from(const model::DecodeRequest& r, int first) {
        sampling = r.sampling ? *r.sampling : bk::SamplerParams{};
        if (!r.sampling) {
            sampling.greedy = true;
            sampling.temperature = 0;
        }
        sampling.counter += (uint64_t) first;
        sampling.logit_bias = biased ? bias : nullptr;
        if (!draft) return false;
        const bool draws = !sampling.greedy && sampling.temperature > 0.0f && sampling.draw_drafts &&
                           bk::sampler_list_len(sampling.top_k, V) <= bk::kSamplerNarrowMax;
        draft->set_draw(draws ? sampling.temperature : 0.0f, sampling.seed);
        return draws;
    }
    // A window over the drafter's tree: the request's rows are the tree's first nodes, row t node t at position
    // r.pos + its depth, which reads its ancestors' keys and values (kernels.hpp, kTreeSlots) and draws at its depth, so
    // each row holds the bits a window whose rows are its path gives it. The kept path runs from the first row through
    // the nodes whose token is the pick of the node before. Its keys and values, and the rows the drafter reads, then go
    // where a window of those rows alone leaves them, and the session stands after them. False: the rows are not such a
    // tree and are read as a path, which keeps fewer drafts and never a wrong one. A request's penalties count over a
    // row's own tail, which a path's rows have.
    bool tree_window(const model::DecodeRequest& r) {
        const int N = r.n_tokens;
        if (!r.tree_accepted || !draft || !r.row_tokens || N < 3 || N > kRows || r.forced > 0 || r.guess || r.ahead ||
            (r.history && r.history_len > 0))
            return false;
        const bk::DraftTree* tr = draft->tree(r.tokens[0], r.pos);
        if (!tr || tr->n_nodes < N) return false;
        bool path = true;
        for (int t = 1; t < N; ++t) {
            if (tr->tokens[t] != r.tokens[t]) return false;
            path = path && tr->parent[t] == t - 1;
        }
        if (path) return false;
        int32_t* depth = tree_h.data() + (size_t) kRows * kTreeSlots;
        for (int t = 0; t < N; ++t) {
            int32_t* row = tree_h.data() + (size_t) t * kTreeSlots;
            row[0] = depth[t] = tr->depth[t];
            for (int u = t; u >= 0; u = tr->parent[u]) row[1 + tr->depth[u]] = u;
        }
        struct Rows {   // the forward's rows are the tree's until the window ends, however it ends
            bool& on;
            ~Rows() { on = false; }
        } rows{tree_rows = true};
        bk::SamplerParams sp;
        forward(r.tokens, N, true, lists_ok(r, sp) ? &sp : nullptr);
        draws_from(r, 0);
        sampling.draw_at = a.tree + (size_t) kRows * kTreeSlots;
        int32_t pick[kRows];
        pick_rows(0, N, 0);
        sampling.draw_at = nullptr;
        check(cudaMemcpyAsync(pick, picks, (size_t) N * 4, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));
        kept.len = 0;
        for (int cur = 0, next = 0; next >= 0; cur = next) {
            kept.row[kept.len] = cur;
            r.row_tokens[kept.len++] = pick[cur];
            next = -1;
            for (int c = cur + 1; c < N && next < 0; ++c)
                if (tr->parent[c] == cur && tr->tokens[c] == pick[cur]) next = c;
        }
        const int L = kept.len;
        if (kept.row[L - 1] != L - 1) {
            each([&](Lane& l) {
                tree_keep(l.ring, 2 * g.window_layers(), cap, l.cells, (int64_t) cell_stride, r.pos, kept, l.st);
            });
            draft->keep(kept.row, L);
        } else {
            kept.len = 0;   // the rows are in place
        }
        draft->commit(r.pos, L);
        draft->note(r.pos, L);
        at = r.pos + L;
        heads = L;
        skipped = 0;
        hist_len = 0;
        *r.tree_accepted = L - 1;
        if (r.next_token) *r.next_token = r.row_tokens[L - 1];
        if (r.logits) {
            check(cudaMemcpyAsync(r.logits, row(kept.len ? kept.row[L - 1] : L - 1), (size_t) V * 4, cudaMemcpyDeviceToHost, st));
            check(cudaStreamSynchronize(st));
        }
        return true;
    }
    // The last window's logits whole and, after a tree's, at the rows of its kept path, for a read of them by row.
    void settle() {
        if (apart > 0) {
            Lane& l = lanes[1];
            const int64_t half = V / 2;
            check(cudaSetDevice(l.c->id));
            check(cudaMemcpy2DAsync(logits + half, (size_t) V * 4, l.logits, (size_t) half * 4, (size_t) half * 4, (size_t) apart,
                                    cudaMemcpyDefault, l.st));
            check(cudaStreamSynchronize(l.st));
            check(cudaSetDevice(a.c->id));
            apart = 0;
        }
        for (int k = 1; k < kept.len; ++k)
            if (kept.row[k] != k)
                check(cudaMemcpyAsync(row(k), row(kept.row[k]), (size_t) V * 4, cudaMemcpyDeviceToDevice, st));
        kept.len = 0;
    }
    // --diag-tp-check, both cards synced: the last forward's rows of the residual and the scales of the head's input hold
    // the same bits on each card.
    void cards_agree(int n) {
        auto same = [&](const char* what, const void* p0, const void* p1, size_t bytes) {
            const void* p[2] = {p0, p1};
            for (int i : {1, 0}) {
                seen[i].resize(bytes);
                check(cudaSetDevice(lanes[i].c->id));
                check(cudaMemcpy(seen[i].data(), p[i], bytes, cudaMemcpyDeviceToHost));
            }
            const auto d = std::mismatch(seen[0].begin(), seen[0].end(), seen[1].begin()).first;
            if (d != seen[0].end())
                throw std::runtime_error(std::string("tensor parallelism: the cards' ") + what + " differ at byte " +
                                         std::to_string(d - seen[0].begin()) + " before position " + std::to_string(at));
        };
        same("residual rows", lanes[0].h, lanes[1].h, (size_t) n * E * 4);
        if (g.gguf) same("head input scales", lanes[0].act_e.iq.rec, lanes[1].act_e.iq.rec, iq_rec_bytes(n, E));
        else same("head input scales", lanes[0].act_e.act.scale, lanes[1].act_e.act.scale, (size_t) n * 4);
    }
    // Whether the rings still hold the window of position p.
    bool held(int64_t p) const { return p >= std::max<int64_t>(0, hw - slack); }
    // The session at `p` for `n` rows: where it is, a restart, or back over rows the rings still hold the window of.
    Result begin(const int32_t* ids, int n, int64_t p) {
        if (!ids || p < 0 || n <= 0 || p > m.ctx_ - n) return {Status::Refused, "invalid token range or context exhausted"};
        if (std::any_of(ids, ids + n, [&](int32_t t) { return t < 0 || t >= V; })) return {Status::Refused, "invalid token id"};
        if (p == 0) at = hw = 0;
        if (p < at && held(p)) at = p;
        if (at != p) return {Status::Refused, "restore the session's state before changing position"};
        copied = std::min(copied, at);
        if (draft) draft->rewind(p);
        return {};
    }
    float* row(int r) const { return logits + (size_t) r * (size_t) V; }

public:
    explicit Session(MuseModel& model)
        : m(model), g(m.pack_.geo), a(lanes[0]), st(m.cards[0].stream), E(g.n_embd), nh(g.n_head / 2), qd(nh * kHeadDim),
          hf(g.n_ff / 2), V(g.n_vocab), cap(ring_cap(g.window)), slack(cap - g.window), cell((size_t) kv_cell(g.kv_bits)) {
        layer_ring = 2 * (size_t) cap * kHeadDim * 2;
        ring_bytes = (size_t) g.window_layers() * layer_ring;
        cell_stride = (size_t) g.global_layers() * cell;
        const int devices[2] = {m.cards[0].id, m.cards[1].id};
        std::string err;
        if (!words.init(devices, err)) throw std::runtime_error(err);
        // the rotary frequencies, in the arithmetic the model computes them with
        float inv[kHeadDim / 2];
        for (int i = 0; i < kHeadDim / 2; ++i) inv[i] = 1.0f / std::pow(g.rope_base, (float) (2 * i) / (float) kHeadDim);
        for (int i : {0, 1}) {
            lanes[i].c = &m.cards[i];
            lanes[i].st = m.cards[i].stream;
        }
        row_lists = bk::sampler_part_lists(V / 2) + bk::sampler_part_lists(V - V / 2);
        each([&](Lane& l) {
            Card& c = *l.c;
            auto rows = [&](int64_t width) { return static_cast<float*>(c.alloc((size_t) kChunk * (size_t) width * 4)); };
            auto act = [&](int64_t K) { return Input::at(g.gguf, c.alloc(Input::bytes(g.gguf, kChunk, K)), kChunk, K); };
            l.h = rows(E);
            l.upd = rows(E);
            l.proj = rows(2 * qd + 2 * kHeadDim);
            l.q = rows(qd);
            l.att = rows(qd);
            l.part = static_cast<float*>(c.alloc(attn_scratch_floats() * 4));
            l.gu = rows(2 * hf);
            l.act_e = act(E);
            l.act_o = act(qd);
            l.act_d = act(hf);
            for (float*& r : l.recv) r = rows(E);
            l.tokens = static_cast<int32_t*>(c.alloc((size_t) kChunk * 4));
            l.turn = static_cast<int32_t*>(c.alloc((size_t) (2 + kRows) * 4));
            l.ring = static_cast<uint16_t*>(c.alloc(ring_bytes));
            l.ring2 = static_cast<uint16_t*>(c.alloc((size_t) c.windows * layer_ring));
            l.cells = static_cast<uint8_t*>(c.alloc(cell_stride * (size_t) m.ctx_));
            if (m.far_copy_) make_far(l);
            else l.cells2 = static_cast<uint8_t*>(c.alloc((size_t) c.globals * cell * (size_t) m.ctx_));
            if (m.early_taps()) l.early = static_cast<float*>(c.alloc((size_t) 2 * kPiece * (size_t) E * 4));
            l.inv_freq = static_cast<float*>(c.alloc(sizeof inv));
            check(cudaMemcpy(l.inv_freq, inv, sizeof inv, cudaMemcpyHostToDevice));
            l.tree = static_cast<int32_t*>(c.alloc((size_t) kRows * (kTreeSlots + 1) * 4));
            l.lists = static_cast<int32_t*>(
                c.alloc((size_t) kRows * (size_t) (c.index ? bk::sampler_part_lists(V - V / 2) : row_lists) * bk::kSamplerNarrowMax * 8));
            l.peak = static_cast<uint32_t*>(c.alloc((size_t) (kChunk + kPiece) * 4));   // a second stream's after them
            check(cudaMemset(l.peak, 0, (size_t) (kChunk + kPiece) * 4));
            l.meet = c.alloc(meet_bytes());
            check(cudaMemset(l.meet, 0, meet_bytes()));
            l.logits = static_cast<float*>(c.alloc((size_t) kRows * (size_t) (c.index ? V / 2 : V) * 4));
            Twin& t = twins[c.index];
            t.lane = l;
            t.lane.meet = nullptr;   // its launches run beside the card's own
            t.lane.proj += (size_t) kPiece * (2 * qd + 2 * kHeadDim);
            t.lane.q += (size_t) kPiece * qd;
            t.lane.att += (size_t) kPiece * qd;
            t.lane.gu += (size_t) kPiece * 2 * hf;
            t.lane.peak += kChunk;
            auto piece = [&](int64_t K) { return Input::at(g.gguf, c.alloc(Input::bytes(g.gguf, kPiece, K)), kPiece, K); };
            t.lane.act_o = piece(qd);
            t.lane.act_d = piece(hf);
            t.lane.part = static_cast<float*>(c.alloc(attn_scratch_floats() * 4));
            check(cudaStreamCreateWithFlags(&t.lane.st, cudaStreamNonBlocking));
            for (cudaEvent_t* e : {&t.fork, &t.join}) check(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
            if (m.turns_) {
                turns.passed[c.index].resize((size_t) g.n_layers);
                turn_events(c.index, [&](cudaEvent_t& e) { check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); });
                check(cudaStreamCreateWithFlags(&turns.over[c.index], cudaStreamNonBlocking));
            }
            if (!c.index) return;
            check(cudaStreamCreateWithFlags(&handoff.st, cudaStreamNonBlocking));
            for (int i : {0, 1})
                for (cudaEvent_t* e : {&handoff.made[i], &handoff.landed[i]}) check(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        });
        logits = a.logits;
        auto floats = [&](size_t count) { return static_cast<float*>(a.c->alloc(count * 4)); };
        bias = floats((size_t) V);
        mask = floats((size_t) V);
        lp = floats(bk::row_logprobs_scratch_floats(kRows, V) + (size_t) kRows * bk::kLogprobStride);
        picks = static_cast<int*>(a.c->alloc((size_t) kRows * 4));
        history = static_cast<int*>(a.c->alloc((size_t) kRows * model::kMostHistory * 4));
        if (m.draft_) draft = std::make_unique<Drafter>(m, lanes[1].st);
        for (int k = 0; k < g.n_layers; ++k)
            if (k + 1 == g.n_layers || (draft && draft->slot_of(k) >= 0)) stops.push_back(k + 1);
        for (Lane& l : lanes) l.graphs.assign(2 * kRows * stops.size(), nullptr);
        tree_h.assign((size_t) kRows * (kTreeSlots + 1), 0);
        if (core::diagnostics().profile)
            for (core::StageClock& c : clocks)
                if (!c.init({devices[0], devices[1]}, kStageNames, kStageWaits, kStamps, err)) throw std::runtime_error(err);
    }
    ~Session() override {
        for (core::StageClock& c : clocks)
            if (c.on()) c.report("granite muse_glimmer");
        for (Lane& l : lanes) {
            if (cudaSetDevice(l.c->id) != cudaSuccess) continue;
            cudaStreamSynchronize(l.st);
            for (cudaGraphExec_t graph : l.graphs)
                if (graph) cudaGraphExecDestroy(graph);
            Twin& t = twins[l.c->index];
            if (t.lane.st) cudaStreamSynchronize(t.lane.st);
            if (l.stage.copies) cudaStreamSynchronize(static_cast<cudaStream_t>(l.stage.copies));   // it reads history_ram
            for (void* e : {l.stage.landed[0], l.stage.landed[1], l.stage.spent[0], l.stage.spent[1]})
                if (e) cudaEventDestroy(static_cast<cudaEvent_t>(e));
            if (l.stage.copies) cudaStreamDestroy(static_cast<cudaStream_t>(l.stage.copies));
            for (cudaEvent_t e : {t.fork, t.join})
                if (e) cudaEventDestroy(e);
            if (const cudaStream_t over = turns.over[l.c->index]) {
                cudaStreamSynchronize(over);
                cudaStreamDestroy(over);
            }
            turn_events(l.c->index, [](cudaEvent_t& e) {
                if (e) cudaEventDestroy(e);
            });
            if (l.c->index) {
                if (handoff.st) cudaStreamSynchronize(handoff.st);
                for (cudaEvent_t e : {handoff.made[0], handoff.made[1], handoff.landed[0], handoff.landed[1]})
                    if (e) cudaEventDestroy(e);
                if (handoff.st) cudaStreamDestroy(handoff.st);
            }
            if (t.lane.st && t.lane.st != l.st) cudaStreamDestroy(t.lane.st);
        }
        for (void* p : history_ram) cudaFreeHost(p);
    }
    // `bytes` of mapped host memory for a card's BasinKV.
    uint8_t* pin(const Card& c, size_t bytes) {
        bool known = false;
        const uint64_t budget = platform::ram_budget(&known);
        if (known && bytes > budget)
            throw std::runtime_error("BasinKV needs " + std::to_string(bytes >> 20) + " MiB of pinned RAM a card, only " +
                                     std::to_string(budget >> 20) + " MiB available after the RAM reserve");
        void* mapped = nullptr;
        if (cudaHostAlloc(&history_ram[c.index], bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&mapped, history_ram[c.index], 0) != cudaSuccess)
            throw std::runtime_error("cannot pin BasinKV's " + std::to_string(bytes >> 20) + " MiB of host memory");
        return static_cast<uint8_t*>(mapped);
    }
    void make_stage(Lane& l) {
        BasinStage& s = l.stage;
        s.bits = g.kv_bits;
        for (uint8_t*& x : s.buffer) x = static_cast<uint8_t*>(l.c->alloc((size_t) BasinStage::kTiles * (size_t) BasinStage::tile_bytes(g.kv_bits)));
        s.sums = static_cast<float*>(l.c->alloc(basin_sums_floats() * 4));
        cudaStream_t copies = nullptr;
        check(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
        s.copies = copies;
        for (void** e : {&s.landed[0], &s.landed[1], &s.spent[0], &s.spent[1]})
            check(cudaEventCreateWithFlags(reinterpret_cast<cudaEvent_t*>(e), cudaEventDisableTiming));
    }
    // --kv basinkv: the pinned copy of the other card's head for this card's stage.
    void make_far(Lane& l) {
        far_ctx = (m.ctx_ + kBasinTile - 1) / kBasinTile * kBasinTile;
        const size_t bytes = (size_t) l.c->globals * (size_t) far_ctx * cell;
        l.far2 = pin(*l.c, bytes);
        make_stage(l);
        log::info("granite muse_glimmer", "BasinKV CUDA%d: the other card's head of %d layers, %zu MiB, in pinned RAM", l.c->id,
                  l.c->globals, bytes >> 20);
    }

    int prompt_tail_rows() const override { return kRows; }
    // the drafter's block capped by --spec; without one, the windows the prompt-lookup drafts fill
    int max_window() const override { return draft ? std::clamp(m.spec_, 1, kRows) : kRows; }
    bool copy_drafts() const override { return true; }
    double once_ms() const override { return once; }
    Result draft_begin(int32_t anchor, int64_t pos, int n) override try {
        if (!draft) return {Status::NotImplemented, "this start has no drafter"};
        check(cudaSetDevice(a.c->id));
        return draft->begin(anchor, pos, n, st);
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override {
        n = 0;
        if (!draft) return {Status::NotImplemented, "this start has no drafter"};
        return draft->end(ids, conf, max_n, n, st);
    }
    bool drafts_drawn() const override { return draft && draft->drawn(); }
    int draft_tree(int32_t* ids, int32_t* parent, float* chance, int max_n) override {
        const bk::DraftTree* tr = draft ? draft->last_tree() : nullptr;
        if (!tr) return 0;
        const int n = std::min(tr->n_nodes - 1, max_n);
        for (int i = 0; i < n; ++i) {
            ids[i] = tr->tokens[i + 1];
            parent[i] = tr->parent[i + 1] - 1;
            chance[i] = tr->chance[i + 1];
        }
        return std::max(n, 0);
    }
    bool takes_guess() const override { return true; }
    bool reads_ahead() const override { return true; }
    uint64_t edit_identity() const override {
        const std::vector<float>& e = m.edit_.data;
        return e.empty() ? 0 : core::conversation_store_hash(e.data(), e.size() * sizeof(float), 0);
    }
    bool goes_back_to(int64_t p) const override { return p == at || (p >= 0 && p < at && held(p)); }

    Result prefill_chunk(const model::PrefillRequest& r) override try {
        if (Result z = begin(r.tokens, r.n_tokens, r.pos); !z.ok()) return z;
        tap_from = r.pos + r.n_tokens - g.draft.window;   // the positions a block after the prompt can reach
        if (m.turns_ && r.n_tokens >= kTurnsFrom) {
            in_turns(r);
            return {};
        }
        if (!m.turns_ && r.n_tokens >= stages_from(g.gguf)) {
            stages(r);
            return {};
        }
        for (int i = 0; i < r.n_tokens; i += kChunk) {
            const int n = std::min(kChunk, r.n_tokens - i);
            forward(r.tokens + i, n, false);
            if (r.progress) r.progress(i + n);
            if (r.stop && r.stop()) break;
        }
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }

    // ---- pictures: the encoder's rows on the first card (--vision), or rows from outside (--vision-external)
    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override try {
        if (!m.encoder.staged()) return {Status::Refused, "start muse_glimmer with --vision to encode pictures"};
        check(cudaSetDevice(a.c->id));
        grid = {};
        std::string err;
        if (!m.encoder.encode(data, bytes, rows, n_rows, err)) return {Status::Error, "muse_glimmer: " + err};
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    void images_done() override { m.encoder.release(); }
    // A picture's rows at positions pos..: the token there is <|patch|>, the rows the embeddings, a prompt chunk at a time.
    Result prefill_embeddings(const float* rows, int n, int64_t pos, model::ImageGrid) override try {
        if (!rows || n < 1) return {Status::Refused, "muse_glimmer: no picture rows"};
        const std::vector<int32_t> pads((size_t) n, g.image_token);
        if (Result z = begin(pads.data(), n, pos); !z.ok()) return z;
        tap_from = pos + n - g.draft.window;
        if (m.turns_ && n >= kTurnsFrom) {
            model::PrefillRequest r;
            r.tokens = pads.data();
            r.n_tokens = n;
            r.pos = pos;
            in_turns(r, rows);
            return {};
        }
        for (int i = 0; i < n; i += kChunk) forward(pads.data() + i, std::min(kChunk, n - i), false, nullptr, rows + (size_t) i * E);
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }

    Result decode_window(const model::DecodeRequest& r) override try {
        once = 0;
        if (r.ahead && r.n_tokens > kRows) return {Status::Refused, "more rows read ahead than a window holds"};
        if (r.history && r.history_len > model::kMostHistory) return {Status::Refused, "the penalties look back over more tokens than a session holds"};
        if (Result z = begin(r.tokens, r.n_tokens, r.pos); !z.ok()) return z;
        tap_from = 0;
        heads = 0;
        kept.len = 0;
        if (tree_window(r)) return {};
        for (int i = 0; i < r.n_tokens; i += kRows) {
            const int n = std::min(kRows, r.n_tokens - i);
            const bool last = i + n == r.n_tokens;
            const int skip = std::clamp(r.forced - i, 0, n - 1);
            const int drawn = r.row_tokens ? n - skip : last && (r.next_token || r.logits) ? 1 : 0;
            bk::SamplerParams sp;
            forward(r.tokens + i, n, drawn > 0, drawn > 0 && lists_ok(r, sp) ? &sp : nullptr);
            heads = drawn;
            if (!heads) continue;
            skipped = n - heads;
            if (draws_from(r, i + skipped) && r.drawn_drafts && draft->drawn() && i == 0 && skipped == 0 && heads > 1) {
                sampling.drafts = draft->drafts();
                sampling.q_ids = draft->proposal_ids();
                sampling.q_p = draft->proposal();
                sampling.q_n = draft->candidates();
                sampling.n_drawn = heads - 1;
            }
            hist_len = r.history ? r.history_len : 0;
            if (hist_len > 0) {
                const size_t bytes = (size_t) hist_len * heads * 4;
                check(cudaMemcpyAsync(history, r.history + (size_t) (i + skipped) * hist_len, bytes, cudaMemcpyHostToDevice, st));
            }
            pick_rows(skipped, heads, hist_len);
            if (r.row_tokens) check(cudaMemcpyAsync(r.row_tokens + i + skipped, picks, (size_t) heads * 4, cudaMemcpyDeviceToHost, st));
            if (last && r.next_token) check(cudaMemcpyAsync(r.next_token, picks + heads - 1, 4, cudaMemcpyDeviceToHost, st));
            if (last && r.logits) check(cudaMemcpyAsync(r.logits, row(n - 1), (size_t) V * 4, cudaMemcpyDeviceToHost, st));
            check(cudaStreamSynchronize(st));
        }
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }

    Result set_logit_bias(const float* src) override try {
        biased = src != nullptr;
        if (!src) return {};
        check(cudaSetDevice(a.c->id));
        check(cudaMemcpyAsync(bias, src, (size_t) V * 4, cudaMemcpyHostToDevice, st));   // on the stream that reads it
        check(cudaStreamSynchronize(st));
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    Result resample_row(int r, const float* src, int32_t& token) override try {
        if (r < skipped || r >= skipped + heads) return {Status::Error, "no logits for row"};
        settle();
        bk::SamplerParams sp = sampling;
        sp.counter += (uint64_t) (r - skipped);
        sp.n_drawn = 0;   // the row is drawn again, whatever its draft was
        if (src) {
            check(cudaMemcpyAsync(mask, src, (size_t) V * 4, cudaMemcpyHostToDevice, st));
            sp.logit_bias = mask;
        }
        bk::sample_tokens(row(r), 1, V, hist_len ? history + (size_t) (r - skipped) * hist_len : nullptr, hist_len, sp, picks, st);
        check(cudaMemcpyAsync(&token, picks, 4, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    Result copy_logits(int r, float* out) override try {
        if (r < skipped || r >= skipped + heads) return {Status::Error, "no logits for row"};
        settle();
        check(cudaStreamSynchronize(st));
        check(cudaMemcpy(out, row(r), (size_t) V * 4, cudaMemcpyDeviceToHost));
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    Result row_logprobs(int r, int n, const int32_t* ids, int top, float* out) override try {
        if (r < skipped || n < 1 || r + n > skipped + heads || top < 0 || top > bk::kLogprobMaxTop)
            return {Status::Error, "invalid logprob range"};
        settle();
        check(cudaMemcpyAsync(picks, ids, (size_t) n * 4, cudaMemcpyHostToDevice, st));
        float* dest = lp + bk::row_logprobs_scratch_floats(n, V);
        bk::row_logprobs(row(r), n, V, picks, top, dest, lp, st);
        check(cudaMemcpyAsync(out, dest, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }

    // ---- conversations: the window layers' rings by checkpoint, the global layers' cells by position
    size_t running_bytes() const override { return 2 * ring_bytes; }
    Result running_state(int64_t p, bool save, core::RunningState& r) override try {
        if (save && p >= 0 && p < at && held(p)) at = p;   // the rows past a checkpoint's position are dropped
        if (p < 0 || p > m.ctx_ || (save && p != at)) return {Status::Error, "invalid checkpoint position"};
        r.regions = {{lanes[0].ring, ring_bytes}};
        r.stream = lanes[0].st;
        r.peer_regions = {{lanes[1].ring, ring_bytes}};
        r.peer_stream = lanes[1].st;
        r.peer_device = lanes[1].c->id;
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    // The rings hold the window of `p` and nothing known of the positions before it.
    Result running_restored(int64_t p, const uint8_t*) override {
        at = p;
        copied = std::min(copied, p);
        copied_from = p;   // the copies of the rings are not the checkpoint's
        hw = p + slack;
        heads = 0;
        if (draft) draft->forget(p);
        return {};
    }
    size_t cells_bytes(int64_t p) const override { return 2 * (size_t) p * cell_stride; }
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t p) override try {
        if (p < 0 || p > at) return {Status::Error, "invalid cache position"};
        kv.clear();
        bool ok = true;
        for (int i : {1, 0}) {
            check(cudaSetDevice(lanes[i].c->id));
            check(cudaStreamSynchronize(lanes[i].st));   // a tree's kept rows may still be moving
            kv.emplace_back();
            core::ConversationKv& k = kv.back();
            k.format = kCellFormat + i;
            k.cells = p;
            k.page_size = 1;
            k.head_dim = (int64_t) cell_stride;
            k.k.resize_for_overwrite((size_t) p * cell_stride);
            ok = ok && k.k.visit(0, k.k.size(), [&](auto* out, size_t n, size_t off) {
                return cudaMemcpy(out, lanes[i].cells + off, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        }
        if (!ok) return {Status::Error, "cache save failed"};
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t p) override try {
        if (p < 0 || p > m.ctx_) return {Status::Error, "incompatible cache"};
        if (kv.size() != 2 || kv[0].format == kv[1].format) return {Status::Error, "incompatible cache"};
        bool ok = true;
        for (const core::ConversationKv& k : kv) {
            const int i = k.format - kCellFormat;
            if ((i != 0 && i != 1) || k.cells != p || k.head_dim != (int64_t) cell_stride || k.k.size() < (size_t) p * cell_stride)
                return {Status::Error, "incompatible cache"};
            check(cudaSetDevice(lanes[i].c->id));
            check(cudaStreamSynchronize(lanes[i].st));
            ok = ok && k.k.visit(0, (size_t) p * cell_stride, [&](auto* in, size_t n, size_t off) {
                return cudaMemcpy(lanes[i].cells + off, in, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
            check(cudaDeviceSynchronize());   // a lane's stream does not wait for a copy that is still landing
        }
        check(cudaSetDevice(a.c->id));
        copied = 0;
        if (!ok) return {Status::Error, "cache restore failed"};
        return {};
    } catch (const std::exception& e) {
        return {Status::Error, e.what()};
    }
    int64_t kv_bytes() const override {
        return (int64_t) (ring_bytes + cell_stride * (size_t) m.ctx_);
    }
    std::string info_words() const override {   // a dense model has no experts
        return std::string("kv=") + (m.far_copy_ ? "basinkv" : g.kv_bits == 8 ? "int8" : "int4") + " " + program::spill_words({});
    }
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(MuseModel& m) { return std::make_unique<Session>(m); }

}  // namespace granite::models::muse_glimmer
