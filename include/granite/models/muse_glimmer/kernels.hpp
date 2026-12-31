// include/granite/models/muse_glimmer/kernels.hpp - the Muse Glimmer kernels: the products over the release's 4-bit
// weights and int8 activations on the 4-bit tensor cores, the activation quantizers with the norms that feed them, the
// attention's preparation and its two caches (an FP16 window ring, a 4-bit cache of every position).
//
// The model is trained with this arithmetic and the kernels keep it: a weight is (code + offset) * scale with a code
// 0..15 and an FP16 scale and offset per 256 weights of a row; a product's input is each token's values rounded to int8
// by one FP16 scale (the token's largest magnitude over 127); a global layer's keys and values are 4-bit codes with an
// FP16 scale and offset per 32 values.
//
// Activations are fp32 rows ([rows][width], row-major) and every pointer device memory unless a comment says otherwise.
// A row's result never depends on how many rows share its call or where it sits among them, but for the attention of
// a chunk (window_attn) and a chunk's products over a GGUF's blocks (iq_rows). `stream` may be null.
#pragma once

#include "granite/kernels/dense_ops.hpp"
#include "granite/kernels/peer_exchange.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace granite::models::muse_glimmer {

constexpr int kRows = 16;        ///< rows of a decode window
constexpr int kChunk = 2048;     ///< rows of a prompt chunk
constexpr int kHeadDim = 128;    ///< an attention head's width
constexpr int kWGroup = 256;     ///< weights a scale and an offset cover
constexpr int kKvGroup = 32;     ///< cache values a scale and an offset cover
/// A global layer's cache cell of one head: the key's codes (two a byte, the even value low), its four groups' words
/// (the scale's FP16 bits below the offset's), then the value's the same way.
constexpr int kKvCodes = kHeadDim / 2, kKvWords = kHeadDim / kKvGroup * 4;
constexpr int kKvCell = 2 * (kKvCodes + kKvWords);
/// The same of a cell of `bits` a value. 4: the one above, which the INT4 release is trained with. 8: the codes are
/// signed bytes and a group's word is its FP32 scale, its largest magnitude over 127 (a GGUF, trained with neither).
template <int BITS> constexpr int kPartOf = kHeadDim * BITS / 8 + kKvWords;   ///< the key's or the value's bytes
template <int BITS> constexpr int kCellOf = 2 * kPartOf<BITS>;
constexpr int kv_cell(int bits) { return bits == 8 ? kCellOf<8> : kCellOf<4>; }

/// A card's share of a projection [rows][K]: the codes in the order the tensor cores take a 16-row operand
/// ([rows / 16][K / 64][32][4] words) and a word per group and row beside them ([rows / 16][K / 256][8][2]), as the pack
/// holds them (tools/convert/checkpoint_muse_glimmer.py).
struct Fq4 {
    const uint32_t* w = nullptr;
    const uint32_t* s = nullptr;
    int64_t rows = 0, K = 0;
};

/// A call's activations as the products read them. Tokens go in tiles of 8; a call's tokens are padded with zero
/// tokens to act_tokens().
///   frag  [tiles][K / 64][32][4] words: lane 4 j + t holds token j's values from column 8 t and from column 32 + 8 t
///         of the step, their high nibbles (value >> 4) as two words, then their low nibbles (value & 15)
///   sum   [tiles][K / 256][8]: token j's sum of the group's values
///   scale [tokens]
///   low   null, or the call's values hold 16 bits: frag is then their high byte and low their low byte, laid out as
///         frag (the byte's high nibbles as two words, then its low ones)
struct Act {
    uint32_t* frag = nullptr;
    float* sum = nullptr;
    float* scale = nullptr;
    uint32_t* low = nullptr;
};
/// The tokens a call of T tokens is padded to: the products take 8, 16, 32, 64, 128, 192 or blocks of 128.
inline int64_t act_tokens(int64_t T) {
    return T <= 8 ? 8 : T <= 16 ? 16 : T <= 32 ? 32 : T <= 192 ? (T + 63) / 64 * 64 : (T + 127) / 128 * 128;
}
inline size_t act_frag_bytes(int64_t T, int64_t K) { return (size_t) act_tokens(T) * (size_t) K; }
inline size_t act_sum_bytes(int64_t T, int64_t K) { return (size_t) act_tokens(T) * (size_t) (K / kWGroup) * 4; }

/// A weight in GGUF blocks, each tile of 16 rows and 256 columns in the order the products' lanes read it
/// (tools/convert/iq_frag.py). `type` is the order's number, GGUF's of the type or one of the pack's own
/// (granite/kernels/iq_tile.cuh).
struct Iq {
    const uint8_t* w = nullptr;
    int type = 0;
    int64_t rows = 0, K = 0;
    const uint16_t* apart = nullptr;   ///< its columns apart (below), or null: [tiles][kIqApart / 16][32 lanes][8] FP16
};
size_t iq_bytes(int type, int64_t rows, int64_t K);

/// Columns apart. The largest values of an input stand in the same few columns whatever the token, and they set the step
/// of those beside them. A chunk's products (T > 16) over weights with `apart` read kIqApart of the input's columns as
/// FP16 values against FP16 weights, and the int8 ones, zero in those columns, have a step a 128 columns and no
/// multiples. A window's products read every column in int8, with the same weights.
/// The rounding takes the columns as a map [K / 8]: the low byte's bit i is column 8 j + i, the high byte how many of
/// them stand before column 8 j.
constexpr int kIqApart = 64;
inline size_t iq_apart_bytes(int64_t rows) { return (size_t) rows * kIqApart * 2; }
/// columns [kIqApart], ascending -> the map; it throws where they are not.
std::vector<uint16_t> iq_apart_map(const int32_t* columns, int64_t K);
/// Fills w[i].apart of up to four weights over one input from their blocks, on the current card; it waits for the stream.
void iq_apart_fill(const Iq* w, int parts, const int32_t* columns, void* stream);

/// A call's activations for iq_rows: int8 with a step a group of 256 columns and a multiple of it, 1 to 15, each 32.
/// Tokens go in tiles of 8, padded with zeros to iq_act_tokens().
///   frag [tiles][K / 64][32][4] words: lane 4 j + t holds token j's columns 8 t .. 8 t + 7 of the 64, then of the 32 on
///   rec  [tiles][K / 256][8][2]: the group's step (fp32) and its eight multiples, 4 bits each
///   sums [tiles][K / 256][8][16]: the sum of each 16 columns' values by their multiple
/// With columns apart rec holds the steps of the group's two halves, and
///   apart [tiles][kIqApart / 32][32][8]: FP16, lane 4 j + t token j's columns 2 t, 2 t + 1, 2 t + 8 and 2 t + 9 of the
///         first 16 of 32, then of the next
struct IqAct {
    uint32_t* frag = nullptr;
    uint32_t* rec = nullptr;
    int16_t* sums = nullptr;
    uint16_t* apart = nullptr;
};
constexpr int kIqGroups = 40;    ///< groups of 256 columns the widest input of iq_rows has
/// The products take 8 tokens, 16 or blocks of 128.
constexpr int64_t iq_act_tokens(int64_t T) { return T <= 8 ? 8 : T <= 16 ? 16 : (T + 127) / 128 * 128; }
inline size_t iq_frag_bytes(int64_t T, int64_t K) { return (size_t) iq_act_tokens(T) * (size_t) K; }
inline size_t iq_rec_bytes(int64_t T, int64_t K) { return (size_t) iq_act_tokens(T) * (size_t) (K / kWGroup) * 8; }
inline size_t iq_sums_bytes(int64_t T, int64_t K) { return (size_t) iq_act_tokens(T) * (size_t) (K / kWGroup) * 32; }

/// x's rows (`ld` floats apart) rounded into `a`. `map`: the products' weights have columns apart, here and below; a
/// window's rows do not read it.
void iq_act(const float* x, int64_t ld, int64_t T, int64_t K, const IqAct& a, void* stream, const uint16_t* map = nullptr);
/// residual_norm_quant, gate_quant and swiglu_quant with their values rounded for iq_rows, and embed_rows over an embedding
/// held as BF16 [vocab][E]. `edit` is aligned to four floats.
void iq_residual(float* h, const float* upd, const float* post_gain, float post_eps, const float* gain, float eps, int64_t T,
                 int64_t E, const IqAct& a, void* stream, const float* edit = nullptr, float edit_s = 0,
                 const uint16_t* map = nullptr);
void iq_gate(const float* att, const float* gate, int64_t ld, int64_t T, int64_t n, const IqAct& a, void* stream,
             const uint16_t* map = nullptr);
void iq_swiglu(const float* gu, int64_t ld, int64_t T, int64_t n, const IqAct& a, void* stream);
void embed_bf16(const uint16_t* rows, const int32_t* tokens, int64_t T, int64_t E, float eps, float* h, void* stream, bool norm = true);
/// y[t] = w a[t] for up to four weights over one input, their rows one after the other (rows of y `ld` floats apart, 0: all
/// of w's); cap > 0: cap * tanh(y * mult / cap). All the weights have columns apart or none has, and `a` was rounded with
/// their map.
void iq_rows(const Iq* w, int parts, const IqAct& a, int64_t T, float* y, int64_t ld, void* stream, float mult = 1.0f, float cap = 0.0f);

/// h[t] = rms_norm of token tokens[t]'s embedding row, its weights rounded to BF16 as the model holds them (no gain).
/// codes [vocab][E / 2] (the even column low), scale and offset [vocab][E / 256] FP16. `norm` false: the row as held.
void embed_rows(const uint8_t* codes, const uint16_t* scale, const uint16_t* offset, const int32_t* tokens, int64_t T,
                int64_t E, float eps, float* h, void* stream, bool norm = true);

/// The other card's part of a window's update, on its way over the link: fq4_rows on that card sends it to `recv`. The
/// kernel that adds it tells the other card that this card's part is out, `count` being this exchange's among the card's,
/// one more than the last, and `sent` the card's own count (peer_exchange.hpp), and waits. Both cards launch one.
struct PeerPart {
    const void* recv = nullptr;
    granite::kernels::Exchange x;
    uint32_t* sent = nullptr;
    uint32_t count = 0;
    const uint32_t* base = nullptr;   ///< not null: the count is `count` past what the card's memory holds here
};

/// A window's rows dealt to several blocks each: what residual_norm_quant (with `link`), gate_quant and
/// swiglu_quant take as `meet`, where a row's blocks meet: meet_bytes() of the card's memory, zeroed once and then theirs.
/// The bits are those of a call without it, which a card that cannot hold a call's blocks at once makes instead. The blocks
/// of a call wait for each other, so no two streams of a card may run such calls at the same time.
constexpr size_t meet_bytes() { return (size_t) kRows * 512 + 16; }

/// The step between two sublayers, a block a token: h[t] += rms_norm(upd[t], post_eps) * post_gain (upd null: h stays),
/// then the next product's input rms_norm(h[t], eps) * gain rounded to int8 into `act`.
/// `other` (of rows of the model's width): the update is upd + other, each rounded to FP16, the bits pair_sum_half_local
/// leaves of two parts on one card. `link`: the same of a part from the other card, for a window (T <= kRows).
/// A linked edit uses several blocks only when its inputs and residual are aligned to four floats.
void residual_norm_quant(float* h, const float* upd, const float* post_gain, float post_eps, const float* gain, float eps,
                         int64_t T, int64_t E, const Act& act, void* stream, const float* edit = nullptr, float edit_s = 0,
                         const float* other = nullptr, const PeerPart& link = {}, void* meet = nullptr);

/// x's rows (`ld` floats apart) rounded to 16 bits, each by its own largest magnitude over 32767, into a 16-bit `act`:
/// the input of a product whose weights were trained over floating point rows.
void wide_rows(const float* x, int64_t ld, int64_t T, int64_t K, const Act& act, void* stream);
/// The rows silu(gu[t][i]) * gu[t][n + i], i < n (gu's rows `ld` apart), rounded as wide_rows.
void swiglu_wide(const float* gu, int64_t ld, int64_t T, int64_t n, const Act& act, void* stream);

/// y[t][r] = scale[t] * sum over groups of s[r][g] * (codes[r][g] . a[t][g] + offset[r][g] * sum[t][g]), exact integer
/// dots (of int8 values, or of a 16-bit call's); y's rows `ld` floats apart (0: w.rows). cap > 0:
/// y = cap * tanh(y * mult / cap) (the head's soft cap). `peer`: a window's (T <= kRows) values also go to the other
/// card's memory there, rounded to FP16, for its PeerPart or add_part: window_bytes(T, w.rows).
void fq4_rows(const Fq4& w, const Act& a, int64_t T, float* y, int64_t ld, void* stream, float mult = 1.0f, float cap = 0.0f,
              void* peer = nullptr);
/// The two steps of a chunk's MLP input, fq4_rows then swiglu_quant, with nothing in memory between them but the values:
/// y[t] = silu(g) * v of w's rows, the first half of them g and the second v, w.rows / 2 floats a token, and each token's
/// largest magnitude in peak[t] (T zeros before the call). peak_quant then rounds y into `act` and leaves peak zero again.
/// The bits are the two steps'. False, and nothing done, for a call or a share it has no kernel for.
bool fq4_swiglu(const Fq4& w, const Act& a, int64_t T, float* y, uint32_t* peak, void* stream);
void peak_quant(const float* x, int64_t T, int64_t n, uint32_t* peak, const Act& act, void* stream);
/// fq4_rows of a chunk as a card's part of a sum of two: y [T][w.rows] FP16, the rounding of a part that crosses the link.
/// residual_sum_quant takes two such parts where residual_norm_quant takes the update, one card's own and `other`; its
/// bits are residual_norm_quant's over the two products' floats. Only for a chunk that halves_rows says yes to.
inline bool halves_rows(int64_t T) { return T > 0 && act_tokens(T) % 128 == 0; }
void fq4_halves(const Fq4& w, const Act& a, int64_t T, uint16_t* y, void* stream);
void residual_sum_quant(float* h, const uint16_t* part, const uint16_t* other, const float* post_gain, float post_eps,
                        const float* gain, float eps, int64_t T, int64_t E, const Act& act, void* stream,
                        const float* edit = nullptr, float edit_s = 0);
/// residual_norm_quant of a window (with `link` and `meet`, which it needs, and no `edit`) and fq4_rows of `w` over the `act` it
/// leaves, y's rows w.rows apart, in one launch: the bits are theirs. The blocks of the call wait for each other, as `meet` says.
/// False, and nothing done: a call it has no kernel for, or a card that cannot hold its blocks at once.
bool norm_rows(float* h, const float* upd, const float* post_gain, float post_eps, const float* gain, float eps, int64_t T, int64_t E,
               const Act& act, const PeerPart& link, void* meet, const Fq4& w, float* y, void* stream);
inline size_t window_bytes(int64_t T, int64_t rows) { return (size_t) act_tokens(T) * (size_t) rows * 2; }
/// y [T][rows] += a window's part (T <= kRows) that fq4_rows on the other card sent here; the caller waited for it.
void add_part(float* y, int64_t rows, int64_t T, const void* part, void* stream);

/// y[t][n] = x[t] . w[n] for a block's rows (T <= 16; x rows `ld` floats apart, y rows `ld_y`) against BF16 rows
/// w [N][K], on the tensor cores with x rounded to BF16: the drafter's small projections. A row's sums are the same
/// whatever the other rows hold. N a multiple of 16, K of 256. `w` is in the product's order (bf16_pack); `frag` is
/// K * 32 bytes of scratch for the rows rounded once. Two launches.
void bf16_rows(const float* x, int64_t ld, int64_t T, int64_t K, const uint32_t* w, int64_t N, float* y, int64_t ld_y,
               uint32_t* frag, void* stream);
/// BF16 rows w [N][K] into the order bf16_rows reads them, N * K * 2 bytes at `packed` (not `w`): by 16 outputs and
/// 16 columns, a thread's two pairs of each of its two outputs together, so a warp's step is one line of loads.
void bf16_pack(const uint16_t* w, int64_t N, int64_t K, uint32_t* packed, void* stream);

/// A sliding-window layer's cache of a card's key and value head: FP16 [cap][128] each, position p in cell p % cap.
struct WindowCache {
    uint16_t* k = nullptr;
    uint16_t* v = nullptr;
    int64_t cap = 0;
};
/// A global layer's cache of a card's key and value head: position p's kv_cell(bits) bytes at cells + p * stride.
struct CellCache {
    uint8_t* cells = nullptr;
    int64_t stride = 0;
    int bits = 4;        ///< a value's: 4 or 8
    bool host = false;   ///< `cells` is mapped host memory, a layer's alone: basin_prompt_attn reads it (basinkv.hpp)
};

/// A tree window's rows (decode, T <= kRows): row t is a node of a tree of drafts whose root is row 0, at position
/// pos0 + depth, and what it reads from pos0 on are its ancestors' keys and values and its own. Row t's kTreeSlots words
/// at tree + t * kTreeSlots: [0] its depth, [1 + j] the row that is its ancestor at depth j (itself at its own depth).
/// A row's key and value stay in the cell of position pos0 + t, so a row reads position pos0 + j from the cell of
/// pos0 + [1 + j]: the same positions in the same tiles as a window whose rows are the row's path, whose bits it gets.
constexpr int kTreeSlots = 1 + kRows;

/// A window's or chunk's heads out of the card's input projection. proj [T] rows `ld` apart: n_head query heads, their
/// gates (n_head x 128), the key head, the value head. Each query head is RMS-normed and scaled by qk_scale, the key
/// RMS-normed; with inv_freq (64 values) both rotate at position pos0 + t (pairs d and d + 64, cos and sin rounded to
/// BF16 as the model computes them). q [T][n_head][128]. The key and the value go to position pos0 + t of `ring` (as
/// FP16) or of `cells` (as codes); exactly one of the two is given. With `tree` a row rotates at its own position.
/// n_head 0: the key head and the value head alone, and no q.
void attn_prepare(const float* proj, int64_t ld, int64_t T, int n_head, int64_t pos0, float eps, float qk_scale,
                  const float* inv_freq, float* q, const WindowCache* ring, const CellCache* cells, void* stream,
                  const int32_t* tree = nullptr, const int32_t* now = nullptr);

/// Causal attention of rows at positions pos0 + t, scores scaled by 128^-1/2: over the window (pos0 + t - window,
/// pos0 + t] of a ring, or over every position up to pos0 + t of a cache of cells. q and out [T][n_head][128], n_head at
/// most 16; scratch attn_scratch_floats() floats. Queries, keys, values and probabilities enter the products as FP16
/// and every sum is fp32. A row of a window (T <= kRows) holds the same bits at any T; a chunk's rows may differ in
/// their last bits with the chunk's size.
/// With `now` a window's call reads its position from the card's memory when it runs, in place of pos0 (which is then any
/// position it is valid for), as attn_prepare does: the same launch serves every position.
/// A chunk deals the positions to attn_splits(T, positions) blocks, `positions` how many a cache of cells then holds and 0
/// for a ring. The number is all of the chunk that a row's bits depend on: with `splits` a call takes another chunk's.
size_t attn_scratch_floats();
int attn_splits(int64_t T, int64_t positions);
void window_attn(const float* q, const WindowCache& c, int n_head, int64_t pos0, int64_t T, int64_t window, float* scratch,
                 float* out, void* stream, const int32_t* tree = nullptr, const int32_t* now = nullptr, int splits = 0);
void cell_attn(const float* q, const CellCache& c, int n_head, int64_t pos0, int64_t T, float* scratch, float* out,
               void* stream, const int32_t* tree = nullptr, const int32_t* now = nullptr, int splits = 0);
/// The block drafter's: row t at position pos0 + t sees [pos0 + t - window + 1, pos0 + T), so the block's rows see each
/// other, and no position before `from`, the first the ring holds. The ring holds n_kv heads a position ([cap][n_kv][128], keys and values apart) and query head h reads KV head
/// h / (n_head / n_kv); at most 64 query rows a KV head. Scratch block_attn_scratch_floats floats, 16-byte aligned.
size_t block_attn_scratch_floats(int64_t T, int n_head);
void block_attn(const float* q, const WindowCache& c, int n_head, int n_kv, int64_t from, int64_t pos0, int64_t T, int64_t window,
                float* scratch, float* out, void* stream);

/// A tree window's kept path into place: the key and value of row path[k] (the cell of position pos0 + path[k]) to the
/// cell of pos0 + k, for k = 1 .. len - 1 in order, in every plane of `ring` (`planes` of [cap][128] FP16: a card's
/// window layers' keys and values) and in a position's `cells` (`stride` bytes: every global layer's cell; null with
/// `stride` 0: the ring alone). path[k] >= k
/// and rising, so no cell is read after it is written.
struct TreePath {
    int32_t row[kRows];
    int32_t len;
};
void tree_keep(uint16_t* ring, int planes, int64_t cap, uint8_t* cells, int64_t stride, int64_t pos0, const TreePath& path,
               void* stream);

/// `n` positions' `width` bytes from src, `src_stride` bytes a position, to dst, `dst_stride` a position: some layers'
/// cells of a range of positions from one cache into another, which may be the other card's. The widths and the strides
/// are whole 16-byte words, the pointers aligned to them.
void cells_copy(const uint8_t* src, int64_t src_stride, uint8_t* dst, int64_t dst_stride, int64_t width, int64_t n,
                void* stream);

/// A card's heads of the attention's output, a block a token: att[t][i] * sigmoid(gate[t][i]) for i < n (gate's rows `ld`
/// apart) rounded to int8 into `act`, each row by its own largest magnitude: the card's part of the token's row.
void gate_quant(const float* att, const float* gate, int64_t ld, int64_t T, int64_t n, const Act& act, void* stream, void* meet = nullptr);
/// A card's hidden rows of the MLP: silu(gu[t][i]) * gu[t][n + i] for i < n (gu's rows `ld` apart), rounded as gate_quant's.
void swiglu_quant(const float* gu, int64_t ld, int64_t T, int64_t n, const Act& act, void* stream, void* meet = nullptr);

/// The end of a block of drafts (dense_ops.hpp, candidate_path and candidate_tree: the scores, the draw and the tree are theirs).
/// A row's candidates: its `top` likeliest tokens (-1: none), best first, and after each token `j` of the row before (after the
/// anchor, j = 0, for the first row) the scores less the best one's, which candidate that is, the sum of their exponentials and
/// the logarithm of the same sum with the scores scaled as the tree has them.
constexpr int kDraftTop = 20;
struct alignas(16) DraftRow {
    int32_t id[kDraftTop];
    float below[kDraftTop][kDraftTop];
    float sum[kDraftTop], log_scaled[kDraftTop];
    int32_t best[kDraftTop];
};
struct DraftPicks {
    int32_t ids[kRows];         ///< the path
    float conf[kRows];          ///< each pick's row: its best score's share
    kernels::DraftTree tree;
};
/// Rows [0, D) from each row's `per_row` lists of its likeliest tokens (sampler.hpp, sample_part, `top` entries each), whose values
/// stand for the log probabilities: every score is a difference. h [D][rank]; pred and succ BF16 [n_vocab][rank]; rank <= 256.
void draft_rows(const int32_t* lists, int per_row, int top, int n_vocab, const float* h, const uint16_t* pred, const uint16_t* succ,
                int rank, const int32_t* anchor, int D, float scale, DraftRow* rows, void* stream);
/// The path over them, and beside it the tree of `n_nodes` nodes (0: none), whose `scale` is draft_rows'.
void draft_walk(const DraftRow* rows, int D, int top, int n_nodes, float scale, const kernels::CandidateDraw& draw, const int32_t* anchor,
                DraftPicks* out, void* stream);

}  // namespace granite::models::muse_glimmer
