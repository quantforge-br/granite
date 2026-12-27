// include/granite/models/nemotron_h/kernels.hpp - Nemotron Cascade 3's kernels, on one card's share of the model
// (geometry.hpp). Every pointer is device memory unless it says otherwise; a call queues on `stream`.
//
// Arithmetic. A product's input is rounded once, in groups of 32 columns under one fp32 scale: int8, or uint8 for an
// expert's second projection, whose input is a square. The integer sum of a unit's 32 products is exact; times the input's
// scale and the weights' it enters the row's fp32 sum, unit after unit in the columns' order. A row's bits therefore
// depend on its own input alone: not on its place in a window, on the rows beside it, or on whether a window's kernel or
// a prompt's ran it.
#pragma once

#include "granite/models/nemotron_h/geometry.hpp"

#include <cstddef>
#include <cstdint>

namespace granite::models::nemotron_h {

constexpr int kRows = 16;            ///< the most rows of a decode window
constexpr int kPass = 8;             ///< the entries a pass over an expert's weights takes
constexpr int kSlots = kUsed + 2;    ///< a row's parts of an MoE layer's output: its routed experts' by rank, then the shared one's halves
constexpr int kChunk = 2048;         ///< the most rows of a prompt's run
constexpr int kChunkPass = 64;       ///< the entries a prompt's pass takes

enum class Units : int { Q5_0 = 6, Q5_1 = 7, Q8_0 = 8 };   ///< ggml's types, in units (tools/convert/units32.py)
constexpr size_t unit_bytes(Units u) { return u == Units::Q5_0 ? 704 : u == Units::Q5_1 ? 768 : 1088; }
constexpr size_t kSmallUnit = 1408;     ///< a unit of Mamba's projections: 16 rows by 64 columns of 11 bits (units.cuh)
constexpr float kSmallScale = 256.0f;   ///< a value over its FP16 operand
/// The bytes of a projection of `rows` by `cols`.
constexpr size_t units_bytes(Units u, int64_t rows, int64_t cols) { return (size_t) (rows / kUnit) * (size_t) (cols / kUnit) * unit_bytes(u); }
constexpr size_t small_bytes(int64_t rows, int64_t cols) { return (size_t) (rows / 16) * (size_t) (cols / 64) * kSmallUnit; }

/// Rows rounded for integer products: q[row][cols], and per 32 columns s[row][cols / 32] the scale and, for weights with
/// offsets (Q5_1), sum[row][cols / 32] the scale times the sum of the codes. A scale's last two bits are zero, so
/// that three times it is exact.
struct Act8 {
    uint8_t* q = nullptr;
    float* s = nullptr;
    float* sum = nullptr;
};

/// A window's exchange between the cards, on low-latency words (granite/kernels/peer_exchange.hpp). Each card adds the same two
/// FP16 parts, its own and the other's. The words are empty before and after; a card alternates two buffers.
struct Link {
    uint32_t* to = nullptr;      ///< the other card's memory, [rows][kEmbd / 2]
    uint32_t* from = nullptr;    ///< this card's
    uint32_t* abort = nullptr;
};

/// Where a conversation is, on the card: a captured window reads it there.
struct Place {
    int32_t pos = 0;     ///< the run's first row
    int32_t state = 0;   ///< the position Mamba's states are those of: pos - kRows <= state <= pos
};
/// An attention layer's cache on a card: its one key head and its one value head, FP16 [positions][kHeadDim] each.
struct Cells {
    uint16_t *k = nullptr, *v = nullptr;
};

// ---- the products of a window's rows, T <= kRows ------------------------------------------------------------------------

/// y[t][r] = w x[t] of a Q8_0 projection of `rows` by `cols` (kEmbd: attn_in, the head).
void q8_rows(const uint8_t* w, int rows, const Act8& x, int T, float* y, int64_t ld, void* stream);
/// attn_in [kAttnRows][kEmbd] Q8_0 of a window's rows: the queries into q [T][kQShare], the key and the value into the cache.
void attn_in(const uint8_t* w, const Act8& x, int T, float* q, const Cells& cells, const Place* at, void* stream);
/// The card's part of an attention's output, w [kEmbd][kQShare] Q8_0: FP16 into own [T][kEmbd] and to the other card.
void attn_out(const uint8_t* w, const Act8& x, int T, uint16_t* own, const Link& link, void* stream);

/// Mamba's projections as the products read them, from the pack's BF16 units (rows and cols whole units of both): the values as
/// they are, and those below 2^-6 to the nearest of steps of 2^-13. All have to be below 2 in size; the units that hold others count in `beyond`.
void small_units(const uint8_t* bf16, int rows, int cols, uint8_t* to, uint32_t* beyond, void* stream);
/// ssm_in [kSsmInRows][kEmbd] of 11-bit values against FP16 rows, into the ring's rows from at->pos on.
void ssm_in(const uint8_t* w, const uint16_t* x, int T, const Place* at, float* ring, void* stream);
/// ssm_out [kEmbd][kInnerShare] of 11-bit values against FP16 rows: as attn_out.
void ssm_out(const uint8_t* w, const uint16_t* x, int T, uint16_t* own, const Link& link, void* stream);

// ---- the residual between the blocks ------------------------------------------------------------------------------------

/// What the last block adds to the residual, one of the three; none: nothing.
struct Update {
    const int32_t* tokens = nullptr;   ///< the residual starts as these tokens' embeddings (`embd`, BF16 [kVocab][kEmbd])
    const uint16_t* embd = nullptr;
    const uint16_t* slots = nullptr;   ///< an MoE layer's parts [T][kSlots][kEmbd], FP16: summed, and exchanged over `link`
    const uint16_t* own = nullptr;     ///< the card's part [T][kEmbd] as FP16. The other card's: over `link`, or
    const uint16_t* other = nullptr;   ///< in this card's memory already
    Link link;
};
/// h += the update; then x = h normed to a mean square of 1, times the gain, in each form that is asked for.
struct Read {
    const float* norm = nullptr;   ///< [kEmbd]
    float eps = kNormEps;
    float* x = nullptr;            ///< [T][kEmbd]
    uint16_t* half = nullptr;      ///< FP16
    Act8 q;                        ///< int8; without `sum`
    /// h itself as int8, for a drafter: the rows from `tap_first` on, `tap_ld` values apart (their scales tap_ld / 32).
    Act8 tap;
    int tap_first = 0, tap_ld = 0;
};
/// What the next product of a window reads first: the first `lines` times 128 bytes of `runs` runs of weights, `run` bytes apart.
struct Ahead {
    const uint8_t* w = nullptr;
    int runs = 0, lines = 0;
    size_t run = 0;
};
/// Those of the window's products of these weights.
Ahead ssm_in_ahead(const uint8_t* w);
Ahead q8_ahead(const uint8_t* w, int rows, int cols);
/// `ahead`: asked for into the L2 while the residual waits for the other card and is normed.
void residual(float* h, const Update& u, const Read& r, int T, void* stream, const Ahead& ahead = {});

// ---- the experts --------------------------------------------------------------------------------------------------------

/// The experts that rows chose, by expert. An entry is one row's use of an expert; a group is up to `pass` entries of one
/// (kPass in a window, kChunkPass in a prompt). The shared expert is two of the routed ones' size, kExperts and kExperts + 1,
/// that every row uses.
struct ExpertPlan {
    int32_t* groups = nullptr;    ///< [1]: how many
    int32_t* expert = nullptr;    ///< [groups]
    int32_t* start = nullptr;     ///< [groups + 1]: a group's entries are start[g] .. start[g + 1] - 1
    int32_t* kin = nullptr;       ///< [groups]: the first group of the same expert, and from bit 16 on how many it has
    int32_t* row = nullptr;       ///< [entries]
    int32_t* slot = nullptr;      ///< [entries]: which of the row's kSlots parts
    float* weight = nullptr;      ///< [entries]
};
constexpr int plan_entries(int T) { return T * kSlots; }
/// The most groups of T rows.
constexpr int plan_groups(int T, int pass) {
    const int used = T * kUsed < kExperts ? T * kUsed : kExperts;
    return used + T * kUsed / pass + 2 * ((T + pass - 1) / pass);
}
/// Fills `plan` from the router's choice for T <= kChunk rows: ids and weights [T][kUsed].
void expert_plan(const int32_t* ids, const float* weights, int T, const ExpertPlan& plan, void* stream);

/// An MoE layer's experts on a card, expert after expert: up [kFfShare][kEmbd], down [kEmbd][kFfShare]; the shared one's
/// halves are its hidden rows' first and second kFfShare.
struct ExpertWeights {
    const uint8_t *up = nullptr, *down = nullptr;                  ///< Q5_0; down_type
    const uint8_t *shared_up = nullptr, *shared_down = nullptr;    ///< Q8_0: [kSharedShare][kEmbd], [kEmbd][kSharedShare]
    Units down_type = Units::Q5_1;
};
/// hidden[entry] = relu(up x[row])^2 of every entry of T rows' plan, rounded to uint8; x is the rows' input, int8.
void experts_up(const ExpertWeights& w, const ExpertPlan& plan, int T, const Act8& x, const Act8& hidden, void* stream);
/// out[row][slot][kEmbd] = weight * (down hidden[entry]) of every entry, FP16.
void experts_down(const ExpertWeights& w, const ExpertPlan& plan, int T, const Act8& hidden, uint16_t* out, void* stream);
/// A prompt's router logits [T][kExperts] = gate x, fp32, T <= kChunk: the bits of granite::kernels::router's, for its router_select.
/// `parts`: scratch, [kRouterParts][T][kExperts].
constexpr int kRouterParts = 8;
void router_logits_prompt(const float* x, const float* gate, int T, float* parts, float* logits, void* stream);
/// The card's part of a prompt's MoE layer: own [T][kEmbd] is the sum of the slots, FP16, as `residual` makes a window's.
void slots_sum(const uint16_t* slots, int T, uint16_t* own, void* stream);

// ---- a prompt's products, T <= kChunk: the bits of the window's -----------------------------------------------------------

/// attn_in, from position `pos` on.
void attn_in_prompt(const uint8_t* w, const Act8& x, int T, float* q, const Cells& cells, int64_t pos, void* stream);
void attn_out_prompt(const uint8_t* w, const Act8& x, int T, uint16_t* own, void* stream);
/// ssm_in into rows [T][kSsmInRows].
void ssm_in_prompt(const uint8_t* w, const uint16_t* x, int T, float* rows, void* stream);
void ssm_out_prompt(const uint8_t* w, const uint16_t* x, int T, uint16_t* own, void* stream);

// ---- attention --------------------------------------------------------------------------------------------------------

/// The causal attention of rows at->pos .. at->pos + T - 1, their own keys and values in the cache: q [T][kQShare] fp32,
/// scale kHeadDim^-1/2, no positions. out [T][kQShare] int8, without `sum`. `end`: at least at->pos + T, what the launch is
/// sized by. A window's row (T <= kRows) has the same bits for any T and `end`; a chunk's are rounded by the parts its
/// positions are split in, which T and `end` choose.
void attention(const float* q, const Cells& cells, const Place* at, int T, int64_t end, float* scratch, const Act8& out, void* stream);
size_t attention_scratch_floats();

// ---- Mamba-2 ----------------------------------------------------------------------------------------------------------
//
// A row of a card's share, as ssm_in writes it: z [kInnerShare], then the convolution's channels x [kInnerShare], B and C
// [kBcShare] each, then dt [kSsmHeadsShare]. With * the causal convolution of kTaps taps followed by SiLU,
//   d = softplus(dt + dt_bias)     S = exp(d a) S + d x* B*     y = (S C* + D x*) silu(z)
// and out = y normed to a mean square of 1 in each group, times the gain.
//
// Every layer keeps its last kRing rows on the card, a position p's at p % kRing, and its state is that of a position at or
// before the conversation's. A run first takes the rows between the two, which were kept since, and only then its own. So
// rows of a window that are not kept leave nothing to undo: the next window writes over them.

constexpr int kRing = 2 * kRows + kTaps;   ///< a window's rows, those before it that the state lacks, and the convolution's

struct SsmWeights {
    const float *conv = nullptr;                              ///< [kConvShare][kTaps], the last tap the row's own
    const float *conv_bias = nullptr;                         ///< [kConvShare]
    const float *a = nullptr, *d = nullptr, *dt_bias = nullptr;   ///< [kSsmHeadsShare]
    const float *norm = nullptr;                              ///< [kInnerShare]
};
struct SsmRun {
    SsmWeights w;
    const float* ring = nullptr;    ///< the layer's [kRing][kSsmInRows]
    const float* rows = nullptr;    ///< the run's own rows [T][kSsmInRows]; null: they are in the ring
    float* state = nullptr;         ///< [kSsmHeadsShare][kSsmHeadDim][kStates]
    const Place* at = nullptr;
    int T = 0;                      ///< may be 0
    /// Whether the state goes on to the run's end. Else it goes to at->pos, and the run's rows may still be dropped.
    bool keep = false;
    float* y = nullptr;             ///< [T][kInnerShare], before the norm
    uint16_t* out = nullptr;        ///< [T][kInnerShare] FP16
    uint32_t* arrived = nullptr;    ///< [kGroupsShare], zero between runs: a window's blocks of a group that are done
    float* inputs = nullptr;        ///< a prompt's: [T + kRing][kSsmInputs], what the channels of a group and of a head share
};
constexpr int kSsmInputs = 2 * kBcShare + 2 * kSsmHeadsShare;   ///< B*, C*, d and exp(d a)
void ssm_run(const SsmRun& r, void* stream);
/// The last rows of a run's [T] into the ring, for the runs after it.
void ssm_ring(const float* rows, int T, const Place* at, float* ring, void* stream);
/// The rows before at->pos that the convolution of the next one reads, of `layers` rings one after another: into `history`
/// [layers][kTaps - 1][kSsmInRows], or with `back` from it.
void ssm_history(float* rings, const Place* at, float* history, int layers, bool back, void* stream);

// ---- the DFlash 2 drafter ---------------------------------------------------------------------------------------------
//
// Layers as wide as the model's residual with the attention's heads (geometry.hpp), so each card runs its share of them and the
// cards add their parts like the model's. Around each half of a layer a convolution mixes a row with the one before it:
//   conv(z, e, b)[t] = (b[0] + e[t][0]) z[t] + (b[1] + e[t][1]) z[t - 1], z[-1] = 0, with an e per kConvGroup columns
// whose e = `w` x is a product of the half's input: kConvRows values a row, the first half for its input, the rest for its output.

constexpr int kBlock = 8;                                  ///< the most rows of a block of drafts: the anchor, then the drafts'
constexpr int kConvTaps = 2, kConvGroup = 16, kConvGroups = kEmbd / kConvGroup;
constexpr int kConvRows = 2 * kConvTaps * kConvGroups;                 ///< 672: [input, output][z[t], z[t - 1]][kConvGroups]
constexpr int kSelector = 256, kDraftTop = 16;             ///< the selector's width; the candidates of a draft
constexpr int kDraftCells = 16384;                         ///< the most cells of a layer's ring

/// y[t][r] = w x[t], T <= kChunk, Q8_0 of `rows` by `cols`: kEmbd, or 5 or 6 times it (the taps' projection).
void draft_rows(const uint8_t* w, int rows, int cols, const Act8& x, int T, float* y, int64_t ld, void* stream);
/// The card's part of a half's output, w [kEmbd][cols] Q8_0, cols 2048 or 3584: as attn_out.
void draft_part(const uint8_t* w, int cols, const Act8& x, int T, uint16_t* own, const Link& link, void* stream);
/// y[t][r] = w x[t], BF16 of `rows` by kEmbd, T <= kRows.
void draft_bf16(const uint8_t* w, int rows, const uint16_t* x, int T, float* y, int64_t ld, void* stream);

/// The residual h [T][kEmbd] of a block between two halves: it starts as the tokens' embeddings, or takes the last half's output,
/// both cards' parts through the output convolution; then normed as `residual` does, in the forms that are asked for.
struct DraftStep {
    const int32_t* tokens = nullptr;
    const uint16_t* embd = nullptr;
    const uint16_t* own = nullptr;
    Link link;
    const float *e = nullptr, *base = nullptr;   ///< the last half's [T][kConvRows]; its output's [2][kEmbd]
    const float* norm = nullptr;
    float eps = 0.0f;
    float* x = nullptr;
    uint16_t* b = nullptr;
    Act8 q;
};
void draft_step(float* h, const DraftStep& s, int T, void* stream);
/// The input convolution of x [T][kEmbd], rounded for the half's products.
void draft_conv(const float* x, const float* e, const float* base, int T, const Act8& out, void* stream);
/// silu(y[t][i]) * y[t][width + i] rounded to int8, width 2048 or 3584.
void draft_swiglu(const float* y, int width, int T, const Act8& out, void* stream);

/// The drafter's queries and keys turn with their position p: value i of a head with value i + 64, by p * inv_freq[i].
struct DraftRope {
    float inv_freq[kHeadDim / 2] = {};
    explicit DraftRope(double theta);
};
/// The heads of a block's rows from their product y [T][kAttnRows] (q, k, v): queries and keys normed to a mean square of 1, times
/// q_norm and k_norm [kHeadDim], and rotated; q [T][kQShare], the key and the value into the ring.
void draft_heads(const float* y, const float* q_norm, const float* k_norm, float eps, const DraftRope& rope, const Place* at, int T, const Cells& ring, int cells,
                 float* q, void* stream);
/// The context's keys and values, kv [T][layers][k, v][kHeadDim], into the layers' rings from at->pos on, as a block's are; k_norm
/// [layers][kHeadDim]. Ring l has cells[l] positions, p's at p % cells[l]; T is at most the least of them.
struct DraftRings {
    static constexpr int kMost = 8;
    Cells ring[kMost];
    int cells[kMost] = {};
    int layers = 0;
};
void draft_context(const float* kv, const float* k_norm, float eps, const DraftRope& rope, const Place* at, int T, const DraftRings& rings, void* stream);
/// The attention of a block's rows at->pos .. at->pos + T - 1 over a ring: row t reads the positions from
/// max(*floor, at->pos + t - window + 1) to the block's last, or with `causal` its own. q and out as attention's; `cells` whole 64s.
void draft_attention(const float* q, const Cells& ring, int cells, const Place* at, const int32_t* floor, int window, bool causal, int T,
                     float* scratch, const Act8& out, void* stream);
/// The kDraftTop likeliest of a row's `lists` sorted lists of (id, value) pairs (sampler.hpp, sample_part), 32 at most, as
/// candidate_path reads them: [T][kDraftStride].
constexpr int kDraftStride = 2 + 2 * kDraftTop;
void draft_pick(const int32_t* lists, int per_row, int T, float* rows, void* stream);

}  // namespace granite::models::nemotron_h
