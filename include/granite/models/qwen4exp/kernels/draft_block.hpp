// include/granite/models/qwen4exp/kernels/draft_block.hpp - the DFlash 2 drafter's block between its weight products: its
// rows' convolutions and norms, its attention and the choice of its drafts. The sizes are the drafter's own. Nothing in a
// call changes from one block to the next but what its pointers hold, so a graph can keep it. Every function throws
// std::runtime_error when a launch fails.
#pragma once
#include <cstddef>
#include <cstdint>

namespace granite::models::qwen4exp::kernels {

constexpr int kDraftRows = 8;        ///< the anchor and seven drafts
constexpr int kDraftEmbd = 2048;
constexpr int kDraftGroup = 16, kDraftGroups = kDraftEmbd / kDraftGroup;   ///< columns that share a convolution kernel's value
constexpr int kDraftHeads = 16, kDraftKvHeads = 2, kDraftDim = 128;
constexpr int kDraftWindow = 2048;
constexpr int kDraftCells = kDraftWindow + 64;   ///< a ring's cells: position p is in cell p % kDraftCells
constexpr int kDraftTop = 16, kDraftRank = 256;  ///< a draft's candidates, the selector's width

/// A convolution of the block's rows: out_t = (base[0] + k_t[0]) in_t + (base[1] + k_t[1]) in_(t-1), row 0 without the second.
struct DraftConv {
    const float* in = nullptr;      ///< [kDraftRows][kDraftEmbd]
    const float* k = nullptr;       ///< row t's kernels at k + t * 4 kDraftGroups: [2][kDraftGroups]
    const float* base = nullptr;    ///< [2][kDraftEmbd]
};
/// The convolution as BF16 rows [kDraftRows][kDraftEmbd].
void draft_conv(const DraftConv& c, uint16_t* act, void* stream);
/// x += the convolution (c.in null: x stays), then xn = x norm / rms(x), and xn as BF16 rows in `act`.
void draft_step(const DraftConv& c, const float* norm, float eps, float* x, float* xn, uint16_t* act, void* stream);

/// Row t stands at *pos + t and sees the positions [max(*floor, *pos + t - kDraftWindow + 1), *pos + t].
struct DraftAttn {
    const float* q = nullptr;                         ///< [kDraftRows][kDraftHeads][kDraftDim], rotated
    const uint16_t *k = nullptr, *v = nullptr;        ///< FP16 rings [kDraftCells][kDraftKvHeads][kDraftDim]
    const int32_t *pos = nullptr, *floor = nullptr;   ///< the first row's position, the first position the rings hold
    uint16_t* out = nullptr;                          ///< BF16 [kDraftRows][kDraftHeads * kDraftDim]
};
std::size_t draft_attn_scratch_bytes();
/// `scratch` 16-byte aligned.
void draft_attn(const DraftAttn& a, void* scratch, void* stream);

/// The candidates of every draft, its kDraftTop likeliest tokens (ties to the lower place), and what the selector adds to a
/// candidate's logit after each candidate of the draft before it.
struct DraftChoice {
    int32_t token[kDraftRows - 1][kDraftTop];
    float logit[kDraftRows - 1][kDraftTop];
    float pair[kDraftRows - 1][kDraftTop][kDraftTop];   ///< [draft][candidate before][candidate]; the first's rows are the anchor's
};
struct DraftPick {
    const float* logits = nullptr;              ///< [kDraftRows - 1][width]
    int width = 0;
    const int32_t* map = nullptr;               ///< a place's row, null: the place itself; places from `boundary` on lie
    int boundary = 0, offset = 0;               ///<   `offset` tokens further
    const float* h = nullptr;                   ///< [kDraftRows - 1][kDraftRank]
    const uint16_t *before = nullptr, *after = nullptr;   ///< the selector's BF16 codebooks [vocab][kDraftRank]
    const int32_t* anchor = nullptr;
    DraftChoice* out = nullptr;                 ///< the card's or pinned
};
std::size_t draft_pick_scratch_bytes(int width);
void draft_pick(const DraftPick& p, void* scratch, void* stream);

/// The likeliest path through the choices, one token a draft and its share of the draft's softmax.
void draft_path(const DraftChoice& c, int32_t* ids, float* conf);

}  // namespace granite::models::qwen4exp::kernels
