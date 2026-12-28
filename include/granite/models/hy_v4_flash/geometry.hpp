// include/granite/models/hy_v4_flash/geometry.hpp - Hy4.1-flash's sizes, which its kernels are compiled for. A pack of any
// other size is refused when it is opened.
//
// Two cards run every layer on the same rows (tensor parallelism). A "share" is what one of them holds.
#pragma once

#include <cstdint>
#include <cstddef>

namespace granite::models::hy_v4_flash {

constexpr int kCards = 2;
constexpr int kLayers = 42, kEmbd = 3072, kVocab = 120832;
constexpr float kNormEps = 1e-5f;

// the residual is four streams; a hyper-connection mixes them into a block's input and its output back into them
constexpr int kStreams = 4, kMixes = 2 * kStreams;             ///< a block's: four to read with, four to write with
constexpr float kStreamEps = 1e-6f;

// attention: every head reads the same latent rows. A query's 192 values without a position are taken into the latent's
// width (k_b), its 64 others turn with the position
constexpr int kLatent = 512, kRope = 64, kKeyRow = kLatent + kRope;
constexpr int kQueryRank = 1024, kHeadDim = 256, kPlain = kHeadDim - kRope;
constexpr int kWindow = 512;                                   ///< rows a sliding layer sees, its own among them
/// A token's rotary position on the three axes: a text's are equal, a picture's rows have one time. Of a head's kRope / 2 pairs, pair i turns
/// by h when i % 3 is 1, by w when i % 3 is 2, each up to kPairsOfAxis of them, and by t otherwise.
struct RopePos {
    int32_t t = 0, h = 0, w = 0;
};
constexpr int kPairsOfAxis = 10;
constexpr int kHeadsWide = 64, kHeadsSparse = 32;              ///< heads of a sliding layer, and of one that chooses rows
constexpr float kThetaWindow = 1e4f, kThetaSparse = 1e7f;

// a sparse layer reads the pools of four rows its indexer picks: the best complete ones before the row's own, and its own
constexpr int kPool = 4, kPicked = 2048, kPools = kPicked / kPool;
constexpr int kIndexHeads = 16, kIndexDim = 128;

// experts: out(clamp(silu(gate x)) clamp(up x)) in a latent of half the width
constexpr int kExperts = 512, kUsed = 16, kFf = 1536, kExpertWidth = 1536;
constexpr int kFfShare = kFf / kCards, kDenseFf = 13824;
constexpr float kExpertScale = 3.997999906539917f, kExpertClamp = 10.0f;

// the n-gram table: a layer adds to the streams what the token's last two n-grams have in it
constexpr int kEngramLayers = 4, kNgram = 3, kNgramHeads = 8;
constexpr int kEngramRows = (kNgram - 1) * kNgramHeads, kEngramWidth = 96;   ///< table rows a token and layer, values a row
constexpr int kEngramIn = kEngramRows * kEngramWidth;

// the drafter: a block of rows after the last token, which reads what the last row before it read in as many layers of the model
constexpr int kDraftBlock = 8;                                 ///< a window of drafts: the last token and the seven after it
constexpr int kDrafts = kDraftBlock - 1, kDraftLayers = 5, kDraftFf = 9216;
constexpr int kDraftRank = 128;                                ///< of what a draft's token adds to the next one's logits
constexpr int kFusedRows = 3;                                  ///< the block's first rows, which have the model's last state in them

}  // namespace granite::models::hy_v4_flash
