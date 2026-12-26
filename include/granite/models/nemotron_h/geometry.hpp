// include/granite/models/nemotron_h/geometry.hpp - Nemotron Cascade 3 30B A3B's sizes, which its kernels are compiled for.
// A pack of any other size is refused when it is opened.
//
// Two cards run every layer on the same rows (tensor parallelism). A "share" is what one of them holds.
#pragma once

#include <cstddef>

namespace granite::models::nemotron_h {

constexpr int kCards = 2;
constexpr int kLayers = 52, kEmbd = 2688, kVocab = 131072;
constexpr float kNormEps = 1e-5f;
constexpr int kUnit = 32;                ///< rows and columns of a product's unit (tools/convert/units32.py)

// attention: no positions; a card has one key and value head and the query heads that read it
constexpr int kHeads = 32, kKvHeads = 2, kHeadDim = 128;
constexpr int kHeadsShare = kHeads / kCards;
constexpr int kQShare = kHeadsShare * kHeadDim;                ///< query values a row, 2048
constexpr int kAttnRows = kQShare + 2 * kHeadDim;              ///< rows of attn_in: q, then k, then v

// experts: y = down relu(up x)^2; the shared one is as wide as two routed ones
constexpr int kExperts = 128, kUsed = 6, kFf = 1856, kFfShared = 3712;
constexpr int kFfShare = kFf / kCards;                         ///< hidden rows of an expert on a card, 928
constexpr int kSharedShare = kFfShared / kCards;               ///< of the shared one, 1856: two times kFfShare
constexpr float kExpertScale = 2.5f;

// Mamba-2: heads of 64 channels with 128 states, eight heads a group; a group has its B, its C and its norm
constexpr int kInner = 4096, kSsmHeads = 64, kSsmHeadDim = 64, kStates = 128, kGroups = 8, kTaps = 4;
constexpr int kInnerShare = kInner / kCards;                   ///< 2048
constexpr int kSsmHeadsShare = kSsmHeads / kCards;             ///< 32
constexpr int kGroupsShare = kGroups / kCards;                 ///< 4
constexpr int kGroupHeads = kSsmHeads / kGroups;               ///< 8
constexpr int kGroupWidth = kInner / kGroups;                  ///< 512 channels: a group's norm
constexpr int kBcShare = kGroupsShare * kStates;               ///< values of B, and of C, 512
constexpr int kConvShare = kInnerShare + 2 * kBcShare;         ///< the convolution's channels: x, B, C, 3072
constexpr int kSsmInRows = kInnerShare + kConvShare + kSsmHeadsShare;   ///< rows of ssm_in: z, x, B, C, dt, 5152
constexpr size_t kStateShare = (size_t) kSsmHeadsShare * kSsmHeadDim * kStates;   ///< a layer's state, 262144 values

}  // namespace granite::models::nemotron_h
