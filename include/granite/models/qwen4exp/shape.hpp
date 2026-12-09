// granite/models/qwen4exp/shape.hpp - the widths of Qwen4-35B-A3B, the one shape of the Qwen4-Exp architecture granite
// runs.  Kernels that hold a width as a compile-time constant take it from here; a pack of any other shape is refused
// at load.
#pragma once

#include <cstdint>

namespace granite::models::qwen4exp {

struct Shape {
    int embd;          ///< hidden size
    int heads;         ///< attention query heads (head width 256)
    int gdn_v;         ///< GDN value heads (key heads 16, head width 128)
    int idx_dim;       ///< indexer head width (4 query heads, one key head)
    int ff;            ///< routed (and shared) expert width
    int lr;            ///< hyper-connection low rank (hc_lowrank)
    constexpr int conv() const { return 2 * 128 * 16 + 128 * gdn_v; }   ///< GDN conv channels
    constexpr int value() const { return 128 * gdn_v; }                 ///< GDN value width (equals heads * 256)
    constexpr int idx_q() const { return 4 * idx_dim; }                 ///< indexer query width
    constexpr bool operator==(const Shape&) const = default;
};

inline constexpr Shape kA3b{2048, 16, 32, 128, 512, 256};
static_assert(kA3b.value() == kA3b.heads * 256, "the attention output and the GDN output share buffers of one width");

inline constexpr int kLayers = 40;          ///< decoder layers (the MTP layer is the drafter's)
inline constexpr int kFullEvery = 4;        ///< every fourth layer is sparse attention, the others Gated DeltaNet
inline constexpr int kKvHeads = 2;          ///< attention key/value heads
inline constexpr int kHeadDim = 256;        ///< attention head width
inline constexpr int kExperts = 256;        ///< routed experts per layer
inline constexpr int kTopK = 8;             ///< experts per token
inline constexpr int kHcStreams = 4;        ///< hyper-connection streams
inline constexpr int kGdnKeyHeads = 16;     ///< GDN key heads
inline constexpr int kGdnHeadDim = 128;     ///< GDN key and value head width
inline constexpr int kIdxHeads = 4;         ///< indexer query heads
inline constexpr int kIdxTopK = 2048;       ///< positions the indexer keeps per query
inline constexpr int64_t kVocab = 248320;   ///< token embedding and output head rows
inline constexpr int kEditRank = 2;         ///< columns of a residual edit's projector basis

/// Whether layer `l` is a sparse attention (QSA) layer; the others are Gated DeltaNet.
constexpr bool is_full_attention(int l) { return (l + 1) % kFullEvery == 0; }

}  // namespace granite::models::qwen4exp
