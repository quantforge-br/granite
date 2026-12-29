// include/granite/models/hy_v4_flash/kernels.hpp - Hy4.1-flash's kernels, on one card's share of the model (geometry.hpp).
// Every pointer is device memory unless it says otherwise; a call queues on `stream`.
//
// Arithmetic. A product's input is rounded once: int8 under one fp32 scale a 32 columns for a matrix in GGUF's blocks, BF16
// for a BF16 matrix. The sum of 32 integer products is exact; it enters the row's fp32 sum times the scales, step after step
// in the columns' order, and the parts that warps make are added in a fixed order. A row's bits therefore depend on what the
// row reads, and not on its place in a window or on the rows beside it.
//
// The cards. What crosses between them in a window does so inside the kernels, on low-latency words
// (granite/kernels/peer_exchange.hpp): a word that is zero has not arrived yet. Who reads words last empties them, before the
// card sends what the other needs to write them again.
#pragma once

#include "granite/models/hy_v4_flash/geometry.hpp"

#include <cstddef>
#include <cstdint>

namespace granite::models::hy_v4_flash {

constexpr int kRows = 16;            ///< the most rows of a decode window
constexpr int kPass = 8;             ///< the rows a pass over a matrix takes
constexpr int kChunk = 2048;         ///< the most rows of a prompt's run
constexpr int kUnit = 32;            ///< columns under one scale of a rounded row
constexpr int kTileRows = 16, kTileCols = 256;
constexpr int kUnitBytes = 1024;     ///< of a BF16 matrix's unit: 32 rows by 16 columns
/// Bytes from one row of units to the next, as a card holds them. Rows of a multiple of 96 KB would all start on the same memory channels,
/// and what is read side by side would share those (560 GB/s instead of 750): such a row has a unit after it that nobody reads.
constexpr size_t unit_row(int cols) { return ((size_t) cols / 16 + (cols % 1536 == 0)) * kUnitBytes; }

/// A matrix in GGUF's blocks, in tiles of 16 rows by 256 columns (tools/convert/iq_frag.py); `type` is ggml's, kNibbles more once
/// nibble_order() has been over it.
struct Tiles {
    const uint8_t* w = nullptr;
    int type = 0;
};
constexpr int kNibbles = 128;
/// A tile's bytes; 0 for a type no kernel here takes.
constexpr size_t tile_bytes(int type) {
    switch (type % kNibbles) {
        case 8: return 16 * 272;     // Q8_0
        case 12: return 16 * 144;    // Q4_K
        case 16: return 16 * 66;     // IQ2_XXS
        case 17: return 16 * 74;     // IQ2_XS
        case 18: return 16 * 98;     // IQ3_XXS
        case 21: return 16 * 110;    // IQ3_S
        case 22: return 16 * 82;     // IQ2_S
        case 23: return 16 * 136;    // IQ4_XS
        case 41: return 16 * 36;     // Q1_0
    }
    return 0;
}
/// Five of ggml's types take fewer instructions with a tile's words turned around (kernels/nibbles.cuh), and the kernels take them no other
/// way: Q1_0, IQ2_XXS, IQ2_XS, IQ2_S and IQ4_XS. The number of the others is their own.
constexpr int nibble_type(int type) { return type == 41 || type == 16 || type == 17 || type == 22 || type == 23 ? type + kNibbles : type; }
/// Turns a matrix as the pack has it around, on the card and in place, if its type is one of those.
void nibble_order(Tiles& w, int64_t rows, int64_t cols, void* stream);

/// Rounded rows: q[row][cols]; per 32 columns s[row][cols / 32] the scale and sum[row][cols / 32] the scale times the sum of
/// the codes, which only a matrix with offsets (Q4_K) reads. A scale's last two bits are zero.
struct Act8 {
    int8_t* q = nullptr;
    float *s = nullptr, *sum = nullptr;
};

/// The cards' words for one thing they exchange: the other card's memory, this card's.
struct Link {
    uint32_t *to = nullptr, *from = nullptr;
};

// ---- the weights ----------------------------------------------------------------------------------------------------------

/// A hyper-connection: from the four streams, normed as one row of 4 kEmbd, to `mixes` numbers (kMixes: what the sublayer reads of
/// each stream and what each takes of its output; kStreams for the head, which has no output).
struct Mix {
    const float* fn = nullptr;      ///< [mixes][kStreams][kEmbd]
    const float* base = nullptr;    ///< [mixes]
    const float* scale = nullptr;   ///< a group of kStreams mixes has one
};
struct LatentWeights {
    const uint8_t *q_a = nullptr, *kv_a = nullptr;             ///< BF16 units [kQueryRank][kEmbd], [kKeyRow][kEmbd]
    const float *q_norm = nullptr, *kv_norm = nullptr;         ///< [kQueryRank], [kLatent]
};
/// The heads of a card, head after head.
struct HeadWeights {
    Tiles q_b;                                                 ///< Q8_0 [heads kHeadDim][kQueryRank]
    const uint8_t *k_b = nullptr, *v_b = nullptr;              ///< BF16 units [heads][kLatent][kPlain], [heads][kHeadDim][kLatent]
    const float* sinks = nullptr;                              ///< [heads]
    Tiles gate, out;                                           ///< [heads kHeadDim][kEmbd]; the card's columns [kEmbd][heads kHeadDim]
};
struct IndexWeights {
    const uint8_t *key = nullptr, *query = nullptr;            ///< BF16 units [kIndexDim][kEmbd], [kIndexHeads kIndexDim][kQueryRank]
    const uint8_t *value = nullptr, *gate = nullptr;           ///< BF16 units [kIndexDim][kIndexDim]
    const float *key_norm = nullptr, *norm = nullptr;          ///< [kIndexDim]
    const float* weight = nullptr;                             ///< [kIndexHeads][kEmbd]
    const float* place = nullptr;                              ///< [kPool][kIndexDim]
};
struct EngramWeights {
    const uint8_t* kv = nullptr;                               ///< BF16 units: the card's half of each of the kStreams + 1 vectors of [kEmbd], [kEngramIn]
    const float* kv_bias = nullptr;                            ///< [kStreams + 1][kEmbd]
    const float* row_norm = nullptr;                           ///< [kEngramRows][kEngramWidth]
    const float *gate = nullptr, *scale = nullptr;             ///< [kStreams][kEmbd]
    const float* gain = nullptr;                               ///< [kEmbd]
};
struct DenseWeights {
    const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;   ///< BF16 units [kDenseFf / 2][kEmbd] twice, [kEmbd][kDenseFf / 2]
};
struct ExpertWeights {
    const uint8_t* router = nullptr;                           ///< BF16 units [kExperts][kEmbd]
    const float* bias = nullptr;                               ///< [kExperts]
    const uint8_t *down = nullptr, *up = nullptr;              ///< BF16 units: rows of [kExpertWidth][kEmbd], columns of [kEmbd][kExpertWidth]
    Tiles shared_in, shared_out;                               ///< Q8_0: gate and up [kFfShare][kEmbd], tile by tile; [kEmbd][kFfShare]
    Tiles in, out;                                             ///< expert after expert: gate and up [kFfShare][kExpertWidth]; [kExpertWidth][kFfShare]
};

// ---- a window's rows, T <= kRows ------------------------------------------------------------------------------------------

/// Where a conversation is, on the card: a captured window reads it there.
struct Place {
    int32_t pos = 0;     ///< the window's first row
    uint32_t turn = 0;   ///< the window's number, never 0: what the host has read for it is in slot turn % kFeedSlots (EngramFeed)
    int32_t shift = 0;   ///< a window's rows are text: row t's rotary position is pos + shift + t
    RopePos open;        ///< the rotary position of cell pos / kPool kPool, whose pool a window may finish: it may be a picture's
};

/// What the last sublayer adds to the streams, one of the three; none: nothing.
struct Update {
    const int32_t* tokens = nullptr;   ///< the streams start as these tokens' embeddings: a card has those of kVocab / 2 from
    const uint16_t* embd = nullptr;    ///< `first` on, BF16, and sends them to the other over `link`
    int first = 0;
    const uint16_t* own = nullptr;     ///< the card's part [T][kEmbd] of the sublayer's output, FP16; the other card's: over `link`
    Link link;
    const uint16_t* embd_other = nullptr;   ///< a prompt's: the other card's embeddings, read in its memory,
    const uint16_t* other = nullptr;        ///< and its part of the output, which is here already
    const float* norm = nullptr;       ///< the output's [kEmbd]
    uint32_t* done = nullptr;          ///< words [T][kExpertWidth / 4] that nobody reads any more: emptied
};
/// The rows a sublayer reads: the streams' mix normed to a mean square of 1, times the gain, in each form that is asked for.
struct Read {
    Mix mix;
    int mixes = 0;                     ///< kMixes, or kStreams before the head
    const float* norm = nullptr;       ///< [kEmbd]
    uint16_t* b = nullptr;             ///< BF16 [T][kEmbd]
    Act8 q;                            ///< with `sum` when it has a place
};
/// h [T][kStreams][kEmbd] += the update, to each stream by its number in `post` [T][kStreams] normed to a mean square of 1; then
/// the next sublayer's rows, and its numbers into `post`. `sums` [kStreamFloats] and `arrived` [kStreamCounts] are the launch's
/// own; `arrived` is zero before and after. T <= kChunk; past kRows nothing comes over `link` and there is nothing `done`.
void streams(float* h, float* post, const Update& u, const Read& r, int T, float* sums, uint32_t* arrived, uint32_t* abort, void* stream);
constexpr int kStreamParts = 16;         ///< of a row, each a block's
constexpr int kStreamGroups = 15;        ///< of blocks over the rows that the n-grams are added to
constexpr int kStreamChains = 60;        ///< of a prompt's rows, each taken up one row after another
constexpr int kStreamFloats = kStreamChains * 4 * kStreamParts * 32, kStreamCounts = kStreamChains * 5;
static_assert(kStreamFloats >= kRows * 2 * kStreamParts * 64 && kStreamCounts >= 3 * kRows && kStreamGroups <= kRows);

/// What the host reads from the n-gram table for a window, in memory of its own that both cards see: the first n-gram layer's rows are
/// there once ready[slot][0] is the window's turn, the others' once ready[slot][1] is.
constexpr int kFeedSlots = 4;
struct EngramFeed {
    const uint16_t* rows = nullptr;      ///< BF16 [kFeedSlots], each with room for a full window's: [kEngramLayers][T][kEngramIn]
    const int32_t* valid = nullptr;      ///< [kFeedSlots][kRows]
    const uint32_t* ready = nullptr;     ///< [kFeedSlots][2]
};
/// The rows of the first n-gram layer, with `valid` [T], or those of the others, once they are there: rows [kEngramLayers][kRows][kEngramIn].
void engram_fetch(const EngramFeed& from, const Place* at, bool first, int T, uint16_t* rows, int32_t* valid, uint32_t* abort, void* stream);
/// A key a stream and a value, FP16 words [T][kStreams + 1][kEmbd / 2], of an n-gram layer from its table rows [T][kEngramIn], BF16: the
/// card's half of each, into its own words (kv.from) and the other card's. valid[T]: 0 for a token without n-grams, whose rows
/// count as zero.
void engram_open(const EngramWeights& w, int card, const uint16_t* rows, const int32_t* valid, int T, const Link& kv, void* stream);
/// The keys and the value of an n-gram layer: a window's words, or a prompt's halves by card, FP16 [T][kStreams + 1][kEmbd / 2].
struct EngramKeys {
    Link link;
    const uint16_t* halves[kCards] = {};
};
/// h += what the n-grams give each stream, after `u` as `streams` adds it; empties the words of engram_open. post, sums and
/// arrived: as for `streams`.
void engram_add(const EngramWeights& w, float* h, const float* post, const Update& u, const EngramKeys& kv, const int32_t* valid, int T, float* sums,
                uint32_t* arrived, uint32_t* abort, void* stream);

/// An attention's products of the residual: q_a x [T][kQueryRank], kv_a x [T][kKeyRow] and gate x [T][heads kHeadDim]; a sparse
/// layer's indexer key x [T][kIndexDim] too (`key` null: none). With no heads there is no gate.
struct Opened {
    float *q = nullptr, *kv = nullptr, *gate = nullptr, *key = nullptr;
};
void attention_open(const LatentWeights& w, const uint8_t* index_key, const Tiles& gate, int heads, const uint16_t* b, const Act8& x, int T,
                    const Opened& out, void* stream);

/// A sliding layer's cache: a ring of kRing positions, position p's at p % kRing, in tiles of 16, twice: as the lanes take the
/// keys' columns, and as they take a column's keys.
constexpr int kRing = 1024;
constexpr int kKeyGroup = 64, kKeyGroups = kLatent / kKeyGroup;     ///< a cached row's latent is int8 under a scale a 64 values
struct WindowTile {
    int8_t keys[kLatent / 32][32][16];      ///< [32 columns][lane 4 g + t]: rows g and g + 8, columns 8 t .. 8 t + 7
    uint16_t rope[kRope / 16][32][8];       ///< BF16 [16 columns][lane]: rows g and g + 8, columns 4 t .. 4 t + 3
    uint8_t columns[kLatent / 16][32][8];   ///< the codes plus 128 [16 columns][lane]: columns g and g + 8, rows 4 t .. 4 t + 3
    float scale[kKeyGroups][kTileRows];
};
/// What a sliding layer's heads have in common, of the rows b: the inner queries normed and rounded, for window_heads, and the latents, which
/// enter the ring with their rope parts. The rest is the launch's own; `arrived` [4] is zero before and after.
struct WindowRows {
    Act8 q;                       ///< [T][kQueryRank], without `sum`
    float* kv = nullptr;          ///< [T][kLatent]
    float* squares = nullptr;     ///< [kWindowSquares]
    uint32_t* arrived = nullptr;
};
constexpr int kWindowSquares = kRows * (kQueryRank + kLatent) / 32;
void window_open(const LatentWeights& l, const uint16_t* b, const Place* at, int T, WindowTile* ring, const WindowRows& o, uint32_t* abort, void* stream);
/// The attention of a sliding layer's heads: queries from q as window_open leaves them, the scores of the last kWindow rows of the ring, their
/// values, times the sigmoid of w.gate x: out [T][heads kHeadDim] int8. `told` are the words that the launch's blocks tell each other,
/// window_words(heads) of them, zero before and after.
constexpr int kToldWords = kHeadDim / 4 + kWindow + 2 * kTileRows + kHeadDim / 2;   ///< of a head's block and row: query, scores, value
constexpr size_t window_words(int heads) { return (size_t) kPass * heads * (2 * kToldWords + kHeadDim); }
void window_heads(const HeadWeights& w, int heads, const Act8& q, const Act8& x, const Place* at, int T, const WindowTile* ring, const Act8& out,
                  uint32_t* told, uint32_t* abort, void* stream);
/// A sparse layer's cache, a row a position: int8 latents under a scale a kKeyGroup values, and the rope part turned by its position.
/// Then what the layer chooses rows by: a key for every kPool positions, int8 under a scale a half of it, in tiles of 16; and what the
/// last kTail positions, at p % kTail, give the key of their pool.
constexpr int kTail = 32;
struct PoolTile {
    int8_t keys[kIndexDim / 32][32][16];    ///< as WindowTile's
    float scale[2][kTileRows];
};

/// Optional BasinKV backing for a sparse layer. The leading `near` positions
/// stay in device memory. The suffix is one mapped, pinned host allocation
/// laid out as latent rows, scales, rotary rows and pool tiles. Keeping the
/// layout per layer lets the existing attention kernels use the same cache
/// representation in both modes.
struct BasinKV {
    uint8_t* cold = nullptr;       ///< mapped device pointer to the suffix
    int32_t near = 0;              ///< first position in `cold`, page aligned
    int32_t cells = 0;             ///< allocated positions, including padding

    size_t cold_bytes() const {
        const size_t n = cells > near ? (size_t) (cells - near) : 0;
        return n * (kLatent + 2 * kKeyGroups + 2 * kRope) + (n / (kPool * kTileRows)) * sizeof(PoolTile);
    }
};
struct SparseCache {
    int8_t* latent = nullptr;       ///< [positions][kLatent]
    uint16_t* scale = nullptr;      ///< FP16 [positions][kKeyGroups]
    uint16_t* rope = nullptr;       ///< BF16 [positions][kRope]
    PoolTile* pools = nullptr;      ///< [positions / (kPool kTileRows)]
    float* tail = nullptr;          ///< [kTail][2][kIndexDim]: a position's value and gate
    BasinKV basin;                  ///< --kv basinkv: cold rows in mapped host memory
};

#ifdef __CUDACC__
__device__ __forceinline__ int8_t* basin_latent(const SparseCache& c, size_t p) {
    if (!c.basin.cold || p < (size_t) c.basin.near) return c.latent + p * kLatent;
    return reinterpret_cast<int8_t*>(c.basin.cold + (p - c.basin.near) * kLatent);
}
__device__ __forceinline__ uint16_t* basin_scale(const SparseCache& c, size_t p) {
    if (!c.basin.cold || p < (size_t) c.basin.near) return c.scale + p * kKeyGroups;
    const size_t n = (size_t) (c.basin.cells - c.basin.near);
    const size_t off = n * kLatent;
    return reinterpret_cast<uint16_t*>(c.basin.cold + off + (p - c.basin.near) * kKeyGroups * sizeof(uint16_t));
}
__device__ __forceinline__ uint16_t* basin_rope(const SparseCache& c, size_t p) {
    if (!c.basin.cold || p < (size_t) c.basin.near) return c.rope + p * kRope;
    const size_t n = (size_t) (c.basin.cells - c.basin.near);
    const size_t off = n * (kLatent + kKeyGroups * sizeof(uint16_t));
    return reinterpret_cast<uint16_t*>(c.basin.cold + off + (p - c.basin.near) * kRope * sizeof(uint16_t));
}
__device__ __forceinline__ PoolTile* basin_pool(const SparseCache& c, size_t pool) {
    const size_t p = pool * kPool;
    if (!c.basin.cold || p < (size_t) c.basin.near) return c.pools + pool / kTileRows;
    const size_t n = (size_t) (c.basin.cells - c.basin.near);
    const size_t off = n * (kLatent + (kKeyGroups + kRope) * sizeof(uint16_t));
    return reinterpret_cast<PoolTile*>(c.basin.cold + off + ((p - c.basin.near) / (kPool * kTileRows)) * sizeof(PoolTile));
}
#endif
/// A window's rows in a sparse layer.
struct SparseWork {
    int8_t* codes = nullptr;        ///< [T][heads][kLatent]: the heads' queries in the latents' space
    float* scale = nullptr;         ///< [T][heads][kKeyGroups]
    uint16_t* turned = nullptr;     ///< BF16 [T][heads][kRope]
    int8_t* index = nullptr;        ///< [T][kIndexHeads][kIndexDim]: the indexer's queries
    float* index_scale = nullptr;   ///< [T][kIndexHeads][kIndexDim / 32]
    float* index_weight = nullptr;  ///< [T][kIndexHeads]
    float* scores = nullptr;        ///< [T][pools]
    int64_t pools = 0;              ///< of the cache, a multiple of 16
    int32_t* picked = nullptr;      ///< [T][kPools + 1]: how many, then the pools, ascending, the row's own last
    uint16_t* means = nullptr;      ///< FP16 [T][kSparseParts][heads][kLatent]: of a part's rows, by their probabilities
    float* parts = nullptr;         ///< [T][kSparseParts][heads][2]: the part's top score, and its sum of exp(score - top)
};
constexpr int kSparseParts = 32;    ///< of the rows that a row reads, 16 pools each
constexpr int kMostPools = 49152;   ///< of a cache: what sparse_pick chooses from

/// The queries of the heads and of the indexer; the rows' own latents and pools enter the cache.
void sparse_open(const LatentWeights& l, const HeadWeights& w, const IndexWeights& x, int heads, const Opened& o, const uint16_t* b, const Place* at, int T,
                 const SparseCache& c, const SparseWork& k, void* stream);
/// The scores of the pools before each row's own, the sum over the indexer's heads of weight max(0, query key), and the kPools - 1 best
/// of them (the lower number wins a tie). `first`: what row of `picked` the scores' first is.
void sparse_score(const Place* at, int T, const SparseCache& c, const SparseWork& k, void* stream);
void sparse_pick(const Place* at, int first, int T, const SparseWork& k, void* stream);
/// What the heads read of the picked rows, a part of them a block, and beside it gate x [T][heads kHeadDim]; then the parts as one, the values
/// times the sigmoid of that: out [T][heads kHeadDim] int8.
void sparse_heads(const Tiles& gate, int heads, const Act8& x, const Place* at, int T, const SparseCache& c, const SparseWork& k, float* gates, void* stream);
void sparse_values(const HeadWeights& w, int heads, const float* gate, int T, const SparseWork& k, const Act8& out, void* stream);

/// The card's part of an attention's output: FP16 into own [T][kEmbd] and to the other card. The columns are kHeadDim a head.
void attention_out(const Tiles& w, int heads, const Act8& x, int T, uint16_t* own, const Link& link, void* stream);

/// The first layer's dense block: hidden [T][kDenseFf / 2] BF16, then the card's part of the output.
void dense_in(const DenseWeights& w, const uint16_t* x, int T, uint16_t* hidden, void* stream);
void dense_out(const DenseWeights& w, const uint16_t* hidden, int T, uint16_t* own, const Link& link, void* stream);

/// The experts that a window's rows chose. A group is up to kPass rows of one expert, in the order of the experts.
struct Plan {
    int32_t groups = 0;
    int32_t expert[kRows * kUsed];
    alignas(8) int8_t row[kRows * kUsed][kPass];    ///< a group's rows first, then below 0; the card reads a group's as one word
    int8_t rank[kRows * kUsed][kPass];      ///< the expert's place among that row's own
    float weight[kRows][kUsed];             ///< of a row's own experts, in the order of their numbers
};
/// A row in the experts' width as two cards make it, half a card: words of four int8 values, then of a group's scale.
constexpr int kLatentWords = kExpertWidth / 4 / kCards + kExpertWidth / kUnit / kCards;
constexpr int kOutParts = kExpertWidth / 64;   ///< of the experts' width: a block of experts_out has one of a group's
struct ExpertWork {
    float* scores = nullptr;            ///< [T][kExperts]
    uint32_t* input = nullptr;          ///< words [T][kCards][kLatentWords]: this card's own copy of its half, and
    Link input_link;                    ///< the other half, over its words: `from` is `input` itself, `to` the other card's
    Act8 shared;                        ///< [T][kFfShare], the shared expert's hidden values
    Plan* plan = nullptr;
    Act8 hidden;                        ///< [kRows kUsed][kPass][kFfShare]
    float* parts = nullptr;             ///< [T][kUsed][kExpertWidth]: what each of a row's own experts makes of it
    uint32_t* made = nullptr;           ///< [kOutParts]: how many groups have left their part there; zero before and after
    float* sum = nullptr;               ///< [T][kExpertWidth / 2]: the card's half of its experts' sum
    Link sum_link;                      ///< FP16 words [T][kExpertWidth / 4]: the other card's part of that half
    float* shared_sum = nullptr;        ///< [T][kEmbd]: the shared expert's part of the block's output
};
/// The router's scores and the experts' input of a window's rows.
void experts_open(const ExpertWeights& w, int card, const uint16_t* b, int T, const ExpertWork& k, void* stream);
/// The kUsed likeliest of a row's sigmoid(score) + bias (the lower number wins a tie), weighed by their shares of the sigmoids; and the
/// shared expert's hidden values.
void experts_choose(const ExpertWeights& w, const Act8& x, int T, const ExpertWork& k, void* stream);
/// hidden = min(silu(gate y), 10) clip(up y, 10) of every row and expert.
void experts_in(const Tiles& w, int T, const ExpertWork& k, uint32_t* abort, void* stream);
/// The experts' weighted sums, a row's in the order of the experts' numbers; and the shared expert's part of the output.
void experts_out(const ExpertWeights& w, int card, int T, const ExpertWork& k, void* stream);
/// The card's part of the block's output, routed and shared: FP16 into own [T][kEmbd] and to the other card.
void experts_close(const ExpertWeights& w, int T, const ExpertWork& k, uint16_t* own, const Link& link, uint32_t* abort, void* stream);

/// logits[t][r] of the card's half of the vocabulary.
void head_rows(const Tiles& w, const Act8& x, int T, float* logits, int64_t ld, void* stream);

// ---- a prompt's rows, T <= kChunk -------------------------------------------------------------------------------------------
//
// The same arithmetic but for the order of the additions, and for three values between launches that are FP16: the output gate, an
// expert's part of a row, its card's part of the experts' sum. No launch waits for the other card: what crosses does so between them.

/// The gate's product as its sigmoid, FP16 [T][heads kHeadDim]; the others as `out` says. `sigmoids` null: out.kv and out.key alone.
void prompt_open(const LatentWeights& w, const uint8_t* index_key, const Tiles& gate, int heads, const uint16_t* b, const Act8& x, int T, const Opened& out,
                 uint16_t* sigmoids, void* stream);
/// The rows q [T][kQueryRank] normed: int8, and BF16 into b unless it is null.
void prompt_inner(const LatentWeights& w, const float* q, int T, const Act8& out, uint16_t* b, void* stream);
/// The cosine and the sine by which a head's pairs turn in rows at the rotary positions `places` [T], each [T][kRope / 2][2]: for the sliding
/// layers and for those that choose rows. Once a run: every head of every layer reads them.
struct RowAngles {
    float *window = nullptr, *sparse = nullptr;
};
void prompt_angles(const RopePos* places, int T, const RowAngles& out, void* stream);
/// The heads' queries as an attention takes them: in the latents' space int8 [T][heads][kLatent] under scales [T][heads][kKeyGroups], and
/// the rope part turned, BF16 [T][heads][kRope]. `angles`: RowAngles' of the layer's kind.
struct HeadQueries {
    int8_t* codes = nullptr;
    float* scale = nullptr;
    uint16_t* turned = nullptr;
};
void prompt_queries(const HeadWeights& w, int heads, const Act8& inner, const float* angles, int T, const HeadQueries& out, void* stream);
/// Cached rows one after the other, as SparseCache has them.
struct LatentRows {
    int8_t* latent = nullptr;       ///< [rows][kLatent]
    uint16_t* scale = nullptr;      ///< FP16 [rows][kKeyGroups]
    uint16_t* rope = nullptr;       ///< BF16 [rows][kRope]
    BasinKV basin;                  ///< optional mapped suffix when rows are written into a sparse cache
};
/// Where a sliding layer has its rows for a run: position p's is row p - window_base(pos), from kWindow before the run on.
constexpr int kSpan = 64;            ///< rows of a run that see the same cells
constexpr int kWindowRows = kWindow + kSpan + kChunk;
constexpr int window_base(int pos) { return pos / kSpan * kSpan - kWindow; }
/// The latents of the rows kv [T][kKeyRow]: a sparse layer's into its cache, a sliding layer's into its rows for the run. `places`, here and
/// below: the rows' rotary positions [T].
void prompt_latents(const LatentWeights& w, bool sparse, const float* kv, const Place* at, const RopePos* places, int T, const LatentRows& to, void* stream);
void prompt_latents(const LatentWeights& w, bool sparse, const float* kv, const Place* at, const RopePos* places, int T, const SparseCache& to, void* stream);
/// What a run reads of the ring, and what it leaves there.
void prompt_window_open(const WindowTile* ring, const Place* at, const LatentRows& to, void* stream);
void prompt_window_close(const LatentRows& from, const Place* at, int T, WindowTile* ring, void* stream);
/// A sliding layer's heads: their values times the sigmoids, out [T][heads kHeadDim] int8.
void prompt_window(const HeadWeights& w, int heads, const HeadQueries& q, const LatentRows& rows, const uint16_t* sigmoids, const Place* at, int T, const Act8& out,
                   void* stream);
/// A sparse layer's choice for a run. kTogether rows side by side, from a multiple of that on, read together the pools that one of them
/// chose: a row's values depend on these. The fewer rows, the fewer pools that most of them did not choose.
constexpr int kScoreRows = 160;      ///< whose scores are there at a time
constexpr int kTogether = 4;
constexpr int kMostTogether = kTogether * kPools;
constexpr int prompt_unions(int T) { return (T + kTogether - 1) / kTogether + 1; }   ///< at most
struct PromptSparse {
    uint16_t* key = nullptr;        ///< BF16 [T][kIndexDim]: the rows' keys for the indexer, normed
    float* own = nullptr;           ///< [T][2][kIndexDim]: their values and gates
    SparseWork k;                   ///< index, index_scale, index_weight and picked of T rows, scores [kScoreRows][pools]
    uint32_t* read = nullptr;       ///< [prompt_unions(T)][kMostTogether]: 256 times a pool plus a bit for each row that reads it, ascending
    int32_t* many = nullptr;        ///< [prompt_unions(T)]
    uint16_t* means = nullptr;      ///< BF16 [T][heads][kLatent]
};
/// The indexer's queries and weights from the inner queries b, BF16, and the residual x, BF16; the pools that the rows complete, and the cache's
/// tail, from key [T][kIndexDim]. `angles`: RowAngles::sparse. b null: the pools and the tail alone.
void prompt_index(const IndexWeights& w, const uint16_t* b, const uint16_t* x, const float* key, const Place* at, const RopePos* places, const float* angles, int T,
                  const SparseCache& c, const PromptSparse& k, void* stream);
void prompt_choose(const Place* at, int T, const SparseCache& c, const PromptSparse& k, void* stream);
/// What the heads read, k.means; then the values times the sigmoids, out [T][heads kHeadDim] int8.
void prompt_sparse(const HeadWeights& w, int heads, const HeadQueries& q, const SparseCache& c, const Place* at, int T, const PromptSparse& k, void* stream);
void prompt_values(const HeadWeights& w, int heads, const uint16_t* sigmoids, int T, const PromptSparse& k, const Act8& out, void* stream);
/// The card's part of an attention's output, FP16 [T][kEmbd].
void prompt_attention_out(const Tiles& w, int heads, const Act8& x, int T, uint16_t* own, void* stream);
/// The first layer's dense block; hidden BF16 [T][kDenseFf / 2].
void prompt_dense(const DenseWeights& w, const uint16_t* x, int T, uint16_t* hidden, uint16_t* own, void* stream);
/// The card's half of an n-gram layer's keys and value (EngramKeys::halves); x BF16 [T][kEngramIn] is the launch's own.
void prompt_engram(const EngramWeights& w, int card, const uint16_t* rows, const int32_t* valid, int T, uint16_t* x, uint16_t* own, void* stream);
/// own = w x, and `more` [T][kEmbd] unless it is null: BF16 units [kEmbd][cols], x BF16 [T][cols].
void prompt_back(const uint8_t* w, int cols, const uint16_t* x, int T, const float* more, uint16_t* own, void* stream);

/// The experts of a prompt's rows. A row's picks are in the order of the experts' numbers; an entry is a row's pick, and an expert's entries go one
/// after the other, in groups of up to kGroupRows.
constexpr int kGroupRows = 128;
constexpr int prompt_groups(int T) { return kExperts + (T * kUsed) / kGroupRows; }   ///< at most
struct PromptPlan {
    uint16_t* pick = nullptr;       ///< [T][kUsed]: the experts
    float* share = nullptr;         ///< [T][kUsed]: their weights
    int32_t* count = nullptr;       ///< [2][kExperts]: an expert's entries, and those that have their place
    int32_t* start = nullptr;       ///< [kExperts]: its first entry
    int32_t* entry = nullptr;       ///< [T kUsed]: kUsed times the row plus the pick
    int32_t* groups = nullptr;      ///< how many
    struct Group {
        int32_t expert, first, n;   ///< its entries
        int32_t kin;                ///< the first group of the expert, and how many it has times 65536
    }* group = nullptr;             ///< [prompt_groups(T)]
};
struct PromptExperts {
    float* scores = nullptr;        ///< [T][kExperts]
    Act8 input[kCards];             ///< [T][kExpertWidth / 2]: each card makes a half
    Act8 shared;                    ///< [T][kFfShare]
    PromptPlan plan;
    Act8 hidden;                    ///< [T kUsed][kFfShare], by entry
    uint16_t* parts = nullptr;      ///< FP16 [T][kUsed][kExpertWidth]: a row's experts times their weights
    float* sum = nullptr;           ///< [T][kExpertWidth / 2]: the card's half of its experts' sum
    uint16_t *give = nullptr, *got = nullptr;   ///< FP16, the other half for the other card, and what that one gives
    uint16_t* wide = nullptr;       ///< BF16 [T][kExpertWidth / 2]: the whole sum's half
    float* back = nullptr;          ///< [T][kEmbd]: the shared expert's part of the output
};
/// The scores, the card's half of `input`, and `shared`.
void prompt_experts_open(const ExpertWeights& w, int card, const uint16_t* b, const Act8& x, int T, const PromptExperts& k, void* stream);
void prompt_experts_choose(const float* bias, int T, const PromptExperts& k, void* stream);
/// The experts of every group, once both halves of `input` are here: `sum` and `give`.
void prompt_experts(const Tiles& in, const Tiles& out, int card, int T, const PromptExperts& k, void* stream);
/// The shared expert's part of the output, `back`.
void prompt_experts_shared(const ExpertWeights& w, int T, const PromptExperts& k, void* stream);
/// The card's part of the block's output, once `got` and `back` are here.
void prompt_experts_close(const ExpertWeights& w, int T, const PromptExperts& k, uint16_t* own, void* stream);

// ---- the drafter: a block of T <= kDrafts rows, from the last token's on ------------------------------------------------------
//
// A layer of it is attention_open, draft_queries, draft_heads, draft_values and attention_out, then draft_in and attention_out for its
// feed-forward block. The rows have the last token and then the mask in them; the token that a row gives enters the next row's logits
// alone, in draft_correct and draft_pick, a pair of launches a draft.

struct DraftLayer {
    const float *attn_norm = nullptr, *attn_post_norm = nullptr, *ffn_norm = nullptr;
    LatentWeights latent;
    HeadWeights head;
    Tiles in, out;                                             ///< Q8_0: gate and up [kDraftFf / 2][kEmbd], tile by tile; [kEmbd][kDraftFf / 2]
};
struct DraftWeights {
    Tiles fuse;                                                ///< Q8_0 [kEmbd / 2][2 kEmbd]: the card's half of the rows
    const float *token_norm = nullptr, *state_norm = nullptr;  ///< [kEmbd]
    const float* gate[kFusedRows] = {};                        ///< [kEmbd]
    const uint16_t* mask = nullptr;                            ///< BF16 [kEmbd]: the mask's embedding
    const float *output_norm = nullptr, *correct_state_norm = nullptr, *correct_token_norm = nullptr;   ///< [kEmbd]
    Tiles correct_state, correct_token;                        ///< Q8_0: gate and up [kEmbd / 2][kEmbd], tile by tile
    const uint8_t* down = nullptr;                             ///< BF16 units [kDraftRank][kEmbd / 2]
    Tiles out;                                                 ///< Q8_0: a tile has 32 tokens by kDraftRank columns, the second 16 where a tile's last half of columns is
    const float *scale = nullptr, *confidence = nullptr, *bias = nullptr;   ///< [kDrafts], [kEmbd + kDraftRank], [1]
};
/// Where a block stands, on the card.
struct DraftPlace {
    Place at;            ///< the last token's position
    int32_t token = 0;   ///< it
    int32_t row = 0;     ///< the row before it, in the window that was the last
};
/// A block's rows between its launches. The words are of the cards' exchanges, as a window's.
struct DraftWork {
    float* x = nullptr;             ///< [T][kEmbd]: the residual
    uint16_t* token = nullptr;      ///< BF16 [kEmbd]: the last token's embedding
    float* fused = nullptr;         ///< [kEmbd / 2]: the card's half of what the first rows get
    LatentRows own;                 ///< the rows' own latents, [T]
    float* lead = nullptr;          ///< [T][2][kEmbd / 2]: the correction's gate and up, of the rows' states alone
    float* chance = nullptr;        ///< [T]: the confidence, of the states alone
    float* logits = nullptr;        ///< [T][kVocab / 2]: the head's
    float* parts = nullptr;         ///< [kEmbd / 2 / kTileRows][kDraftRank]
    float* delta = nullptr;         ///< [kDraftRank]: the card's part
    uint64_t* best = nullptr;       ///< [2]: the card's likeliest token (draft_key), and the launch's own, zero before and after
    uint32_t* count = nullptr;      ///< zero before and after a launch
    Link token_link, fused_link, delta_link, best_link;        ///< words [kEmbd / 2], [kEmbd / 2], [kDraftRank], [4]
    uint64_t* found = nullptr;      ///< [kDrafts], the host's memory: the card's likeliest token of each row
    float* sure = nullptr;          ///< [kDrafts], the host's memory: how likely the model is to take it
};
/// A logit and its token as a number: the larger the likelier, the lower token first among equals. Never 0.
constexpr int32_t draft_token(uint64_t key) { return (int32_t) ~(uint32_t) key; }

/// The card's half of what the first rows get from the token's embedding, which the card that has it sends, and from the state before it:
/// states [][kEmbd] BF16, by the last window's rows.
void draft_fuse(const DraftWeights& w, int card, const uint16_t* embd, const DraftPlace* at, const uint16_t* states, const DraftWork& k, uint32_t* abort, void* stream);
/// What a step adds to the rows: with `own`, a sublayer's output as the cards' parts, times `norm` once it is normed, if there is one; without,
/// the rows start.
struct DraftAdd {
    const uint16_t* own = nullptr;
    Link link;
    const float* norm = nullptr;
};
/// The rows normed and weighed: `q`, and `b` when it has a place; after the last layer (`last`) also normed again for the correction: `state`.
struct DraftRead {
    const float* norm = nullptr;
    uint16_t* b = nullptr;
    Act8 q;
    bool last = false;
    Act8 state = {};
};
void draft_step(const DraftWeights& w, int card, const DraftAdd& a, const DraftRead& r, int T, const DraftWork& k, uint32_t* abort, void* stream);
/// The heads' queries, the rows' latents into k.own, and the list `picked` [][kPools + 1] of the row before the block as the block's.
void draft_queries(const LatentWeights& l, const HeadWeights& w, int heads, const Opened& o, const int32_t* picked, const DraftPlace* at, int T, const LatentRows& own,
                   const SparseWork& s, void* stream);
/// What every row reads of the cache `c`, as sparse_heads has it; then with it what the row reads of the block, up to itself.
void draft_heads(int heads, const DraftPlace* at, int T, const SparseCache& c, const SparseWork& s, void* stream);
void draft_values(const HeadWeights& w, int heads, const float* gate, int T, const LatentRows& own, const SparseWork& s, const Act8& out, void* stream);
/// The feed-forward block's hidden values, int8 [T][kDraftFf / 2]; the same of the correction, of the rows' states x: k.lead.
void draft_in(const Tiles& w, const Act8& x, int T, const Act8& hidden, void* stream);
void draft_lead(const Tiles& w, const Act8& x, int T, float* lead, void* stream);
/// The correction of row j's logits by the token before it, the likelier of what the cards found for row j - 1: the card's part of k.delta.
void draft_correct(const DraftWeights& w, int card, const uint16_t* embd, int j, const DraftWork& k, uint32_t* abort, void* stream);
/// Row j's likeliest token, and with `more` its embedding to the other card.
void draft_pick(const DraftWeights& w, int card, const uint16_t* embd, int j, bool more, const DraftWork& k, uint32_t* abort, void* stream);

}  // namespace granite::models::hy_v4_flash
