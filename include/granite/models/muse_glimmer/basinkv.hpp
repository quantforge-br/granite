// include/granite/models/muse_glimmer/basinkv.hpp - BasinKV for the global layers (--kv basinkv).
//
// It moves only what no decode window reads: a stage's copy of the other card's head, which a long prompt goes through
// (session.cpp), lies in pinned host memory. A chunk reads every position of it: the cells cross the link in segments and
// a row's sums go on from one segment to the next, so the bits are those of a cache wholly on the card, at any length.
#pragma once

#include "granite/models/muse_glimmer/kernels.hpp"

namespace granite::models::muse_glimmer {

constexpr int kBasinTile = 64;   ///< positions a block of the attention stages at a time

/// What a chunk's segments go through on a card.
struct BasinStage {
    static constexpr int kTiles = 1024;   ///< of a segment
    uint8_t* buffer[2] = {};              ///< [kTiles] tiles each
    float* sums = nullptr;                ///< basin_sums_floats()
    void* copies = nullptr;               ///< the segments' own stream
    void *landed[2] = {}, *spent[2] = {}; ///< events, a buffer each
    int bits = 4;                         ///< of the cells
    static constexpr int64_t tile_bytes(int bits) { return kBasinTile * (int64_t) kv_cell(bits); }
    static size_t bytes(int bits);        ///< what a card holds for it
};
size_t basin_sums_floats();
inline size_t BasinStage::bytes(int bits) { return 2 * (size_t) (kTiles * tile_bytes(bits)) + basin_sums_floats() * 4; }
/// cell_attn's bits for any T <= kChunk over `host`, one layer's mapped cells [positions][kv_cell(s.bits)].
void basin_prompt_attn(const BasinStage& s, const uint8_t* host, const float* q, int n_head, int64_t pos0, int64_t T,
                       float* scratch, float* out, void* stream, bool ahead = false);
/// Starts the first segment of a basin_prompt_attn to come (the same host) on its way, for the card to have it once it is
/// done with what is on its stream. That call is the stage's next, and says it was asked for with `ahead`.
/// False when the segment holds cells of positions from pos0 on, which are not written yet: nothing is on its way.
bool basin_prompt_ahead(const BasinStage& s, const uint8_t* host, int64_t pos0);

}  // namespace granite::models::muse_glimmer
