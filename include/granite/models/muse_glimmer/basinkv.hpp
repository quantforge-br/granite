// include/granite/models/muse_glimmer/basinkv.hpp - BasinKV for the global layers, in two forms.
//
// --kv basinkv moves only what no decode window reads: a stage's copy of the other card's head, which a long prompt goes
// through (session.cpp). It is exact at any length and is basin_prompt_attn alone.
//
// --kv basinkv-lossy, the rest of this file, takes cells of 4 bits alone: every cell of a card's head lies in pinned host
// memory as the model was trained to read it, and the card holds the leading tiles of each layer and a cache of the
// others (basin_clock.cuh). A page is a tile of kBasinTile positions, what a block of the attention stages.
//
// A prompt's chunk reads every position: the tiles past the resident ones cross the link in segments and a row's sums
// go on from one segment to the next, so the bits are those of a cache wholly on the card. A decode window reads the
// resident tiles and, while the slots hold them all (up to whole() positions), every other: it is exact too. Past that
// a window is an approximation: of the tiles past the resident ones its rows read the kBasinPick that weigh most by a
// bound on their keys (basin_select), the latest always among them. The slots hold twice as many, so that a tile many
// windows choose crosses the link once. What a window reads depends on its rows and the cells alone, never on what the
// card held before it.
//
// The bound: a tile's index is the middle c and the half range r of its keys, value by value. A query q scores no key of
// the tile above q . c + |q| . r; the estimate is q . c + kBasinReach |q| . r. The layers have no positions of their
// own, so nothing of a head's keys turns with their distance and one constant serves them all.
#pragma once

#include "granite/kernels/basin_clock.cuh"
#include "granite/models/muse_glimmer/kernels.hpp"

namespace granite::models::muse_glimmer {

constexpr int kBasinTile = 64;                             ///< positions of a page
constexpr int kBasinHot = 2048;                            ///< a layer's leading tiles on the card, at most
constexpr int kBasinSlots = 4096;                          ///< a layer's slots for the tiles past them
constexpr int kBasinPick = 2048;                           ///< tiles past the resident ones a window reads when not all fit
constexpr int kBasinRecent = 32;                           ///< of those, the ones before the window's own it always reads
constexpr float kBasinReach = 0.25f;                       ///< the weight of a tile's half range in its score
constexpr int64_t kBasinTileBytes = kBasinTile * (int64_t) kKvCell;
static_assert(kBasinPick <= kBasinSlots && kBasinRecent + 2 <= kBasinPick);

struct BasinKV {
    granite::kernels::BasinClock clock;   ///< a page: layer * tiles + tile; a layer's slots are a bank
    /// The card's tiles: each layer's slots, then each layer's resident tiles. map[] places both kinds.
    uint8_t* pool = nullptr;
    uint8_t* host = nullptr;              ///< mapped: layer l's position p at host + (l * ctx + p) * kKvCell
    uint16_t* index = nullptr;            ///< FP16 [layers][tiles][2][kHeadDim]: the middles, then the half ranges
    float* scores = nullptr;              ///< [kRows * 16][tiles], then a value a query, then one a tile
    int32_t* list = nullptr;              ///< [hot + kBasinSlots]: the tiles a window reads, in order
    int layers = 0, tiles = 0, hot = 0;   ///< tiles: of the context; hot: each layer's resident ones
    int slots = 0;                        ///< of a layer: kBasinSlots, 0 when every tile is resident
    int64_t ctx = 0;                      ///< positions, a multiple of kBasinTile

    GRANITE_BASIN_BOTH int64_t first_hot(int layer) const { return (int64_t) layers * slots + (int64_t) layer * hot; }
    GRANITE_BASIN_BOTH int64_t hot_cells() const { return (int64_t) hot * kBasinTile; }
    GRANITE_BASIN_BOTH uint8_t* host_layer(int layer) const { return host + (size_t) layer * (size_t) ctx * kKvCell; }
    /// Layer l's resident cells, positions 0 .. hot_cells() - 1.
    CellCache resident(int layer) const { return {pool + first_hot(layer) * kBasinTileBytes, kKvCell}; }
    bool paged(int64_t end) const { return end > hot_cells(); }
    /// The most positions whose windows are exact.
    int64_t whole() const { return hot_cells() + (int64_t) kBasinSlots * kBasinTile; }
    size_t pool_bytes() const { return (size_t) layers * (size_t) (hot + slots) * kBasinTileBytes; }
    size_t host_bytes() const { return (size_t) layers * (size_t) ctx * kKvCell; }
    size_t index_bytes() const { return (size_t) layers * tiles * 2 * kHeadDim * 2; }
    size_t score_floats() const { return (size_t) (kRows * 16 + 1) * tiles + kRows * 16; }
};

/// Empties the cache: only the resident tiles have a place.
void basin_reset(const BasinKV& b, void* stream);
/// The tiles from `tile` on of every layer were written: their slots hold what was there before.
void basin_retire(const BasinKV& b, int tile, void* stream);
/// The index of a layer's tiles [first, last), of the positions below `end`, from the cells in host memory.
void basin_index(const BasinKV& b, int layer, int first, int last, int64_t end, void* stream);
/// The tiles a window's rows (q [T][n_head][128], the first at pos0) read of a layer, into b.list, each brought to the
/// card. Returns how many.
int basin_select(const BasinKV& b, int layer, const float* q, int n_head, int64_t pos0, int64_t T, void* stream);
/// cell_attn over the tiles of b.list alone; a list of every tile leaves cell_attn's bits.
void basin_attn(const BasinKV& b, int layer, int listed, const float* q, int n_head, int64_t pos0, int64_t T, float* scratch,
                float* out, void* stream, const int32_t* tree = nullptr);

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
/// cell_attn's bits for any T <= kChunk, the cells of positions 0 .. resident - 1 read from `near` (null: none) and the
/// rest from `host`, one layer's mapped cells [positions][kv_cell(s.bits)].
void basin_prompt_attn(const BasinStage& s, const uint8_t* near, int64_t resident, const uint8_t* host, const float* q,
                       int n_head, int64_t pos0, int64_t T, float* scratch, float* out, void* stream, bool ahead = false);
/// Starts the first segment of a basin_prompt_attn to come (near null, the same host) on its way, for the card to have it
/// once it is done with what is on its stream. That call is the stage's next, and says it was asked for with `ahead`.
/// False when the segment holds cells of positions from pos0 on, which are not written yet: nothing is on its way.
bool basin_prompt_ahead(const BasinStage& s, const uint8_t* host, int64_t pos0);

/// tree_keep for the cells: in host memory, and on the card where the position is a resident one.
void basin_keep(const BasinKV& b, int64_t pos0, const TreePath& path, void* stream);

}  // namespace granite::models::muse_glimmer
