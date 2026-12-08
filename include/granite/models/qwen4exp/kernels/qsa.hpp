// include/granite/models/qwen4exp/kernels/qsa.hpp - the sparse attention (QSA) layers' geometry, step record and
// indexer state.
//
// A QSA layer attends over a selection of its cached cells. An indexer pools one key per `idx_block` cells, scores
// the pooled blocks against its own query heads and keeps the best `idx_top_k` cells; the attention then reads only
// those cells. Every per-token value a kernel needs derives from the new cell's position and lives in a small device
// record (`step`), so the argument lists stay constant across tokens and the decode captures into a graph.
#pragma once

#include "granite/models/qwen4exp/shape.hpp"

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

struct QsaShapes {
    int64_t n_head = 0;     ///< query heads; a multiple of n_head_kv, q head h reads kv head h / (n_head / n_head_kv)
    int64_t n_head_kv = 0;  ///< key/value heads
    int64_t head_dim = 0;   ///< attention head width
    int64_t n_rot = 0;      ///< rotated dims of head_dim (and of idx_dim), NEOX pairs (i, i + n_rot / 2)
    int64_t idx_n_head = 0; ///< indexer query heads
    int64_t idx_dim = 0;    ///< indexer head width
    int64_t idx_block = 0;  ///< cells pooled into one indexer key
    int64_t idx_top_k = 0;  ///< cells of selection budget
    int64_t page_size = 0;  ///< KV page granule in cells
};

/// The model's geometry, or with `cards` = 2 one card's share of it: half the key/value heads and the query heads that
/// read them (the indexer stays whole). Every kernel here is built for these and refuses another.
inline constexpr QsaShapes qsa_shapes(int cards = 1) {
    QsaShapes s;
    s.n_head = kA3b.heads / cards;
    s.n_head_kv = kKvHeads / cards;
    s.head_dim = kHeadDim;
    s.n_rot = 64;
    s.idx_n_head = kIdxHeads;
    s.idx_dim = kA3b.idx_dim;
    s.idx_block = 4;
    s.idx_top_k = kIdxTopK;
    s.page_size = 4;   // one page per indexer block
    return s;
}
/// s is qsa_shapes(1) or qsa_shapes(2).
inline constexpr bool qsa_is_model_shape(const QsaShapes& s) {
    for (int cards = 1; cards <= 2; ++cards) {
        const QsaShapes m = qsa_shapes(cards);
        if (s.n_head == m.n_head && s.n_head_kv == m.n_head_kv && s.head_dim == m.head_dim && s.n_rot == m.n_rot &&
            s.idx_n_head == m.idx_n_head && s.idx_dim == m.idx_dim && s.idx_block == m.idx_block &&
            s.idx_top_k == m.idx_top_k && s.page_size == m.page_size)
            return true;
    }
    return false;
}

inline constexpr float qsa_rms_eps() { return 1e-6f; }
inline constexpr double qsa_freq_base() { return 1e7; }

/// The selection width `min(n_kv, idx_top_k + idx_block - 1)`: the budget is whole blocks plus the cells of the
/// incomplete tail block. Below it the selection is the identity.
inline constexpr int64_t qsa_selection_width(int64_t n_kv, const QsaShapes& s) {
    const int64_t w = s.idx_top_k + s.idx_block - 1;
    return n_kv < w ? n_kv : w;
}

/// The cells whose selection the top-k capacity is sized for: `cap` >= qsa_selection_width(kTopkMaxCells, s).
inline constexpr int64_t kTopkMaxCells = 32768;

/// The per-token values every QSA kernel reads, int32 device memory, one record per window row. All four derive
/// from the position (qsa_step_fill), so a caller cannot update one and forget another.
enum QsaStep : int {
    kStepPos = 0,     ///< the new cell's sequence position
    kStepNKv = 1,     ///< pos + 1: cells in the cache
    kStepNBid = 2,    ///< n_kv / idx_block: completed indexer blocks
    kStepWidth = 3,   ///< qsa_selection_width(n_kv, s): cells the selection returns
    kStepCount = 4,
};

inline constexpr uint64_t qsa_step_bytes() { return sizeof(int32_t) * (uint64_t) kStepCount; }

/// Fills a host record of kStepCount int32 from `pos` (>= 0), for one upload.
inline void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes& s) {
    const int64_t n_kv = pos + 1;
    host_step[kStepPos] = (int32_t) pos;
    host_step[kStepNKv] = (int32_t) n_kv;
    host_step[kStepNBid] = (int32_t) (n_kv / s.idx_block);
    host_step[kStepWidth] = (int32_t) qsa_selection_width(n_kv, s);
}

/// The indexer's per-layer state (device pointers):
///   tail      (idx_block - 1, idx_dim) f32   raw keys of the block being filled, slot = pos % idx_block
///   dead      (idx_dim,) f32                 the spare key, rms_norm(raw key of cell 0), constant after cell 0
///   pooled    (max_cells / idx_block + 1) rows of idx_dim f32, row b at pooled + b * pooled_stride: completed
///             block b, and the spare key at row n_bid
///   block_pos (1,) i32                       the last completed block's rotary position
struct QsaIndexerBuffers {
    float* tail = nullptr;
    float* dead = nullptr;
    float* pooled = nullptr;
    int64_t pooled_stride = 0;   ///< floats from a pooled row to the next (idx_dim: contiguous)
    int32_t* block_pos = nullptr;
};

}  // namespace granite::models::qwen4exp::kernels
