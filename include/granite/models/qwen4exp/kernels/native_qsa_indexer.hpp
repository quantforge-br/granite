// include/granite/models/qwen4exp/kernels/native_qsa_indexer.hpp - the QSA indexer's key cache: raw keys of the block
// being filled, pooled keys of completed blocks, and the spare key.
//
// fp16-rounded raw-key tail / f32 pooling / weighted RMS norm / text rotary embedding, at the fixed geometry
// idx_dim 128, idx_block 4, n_rot 64, in the buffers of QsaIndexerBuffers: tail[3][128] stores the fp16-rounded raw
// values of the block being filled; dead[128] is the spare key (cell 0's key repeated); pooled holds the completed
// blocks followed by the spare; block_pos[1] changes only on a completion and records that block's rotary position.
//
// A relative position is a cell index, advancing 0..max_cells-1 (kStepPos). The sequence is text and contiguous,
// with a nonnegative pos_base divisible by four; clear the state before starting a new sequence. Completed block b
// rotates at pos_base + 4*b; the spare always rotates at zero. Under rope scaling the zero angle keeps the spare's
// rotation an identity, and YaRN's mscale rides in through cos(0) on both the pooled keys and the indexer queries,
// so the selection is unchanged.
//
// Explicit nonnull stream; no allocation or synchronization. All spans aligned, disjoint and live through graph
// replay, with finite values; raw values must round to finite fp16 and epsilon must be finite and positive.
// max_cells is a positive fixed capacity; pos_base + max_cells must fit int32. Out-of-range device positions are
// ignored.
#pragma once

#include "granite/kernels/rope_scaling.hpp"
#include "granite/models/qwen4exp/kernels/qsa.hpp"

namespace granite::models::qwen4exp::kernels {

/// The appends of cells [p0, p0 + n) at once, leaving the buffers exactly as n single appends in order would (a
/// prompt chunk appends before any query reads the state). raw [n][128]. Host-side positions (not for a captured
/// graph).
/// Optional grid points to [n][3] rotary coordinates with the unfinished block's first triple
/// at grid - 3 * (p0 % 4). The block position and cache addresses stay in physical cells.
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const granite::kernels::RopeScaling& scaling, void* stream,
                                     const int32_t* grid = nullptr);

/// Every QSA layer's commit in one launch: layer l's tail restored from tail_snap, then rows raw + t * idx_dim
/// appended at relative positions pos[t] (t < n_tok, < 0 skipped), as n_tok native_qsa_indexer_append calls with
/// pos_base 0 would, bitwise. With rope_pos, row t's pooled key rotates by rope_pos[t * rope_stride] - pos[t] more,
/// as the window's own append rotated it.
constexpr int kQsaCommitMaxLayers = 16;
struct QsaCommitLayer {
    const float* raw = nullptr;
    const float* tail_snap = nullptr;
    const float* gamma = nullptr;
    float *tail = nullptr, *dead = nullptr, *pooled = nullptr;
    int32_t* block_pos = nullptr;
    int max_cells = 0;
    int pooled_stride = 0;   ///< floats from a pooled row to the next
};
struct QsaCommitLayers {
    QsaCommitLayer layer[kQsaCommitMaxLayers];
    const int32_t* pos = nullptr;
    const int32_t* rope_pos = nullptr;   ///< the window's K rotary positions (null: the cell positions)
    int rope_stride = 0;
    float epsilon = 0.0f;
    int n_layers = 0, n_tok = 0;
};
void native_qsa_indexer_commit_layers(const QsaCommitLayers& a, const QsaShapes& s,
                                      const granite::kernels::RopeScaling& scaling, void* stream);

/// Append one raw indexer key (idx_dim fp32, never normed or rotated) at the device relative position, pooling the
/// block if this cell completes it. rope_pos_device: the row's K rotary position; a completed block's pooled key
/// rotates by its difference from the cell, the block position unchanged (null: no difference).
void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device,
                               int32_t pos_base, const float* gamma, float epsilon,
                               const QsaIndexerBuffers& buffers, const QsaShapes& shapes,
                               int64_t max_cells, const granite::kernels::RopeScaling& scaling, void* stream,
                               const int32_t* rope_pos_device = nullptr);

/// Loads this file's kernels now (their first launch otherwise loads them inside the first prompt).
void native_qsa_indexer_warm();

}  // namespace granite::models::qwen4exp::kernels
