// include/granite/models/qwen4exp/kernels/qsa_select.hpp - the QSA indexer's block scores and top-k selection, for the
// rows of a window (or many prompt rows) at once and at long context.
//
//   qsa_block_scores      : one warp per (query, block), fp32; relu per indexer head, summed over the heads; block
//                           n_bid (the incomplete tail) scores the `dead` key and gets +1e9 when it has cells, so a
//                           query always keeps its own newest cells.
//   qsa_block_scores_bf16 : the same for prompt rows on the BF16 tensor cores (a tile of queries against stages of
//                           keys).
//   qsa_block_topk        : tiled candidate selection followed by a weighted radix select. Emits cells in ascending
//                           order with ties to the lowest index.
//
// Queries carry their own step record (pos, n_kv, n_bid, width) as everywhere else in QSA.
#pragma once

#include "granite/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>

namespace granite::models::qwen4exp::kernels {

/// scores [nq][max_blocks] (a row's width: every query's n_bid is below it); q_idx [nq][idx_n_head][idx_dim] (normed and
/// rotated); steps [nq][kStepCount]. Pooled row b is read at pooled + b * pooled_stride.
void qsa_block_scores(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx,
                      const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                      void* stream,
                      int64_t active_blocks = -1,    ///< > 0 launches only this many blocks (the batch's largest
                                                     ///< n_bid + 1; not for a captured graph)
                      bool skip_identity = false);   ///< nothing written when every query's selection is the
                                                     ///< identity (n_kv <= width: the top-k reads no score)

/// Round the completed pooled keys to BF16 once for all score batches in the prompt slice.
/// packed is a 16-byte aligned scratch plane of [rows][idx_dim] elements.
void qsa_pack_keys_bf16(const float* pooled, int64_t pooled_stride, int64_t rows, uint16_t* packed, void* stream);

constexpr int kScoreQueries = 32;   ///< Prompt queries per score tile.
/// qsa_block_scores on the BF16 tensor cores. The queries and the completed keys from qsa_pack_keys_bf16
/// use BF16, the products sum in FP32. A near tie can select differently from FP32.
/// The tail block n_bid is block_scores_kernel's arithmetic. active_blocks > 0: no query of the call has more blocks.
void qsa_block_scores_bf16(const uint16_t* packed, const float* dead, const float* q_idx,
                           const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                           void* stream, int64_t active_blocks);

/// Per-stream temporary space for the tiled top-k. No initialization is needed.
uint64_t qsa_topk_scratch_bytes(int64_t nq);

/// ids [nq][cap] (cells, ascending) from scores [nq][max_blocks]. cap >= qsa_selection_width(kTopkMaxCells, s).
/// active_blocks, if positive, bounds every n_bid + 1 including on graph replay. scratch is a device allocation
/// of qsa_topk_scratch_bytes(nq) bytes, or null to select from the full row.
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream,
                    int64_t active_blocks = -1, void* scratch = nullptr);

/// The plain kernel (256 threads, one shared histogram, keys read from memory on every radix pass): the same ids.
void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream);

}  // namespace granite::models::qwen4exp::kernels
