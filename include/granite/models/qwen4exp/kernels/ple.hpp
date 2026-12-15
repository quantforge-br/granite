// include/granite/models/qwen4exp/kernels/ple.hpp - the per-layer n-gram embedding (PLE): its widths, the n-gram hash's
// constants, the PLE layer's weights and the key projection of a window's gathered rows.
//
// One token: sixteen rows of the n-gram table, flattened head-slowest into one n_embd-wide vector `emb`, update the
// token's residual streams:
//
//     key        = grouped_norm(ple_key @ emb, ple_norm_key)    hc_dim: per-stream RMS, then a [hc][n_embd] gamma
//     query      = grouped_norm(hidden, ple_norm_query)
//     value      = ple_value @ emb                              n_embd
//     s[h]       = sum_c(key[h][c] * query[h][c]) / sqrt(n_embd)
//     gate[h]    = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
//     gated[h]   = value * gate[h]                              the value broadcast over the streams
//     normalized = grouped_norm(gated, ple_norm_conv)           the convolution's input
//     conv       = sum_k kW[k][c] * normalized[t - (kern - 1 - k) * ngram][c]
//     out        = hidden + gated + silu(conv)
//
// The convolution's state is the history of NORMALIZED rows (not the gated ones), row-fastest: hist[c * NG_HIST + r],
// oldest first.  `ple_conv1d.weight` is [hc_dim][kern] with the tap fastest, so tap k of channel c is kW[k + kern * c].
// `ple_key` and `ple_value` are BF16 rows [out][n_embd].
#pragma once

#include "granite/models/qwen4exp/shape.hpp"

#include <cstdint>

namespace granite::models::qwen4exp {

inline constexpr int NGRAM_SIZE = 3;            ///< qwen4exp.ple.ngram_size
inline constexpr int HEADS_PER_NGRAM = 8;       ///< qwen4exp.ple.heads_per_ngram
inline constexpr int PLE_N_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM;   ///< table rows per token
inline constexpr int PLE_CONV_KERNEL = 4;       ///< qwen4exp.ple.conv_kernel
inline constexpr int32_t PLE_EOS_TOKEN_ID = 248044;
inline constexpr int NG_N_EMBD = kA3b.embd;
inline constexpr int NG_HC = kHcStreams;
inline constexpr int NG_HC_DIM = NG_HC * NG_N_EMBD;
/// Values per table row (qwen4exp.embedding_length_per_layer_input): sixteen rows are one n_embd vector.
inline constexpr int PLE_HEAD_DIM = NG_N_EMBD / PLE_N_HEADS;
/// An IQ4_NL row: whole 32-value blocks of 18 bytes.
inline constexpr int PLE_ROW_BYTES = PLE_HEAD_DIM / 32 * 18;
inline constexpr int PLE_Q8_ROW_BYTES = PLE_HEAD_DIM / 32 * 34;
/// Normalized rows the convolution keeps: its taps reach (kern - 1) * ngram rows back.
inline constexpr int NG_HIST = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE;
inline constexpr int32_t TOKEN_NULL = -1;       ///< a missing predecessor (llama's LLAMA_TOKEN_NULL)
inline constexpr float NG_RMS_EPS = 1e-6f;
static_assert(PLE_HEAD_DIM * PLE_N_HEADS == NG_N_EMBD && PLE_HEAD_DIM % 32 == 0, "a row is whole IQ4_NL blocks");

/// The hash's constants, from the pack's metadata (ple_consts_from_meta): one multiplier per n-gram position, and per
/// table head its rows (a prime) and its first row.
struct PleConsts {
    uint64_t mult[NGRAM_SIZE];
    uint64_t vocab[PLE_N_HEADS];
    uint64_t offset[PLE_N_HEADS];
    int32_t eos = PLE_EOS_TOKEN_ID;   ///< the id that ends a document: the history behind it is cut
};

/// The PLE layer's weights (`blk.1.*`), on the card.
///
///   key_bf16                 `ple_key.weight` BF16 [hc_dim][n_embd], w[o * n_embd + i]
///   value_bf16               `ple_value.weight` BF16 [n_embd][n_embd]
///   norm_key/query/conv      F32 [hc][n_embd], applied as `x * w` (no (1 + w) folding)
///   conv1d_f16               `ple_conv1d.weight` F16, kW[k + PLE_CONV_KERNEL * c]
struct PleWeights {
    const uint16_t* key_bf16 = nullptr;
    const uint16_t* value_bf16 = nullptr;
    const float* norm_key = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv = nullptr;
    const uint16_t* conv1d_f16 = nullptr;
};

/// The key projections of T contiguous embedding rows, emb [T][n_embd] -> key [T][hc_dim], each row bitwise its
/// single-row BF16 MMVF (bf16_gemv_fp32_mmvf_multi, eight rows a launch). Throws on a null pointer or T < 1.
void ple_key_rows(const float* emb, int T, const PleWeights& w, float* key, void* stream);

}  // namespace granite::models::qwen4exp
