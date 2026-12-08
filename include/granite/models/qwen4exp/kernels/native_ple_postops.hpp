// include/granite/models/qwen4exp/kernels/native_ple_postops.hpp - the PLE layer after its two projections, for a
// decode window and for a prompt chunk (the arithmetic is in kernels/ple.hpp).
#pragma once

#include "granite/kernels/window_segs.hpp"
#include "granite/models/qwen4exp/kernels/ple.hpp"

namespace granite::models::qwen4exp {

/// A decode window's PLE after its projections, T rows in two launches: per row, element for element, the pending
/// residual write `R += block_out * 2 sigmoid(inject / hc)` into the hidden rows, the PLE block, the history advance
/// and a copy of the advanced history.
struct PleWindowArgs {
    float* R = nullptr;                 ///< [T][hc_dim] hidden rows: the pending write, then the result
    const float* block_out = nullptr;   ///< [T][n_embd] the pending write's block output
    const float* inject = nullptr;      ///< [T][hc] its inject
    const float* key = nullptr;         ///< [T][hc_dim] projected keys
    const float* value = nullptr;       ///< [T][n_embd] projected values
    /// NG_HIST rows per channel, advanced past the T rows.  With segments, [T][NG_HIST * hc_dim]: a segment's history
    /// is at its first row, and only those slots are read and advanced.
    float* history = nullptr;
    float* hist_snap = nullptr;         ///< [T][NG_HIST * hc_dim]: the history after each row
    /// The rows are segments of different conversations (n > 0): each segment's rows advance its own history in order,
    /// as a window of that segment alone would.
    granite::kernels::WindowSegs segs{};
    float* scratch = nullptr;           ///< 2 * T * hc_dim floats
    int T = 0;
};
/// Throws on a null pointer, an empty window or a segment table that does not cover the T rows.
void native_ple_window(const PleWindowArgs& a, const PleWeights& w, void* stream);

/// The prompt path: T tokens at once, element for element the arithmetic of the window without its pending write.
/// `key` (T x hc_dim) holds the projected keys; `hidden` (T x hc_dim) becomes the result; `value` T x n_embd;
/// `query_norm` (T x hc_dim, the normalized gated values) and `gate` (T x hc) are scratch; `history` (NG_HIST rows per
/// channel) is advanced past the T tokens.
void native_ple_postops_batch(const float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gate, int T, void* stream);

}  // namespace granite::models::qwen4exp
