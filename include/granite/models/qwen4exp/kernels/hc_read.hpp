// include/granite/models/qwen4exp/kernels/hc_read.hpp - the hyper-connection read of a decode window (1..8 rows a
// launch) on the pack's E4M3 matrices, as one kernel.
//
// Per row t, with the four streams R[t][c] of kA3b.embd values and the matrices' E4M3 codes times their BF16 row scales:
//
//   R'[c] = R[c] + b * 2 sigmoid(inj_prev[c] / 4)            (when apply; b = bo_prev, bo_prev + the other card's part,
//                                                             or the routed experts' combine
//                                                             sum_j c_w[j] * c_parts[j] + c_shared;
//                                                             with edit, b - edit_scale (b . E) E^T in its place)
//   xn[c] = bf16(R'[c] * rsqrt(mean(R'[c]^2) + eps) * w_norm[c])
//   inject[j] = w_inject[j] . xn                             (when w_inject)
//   lo = silu((w_down . e4m3(xn)) / 4)                       xn rounded to E4M3, one scale (amax / 448) per 512 values
//   mixed[d] = mean_c xn[c][d] * sigmoid(w_up[c][d] . e4m3(lo))   lo rounded to E4M3, one scale per row
//
// and mixed's q8_1 blocks (when xq). R' goes to R_out when R_out is set and either apply or R_out != R. The E4M3
// products are exact; their sums are FP32. A row's outputs do not depend on the other rows of its window or on its place
// in it. Row data is contiguous at the strides below; the float rows, codes and w_inject are 16-byte aligned.
#pragma once

#include "granite/kernels/peer_exchange.hpp"
#include "granite/models/qwen4exp/shape.hpp"

#include <cstddef>
#include <cstdint>

#include <vector_types.h>

namespace granite::models::qwen4exp {

/// Rows one launch takes; a wider window runs as consecutive launches of this many rows.
constexpr int kHcReadRows = 8;

struct HcReadArgs {
    int T = 0;                            ///< rows, >= 1; row t's data at the fixed strides below
    const float* R = nullptr;             ///< [T][4][2048]
    float* R_out = nullptr;               ///< [T][4][2048]; == R for the in-place update
    bool apply = false;                   ///< fold the previous half's write
    const float* bo_prev = nullptr;       ///< [T][2048], or null when c_parts
    const float* bo_peer = nullptr;       ///< [T][2048], or null: the other card's part of b, added to bo_prev's
    /// The card's LL receive buffers [T][2048] (peer_exchange.hpp), or null: the other card's share of b, which its
    /// send wrote into the buffer selected by (*seq + 1) & 1. After all streams have read the words the kernel
    /// clears both slots of each word, then counts the exchange in seq. Both buffers must start at zero.
    uint2* peer_ll[2] = {};
    uint32_t* seq = nullptr;              ///< with peer_ll: the card's count of exchanges
    uint32_t* abort = nullptr;            ///< with peer_ll: the pair's abort word
    const float* c_parts = nullptr;       ///< [T][c_k][2048]: b formed here as the routed experts' combine
    const float* c_w = nullptr;           ///< [T][c_k]
    const float* c_shared = nullptr;      ///< [T][2048], or null (no shared expert term)
    int c_k = 0;
    /// With apply: the write's edit, or null. E [2048][kEditRank] f32 with orthonormal columns, 16-byte aligned; it
    /// takes the whole write (both cards' parts added), its two dots summed in one order on every card.
    const float* edit = nullptr;
    float edit_scale = 0.f;
    const float* inj_prev = nullptr;      ///< [T][4], raw (the gate is taken here)
    const float* w_norm = nullptr;        ///< [4 * 2048] f32, the stored (1 + w)
    const uint8_t* down_codes = nullptr;  ///< E4M3 [256][4 * 2048]
    const uint16_t* down_scales = nullptr;///< BF16 [256]
    const uint8_t* up_codes = nullptr;    ///< E4M3 [4 * 2048][256]
    const uint16_t* up_scales = nullptr;  ///< BF16 [4 * 2048]
    const uint16_t* w_inject = nullptr;   ///< BF16 [4][4 * 2048], or null (the head's read)
    float eps = 1e-6f;
    float* inject_out = nullptr;          ///< [T][4] (when w_inject)
    float* mixed = nullptr;               ///< [T][2048]
    void* xq = nullptr;                   ///< mixed's q8_1 blocks [T][2048 / 32] (36 bytes each), or null
    /// Device memory of hc_read_scratch_bytes() bytes, zeroed once before its first read; the read leaves it ready for
    /// the next. Reads that may run at the same time need their own.
    void* scratch = nullptr;
};

size_t hc_read_scratch_bytes();

/// Enqueue the read on `stream`. Throws std::invalid_argument on bad arguments.
void hc_read(const HcReadArgs& a, void* stream);

}  // namespace granite::models::qwen4exp
