// include/granite/models/qwen4exp/kernels/hc_read.hpp - the hyper-connection read of a decode window (1..8 rows a
// launch) on the pack's E4M3 matrices, as one kernel.
//
// Per row t, with the four streams R[t][c] of kA3b.embd values and the matrices' E4M3 codes times their BF16 row scales:
//
//   R'[c] = R[c] + b * 2 sigmoid(inj_prev[c] / 4)            (when apply; b = f16(own), or f16(own) + f16(other card's);
//                                                             own = bo_prev, or the routed experts' combine
//                                                             sum_j c_w[j] * c_parts[j] + c_shared;
//                                                             with edit, b - edit_scale (b . E) E^T in its place)
//   xn[c] = bf16(R'[c] * rsqrt(mean(R'[c]^2) + eps) * w_norm[c])
//   inject[j] = w_inject[j] . xn                             (when w_inject)
//   lo = silu((w_down . e4m3(xn)) / 4)                       xn rounded to E4M3, one scale (amax / 448) per 512 values
//   mixed[d] = f16(mean_c xn[c][d] * sigmoid(w_up[c][d] . e4m3(lo)))   lo rounded to E4M3, one scale per row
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

/// The most rows of a window.
constexpr int kHcReadRows = 8;

struct HcReadArgs {
    int T = 0;                            ///< rows, 1 .. kHcReadRows; row t's data at the fixed strides below
    /// The read's place among its window's reads: 0, 1, 2, ... It selects the scratch's words and the LL buffers, so that no
    /// block waits for a count. A window has at least two reads, all of T rows; on one scratch, windows run one after the other.
    int index = 0;
    const float* R = nullptr;             ///< [T][4][2048]
    float* R_out = nullptr;               ///< [T][4][2048]; == R for the in-place update
    bool apply = false;                   ///< fold the previous half's write
    const float* bo_prev = nullptr;       ///< [T][2048]: the card's share of the write, or null when c_parts
    /// With two cards: the card's LL receive buffers (peer_exchange.hpp) [T][2048 / 2], where the other card's read of the same
    /// index sends its share, and the other card's, where this read sends its own; the read takes buffer index & 1 of each. It
    /// clears the words it received. Both buffers must start at zero. Null on one card.
    uint32_t* peer_ll[2] = {};
    uint32_t* send_ll[2] = {};
    uint32_t* abort = nullptr;            ///< with peer_ll: the pair's abort word
    const float* c_parts = nullptr;       ///< [T][c_k][2048]: the share formed here as the routed experts' combine
    const float* c_w = nullptr;           ///< [T][c_k]
    const float* c_shared = nullptr;      ///< [T][2048], or null (no shared expert term)
    const float* c_shared_gate = nullptr; ///< with c_shared: [T], raw; the shared row is scaled by its sigmoid. Or null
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
    float* mixed = nullptr;               ///< [T][2048], FP16 values
    void* xq = nullptr;                   ///< mixed's q8_1 blocks [T][2048 / 32] (36 bytes each), or null
    /// Device memory of hc_read_scratch_bytes() bytes, zeroed once before its first window. Reads that may run at the
    /// same time need their own.
    void* scratch = nullptr;
};
constexpr int kHcPicks = 8;   ///< the combine's c_k: the routed experts a row takes

size_t hc_read_scratch_bytes();

/// Enqueue the read on `stream`. Throws std::invalid_argument on bad arguments.
void hc_read(const HcReadArgs& a, void* stream);

}  // namespace granite::models::qwen4exp
