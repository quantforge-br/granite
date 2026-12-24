// include/granite/models/qwen4exp/kernels/hc_prompt.hpp - the hyper-connection read of a prompt chunk (any number of
// rows) on the pack's E4M3 matrices: the arithmetic of hc_read.hpp, as four launches.
//
// The encode has hc_read's arithmetic, a block a row's two streams: R' (when apply), xn, the injection partials, the E4M3
// codes of xn and their segment scales come out bit for bit as a decode window's. The down and up products then run as
// tiled GEMMs on the f16 tensor cores (E4M3 to f16 is exact), the down product's partials summed per 512-value segment
// and folded with the segment scales in segment order; only the FP32 order inside a segment differs from hc_read, so lo
// and mixed agree with it to FP32 rounding (and to the E4M3 rounding of lo that such a difference can flip).
#pragma once

#include <cstddef>
#include <cstdint>

namespace granite::models::qwen4exp {

struct HcPromptArgs {
    int T = 0;                            ///< rows, >= 1
    float* R = nullptr;                   ///< [T][4][2048]; R' written back in place when apply
    bool apply = false;                   ///< fold the previous half's write
    const uint16_t* bo = nullptr;         ///< FP16 [T][2048] (when apply): this card's share of the write
    const uint16_t* bo_peer = nullptr;    ///< FP16 [T][2048], or null: the other card's, added to bo's in FP32
    const float* edit = nullptr;          ///< the write's edit (hc_read.hpp), or null
    float edit_scale = 0.f;
    const float* inj_prev = nullptr;      ///< [T][4], raw (the gate is taken here)
    const float* w_norm = nullptr;        ///< [4 * 2048] f32
    const uint8_t* down_codes = nullptr;  ///< E4M3 [256][4 * 2048]
    const uint16_t* down_scales = nullptr;///< BF16 [256]
    const uint8_t* up_codes = nullptr;    ///< E4M3 [4 * 2048][256]
    const uint16_t* up_scales = nullptr;  ///< BF16 [4 * 2048]
    const uint16_t* w_inject = nullptr;   ///< BF16 [4][4 * 2048], or null
    float eps = 1e-6f;
    float* inject_out = nullptr;          ///< [T][4] (when w_inject)
    uint16_t* mixed = nullptr;            ///< FP16 [T][2048]
    void* scratch = nullptr;              ///< hc_prompt_scratch_bytes(T) bytes, 256-byte aligned
};

/// Scratch bytes of a read of up to `max_rows` rows.
size_t hc_prompt_scratch_bytes(int max_rows);
/// Enqueue the read on `stream`. Throws std::invalid_argument on bad arguments.
void hc_prompt_read(const HcPromptArgs& a, void* stream);

}  // namespace granite::models::qwen4exp
