// include/granite/kernels/expert_halves.hpp - two cards' halves of a layer's routed experts (tensor parallelism).
//
// Card c holds the gate and up rows [c F, c F + F) of every expert, F half the experts' n_ff, and the same columns of
// every down row: each expert a blob of the half's layout (native_expert_layout at n_ff F). The gate and up halves are
// whole row ranges of the blob, read straight from the file (ExpertHalfRows); the down rows hold both halves side by
// side, so they land whole in RAM and each card's columns are cut from there (DownHalves).
#pragma once

#include "granite/kernels/native_expert_layout.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace granite::kernels {

/// Card `card`'s gate rows and up rows inside a whole blob of layout `whole`, at the half's n_ff `ff`: byte offsets and
/// lengths. They land at 0 and at the half's up_off.
struct ExpertHalfRows {
    uint64_t gate_at = 0, gate_bytes = 0, up_at = 0, up_bytes = 0;
};
inline ExpertHalfRows expert_half_rows(const NativeExpertLayout& whole, int card, int64_t ff) {
    const uint64_t f = (uint64_t) ff, c = (uint64_t) card;
    return {c * f * whole.gu_row, f * whole.gu_row, whole.up_off + c * f * whole.up_row, f * whole.up_row};
}

/// Whether experts of layout `whole` split into two of layout `half`: half the n_ff, half the down row.
inline bool expert_halves_split(const NativeExpertLayout& whole, const NativeExpertLayout& half) {
    return whole.n_ff == 2 * half.n_ff && half.d_row * 2 == whole.d_row && half.n_embd == whole.n_embd;
}

/// Every layer's whole down rows (and the blob's tail after them) of every expert, in RAM until each card has its half.
class DownHalves {
public:
    struct Layer {
        NativeExpertLayout whole, half;
        int n_expert = 0;
    };
    /// Where a card's half of one layer goes: blobs `stride` apart from `experts`, on `device`.
    struct Dest {
        int device = 0;
        uint8_t* experts = nullptr;
        uint64_t stride = 0;
    };

    /// Room for `layers`' down rows; false, with `err`, when RAM refuses.
    bool reserve(const std::vector<Layer>& layers, std::string& err);
    /// Where expert `e` of layer `l` lands: its down rows and tail, whole.bytes - whole.down_off bytes.
    uint8_t* expert(int l, int e) const;
    /// Every layer's half for both cards (dest[card][layer], at the half's down_off of each blob), through one page-locked
    /// slot; frees the RAM. Leaves `device` current.
    bool place(const std::vector<Dest> (&dest)[2], int device, std::string& err);

private:
    std::vector<Layer> layers_;
    std::vector<uint64_t> at_;   // layer l's first byte in stage_
    std::unique_ptr<uint8_t[]> stage_;
};

}  // namespace granite::kernels
