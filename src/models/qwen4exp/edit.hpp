// Runtime residual edit for Qwen4-35B-A3B: OpenUncensored's safetensors file, loaded at start instead of a pack's
// residual_edit section. The bases keep the same layout as the section (F32 [n_embd][kEditRank] a layer, 16-byte
// aligned), each layer's writers sharing one basis and scale.
#pragma once

#include "models/qwen4exp/pack.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace granite::models::qwen4exp {

struct EditOptions {
    std::string path;
    std::string strength;
};

/// The runtime edit's device image: the bases packed in layer order (each n_embd*kEditRank floats, so every basis
/// stays 16-byte aligned), and the layers mapped into it (basis relative to `bytes`).
struct Edit {
    std::vector<uint8_t> bytes;
    std::vector<ResidualEdit> layers;
};

constexpr size_t kEditMaxBytes = 4 << 20;

/// Reads the file named by `options.path` and validates it with the same entry checks as a pack's residual_edit
/// section. No path leaves `edit` empty; a strength of 0 disables the edit; a pack with its own section beside --edit,
/// or --edit-strength without --edit, is refused.
bool read_edit(const Pack& pack, const EditOptions& options, Edit& edit, std::string& err);

}  // namespace granite::models::qwen4exp
