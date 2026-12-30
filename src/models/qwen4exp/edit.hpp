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

constexpr size_t kEditMaxBytes = 4 << 20;

/// Load an external edit into the pack. A packed edit precludes both external options, even with zero gains.
bool read_edit(Pack& pack, const EditOptions& options, std::string& err);

}  // namespace granite::models::qwen4exp
