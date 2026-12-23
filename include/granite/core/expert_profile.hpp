// include/granite/core/expert_profile.hpp - which routed experts a start puts in VRAM first.
#pragma once

#include "granite/core/model_file.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace granite::core {

/// The expert profile, the model's `profile` section: `version, n_layers, n_expert, slots, n_ranked` (uint32,
/// little-endian), then `n_ranked` `(layer, expert)` pairs (uint16 each) ranked by descending routing frequency, then
/// an `n_layers x n_expert` int32 table of each pair's rank (-1: not ranked).  A profile ranked by frequency over a
/// whole trace beats filling the tier with the first distinct experts a run routes.
///
/// The frequency table is not returned: the engine measures the hit rate by running rather than by re-deriving what
/// the file claims.
bool read_expert_profile(const FileRange& range, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err);

}  // namespace granite::core
