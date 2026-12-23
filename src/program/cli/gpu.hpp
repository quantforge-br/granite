#pragma once

#include <optional>
#include <vector>
#include "granite/program/gpu_select.hpp"

namespace granite::program { struct CommonOptions; }

namespace granite::program::cli {

// An exit code for --gpu-plan or a failed choice; otherwise selected cards and roles are applied.
std::optional<int> select_gpus(CommonOptions& o, std::vector<GpuCard>& chosen_cards, int max_expert_tiers);

}  // namespace granite::program::cli
