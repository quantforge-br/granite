#pragma once

#include "models/muse_glimmer/pack.hpp"

namespace granite::models::muse_glimmer {

struct EditOptions { std::string path; std::string strength; };
constexpr int kEditWidth = 6656;
constexpr int kEditLayers = 52;
constexpr int kEditStride = 2 * (kEditWidth + 1);
struct Edit { std::vector<float> data; };
bool read_edit(const Pack& pack, const EditOptions& options, Edit& edit, std::string& err);

}  // namespace granite::models::muse_glimmer
