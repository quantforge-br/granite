#pragma once

#include "models/muse_glimmer/pack.hpp"

namespace granite::models::muse_glimmer {

struct EditOptions { std::string path; std::string strength; };
constexpr int kEditWidth = 6656;
constexpr int kEditLayers = 52;
constexpr int kEditStride = 2 * (kEditWidth + 1);
struct Edit {
    std::vector<float> data;

    // The card holds only vectors. Each writer with zero gain takes its unedited path.
    const float* basis(const float* vectors, int layer, int kind, float& gain) const {
        const size_t index = (size_t) layer * 2 + kind;
        gain = data.empty() ? 0.f : data[index * (kEditWidth + 1) + kEditWidth];
        return gain == 0.f ? nullptr : vectors + index * kEditWidth;
    }
};
bool read_edit(const Pack& pack, const EditOptions& options, Edit& edit, std::string& err);

}  // namespace granite::models::muse_glimmer
