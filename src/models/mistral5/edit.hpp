#pragma once

#include "models/mistral5/pack.hpp"


namespace granite::models::mistral5 {

struct EditOptions {
    std::string path;
    std::string strength;
};

// Column-major basis vectors, followed by their three gains, per logical mixer.
constexpr int kEditWidth = 3072;
constexpr int kEditStride = 3 * (kEditWidth + 1);
constexpr int kEditFirst = 8, kEditLast = 35;
struct Edit {
    std::vector<float> data;
    std::vector<int> offsets;  // one per forward block, -1 for an unedited write
};
bool read_edit(const Pack& pack, const EditOptions& options, Edit& edit, std::string& err);
bool parse_edit(const std::vector<uint8_t>& bytes, const Geometry& geo, const std::string& strength,
                Edit& edit, std::string& err);

}  // namespace granite::models::mistral5
