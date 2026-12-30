// src/models/mistral5/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "granite/model/meta.hpp"

#include <string>

namespace granite::models::mistral5 {

inline constexpr const char* kArch = "mistral5";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    return model::meta_u(g, kArch, suffix);
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "embedding_length", "attention.head_count", "expert_count", "expert_latent_length",
                          "gdp.head_count"})
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    if (!g.get(std::string(kArch) + ".layer_pattern")) return std::string("missing ") + kArch + ".layer_pattern";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) { return model::describe_gguf(g, kArch); }

}  // namespace granite::models::mistral5
