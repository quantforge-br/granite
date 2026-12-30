// src/models/muse_glimmer/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test
// can check it without linking the model.
#pragma once

#include "granite/model/meta.hpp"

#include <string>

namespace granite::models::muse_glimmer {

inline constexpr const char* kArch = "muse_glimmer";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    return model::meta_u(g, kArch, suffix);
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "vocab_size", "attention.head_count",
                          "attention.head_count_kv", "attention.key_length", "attention.sliding_window"})
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) { return model::describe_gguf(g, kArch); }

}  // namespace granite::models::muse_glimmer
