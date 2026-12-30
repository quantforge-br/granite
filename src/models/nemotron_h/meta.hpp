// src/models/nemotron_h/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "granite/model/meta.hpp"

#include <string>

namespace granite::models::nemotron_h {

inline constexpr const char* kArch = "nemotron_h";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    return model::meta_u(g, kArch, suffix);
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "embedding_length", "vocab_size", "attention.head_count", "attention.head_count_kv",
                          "attention.key_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
                          "expert_shared_feed_forward_length", "ssm.head_count", "ssm.state_size", "ssm.group_count"})
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) { return model::describe_gguf(g, kArch); }

}  // namespace granite::models::nemotron_h
