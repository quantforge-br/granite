// src/models/hy_v4_flash/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "granite/model/meta.hpp"

#include <string>

namespace granite::models::hy_v4_flash {

inline constexpr const char* kArch = "hy_v4_flash";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    return model::meta_u(g, kArch, suffix);
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "embedding_length", "vocab_size", "attention.q_lora_rank", "attention.kv_lora_rank",
                          "attention.key_length_mla", "attention.sliding_window", "attention.indexer.top_k", "expert_count",
                          "expert_used_count", "expert_feed_forward_length", "expert_latent_length", "hyper_connection.count",
                          "ple.ngram_size"})
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) { return model::describe_gguf(g, kArch); }

}  // namespace granite::models::hy_v4_flash
