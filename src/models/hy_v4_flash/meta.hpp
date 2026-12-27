// src/models/hy_v4_flash/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "granite/artifact/gguf_reader.hpp"
#include "granite/model/adapter.hpp"

#include <string>

namespace granite::models::hy_v4_flash {

inline constexpr const char* kArch = "hy_v4_flash";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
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

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.context_length = (int64_t) key_u(g, "context_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.n_vocab = (int64_t) key_u(g, "vocab_size");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace granite::models::hy_v4_flash
