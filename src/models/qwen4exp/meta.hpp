// src/models/qwen4exp/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.  open_pack checks every width; this checks the ones that make the shape.
#pragma once

#include "granite/artifact/gguf_reader.hpp"
#include "granite/model/adapter.hpp"
#include "granite/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/pack.hpp"

#include <string>

namespace granite::models::qwen4exp {

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    const Shape& s = kA3b;
    const struct {
        const char* key;
        uint64_t built;
    } widths[] = {{"block_count", (uint64_t) kLayers}, {"embedding_length", (uint64_t) s.embd},
                  {"attention.head_count", (uint64_t) s.heads}, {"ssm.time_step_rank", (uint64_t) s.gdn_v},
                  {"attention.indexer.key_length", (uint64_t) s.idx_dim}, {"expert_feed_forward_length", (uint64_t) s.ff},
                  {"hyper_connection.low_rank", (uint64_t) s.lr}, {"expert_count", (uint64_t) kExperts},
                  {"expert_used_count", (uint64_t) kTopK}};
    for (const auto& w : widths)
        if (key_u(g, w.key) != w.built)
            return std::string(kArch) + "." + w.key + " = " + std::to_string(key_u(g, w.key)) +
                   ": granite runs Qwen4-35B-A3B only, built for " + std::to_string(w.built);
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.n_expert_shared = 1;
    d.context_length = (int64_t) key_u(g, "context_length");
    d.n_vocab = kVocab;
    return d;
}

}  // namespace granite::models::qwen4exp
