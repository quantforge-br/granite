// include/granite/model/meta.hpp - a model's sizes from a file's metadata, by the prefix of its architecture. Free of the
// runtime, so a CPU test can read them without linking a model.
#pragma once

#include "granite/artifact/gguf_reader.hpp"
#include "granite/model/adapter.hpp"

#include <cstdint>
#include <string>

namespace granite::model {

/// The number `arch`.`suffix`, 0 when the file has none.
inline uint64_t meta_u(const GgufFile& g, const char* arch, const char* suffix) {
    const MetaValue* v = g.get(std::string(arch) + "." + suffix);
    return v ? v->u : 0;
}

/// What the file says of the model's sizes: 0 for a key it lacks. The vocabulary is the tokenizer's when the file has one.
inline ModelDesc describe_gguf(const GgufFile& g, const char* arch) {
    const auto n = [&](const char* suffix) { return (int64_t) meta_u(g, arch, suffix); };
    ModelDesc d;
    d.arch = arch;
    d.n_layers = n("block_count");
    d.n_embd = n("embedding_length");
    d.context_length = n("context_length");
    d.n_expert = n("expert_count");
    d.n_expert_used = n("expert_used_count");
    d.n_ff_exp = n("expert_feed_forward_length");
    d.n_vocab = n("vocab_size");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace granite::model
