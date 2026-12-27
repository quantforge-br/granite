// src/models/nemotron_h/pack.cpp - reads the Nemotron Cascade 3 pack's meta section.
#include "models/nemotron_h/pack.hpp"

#include <cmath>

namespace granite::models::nemotron_h {

using core::Json;

bool read_tensors(const core::ModelFile& file, const std::string& section, Tensors& tensors, std::string& err) {
    const core::ModelFile::Section* sec = file.find(section);
    const Json* table = file.meta().get("tensors");
    if (!sec || !table || !table->is_object()) {
        err = file.path() + ": no tensors, or no " + section + " section";
        return false;
    }
    for (const auto& [name, t] : table->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : -1;
        if (const Json* sh = t.get("shape"))
            for (const Json& d : sh->items) r.shape.push_back(d.u64());
        r.bytes = t.get("bytes") ? t.get("bytes")->u64() : 0;
        if (!t.get("offset") || !r.bytes || t.get("offset")->u64() > sec->bytes || r.bytes > sec->bytes - t.get("offset")->u64()) {
            err = file.path() + ": tensor " + name + " has no place in the " + section + " section";
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        tensors.emplace(name, std::move(r));
    }
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "nemotron_h") {
        err = path + ": not a nemotron_h pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    if (!kv || !kv->is_object()) {
        err = path + ": meta has no gguf_kv";
        return false;
    }
    // the kernels are compiled for one size of everything
    const std::pair<const char*, double> sizes[] = {
        {"block_count", kLayers}, {"embedding_length", kEmbd}, {"vocab_size", kVocab}, {"norm_epsilon", kNormEps},
        {"attention.head_count", kHeads}, {"attention.head_count_kv", kKvHeads}, {"attention.key_length", kHeadDim},
        {"expert_count", kExperts}, {"expert_used_count", kUsed}, {"expert_feed_forward_length", kFf},
        {"expert_shared_feed_forward_length", kFfShared}, {"expert_weights_scale", kExpertScale}, {"ssm.head_count", kSsmHeads},
        {"ssm.head_length", kSsmHeadDim}, {"ssm.state_size", kStates}, {"ssm.group_count", kGroups}, {"ssm.conv_kernel", kTaps}};
    for (const auto& [name, want] : sizes) {
        const Json* j = kv->get(std::string("nemotron_h.") + name);
        if (!j || !j->is_number() || std::fabs(j->num() - want) > 1e-6 * want) {
            err = path + ": nemotron_h." + name + (j ? " is not the one this engine runs" : " is missing");
            return false;
        }
    }
    const Json* context = kv->get("nemotron_h.context_length");
    p.geo.context_length = context && context->is_number() ? (int64_t) context->num() : 0;
    const Json* pattern = kv->get("nemotron_h.block_pattern");
    if (p.geo.context_length < 1 || p.geo.context_length > 1048576 || !pattern || !pattern->is_string() ||
        pattern->s.size() != (size_t) kLayers || pattern->s.find_first_not_of("ME*") != std::string::npos) {
        err = path + ": a context length or a layer pattern this engine does not run";
        return false;
    }
    for (int l = 0; l < kLayers; ++l)
        p.geo.block[l] = pattern->s[l] == 'M' ? Block::Mamba : pattern->s[l] == 'E' ? Block::Moe : Block::Attention;
    return read_tensors(p.file, "gguf", p.tensors, err);
}

}  // namespace granite::models::nemotron_h
