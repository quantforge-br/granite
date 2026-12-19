// src/models/muse_glimmer/pack.cpp - reads the Muse Glimmer pack's meta section.
#include "models/muse_glimmer/pack.hpp"

#include "granite/models/muse_glimmer/kernels.hpp"

namespace granite::models::muse_glimmer {

using core::Json;

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "muse_glimmer") {
        err = path + ": not a muse_glimmer pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("muse_glimmer." + s);
        if (!j && missing.empty()) missing = "muse_glimmer." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    Geometry& g = p.geo;
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_vocab = (int) num("vocab_size");
    g.context_length = (int64_t) num("context_length");
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.head_dim = (int) num("attention.key_length");
    g.window = (int) num("attention.sliding_window");
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.post_eps = (float) num("attention.post_norm_epsilon");
    g.qk_scale = (float) num("attention.qk_scale");
    g.rope_base = (float) num("rope.freq_base");
    g.output_mult = (float) num("output_multiplier");
    g.softcap = (float) num("final_logit_softcapping");
    const int weight_group = (int) num("quant.weight_group"), kv_group = (int) num("quant.kv_group");
    const Json* pattern = k("attention.sliding_window_pattern");
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    if (!pattern->is_array() || pattern->count != (uint64_t) g.n_layers || pattern->items.size() != pattern->count) {
        err = path + ": the sliding window pattern does not name every layer";
        return false;
    }
    for (const Json& j : pattern->items) g.sliding.push_back(j.type == Json::Type::Bool && j.b);
    // what the kernels run: heads of 128 values, a key and value head a card, widths in whole groups and tiles
    if (g.n_layers < 1 || g.n_layers > 64 || g.head_dim != kHeadDim || g.n_kv != 2 || g.n_head < 2 || g.n_head % 2 ||
        g.n_embd <= 0 || g.n_embd % kWGroup || g.n_embd > 16384 || g.n_ff <= 0 || g.n_ff % (2 * kWGroup) || g.n_ff > 65536 ||
        (g.n_head / 2 * kHeadDim) % kWGroup || g.n_vocab <= 0 || g.n_vocab % 32 || weight_group != kWGroup ||
        kv_group != kKvGroup || g.window < 1 || g.window > 8192 || g.window_layers() == 0 || g.global_layers() == 0 ||
        g.context_length < 1 || g.context_length > 1048576 || !(g.rms_eps > 0) || !(g.post_eps > 0) || !(g.qk_scale > 0) ||
        !(g.rope_base > 1) || !(g.output_mult > 0) || !(g.softcap > 0)) {
        err = path + ": a Muse Glimmer geometry this engine does not run";
        return false;
    }
    const core::ModelFile::Section* sec = p.file.find("gguf");
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        if (!sec || !t.get("offset") || !r.bytes || t.get("offset")->u64() > sec->bytes ||
            r.bytes > sec->bytes - t.get("offset")->u64()) {
            err = path + ": tensor " + name + " has no place in the gguf section";
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }
    return true;
}

}  // namespace granite::models::muse_glimmer
