// src/models/muse_glimmer/pack.cpp - reads the Muse Glimmer pack's meta section.
#include "models/muse_glimmer/pack.hpp"

#include "granite/kernels/logprobs.hpp"
#include "granite/models/muse_glimmer/kernels.hpp"

#include <cmath>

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
    if (const Json* f = kv->get("muse_glimmer.quant.weight_format")) {
        g.gguf = f->is_string() && f->s == "gguf";
        if (!g.gguf) {
            err = path + ": weights of a format this engine does not run";
            return false;
        }
        const double bits = num("quant.kv_bits");
        g.kv_bits = bits == 4 ? 4 : bits == 8 ? 8 : 0;
        if (const Json* n = kv->get("muse_glimmer.quant.columns_apart")) {
            g.apart = n->is_number() && n->num() == kIqApart;
            if (!g.apart) {
                err = path + ": columns apart in a number this engine does not run";
                return false;
            }
        }
    }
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
    const auto positive = [](float v) { return v > 0 && std::isfinite(v); };
    if (g.n_layers < 1 || g.n_layers > 64 || g.head_dim != kHeadDim || g.n_kv != 2 || g.n_head < 2 || g.n_head % 2 || g.n_head > 32 ||
        g.n_embd <= 0 || g.n_embd % kWGroup || g.n_embd > 8192 || g.n_ff <= 0 || g.n_ff % (2 * kWGroup) ||
        g.n_ff / 2 > kIqGroups * kWGroup || (g.n_head / 2 * kHeadDim) % kWGroup || g.n_vocab <= 0 || g.n_vocab % 32 ||
        g.n_vocab > 262144 || weight_group != kWGroup ||
        kv_group != kKvGroup || g.kv_bits == 0 || g.window < 1 || g.window > 8192 || g.window_layers() == 0 || g.global_layers() == 0 ||
        g.context_length < 1 || g.context_length > 1048576 || !positive(g.rms_eps) || !positive(g.post_eps) || !positive(g.qk_scale) ||
        !positive(g.rope_base - 1) || !positive(g.output_mult) || !positive(g.softcap)) {
        err = path + ": a Muse Glimmer geometry this engine does not run";
        return false;
    }
    if (kv->get("muse_glimmer.dflash2.block_count")) {
        DraftGeometry& d = g.draft;
        d.layers = (int) num("dflash2.block_count");
        d.block = (int) num("dflash2.block_size");
        d.n_ff = (int) num("dflash2.feed_forward_length");
        d.n_head = (int) num("dflash2.attention.head_count");
        d.n_kv = (int) num("dflash2.attention.head_count_kv");
        d.window = (int) num("dflash2.attention.sliding_window");
        d.eps = (float) num("dflash2.attention.layer_norm_rms_epsilon");
        d.theta = (float) num("dflash2.rope.freq_base");
        d.mask_id = (int) num("dflash2.mask_token_id");
        d.conv_group = (int) num("dflash2.conv_group_size");
        d.rank = (int) num("dflash2.selector.rank");
        d.top_k = (int) num("dflash2.selector.top_k");
        const Json* targets = k("dflash2.target_layers");
        if (targets && targets->is_array())
            for (const Json& j : targets->items) d.targets.push_back(j.is_number() ? (int) j.num() : -1);
        bool ordered = !d.targets.empty() && d.targets.size() <= 8 && d.targets.front() >= 0 && d.targets.back() < g.n_layers;
        for (size_t i = 1; i < d.targets.size(); ++i) ordered = ordered && d.targets[i] > d.targets[i - 1];
        // what the drafter's kernels run: a block within a window's rows, heads and widths in whole tiles and groups
        if (!missing.empty() || !ordered || num("dflash2.attention.key_length") != kHeadDim || d.layers < 1 || d.layers > 15 ||
            d.block < 2 || d.block > kRows || d.n_kv < 1 || d.n_head < d.n_kv || d.n_head % d.n_kv || d.n_head / d.n_kv > 8 ||
            (d.n_head * kHeadDim) % kWGroup || (d.n_kv * kHeadDim) % 64 || d.n_ff < 2 * kWGroup || d.n_ff % kWGroup || d.n_ff > 32768 ||
            d.window < 1 || d.window > 8192 || !positive(d.eps) || !positive(d.theta - 1) || d.mask_id < 0 || d.mask_id >= g.n_vocab ||
            d.conv_group < 1 || g.n_embd % d.conv_group || (g.n_embd / d.conv_group) % 4 || d.rank < 1 || d.rank % 16 || d.top_k < 1 || d.top_k > kernels::kLogprobMaxTop) {
            err = path + ": a DFlash 2 drafter this engine does not run" + (missing.empty() ? "" : " (meta.gguf_kv lacks " + missing + ")");
            return false;
        }
    }
    const core::ModelFile::Section* sec = p.file.find("gguf");
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? t.get("bytes")->u64() : 0;
        if (!sec || !t.get("offset") || !r.bytes || t.get("offset")->u64() > sec->bytes ||
            r.bytes > sec->bytes - t.get("offset")->u64()) {
            err = path + ": tensor " + name + " has no place in the gguf section";
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }
    // the picture token's id from the tokenizer's vocabulary (meta keeps only the head of the token list)
    std::vector<uint8_t> raw;
    Json vocab;
    if (p.file.find("tokenizer/vocab.json") &&
        (!p.file.read("tokenizer/vocab.json", raw, err) || !parse_json((const char*) raw.data(), raw.size(), vocab, err))) {
        err = path + ": tokenizer/vocab.json: " + err;
        return false;
    }
    if (const Json* id = vocab.get("<|patch|>"); id && id->type == Json::Type::Int && !id->neg && id->u < (uint64_t) g.n_vocab)
        g.image_token = (int) id->u;
    p.vision = p.file.range("vision/mmproj");
    return true;
}

}  // namespace granite::models::muse_glimmer
