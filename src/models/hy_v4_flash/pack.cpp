// src/models/hy_v4_flash/pack.cpp - reads the Hy4.1-flash pack's meta section.
#include "models/hy_v4_flash/pack.hpp"

#include "granite/platform/file.hpp"

#include <algorithm>
#include <cmath>

namespace granite::models::hy_v4_flash {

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
    if (!arch || !arch->is_string() || arch->s != "hy_v4_flash") {
        err = path + ": not a hy_v4_flash pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    if (!kv || !kv->is_object()) {
        err = path + ": meta has no gguf_kv";
        return false;
    }
    const auto refuse = [&](const std::string& what) {
        err = path + ": hy_v4_flash." + what + " is missing or not the one this engine runs";
        return false;
    };
    const auto get = [&](const std::string& name) { return kv->get("hy_v4_flash." + name); };
    // the kernels are compiled for one size of everything
    const std::pair<const char*, double> sizes[] = {
        {"block_count", kLayers}, {"embedding_length", kEmbd}, {"vocab_size", kVocab}, {"feed_forward_length", kDenseFf},
        {"leading_dense_block_count", 1}, {"attention.q_lora_rank", kQueryRank}, {"attention.kv_lora_rank", kLatent},
        {"attention.key_length_mla", kHeadDim}, {"attention.value_length_mla", kHeadDim}, {"attention.sliding_window", kWindow},
        {"attention.layer_norm_rms_epsilon", kNormEps}, {"attention.indexer.head_count", kIndexHeads},
        {"attention.indexer.key_length", kIndexDim}, {"attention.indexer.top_k", kPicked}, {"attention.indexer.kpool", kPool},
        {"rope.dimension_count", kRope}, {"rope.freq_base", kThetaSparse}, {"rope.freq_base_swa", kThetaWindow}, {"expert_count", kExperts},
        {"expert_used_count", kUsed}, {"expert_feed_forward_length", kFf}, {"expert_latent_length", kExpertWidth}, {"expert_shared_count", 1},
        {"expert_weights_scale", kExpertScale}, {"expert_gating_func", 2}, {"hyper_connection.count", kStreams},
        {"hyper_connection.epsilon", kStreamEps}, {"hyper_connection.magnitude", 2}, {"ple.ngram_size", kNgram},
        {"ple.heads_per_ngram", kNgramHeads}, {"embedding_length_per_layer_input", kEngramWidth}};
    for (const auto& [name, want] : sizes) {
        const Json* j = get(name);
        if (!j || !j->is_number() || std::fabs(j->num() - want) > 1e-6 * want) return refuse(name);
    }
    const auto list = [&](const char* name, size_t n) -> const std::vector<Json>* {
        const Json* j = get(name);
        return j && j->is_array() && j->items.size() == n ? &j->items : nullptr;
    };
    const Json* context = get("context_length");
    p.geo.context_length = context && context->is_number() ? (int64_t) context->num() : 0;
    if (p.geo.context_length < 1 || p.geo.context_length > 1048576) return refuse("context_length");
    const auto *pattern = list("attention.sliding_window_pattern", kLayers), *heads = list("attention.head_count", kLayers);
    const auto* clamp = list("swiglu_clamp_exp", kLayers);
    if (!pattern || !heads) return refuse("attention.sliding_window_pattern");
    if (!clamp) return refuse("swiglu_clamp_exp");
    for (int l = 0; l < kLayers; ++l) {
        const Json& w = (*pattern)[l];
        p.geo.window[l] = w.is_number() ? w.num() != 0 : w.b;
        p.geo.engram[l] = -1;
        if ((int) (*heads)[l].num() != p.geo.heads(l)) return refuse("attention.head_count");
        if (l > 0 && (*clamp)[l].num() != kExpertClamp) return refuse("swiglu_clamp_exp");
    }
    if (p.geo.window[kLayers - 1]) return refuse("attention.sliding_window_pattern");   // a prompt's pass leaves out what only a next layer reads
    const auto *layers = list("ple.layers", kEngramLayers), *mult = list("ple.layer_multipliers", kEngramLayers * kNgram);
    const auto *first = list("ple.head_offsets", kEngramLayers * kEngramRows), *size = list("ple.head_vocab_sizes", kEngramLayers * kEngramRows);
    const Json* pad = get("engram.pad_token_id");
    if (!layers || !mult || !first || !size) return refuse("ple.layers");
    if (!pad || !pad->is_number() || pad->num() < 0 || pad->num() >= kVocab) return refuse("engram.pad_token_id");
    for (int e = 0; e < kEngramLayers; ++e) {
        const uint64_t l = (*layers)[e].u64();
        // in order, none at layer 0, no two side by side: a prompt's two waves take turns with one n-gram layer's rows on a card
        if (l >= (uint64_t) kLayers || l <= (e ? (*layers)[e - 1].u64() + 1 : 0)) return refuse("ple.layers");
        p.geo.engram[l] = e;
        for (int i = 0; i < kNgram; ++i) {
            const Json& m = (*mult)[e * kNgram + i];
            if (m.type != Json::Type::Int || m.neg) return refuse("ple.layer_multipliers");
            p.hash.mult[e][i] = m.u64();
        }
        for (int i = 0; i < kEngramRows; ++i) {
            const uint64_t from = (*first)[e * kEngramRows + i].u64(), rows = (*size)[e * kEngramRows + i].u64();
            if (rows == 0 || rows > UINT32_MAX || from > UINT32_MAX - rows) return refuse("ple.head_vocab_sizes");   // a row's number is 32 bits
            p.hash.first[e][i] = from, p.hash.size[e][i] = rows;
            p.hash.table = std::max(p.hash.table, from + rows);
        }
    }
    if (kv->get("hy_v4_next_dfly.block_count")) {
        const auto of = [&](const std::string& name) { return kv->get("hy_v4_next_dfly." + name); };
        const std::pair<const char*, int> same[] = {{"block_count", kDraftLayers}, {"block_size", kDraftBlock}, {"embedding_length", kEmbd}, {"feed_forward_length", kDraftFf},
                                                    {"attention.head_count", kHeadsSparse}, {"logit_correction_rank", kDraftRank}, {"target_index_top_k", kPicked}};
        const Json *reads = of("target_kv_layers"), *mask = of("mask_token_id");
        bool ok = reads && reads->is_array() && reads->items.size() == (size_t) kDraftLayers && mask && mask->is_number() && mask->num() >= 0 && mask->num() < kVocab;
        for (const auto& [name, want] : same) {
            const Json* j = of(name);
            ok = ok && j && j->is_number() && j->num() == want;
        }
        for (int i = 0; ok && i < kDraftLayers; ++i) {
            const uint64_t l = reads->items[(size_t) i].u64();
            ok = l < (uint64_t) kLayers && !p.geo.window[l];
            p.geo.draft.reads[(size_t) i] = (int) l;
        }
        if (!ok) {
            err = path + ": a drafter this engine does not run";
            return false;
        }
        p.geo.draft.present = true;
        p.geo.draft.mask = (int32_t) mask->num();
    }
    if (!read_tensors(p.file, "gguf", p.tensors, err)) return false;
    const TensorRef* map = p.tensors.get("engram_tokens");
    p.hash.token_map.resize(kVocab);
    p.hash.pad = (int32_t) pad->num();
    const int fd = platform::open_fd_utf8(path);
    const bool read = map && map->type == kTypeI32 && map->shape == std::vector<uint64_t>{(uint64_t) kVocab} && map->bytes == kVocab * sizeof(int32_t) && fd >= 0 &&
                      platform::pread_all(fd, p.hash.token_map.data(), map->bytes, map->offset);
    if (fd >= 0) platform::close_fd(fd);
    if (!read || p.hash.token_map[(size_t) p.hash.pad] < 0) {
        err = path + ": no ids of the n-gram table (engram_tokens)";
        return false;
    }
    return true;
}

}  // namespace granite::models::hy_v4_flash
