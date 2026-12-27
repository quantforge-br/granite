// src/models/mistral5/pack.cpp - reads the Mistral 5 pack's meta section.
#include "models/mistral5/pack.hpp"

#include <cmath>

#include <sstream>

namespace granite::models::mistral5 {
namespace {

using core::Json;
double num_or(const Json* j, double d) { return j && j->is_number() ? j->num() : d; }
bool positive(float v) { return v > 0 && std::isfinite(v); }

constexpr uint64_t kExpertValues = 768 * 4096;   // of an expert's up rows, and of its down rows

// Bytes of one role's rows of an expert in `type` (0: a format no expert has there).
uint64_t role_bytes(int type, bool up) {
    if (type == kTypeMxfp4) return kExpertValues / 32 * 17;
    return expert_format(type, up) ? kExpertValues / 256 * expert_block_bytes(type) : 0;
}

bool image_tokens_ok(const Geometry& g) {
    for (int id : {g.img_token, g.img_break, g.img_end})
        if (id < 0 || id >= g.n_vocab) return false;
    return true;
}

}  // namespace

uint64_t ExpertLayer::up_bytes() const { return role_bytes(up_type, true); }

bool read_experts_layout(const std::string& text, int n_moe, int n_layers, int n_expert, uint64_t bytes,
                         std::vector<ExpertLayer>& experts, std::string& err) {
    experts.assign((size_t) n_layers, ExpertLayer{});
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l;
        int up, down;
        unsigned long long off, by;
        std::string more;
        const bool read = (bool) (ls >> l >> up >> down >> off >> by) && !(ls >> more);
        const uint64_t want_up = read ? role_bytes(up, true) : 0, want_down = read ? role_bytes(down, false) : 0;
        if (!read || l < 0 || l >= n_layers || experts[(size_t) l].blob_bytes || !want_up || !want_down ||
            (up == kTypeMxfp4) != (down == kTypeMxfp4) || (l >= n_moe && up != kTypeMxfp4) || by != want_up + want_down) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        experts[(size_t) l] = {up, down, off, by};
    }
    uint64_t at = 0;
    for (size_t l = 0; l < experts.size(); ++l) {
        if (!experts[l].blob_bytes) {
            err = "experts.layout lists no experts for layer " + std::to_string(l);
            return false;
        }
        if (experts[l].offset != at) {
            err = "experts.layout: gap or overlap";
            return false;
        }
        at += experts[l].blob_bytes * (uint64_t) n_expert;
    }
    if (bytes != at) {
        err = "experts.layout: wrong section size";
        return false;
    }
    return true;
}

bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err) {
    blocks.clear();
    n_moe = 0;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        Block b;
        b.layer = (int) i;
        if (c == 'M' || c == '*') {
            b.kind = c == 'M' ? Kind::Gdp : Kind::Sdsa;
            if (i + 1 < pattern.size() && pattern[i + 1] == 'E') {
                b.moe = n_moe++;
                ++i;
            }
        } else if (c == '-') {
            b.kind = Kind::Mlp;
        } else {
            err = std::string("layer pattern: sublayer ") + std::to_string(i) + " is '" + c + "' (M, *, - or E after a mixer)";
            return false;
        }
        blocks.push_back(b);
    }
    return true;
}

bool read_tensors(const core::ModelFile& file, const core::Json& table, const std::string& section,
                  std::map<std::string, TensorRef>& tensors, std::string& err) {
    const core::ModelFile::Section* sec = file.find(section);
    for (const auto& [name, t] : table.members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? t.get("bytes")->u64() : 0;
        if (!sec || !t.get("offset") || !r.bytes || t.get("offset")->u64() > sec->bytes || r.bytes > sec->bytes - t.get("offset")->u64()) {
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
    if (!arch || !arch->is_string() || arch->s != "mistral5") {
        err = path + ": not a mistral5 pack";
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
        const Json* j = kv->get("mistral5." + s);
        if (!j && missing.empty()) missing = "mistral5." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    auto opt = [&](const std::string& s, double d) { return num_or(kv->get("mistral5." + s), d); };
    Geometry& g = p.geo;
    if (const Json* j = k("layer_pattern"); j && j->is_string()) g.pattern = j->s;
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_vocab = (int) num("vocab_size");
    g.context_length = (int64_t) num("context_length");
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.n_head = (int) num("attention.head_count");
    g.head_dim = (int) num("attention.key_length");
    g.idx_heads = (int) num("attention.indexer.head_count");
    g.idx_dim = (int) num("attention.indexer.key_length");
    g.top_k = (int) num("attention.indexer.top_k");
    g.idx_eps = (float) num("attention.indexer.layer_norm_epsilon");
    g.gdp.heads = (int) num("gdp.head_count");
    g.gdp.n = (int) num("gdp.householder_count");
    g.gdp.conv = (int) num("gdp.conv_kernel");
    const int gk = (int) num("gdp.key_length"), gv = (int) num("gdp.value_length");
    const int streams = (int) num("residual.stream_count");
    g.max_forget = (float) num("residual.max_forget");
    g.n_expert = (int) num("expert_count");
    g.n_used = (int) num("expert_used_count");
    g.n_ff_exp = (int) num("expert_feed_forward_length");
    g.n_latent = (int) num("expert_latent_length");
    g.routed_scale = (float) num("expert_weights_scale");
    g.clamp = (float) num("activation_clamp");
    g.mtp_layers = (int) opt("nextn_predict_layers", 0);
    g.mtp_depth = (int) opt("nextn_depth", 0);
    if (kv->get("mistral5.vision.block_count")) {
        g.vision = true;
        g.v_layers = (int) num("vision.block_count");
        g.v_width = (int) num("vision.embedding_length");
        g.v_ff = (int) num("vision.feed_forward_length");
        g.v_heads = (int) num("vision.head_count");
        g.v_patch = (int) num("vision.patch_size");
        g.v_image = (int) num("vision.image_size");
        g.v_merge = (int) num("vision.spatial_merge_size");
        g.v_theta = (float) num("vision.rope.freq_base");
        g.img_token = (int) num("vision.image_token_id");
        g.img_break = (int) num("vision.image_break_token_id");
        g.img_end = (int) num("vision.image_end_token_id");
    }
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    int n_moe = 0;
    if (!parse_pattern(g.pattern, g.blocks, n_moe, err)) return false;
    g.n_moe = n_moe;
    if (g.n_embd != 3072 || g.n_vocab != 262144 || g.n_ff <= 0 || g.n_ff > 32768 || g.n_ff % 256 ||
        g.gdp_layers() != 32 || g.sdsa_layers() != 8 || g.n_moe != 28 || g.pattern.size() != 72 ||
        g.gdp.heads != 24 || g.gdp.n != 3 || g.gdp.conv != 4 || g.n_head != 16 || g.idx_heads != 4 ||
        g.top_k != 2048 || g.n_expert != 512 || g.n_used != 10 || g.n_latent != 768 || g.n_ff_exp != 4096 ||
        g.context_length < 1 || g.context_length > 1048576 || g.mtp_layers != 1 || streams != kStreams || gk != kGdpK || gv != kGdpV ||
        g.gdp.n < 1 || g.gdp.n > kGdpMaxN || g.head_dim != kSdsaHeadDim || g.n_head > kSdsaMaxHeads ||
        g.idx_dim != kIdxDim || g.idx_heads > kIdxMaxHeads || g.n_expert > 512 || g.n_used > 16 || g.n_latent % 256 ||
        g.n_ff_exp % 256 || g.top_k <= 0 || g.top_k % 128 || !positive(g.rms_eps) || !positive(g.idx_eps) ||
        !positive(g.max_forget) || !positive(g.routed_scale) || !positive(g.clamp) || !positive(g.v_theta)) {
        err = path + ": a Mistral 5 geometry this engine does not run";
        return false;
    }
    if (g.vision && !image_tokens_ok(g)) {
        err = path + ": image token ids outside the vocabulary";
        return false;
    }
    if (!read_tensors(p.file, *tj, "gguf", p.tensors, err)) return false;

    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    return read_experts_layout(std::string(text.begin(), text.end()), g.n_moe, g.n_moe + (g.mtp_layers > 0 ? 1 : 0), g.n_expert,
                               p.experts_range.bytes, p.experts, err);
}

bool image_tokens(Pack& p, std::string& err) {
    std::vector<uint8_t> text;
    Json vocab;
    if (!p.file.read("tokenizer/vocab.json", text, err) || !core::parse_json((const char*) text.data(), text.size(), vocab, err)) {
        err = "the image tokens' ids: " + err;
        return false;
    }
    Geometry& g = p.geo;
    const std::pair<const char*, int*> want[] = {{"[IMG]", &g.img_token}, {"[IMG_BREAK]", &g.img_break}, {"[IMG_END]", &g.img_end}};
    for (const auto& [name, id] : want) {
        const Json* v = vocab.get(name);
        if (!v || !v->is_number()) {
            err = std::string("the tokenizer has no ") + name + " token";
            return false;
        }
        if (v->u64() >= (uint64_t) g.n_vocab) {
            err = std::string("the tokenizer's ") + name + " token is outside the vocabulary";
            return false;
        }
        *id = (int) v->u64();
    }
    return true;
}

}  // namespace granite::models::mistral5
