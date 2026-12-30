// src/models/qwen4exp/pack.cpp - reads the Qwen4-35B-A3B pack's meta section and its experts layout.
#include "models/qwen4exp/pack.hpp"

#include "granite/artifact/gguf_reader.hpp"
#include "granite/ggml/ggml.h"
#include "granite/models/qwen4exp/shape.hpp"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>

namespace granite::models::qwen4exp {
namespace {

using core::Json;

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeIq4Nl = 20;
// The GSQ allocation uses one format for both input projections and an independent down format.
bool iq_pair(int gu, int down) {
    if (down != GGML_TYPE_IQ3_S && down != GGML_TYPE_IQ3_XXS && down != GGML_TYPE_IQ2_S) return false;
    return gu == GGML_TYPE_IQ1_M || gu == GGML_TYPE_IQ2_XXS || gu == GGML_TYPE_IQ2_XS ||
           gu == GGML_TYPE_IQ2_S || gu == GGML_TYPE_IQ3_XXS || gu == GGML_TYPE_IQ3_S;
}

void add(std::string& out, const std::string& what) { out += (out.empty() ? "" : "; ") + what; }

std::vector<uint64_t> u64s(const Json* j) {
    std::vector<uint64_t> v;
    if (j && j->is_array())
        for (const Json& x : j->items) v.push_back(x.u64());
    return v;
}

// Whether [at, at + bytes) lies within `size` bytes.
bool within(uint64_t at, uint64_t bytes, uint64_t size) { return at <= size && bytes <= size - at; }

// An integer setting in int's range, or false.
bool int_of(const Json& m, const char* k, int& out) {
    const Json* v = m.get(k);
    if (v == nullptr || v->type != Json::Type::Int || v->neg || v->u > (uint64_t) INT32_MAX) return false;
    out = (int) v->u;
    return true;
}

bool read_i8(const Json& t, const core::ModelFile::Section& sec, I8Matrix& m) {
    const Json *off = t.get("offset"), *sc = t.get("scales_offset");
    if (!off || !sc || !int_of(t, "in", m.in) || !int_of(t, "out", m.out) || m.in < 1 || m.out < 1) return false;
    // the codes, then the scales
    const uint64_t code_bytes = (uint64_t) m.in * (uint64_t) m.out;
    if (!within(off->u64(), code_bytes, sec.bytes) || !within(sc->u64(), (uint64_t) m.out * 4, sec.bytes) ||
        sc->u64() < off->u64() + code_bytes)
        return false;
    m.codes = sec.offset + off->u64();
    m.scales = sec.offset + sc->u64();
    return true;
}

bool read_gguf_tensor(const core::ModelFile& f, const Json& tensors, const char* name, GgufTensor& t, std::string& err) {
    const Json* j = tensors.get(name);
    const core::ModelFile::Section* sec = f.find("gguf");
    if (!j || !sec || !j->get("offset")) {
        err = std::string("the pack has no ") + name;
        return false;
    }
    t.type = j->get("type_id") ? (int) j->get("type_id")->u64() : -1;
    if (const Json* sh = j->get("shape"))
        for (const Json& d : sh->items) t.shape.push_back(d.u64());
    t.bytes = j->get("bytes") ? j->get("bytes")->u64() : 0;
    const uint64_t at = j->get("offset")->u64();
    if (!within(at, t.bytes, sec->bytes)) {
        err = std::string(name) + " runs past the gguf section";
        return false;
    }
    t.offset = sec->offset + at;
    return true;
}

// meta.dflash2 and its section: absent leaves d.present false; a malformed one is an error.
bool read_dflash2(const core::ModelFile& f, const Geometry& g, Dflash2Meta& d, std::string& err) {
    const Json* m = f.meta().get("dflash2");
    if (m == nullptr) return true;
    const core::ModelFile::Section* sec = f.find("dflash2");
    const Json *th = m->get("rope_theta"), *eps = m->get("eps"), *causal = m->get("causal"), *t = m->get("target_layers");
    bool ok = m->is_object() && sec != nullptr && th != nullptr && eps != nullptr && causal != nullptr && t != nullptr && t->is_array();
    ok = ok && int_of(*m, "layers", d.layers) && int_of(*m, "block", d.block) && int_of(*m, "mask_token_id", d.mask_id) &&
         int_of(*m, "window", d.window) && int_of(*m, "heads", d.n_head) && int_of(*m, "kv_heads", d.n_kv) &&
         int_of(*m, "head_dim", d.head_dim) && int_of(*m, "ff", d.n_ff) && int_of(*m, "conv_group", d.conv_group) &&
         int_of(*m, "rank", d.rank) && int_of(*m, "top_k", d.top_k);
    const Json* tens = m->get("tensors");
    if (!ok || tens == nullptr || !tens->is_object()) {
        err = "meta.dflash2 lacks a setting, its tensor table or its section";
        return false;
    }
    d.theta = (float) th->num();
    d.eps = (float) eps->num();
    d.causal = causal->b;
    for (const Json& x : t->items) {
        if (x.type != Json::Type::Int || x.neg || x.u >= (uint64_t) g.n_layers - 1) {
            err = "meta.dflash2 names a target layer outside the model";
            return false;
        }
        d.targets.push_back((int) x.u);
    }
    for (const auto& [name, j] : tens->members) {
        DraftTensor x;
        const Json *ty = j.get("type"), *off = j.get("offset"), *by = j.get("bytes"), *sh = j.get("shape");
        const std::string type = ty != nullptr && ty->is_string() ? ty->s : "";
        x.type = type == "BF16" ? 30 : type == "Q8_0" ? kTypeQ8_0 : type == "F32" ? 0 : -1;
        if (sh != nullptr)
            for (const Json& v : sh->items) x.shape.push_back(v.u64());
        if (x.type < 0 || off == nullptr || by == nullptr || !within(off->u64(), by->u64(), sec->bytes)) {
            err = "dflash2 tensor " + name + " has no type the engine reads or runs past its section";
            return false;
        }
        x.offset = sec->offset + off->u64();
        x.bytes = by->u64();
        d.tensors.emplace(name, x);
    }
    d.present = true;
    return true;
}

// The experts are the GSQ allocation's, a pair of formats a layer, or int4 in every layer: `int4`.
bool read_experts(const core::ModelFile& f, const Geometry& g, std::vector<ExpertLayer>& out, bool& int4, std::string& err) {
    std::vector<uint8_t> text;
    const core::ModelFile::Section* sec = f.find("experts");
    if (!sec || !f.read("experts.layout", text, err)) {
        err = "the pack has no experts section or no experts.layout";
        return false;
    }
    std::istringstream in(std::string((const char*) text.data(), text.size()));
    out.assign((size_t) g.n_layers, {});
    std::vector<bool> seen((size_t) g.n_layers, false);
    int n_int4 = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream w(line);
        int l = -1;
        ExpertLayer e;
        w >> l >> e.gu_type >> e.d_type >> e.offset >> e.blob_bytes;
        if (!w || l < 0 || l >= g.n_layers) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        const bool q4 = e.gu_type == GGML_TYPE_Q4_0 && e.d_type == GGML_TYPE_Q4_0;
        n_int4 += q4;
        int ge, gb, de, db;
        if (!(q4 || iq_pair(e.gu_type, e.d_type)) || !block_geometry(e.gu_type, ge, gb) || !block_geometry(e.d_type, de, db) ||
            g.n_embd % ge || g.n_ff % de) {
            err = "experts.layout: layer " + std::to_string(l) + "'s projections are neither Q4_0 nor a GSQ-RCO pair (gate and up "
                  "IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S; down IQ2_S, IQ3_XXS or IQ3_S)";
            return false;
        }
        const uint64_t matrix = (uint64_t) g.n_embd * g.n_ff;
        const uint64_t want = 2 * (matrix / ge * gb) + matrix / de * db;
        if (seen[(size_t) l] || e.offset % 16 || e.offset > sec->bytes || e.blob_bytes != want ||
            (uint64_t) g.n_expert * want > sec->bytes - e.offset) {
            err = "experts.layout: layer " + std::to_string(l) + " blobs of " + std::to_string(e.blob_bytes) +
                  " bytes, the kernels read " + std::to_string(want);
            return false;
        }
        e.offset += sec->offset;
        out[(size_t) l] = e;
        seen[(size_t) l] = true;
    }
    for (int l = 0; l < g.n_layers; ++l)
        if (!seen[(size_t) l]) {
            err = "experts.layout has no layer " + std::to_string(l);
            return false;
        }
    if (n_int4 != 0 && n_int4 != g.n_layers) {
        err = "experts.layout has Q4_0 experts in " + std::to_string(n_int4) + " of " + std::to_string(g.n_layers) + " layers: all or none";
        return false;
    }
    int4 = n_int4 != 0;
    return true;
}

}  // namespace

bool Edit::append(const Geometry& g, int layer, double scale, const uint8_t* basis, std::string& err, float strength) {
    auto fail = [&](const char* what) {
        err = "residual edit: layer " + std::to_string(layer) + ": " + what;
        return false;
    };
    if (layer < 0 || layer >= g.n_layers || layer + 1 == g.ple_layer) return fail("unavailable block output");
    if (!std::isfinite(scale) || scale < 0 || scale > 2) return fail("expected a finite scale in [0, 2]");
    double c00 = 0, c01 = 0, c11 = 0;
    for (int i = 0; i < g.n_embd; ++i) {
        float row[kEditRank];
        std::memcpy(row, basis + i * sizeof row, sizeof row);
        const double x = row[0], y = row[1];
        if (!std::isfinite(x) || !std::isfinite(y)) return fail("a basis value that is not finite");
        c00 += x * x;
        c01 += x * y;
        c11 += y * y;
    }
    if (std::abs(c00 - 1.0) > 1e-4 || std::abs(c11 - 1.0) > 1e-4 || std::abs(c01) > 1e-4)
        return fail("non-orthonormal basis");
    const float gain = strength < 0 ? (float) scale : strength;
    if (gain != 0.f) {
        layers.push_back({layer, gain, bytes.size()});
        bytes.insert(bytes.end(), basis, basis + (size_t) g.n_embd * kEditRank * sizeof(float));
    }
    return true;
}

bool read_packed_edit(Pack& p, std::string& err) {
    p.edit = {};
    const Json* m = p.file.meta().get("residual_edit");
    const auto* sec = p.file.find("residual_edit");
    if (!m && !sec) return true;
    auto fail = [&](const char* what) { err = std::string("meta.residual_edit: ") + what; return false; };
    if (!m || !sec) return fail("expected both metadata and section");
    const Json *layers = m->get("layers"), *name = m->get("section");
    int rank = 0;
    if ((name && name->s != "residual_edit") || !int_of(*m, "rank", rank) || rank != kEditRank ||
        !layers || !layers->is_array() || !layers->count || layers->count != layers->items.size())
        return fail("expected a rank-2 edit with a nonempty layer list");
    const uint64_t stride = (uint64_t) p.geo.n_embd * kEditRank * sizeof(float);
    if (sec->bytes != layers->count * stride) return fail("expected one basis per layer");
    std::vector<uint8_t> data;
    if (!p.file.read("residual_edit", data, err)) return false;
    Edit out;
    int prev = -1;
    uint64_t offset = 0;
    for (const Json& x : layers->items) {
        int layer;
        const Json *scale = x.get("scale"), *off = x.get("offset");
        if (!int_of(x, "layer", layer) || layer <= prev || !scale || !scale->is_number() || !off || off->u64() != offset)
            return fail("expected ascending layers, scales and contiguous bases in layer order");
        if (!out.append(p.geo, layer, scale->num(), data.data() + offset, err)) return false;
        prev = layer;
        offset += stride;
    }
    p.edit = std::move(out);
    return true;
}

std::string read_geometry(const Json& kv, Geometry& g) {
    std::string bad;
    const auto u = [&](const char* key) -> int64_t {
        const Json* v = kv.get(std::string("qwen4exp.") + key);
        if (!v || !v->is_number()) {
            add(bad, std::string("no qwen4exp.") + key);
            return 0;
        }
        return (int64_t) v->u64();
    };
    const auto f = [&](const char* key, float d) {
        const Json* v = kv.get(std::string("qwen4exp.") + key);
        return v && v->is_number() ? (float) v->num() : d;
    };
    const auto want = [&](const char* key, int64_t got, int64_t built) {
        if (got != built) add(bad, std::string("qwen4exp.") + key + " = " + std::to_string(got) + ", the kernels are built for " + std::to_string(built));
    };
    g.n_layers = (int) u("block_count");
    g.n_embd = (int) u("embedding_length");
    g.n_head = (int) u("attention.head_count");
    g.n_head_kv = (int) u("attention.head_count_kv");
    g.head_dim = (int) u("attention.key_length");
    g.n_rot = (int) u("rope.dimension_count");
    g.ssm_state = (int) u("ssm.state_size");
    g.ssm_k_heads = (int) u("ssm.group_count");
    g.ssm_v_heads = (int) u("ssm.time_step_rank");
    g.ssm_conv = (int) u("ssm.conv_kernel");
    g.idx_heads = (int) u("attention.indexer.head_count");
    g.idx_dim = (int) u("attention.indexer.key_length");
    g.idx_top_k = (int) u("attention.indexer.top_k");
    g.hc = (int) u("hyper_connection.count");
    g.hc_lr = (int) u("hyper_connection.low_rank");
    g.n_expert = (int) u("expert_count");
    g.n_used = (int) u("expert_used_count");
    g.n_ff = (int) u("expert_feed_forward_length");
    g.context_length = u("context_length");
    g.rope_base = f("rope.freq_base", 0.f);
    g.eps = f("attention.layer_norm_rms_epsilon", 1e-6f);
    if (const Json* v = kv.get("qwen4exp.expert_weights_norm")) g.norm_topk = v->is_number() ? v->u64() != 0 : v->b;
    if (const Json* v = kv.get("qwen4exp.rope.mrope_interleaved")) g.mrope_interleaved = v->is_number() ? v->u64() != 0 : v->b;
    const std::vector<uint64_t> sections = u64s(kv.get("qwen4exp.rope.dimension_sections"));
    for (size_t i = 0; i < 4 && i < sections.size(); ++i) g.rope_sections[i] = (int) sections[i];
    const std::vector<uint64_t> ple_layers = u64s(kv.get("qwen4exp.ple.layers"));
    g.ple_layer = ple_layers.size() == 1 ? (int) ple_layers[0] : -1;
    g.ple_dim = (int) u("embedding_length_per_layer_input");
    g.ple_ngram = (int) u("ple.ngram_size");
    g.ple_heads_per_ngram = (int) u("ple.heads_per_ngram");
    g.ple_conv = (int) u("ple.conv_kernel");
    g.ple_eos = (int) u("ple.eos_token_id");
    g.ple_image = (int) u("ple.image_token_id");
    g.ple_multipliers = u64s(kv.get("qwen4exp.ple.layer_multipliers"));
    g.ple_head_offsets = u64s(kv.get("qwen4exp.ple.head_offsets"));
    g.ple_head_rows = u64s(kv.get("qwen4exp.ple.head_vocab_sizes"));
    if (const Json* v = kv.get("qwen4exp.ssm.output_gate_activation"); v && v->is_string() && v->s != "sigmoid")
        add(bad, "qwen4exp.ssm.output_gate_activation = '" + v->s + "', the kernels are built for sigmoid");
    g.idx_block = 0;
    if (const Json* v = kv.get("qwen4exp.attention.compress_ratios"))
        for (const Json& r : v->items)
            if (r.u64() != 0) {
                g.idx_block = (int) r.u64();
                break;
            }
    if (const Json* v = kv.get("qwen4exp.attention.recurrent_layers"); v && v->is_array()) {
        for (size_t l = 0; l < v->items.size(); ++l) {
            const bool recurrent = v->items[l].is_number() ? v->items[l].u64() != 0 : v->items[l].b;
            if (recurrent == g.is_qsa((int) l)) add(bad, "layer " + std::to_string(l) + " is not where the kernels put its kind");
        }
    }
    if (!bad.empty()) return bad;
    const Shape& s = kA3b;
    want("block_count", g.n_layers, kLayers);
    want("embedding_length", g.n_embd, s.embd);
    want("attention.head_count", g.n_head, s.heads);
    want("attention.head_count_kv", g.n_head_kv, kKvHeads);
    want("attention.key_length", g.head_dim, kHeadDim);
    want("rope.dimension_count", g.n_rot, 64);
    want("ssm.state_size", g.ssm_state, kGdnHeadDim);
    want("ssm.group_count", g.ssm_k_heads, kGdnKeyHeads);
    want("ssm.time_step_rank", g.ssm_v_heads, s.gdn_v);
    want("ssm.conv_kernel", g.ssm_conv, 4);
    want("attention.indexer.head_count", g.idx_heads, kIdxHeads);
    want("attention.indexer.key_length", g.idx_dim, s.idx_dim);
    want("attention.indexer.top_k", g.idx_top_k, kIdxTopK);
    want("attention.compress_ratios", g.idx_block, 4);
    want("hyper_connection.count", g.hc, kHcStreams);
    want("hyper_connection.low_rank", g.hc_lr, s.lr);
    want("expert_count", g.n_expert, kExperts);
    want("expert_used_count", g.n_used, kTopK);
    want("expert_feed_forward_length", g.n_ff, s.ff);
    if (const Json* v = kv.get("qwen4exp.expert_shared_feed_forward_length"))
        want("expert_shared_feed_forward_length", (int64_t) v->u64(), s.ff);
    want("ple.layers", g.ple_layer, 1);
    want("embedding_length_per_layer_input", g.ple_dim, 128);
    want("ple.ngram_size", g.ple_ngram, 3);
    want("ple.heads_per_ngram", g.ple_heads_per_ngram, 8);
    want("ple.conv_kernel", g.ple_conv, 4);
    if (g.ple_multipliers.size() != 3 || g.ple_head_offsets.size() != 16 || g.ple_head_rows.size() != 16)
        add(bad, "the n-gram table's multipliers, head offsets or head sizes are not 3, 16 and 16 values");
    if (!g.norm_topk) add(bad, "qwen4exp.expert_weights_norm is false, the router is built to renormalise");
    if (!g.mrope_interleaved || g.rope_sections[0] + g.rope_sections[1] + g.rope_sections[2] + g.rope_sections[3] != g.n_rot / 2)
        add(bad, "the rotary sections are not interleaved over half the rotated dims");
    return bad;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    if (p.file.gguf()) {
        err = path + ": a GGUF; this model runs from its .granite pack";
        return false;
    }
    const Json& m = p.file.meta();
    const Json* kv = m.get("gguf_kv");
    const Json* arch = kv ? kv->get("general.architecture") : nullptr;
    if (!arch || arch->s != kArch) {
        err = path + ": not a qwen4exp pack";
        return false;
    }
    if (std::string bad = read_geometry(*kv, p.geo); !bad.empty()) {
        err = path + ": " + bad;
        return false;
    }
    core::model_sources(p.file, p.src);
    if (p.src.dense.empty() || p.src.dense_index.empty()) {
        err = path + ": no dense pool";
        return false;
    }

    // the int8-row projections and head
    const Json* di = m.get("dense_i8");
    const core::ModelFile::Section* dsec = p.file.find("dense_i8");
    if (!di || !dsec || !di->get("tensors")) {
        err = path + ": no dense_i8 section (the projections run from their int8 rows)";
        return false;
    }
    for (const auto& [name, t] : di->get("tensors")->members) {
        I8Matrix x;
        if (!read_i8(t, *dsec, x)) {
            err = path + ": dense_i8 " + name + " is malformed";
            return false;
        }
        p.dense_i8.emplace(name, x);
    }
    const char* hname = p.file.find("head_i4") ? "head_i4" : "head_i8";
    const Json* hi = m.get(hname);
    const core::ModelFile::Section* hsec = p.file.find(hname);
    if (!hi || !hsec) {
        err = path + ": no head_i8 or head_i4 section";
        return false;
    }
    p.head.bits = hname[6] == '4' ? 4 : 8;
    p.head.codes = hsec->offset;
    const uint64_t scales = hi->get("scales_offset") ? hi->get("scales_offset")->u64() : 0;
    const uint64_t code_bytes = (uint64_t) p.geo.n_embd * kVocab / (p.head.bits == 4 ? 2 : 1);
    if (!int_of(*hi, "in", p.head.in) || !int_of(*hi, "out", p.head.out) || p.head.in != p.geo.n_embd ||
        p.head.out != (int) kVocab || scales < code_bytes || !within(scales, p.head.scale_bytes(), hsec->bytes)) {
        err = path + ": " + hname + " is not [" + std::to_string(kVocab) + "][" + std::to_string(p.geo.n_embd) + "]";
        return false;
    }
    p.head.scales = hsec->offset + scales;
    p.geo.n_vocab = p.head.out;

    // the hyper-connection matrices
    if (!core::hc_fp8_read(p.file, err)) return false;
    if (!core::hc_fp8_loaded()) {
        err = path + ": no hc_fp8 section (the hyper-connection matrices run from their E4M3 rows)";
        return false;
    }

    const Json* tensors = m.get("tensors");
    if (!tensors || !read_gguf_tensor(p.file, *tensors, "token_embd.weight", p.token_embd, err) ||
        !read_gguf_tensor(p.file, *tensors, "per_layer_token_embd.weight", p.ple_table, err))
        return false;
    if (p.token_embd.type != kTypeQ8_0 || p.token_embd.shape.size() != 2 || p.token_embd.shape[0] != (uint64_t) p.geo.n_embd ||
        p.token_embd.shape[1] != (uint64_t) kVocab || p.token_embd.bytes != (uint64_t) kVocab * (uint64_t) p.geo.n_embd / 32 * 34) {
        err = path + ": token_embd.weight is not Q8_0 [" + std::to_string(kVocab) + "][" + std::to_string(p.geo.n_embd) + "]";
        return false;
    }
    if (p.ple_table.shape.size() != 2 || p.ple_table.shape[1] > (uint64_t) UINT32_MAX + 1) {
        err = path + ": per_layer_token_embd.weight is not a table of rows";
        return false;
    }
    uint64_t ple_rows = 0;
    for (size_t h = 0; h < p.geo.ple_head_rows.size(); ++h) {
        if (p.geo.ple_head_offsets[h] != ple_rows || p.geo.ple_head_rows[h] == 0 ||
            p.geo.ple_head_rows[h] > p.ple_table.shape[1] - ple_rows) {
            err = path + ": the n-gram table's heads are not runs of its rows, one after another";
            return false;
        }
        ple_rows += p.geo.ple_head_rows[h];
    }
    const uint64_t block_bytes = p.ple_table.type == kTypeQ8_0 ? 34 : 18;
    if ((p.ple_table.type != kTypeIq4Nl && p.ple_table.type != kTypeQ8_0) ||
        p.ple_table.shape[0] != (uint64_t) p.geo.ple_dim || p.ple_table.bytes != p.ple_table.shape[1] * (uint64_t) p.geo.ple_dim / 32 * block_bytes) {
        err = path + ": per_layer_token_embd.weight is not IQ4_NL or Q8_0 [" + std::to_string(ple_rows) + "][" + std::to_string(p.geo.ple_dim) + "]";
        return false;
    }
    if (!read_dflash2(p.file, p.geo, p.dflash2, err) || !read_packed_edit(p, err)) {
        err = path + ": " + err;
        return false;
    }
    return read_experts(p.file, p.geo, p.experts, p.int4, err);
}

}  // namespace granite::models::qwen4exp
