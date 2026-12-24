// src/models/mistral5/pack.hpp - the Mistral 5 .granite pack as the loader sees it: geometry from the meta's gguf_kv, the
// tensor table and the experts layout (tools/convert/checkpoint_mistral5.py writes it).
#pragma once

#include "granite/core/model_file.hpp"
#include "granite/models/mistral5/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace granite::models::mistral5 {

/// A sublayer's mixer, by the pattern's letter: M a DeltaProduct, * a sparse attention, - a dense MLP.
enum class Kind : int { Gdp, Sdsa, Mlp };

/// One block of the forward: a mixer (with its shortcut MoE when the pattern follows it with E) or a dense MLP. `layer` is
/// the sublayer index the pack names its tensors by (blk.<layer>.*).
struct Block {
    int layer = 0;
    Kind kind = Kind::Gdp;
    int moe = -1;   ///< the MoE layer's index among the experts' layers (-1: none)
};

struct Geometry {
    std::string pattern;
    std::vector<Block> blocks;
    int n_embd = 0, n_ff = 0, n_vocab = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f;
    // SDSA
    int n_head = 16, head_dim = 256, idx_heads = 4, idx_dim = 128, top_k = 2048;
    float idx_eps = 1e-6f;
    // GDP
    GdpShape gdp;
    // the wide residual
    float max_forget = 0.1f;
    // MoE
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_latent = 0, n_moe = 0;
    float routed_scale = 1.f, clamp = 16.f;
    // MTP
    int mtp_layers = 0, mtp_depth = 0;
    // vision: the tower's numbers from mistral5.vision.* (`vision`: the pack carries the tower); the image tokens' ids from
    // there too, else from the tokenizer (image_tokens)
    bool vision = false;
    int v_layers = 0, v_width = 0, v_ff = 0, v_heads = 0, v_patch = 0, v_image = 0, v_merge = 0;
    float v_theta = 10000.f;
    int img_token = -1, img_break = -1, img_end = -1;

    int sdsa_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Sdsa;
        return n;
    }
    int gdp_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Gdp;
        return n;
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

constexpr int kTypeMxfp4 = 39;

/// A MoE layer's experts: `blob_bytes` each, one after another from `offset` in the experts section, an expert's up rows
/// and then its down rows, in one format a role (by ggml's type).
struct ExpertLayer {
    int up_type = 0, down_type = 0;
    uint64_t offset = 0, blob_bytes = 0;

    uint64_t up_bytes() const;     ///< of a blob, its up rows
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;      ///< per MoE layer, the MTP block's last when it has one
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// The blocks of a layer pattern (M, *, - and E letters); false with `err` on a letter or order this engine does not run.
bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err);

/// The tensors a meta section's table lists (type_id, shape, bytes, offset), their offsets from `section`'s start.
bool read_tensors(const core::ModelFile& file, const core::Json& table, const std::string& section,
                  std::map<std::string, TensorRef>& tensors, std::string& err);

/// The experts of `n_layers` layers from the text of `experts.layout`, a line a layer: formats expert_rows reads, or MXFP4 in
/// both roles; the MTP block's layer (from `n_moe` on) is MXFP4. False with `err` when a line is malformed, a layer is
/// missing or the blobs of `n_expert` experts a layer do not fill the section's `bytes`.
bool read_experts_layout(const std::string& text, int n_moe, int n_layers, int n_expert, uint64_t bytes,
                         std::vector<ExpertLayer>& experts, std::string& err);

/// Opens the pack and fills `p`. False with `err` when it is not a Mistral 5 pack, is malformed or has a layout this engine
/// does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);
/// The ids of [IMG], [IMG_BREAK] and [IMG_END] from the pack's tokenizer/vocab.json into `p.geo`, for a pack whose metadata
/// names none (no mistral5.vision.*). False with `err` when the vocabulary lacks one.
bool image_tokens(Pack& p, std::string& err);

}  // namespace granite::models::mistral5
