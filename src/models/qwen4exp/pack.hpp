// src/models/qwen4exp/pack.hpp - the Qwen4-35B-A3B pack as the loader sees it: the geometry from the meta's gguf_kv
// (checked against the one shape the kernels are built for), where each weight form lives (the dense pool and its index,
// the int8-row projections, the int8 or int4 head, the E4M3 hyper-connection matrices, the routed experts, the
// Q8_0 token embedding and the IQ4_NL or Q8_0 n-gram table), the DFlash 2 drafter's section and the optional residual edit.
#pragma once

#include "granite/core/model_file.hpp"
#include "granite/models/qwen4exp/shape.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace granite::models::qwen4exp {

inline constexpr const char* kArch = "qwen4exp";

struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    int ssm_state = 0, ssm_k_heads = 0, ssm_v_heads = 0, ssm_conv = 0;
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0, idx_block = 0;
    int hc = 0, hc_lr = 0;
    int n_expert = 0, n_used = 0, n_ff = 0;
    bool norm_topk = true;
    float rope_base = 0.f, eps = 1e-6f;
    std::array<int, 4> rope_sections{};
    bool mrope_interleaved = false;
    int ple_layer = 0, ple_dim = 0, ple_ngram = 0, ple_heads_per_ngram = 0, ple_conv = 0;
    int ple_eos = -1, ple_image = -1;
    std::vector<uint64_t> ple_multipliers;   ///< per n-gram order (2-gram, 3-gram, ...): the hash multiplier
    std::vector<uint64_t> ple_head_offsets;  ///< per table head: its first row
    std::vector<uint64_t> ple_head_rows;     ///< per table head: its rows (each a prime)
    int64_t context_length = 0;

    bool is_qsa(int layer) const { return layer % 4 == 3; }
    int conv_channels() const { return 2 * ssm_state * ssm_k_heads + ssm_state * ssm_v_heads; }
    int value_dim() const { return ssm_state * ssm_v_heads; }
};

/// An int8-row matrix in the file: codes [out][in] then one FP32 scale per row, absolute offsets.
struct I8Matrix {
    uint64_t codes = 0, scales = 0;
    int in = 0, out = 0;
    uint64_t bytes() const { return (uint64_t) in * out + (uint64_t) out * 4; }
};

/// The output head in the file, absolute offsets: int8 rows with an FP32 scale each (head_i8, bits 8: codes [out][in],
/// scales [out]) or int4 codes with an FP16 scale a group of 32 (head_i4, bits 4: the rows in blocks of 32,
/// w4a8_plane_bytes' layout).
struct HeadMatrix {
    uint64_t codes = 0, scales = 0;
    int in = 0, out = 0, bits = 8;
    uint64_t scale_bytes() const { return bits == 4 ? (uint64_t) out * (in / 32) * 2 : (uint64_t) out * 4; }
};

/// A tensor of the gguf section: its ggml type, its shape (innermost first) and its absolute range.
struct GgufTensor {
    int type = 0;
    std::vector<uint64_t> shape;
    uint64_t offset = 0, bytes = 0;
};

/// A layer's experts: n_expert blobs of `blob_bytes` from `offset` (absolute), each its gate rows, its up rows and its
/// down rows, in the layer's gate/up and down ggml types.
struct ExpertLayer {
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;
};

/// A tensor of the dflash2 section: its type (0 F32, 8 Q8_0, 30 BF16), its shape (outermost first, as the meta lists it)
/// and its absolute range.
struct DraftTensor {
    int type = -1;
    std::vector<uint64_t> shape;
    uint64_t offset = 0, bytes = 0;
};

/// DFlash 2, the block drafter of the pack's dflash2 section (meta.dflash2). `present` false: the pack has none.
struct Dflash2Meta {
    bool present = false;
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, n_ff = 0, conv_group = 0;
    int rank = 0, top_k = 0;
    bool causal = false;
    float theta = 0.f, eps = 0.f;
    std::vector<int> targets;                       ///< target layers: the drafter reads the input of the layer after each
    std::map<std::string, DraftTensor> tensors;     ///< by name

    const DraftTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// A layer's residual edit (meta.residual_edit): each block output y of the layer, its mixer's and its feed-forward's,
/// becomes y - scale (y B) B^T before a hyper-connection takes it. B: f32 [n_embd][kEditRank] at byte offset `basis`, its
/// columns orthonormal.
struct ResidualEdit {
    int layer = 0;
    float scale = 0.f;
    uint64_t basis = 0;
};

/// One device image for both edit sources. Only active layers contribute to the upload and cache identity.
struct Edit {
    std::vector<uint8_t> bytes;
    std::vector<ResidualEdit> layers;

    /// Append in ascending layer order. Check the file's basis and scale before replacing a gain or skipping a zero.
    bool append(const Geometry& g, int layer, double scale, const uint8_t* basis, std::string& err, float strength = -1.f);
};

struct Pack {
    core::ModelFile file;
    core::ModelSources src;
    Geometry geo;
    std::map<std::string, I8Matrix> dense_i8;   ///< by tensor name
    HeadMatrix head;                            ///< output.weight: head_i4 when the pack has it, else head_i8
    GgufTensor token_embd;                      ///< Q8_0 [n_vocab][n_embd]
    GgufTensor ple_table;                       ///< IQ4_NL or Q8_0 [rows][ple_dim]
    std::vector<ExpertLayer> experts;           ///< per layer
    bool int4 = false;                          ///< Q4_0 experts (kernels/w4_experts.hpp), else IQ ones (kernels/gsq_moe.hpp)
    Dflash2Meta dflash2;
    Edit edit;

    const I8Matrix* i8(const std::string& name) const {
        auto it = dense_i8.find(name);
        return it == dense_i8.end() ? nullptr : &it->second;
    }
};

/// The name of layer `l`'s tensor `suffix`.
inline std::string blk(int l, const char* suffix) { return "blk." + std::to_string(l) + "." + suffix; }

/// Read the optional residual_edit section after the geometry and metadata have been checked.
bool read_packed_edit(Pack& p, std::string& err);

/// Opens the pack and fills `p`. False with `err` when it is not a Qwen4-35B-A3B pack this engine runs.
bool open_pack(const std::string& path, Pack& p, std::string& err);

/// The geometry the meta's gguf_kv states; an empty string when it is the shape the kernels are built for, else what
/// differs.
std::string read_geometry(const core::Json& kv, Geometry& g);

}  // namespace granite::models::qwen4exp
