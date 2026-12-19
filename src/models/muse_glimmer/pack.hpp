// src/models/muse_glimmer/pack.hpp - the Muse Glimmer .granite pack as the loader sees it: geometry from the meta's
// gguf_kv and the tensor table (tools/convert/checkpoint_muse_glimmer.py writes it).
#pragma once

#include "granite/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace granite::models::muse_glimmer {

/// The pack's tensor types: ggml's F32 and F16, a card's share of a projection as the tensor cores take it (its codes,
/// and its scales and offsets), and the embedding's codes row by row.
constexpr int kTypeF32 = 0, kTypeF16 = 1, kTypeFragCodes = 1010, kTypeFragScales = 1011, kTypeRowCodes = 1012;

struct Geometry {
    int n_layers = 0, n_embd = 0, n_ff = 0, n_vocab = 0;
    int n_head = 0, n_kv = 0, head_dim = 0, window = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f, post_eps = 1e-8f, qk_scale = 1.f, rope_base = 0.f;
    float output_mult = 1.f, softcap = 0.f;
    std::vector<bool> sliding;   ///< per layer: a sliding window with rotary positions; else every position, none

    int window_layers() const {
        int n = 0;
        for (const bool s : sliding) n += s;
        return n;
    }
    int global_layers() const { return n_layers - window_layers(); }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a Muse Glimmer pack, is malformed or has a layout this
/// engine does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace granite::models::muse_glimmer
