// src/models/muse_glimmer/pack.hpp - the Muse Glimmer .granite pack as the loader sees it: geometry from the meta's
// gguf_kv and the tensor table (tools/convert/checkpoint_muse_glimmer.py writes it).
#pragma once

#include "granite/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace granite::models::muse_glimmer {

/// The pack's tensor types: ggml's F32, F16, I32 and BF16, a card's share of a projection as the tensor cores take it (its
/// codes, and its scales and offsets), and the embedding's codes row by row.
constexpr int kTypeF32 = 0, kTypeF16 = 1, kTypeI32 = 26, kTypeBf16 = 30, kTypeFragCodes = 1010, kTypeFragScales = 1011, kTypeRowCodes = 1012;
/// A GGUF tensor's blocks in the products' order (tools/convert/iq_frag.py): this and the order's number, GGUF's of the
/// type or one of the pack's own.
constexpr int kTypeGguf = 1100;

/// The pack's DFlash 2 drafter (its dflash2.* tensors); `layers` 0: the pack has none. Its width, its vocabulary and
/// its heads' width are the model's.
struct DraftGeometry {
    int layers = 0, block = 0, n_ff = 0, n_head = 0, n_kv = 0, window = 0, mask_id = 0;
    int conv_group = 0, rank = 0, top_k = 0;
    float eps = 1e-5f, theta = 0.f;
    std::vector<int> targets;   ///< the model's layers whose output rows it reads, in order
};

struct Geometry {
    int n_layers = 0, n_embd = 0, n_ff = 0, n_vocab = 0;
    int n_head = 0, n_kv = 0, head_dim = 0, window = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f, post_eps = 1e-8f, qk_scale = 1.f, rope_base = 0.f;
    float output_mult = 1.f, softcap = 0.f;
    int image_token = -1;        ///< <|patch|>: the token a picture's rows stand in for (-1: the vocabulary has none)
    bool gguf = false;           ///< the projections are GGUF blocks, a type a tensor; else the INT4 release's
    bool apart = false;          ///< the pack names the columns of an input that a prompt's products take apart
    int kv_bits = 4;             ///< a cache value's on the global layers: 4 or 8
    std::vector<bool> sliding;   ///< per layer: a sliding window with rotary positions; else every position, none
    DraftGeometry draft;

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
    core::FileRange vision;   ///< the vision/mmproj section: the image encoder's projector (empty: the pack has none)

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a Muse Glimmer pack, is malformed or has a layout this
/// engine does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace granite::models::muse_glimmer
