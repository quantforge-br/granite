// src/models/hy_v4_flash/pack.hpp - the Hy4.1-flash .granite pack as the loader sees it: its layers, its tensor table and how
// a token's n-grams name rows of the n-gram table (tools/convert/checkpoint_hy_v4_flash.py writes it).
#pragma once

#include "granite/core/model_file.hpp"
#include "granite/models/hy_v4_flash/geometry.hpp"
#include "models/hy_v4_flash/engram.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace granite::models::hy_v4_flash {

/// The pack's tensor types: ggml's F32, I32 and BF16, this plus ggml's type for tiles of 16 rows by 256 columns (iq_frag.py), and
/// this plus BF16's for units of 32 rows by 16 columns (units32.py).
constexpr int kTypeF32 = 0, kTypeI32 = 26, kTypeBf16 = 30, kTypeTiles = 1100, kTypeUnits = 1200;

struct Geometry {
    int64_t context_length = 0;
    std::array<bool, kLayers> window{};      ///< a sliding layer; else one that picks its rows
    std::array<int, kLayers> engram{};       ///< which of the n-gram layers it is, -1: none
    struct {
        bool present = false;
        std::array<int, kDraftLayers> reads{};   ///< the model's layer whose cache a layer of it reads
        int32_t mask = 0;                        ///< the token in the block's rows after the first
    } draft;

    int heads(int layer) const { return window[layer] ? kHeadsWide : kHeadsSparse; }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

struct Tensors : std::map<std::string, TensorRef> {
    const TensorRef* get(const std::string& n) const {
        auto it = find(n);
        return it == end() ? nullptr : &it->second;
    }
};
struct Pack {
    core::ModelFile file;
    Geometry geo;
    EngramHash hash;
    Tensors tensors;
};

/// The tensors of a file's meta, whose bytes are in `section`. False with `err` when one lies outside it.
bool read_tensors(const core::ModelFile& file, const std::string& section, Tensors& tensors, std::string& err);

/// Opens the pack and fills `p`. False with `err` when it is not a Hy4.1-flash pack, is malformed or has sizes this engine
/// does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace granite::models::hy_v4_flash
