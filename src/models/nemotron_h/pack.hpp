// src/models/nemotron_h/pack.hpp - the Nemotron Cascade 3 .granite pack as the loader sees it: its layers and its tensor
// table (tools/convert/checkpoint_nemotron_h.py writes it).
#pragma once

#include "granite/core/model_file.hpp"
#include "granite/models/nemotron_h/geometry.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace granite::models::nemotron_h {

/// The pack's tensor types: ggml's F32 and BF16, and this plus ggml's type for a projection in units (units32.py).
constexpr int kTypeF32 = 0, kTypeBf16 = 30, kTypeUnits = 1200;
constexpr int kQ5_0 = 6, kQ5_1 = 7, kQ8_0 = 8;

enum class Block : uint8_t { Mamba, Moe, Attention };

struct Geometry {
    int64_t context_length = 0;
    std::array<Block, kLayers> block{};

    int count(Block b) const {
        int n = 0;
        for (const Block x : block) n += x == b;
        return n;
    }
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
    Tensors tensors;
};

/// The tensors of a file's meta, whose bytes are in `section`. False with `err` when one lies outside it.
bool read_tensors(const core::ModelFile& file, const std::string& section, Tensors& tensors, std::string& err);

/// Opens the pack and fills `p`. False with `err` when it is not a Nemotron Cascade 3 pack, is malformed or has sizes
/// this engine does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace granite::models::nemotron_h
