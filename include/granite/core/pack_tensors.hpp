// include/granite/core/pack_tensors.hpp - the tensors of a .granite file: the table its meta holds, each one's place in the file.
#pragma once

#include "granite/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace granite::core {

struct PackTensor {
    std::string name;
    int type = -1;                 ///< ggml's number of it or one of the pack's own; -1: the table gives none
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

struct PackTensors : std::map<std::string, PackTensor> {
    /// Null when the file has none of that name.
    const PackTensor* get(const std::string& name) const {
        const auto it = find(name);
        return it == end() ? nullptr : &it->second;
    }
};

/// The tensors of a file's meta, whose bytes are in `section`. False with `err` when the file has no such section or table, or
/// when a tensor lies outside the section.
bool read_pack_tensors(const ModelFile& file, const std::string& section, PackTensors& tensors, std::string& err);

}  // namespace granite::core
