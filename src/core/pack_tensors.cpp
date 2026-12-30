// src/core/pack_tensors.cpp - see include/granite/core/pack_tensors.hpp.
#include "granite/core/pack_tensors.hpp"

#include <utility>

namespace granite::core {

bool read_pack_tensors(const ModelFile& file, const std::string& section, PackTensors& tensors, std::string& err) {
    const ModelFile::Section* sec = file.find(section);
    const Json* table = file.meta().get("tensors");
    if (!sec || !table || !table->is_object()) {
        err = file.path() + ": no tensors, or no " + section + " section";
        return false;
    }
    for (const auto& [name, t] : table->members) {
        PackTensor r;
        r.name = name;
        if (const Json* type = t.get("type_id")) r.type = (int) type->num();
        if (const Json* sh = t.get("shape"))
            for (const Json& d : sh->items) r.shape.push_back(d.u64());
        r.bytes = t.get("bytes") ? t.get("bytes")->u64() : 0;
        const Json* at = t.get("offset");
        if (!at || !r.bytes || at->u64() > sec->bytes || r.bytes > sec->bytes - at->u64()) {   // a sum of the two could wrap
            err = file.path() + ": tensor " + name + " has no place in the " + section + " section";
            return false;
        }
        r.offset = sec->offset + at->u64();
        tensors.emplace(name, std::move(r));
    }
    return true;
}

}  // namespace granite::core
