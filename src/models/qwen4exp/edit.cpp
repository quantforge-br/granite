// src/models/qwen4exp/edit.cpp - reads the runtime residual edit file and validates it against the model's geometry.
#include "models/qwen4exp/edit.hpp"

#include "granite/models/qwen4exp/shape.hpp"
#include "granite/platform/file.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <map>

namespace granite::models::qwen4exp {
namespace {

const char* const kMixers[2] = {"linear_attn.out_proj.weight", "self_attn.o_proj.weight"};
const char* const kFfn[2] = {"mlp.experts.down_proj", "mlp.shared_expert.down_proj.weight"};

bool parse_strength(const std::string& text, float& out) {
    const auto r = std::from_chars(text.data(), text.data() + text.size(), out);
    return r.ec == std::errc{} && r.ptr == text.data() + text.size() && std::isfinite(out) && out >= 0 && out <= 2;
}

// "<prefix>layers.<L>.<weight>.<B|s>": layer, weight and the part; false when the key is not of that form.
bool split_key(const std::string& key, int& layer, std::string& weight, char& part) {
    const std::string marker = "layers.";
    const size_t at = key.find(marker);
    if (at == std::string::npos || (at > 0 && key[at - 1] != '.')) return false;
    size_t p = at + marker.size(), q = p;
    while (q < key.size() && key[q] >= '0' && key[q] <= '9') ++q;
    if (q == p || q >= key.size() || key[q] != '.' || q - p > 9) return false;
    layer = 0;
    for (; p < q; ++p) layer = layer * 10 + (key[p] - '0');
    const size_t dot = key.rfind('.');
    if (dot == std::string::npos || dot <= q || dot + 2 != key.size()) return false;
    part = key[dot + 1];
    if (part != 'B' && part != 's') return false;
    weight = key.substr(q + 1, dot - q - 1);
    return !weight.empty();
}

// The tensor's payload offset and size; checks dtype, shape and bounds.
bool tensor_bytes(const core::Json& header, const std::string& key, bool basis, int width, uint64_t payload_size,
                  uint64_t& lo, uint64_t& hi) {
    const core::Json* item = header.get(key);
    const core::Json* type = item ? item->get("dtype") : nullptr;
    const core::Json* shape = item ? item->get("shape") : nullptr;
    const core::Json* offsets = item ? item->get("data_offsets") : nullptr;
    const uint64_t want = basis ? (uint64_t) width * kEditRank * 4 : 4;
    if (!type || type->s != "F32" || !shape || !shape->is_array() || shape->count != (basis ? 2u : 1u) ||
        !offsets || !offsets->is_array() || offsets->count != 2)
        return false;
    for (const core::Json* a : {shape, offsets})
        for (const core::Json& v : a->items)
            if (v.type != core::Json::Type::Int || v.neg) return false;
    if (basis && (shape->items[0].u != (uint64_t) width || shape->items[1].u != (uint64_t) kEditRank)) return false;
    if (!basis && shape->items[0].u != 1) return false;
    lo = offsets->items[0].u;
    hi = offsets->items[1].u;
    return lo <= hi && hi <= payload_size && hi - lo == want;
}

struct Parts {
    bool has[4] = {};   // mixer 0 (linear_attn), mixer 1 (self_attn), expert down, shared down
    bool b[4] = {}, s[4] = {};
    uint64_t bp[4] = {}, sp[4] = {};   // payload offsets
};

}  // namespace

bool read_edit(const Pack& pack, const EditOptions& options, Edit& edit, std::string& err) {
    auto fail = [&](const std::string& what) { err = "residual edit: " + what; return false; };
    edit = {};
    const bool section = !pack.edits.empty() || pack.file.find("residual_edit") != nullptr;
    if (options.path.empty()) {
        if (!options.strength.empty())
            return fail(section ? "the pack already carries a residual_edit section; --edit-strength is refused beside it"
                                : "--edit-strength needs --edit");
        return true;
    }
    if (section) return fail("the pack already carries a residual_edit section; --edit is refused beside it");
    float strength = -1.f;
    const bool override = !options.strength.empty();
    if (override && !parse_strength(options.strength, strength))
        return fail("invalid --edit-strength: expected a number in [0, 2]");
    uint64_t size = 0;
    if (!platform::file_size(options.path, size) || !size || size > kEditMaxBytes)
        return fail("missing or oversized file: " + options.path);
    std::vector<uint8_t> bytes((size_t) size);
    const int fd = platform::open_fd_utf8(options.path);
    const bool ok = fd >= 0 && platform::pread_all(fd, bytes.data(), size, 0);
    if (fd >= 0) platform::close_fd(fd);
    if (!ok || size < 8) return fail("failed to read file: " + options.path);
    uint64_t hlen = 0;
    std::memcpy(&hlen, bytes.data(), 8);
    if (hlen > size - 8) return fail("bad safetensors header length");
    core::Json header;
    std::string jerr;
    if (!core::parse_safetensors_header(reinterpret_cast<const char*>(bytes.data() + 8), (size_t) hlen, header, jerr))
        return fail("bad safetensors header: " + jerr);
    const uint8_t* payload = bytes.data() + 8 + hlen;
    const uint64_t payload_size = size - 8 - hlen;

    const int width = pack.geo.n_embd;
    std::map<int, Parts> layers;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    size_t tensors = 0;
    for (const auto& member : header.members) {
        const std::string& key = member.first;
        if (key == "__metadata__") continue;
        int layer = 0;
        std::string weight;
        char part = 0;
        if (!split_key(key, layer, weight, part)) return fail(key + " is not a layer's <weight>.B or <weight>.s");
        if (layer >= pack.geo.n_layers || layer + 1 == pack.geo.ple_layer)
            return fail(key + " names an unavailable block output");
        int kind = -1;
        for (int i = 0; i < 2 && kind < 0; ++i)
            if (weight == kMixers[i]) kind = i;
        for (int i = 0; i < 2 && kind < 0; ++i)
            if (weight == kFfn[i]) kind = 2 + i;
        if (kind < 0) return fail(key + " edits " + weight + ", which does not write a block output");
        const bool basis = part == 'B';
        const std::string want = basis ? "F32 [" + std::to_string(width) + "," + std::to_string(kEditRank) + "]" : "F32 [1]";
        uint64_t lo = 0, hi = 0;
        if (!tensor_bytes(header, key, basis, width, payload_size, lo, hi))
            return fail(key + " is not " + want);
        ranges.emplace_back(lo, hi);
        Parts& p = layers[layer];
        bool& present = basis ? p.b[kind] : p.s[kind];
        if (present) return fail(key + " appears twice");
        present = true;
        (basis ? p.bp : p.sp)[kind] = lo;
        p.has[kind] = true;
        ++tensors;
    }
    if (layers.empty()) return fail("the file has no edit");
    std::sort(ranges.begin(), ranges.end());
    uint64_t next = 0;
    for (const auto& [lo, hi] : ranges) {
        if (lo != next) return fail("overlapping or missing data");
        next = hi;
    }
    if (next != payload_size || header.members.size() != tensors + (header.get("__metadata__") != nullptr))
        return fail("unexpected data");

    Edit out;
    const uint64_t basis_bytes = (uint64_t) width * kEditRank * 4;
    std::vector<EditEntry> entries;
    std::vector<float> b((size_t) width * kEditRank);
    for (const auto& [layer, p] : layers) {
        const int mixer = pack.geo.is_qsa(layer) ? 1 : 0;
        const bool want[4] = {mixer == 0, mixer == 1, true, true};
        for (int i = 0; i < 4; ++i)
            if (want[i] != p.has[i] || (p.has[i] && (!p.b[i] || !p.s[i])))
                return fail("layer " + std::to_string(layer) +
                            ": the edit does not take its mixer's output projection and both down projections, each with B and s");
        const int ref = mixer == 0 ? 0 : 1;
        for (int i = 0; i < 4; ++i)
            if (i != ref && want[i] && (std::memcmp(payload + p.bp[i], payload + p.bp[ref], (size_t) basis_bytes) != 0 ||
                                        std::memcmp(payload + p.sp[i], payload + p.sp[ref], 4) != 0))
                return fail("layer " + std::to_string(layer) + ": its writers' edits differ; the engine applies one to the layer's block outputs");
        float file_scale = 0.f;
        std::memcpy(&file_scale, payload + p.sp[ref], 4);
        if (!std::isfinite(file_scale) || file_scale < 0 || file_scale > 2)
            return fail("layer " + std::to_string(layer) + ": expected a finite scale in [0, 2]");
        const float scale = override ? strength : file_scale;
        std::memcpy(b.data(), payload + p.bp[ref], (size_t) basis_bytes);
        for (const float v : b)
            if (!std::isfinite(v)) return fail("layer " + std::to_string(layer) + ": a basis value that is not finite");
        double c00 = 0, c01 = 0, c11 = 0;
        for (int i = 0; i < width; ++i) {
            const double x = b[(size_t) i * kEditRank], y = b[(size_t) i * kEditRank + 1];
            c00 += x * x;
            c01 += x * y;
            c11 += y * y;
        }
        if (std::abs(c00 - 1.0) > 1e-4 || std::abs(c11 - 1.0) > 1e-4 || std::abs(c01) > 1e-4)
            return fail("layer " + std::to_string(layer) + ": non-orthonormal basis");
        if (scale == 0.f) continue;   // a file's zero scale leaves the layer out, its basis still checked
        entries.push_back({layer, scale, out.bytes.size()});
        const uint8_t* raw = reinterpret_cast<const uint8_t*>(b.data());
        out.bytes.insert(out.bytes.end(), raw, raw + basis_bytes);
    }
    std::vector<ResidualEdit> checked;
    std::string cerr;
    if (!check_edit_entries(entries, kEditRank, pack.geo, 0, out.bytes.size(), checked, cerr, "the edit"))
        return fail(cerr);
    out.layers = std::move(checked);
    edit = std::move(out);
    return true;
}

}  // namespace granite::models::qwen4exp
