#include "models/muse_glimmer/edit.hpp"

#include "granite/platform/file.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>

namespace granite::models::muse_glimmer {
namespace {
constexpr size_t kMaxBytes = 16 << 20;
bool parse_gain(const std::string& text, float& out) {
    const auto r = std::from_chars(text.data(), text.data() + text.size(), out);
    return r.ec == std::errc{} && r.ptr == text.data() + text.size() && std::isfinite(out) && out >= 0 && out <= 2;
}

bool f32_tensor(const core::Json& item, size_t payload_size, size_t& lo, size_t& hi) {
    const auto* type = item.get("dtype");
    const auto* shape = item.get("shape");
    const auto* offsets = item.get("data_offsets");
    if (item.members.size() != 3 || !type || type->s != "F32" ||
        !shape || !shape->is_array() || shape->count != shape->items.size() ||
        !offsets || !offsets->is_array() || offsets->count != 2) return false;
    lo = offsets->items[0].u64();
    hi = offsets->items[1].u64();
    if (lo > hi || hi > payload_size) return false;
    size_t bytes = sizeof(float);
    for (const auto& dim : shape->items) {
        const uint64_t n = dim.u64();
        if (n > kMaxBytes || (n && bytes > kMaxBytes / n)) return false;
        bytes *= n;
    }
    return bytes == hi - lo;
}
}  // namespace

bool read_edit(const Pack& pack, const EditOptions& options, Edit& edit, std::string& err) {
    auto fail = [&](const std::string& what) { err = "residual edit: " + what; return false; };
    edit = {};
    if (options.path.empty()) return options.strength.empty() || fail("--edit-strength needs --edit");
    float requested_gain = 1.0f;
    if (!options.strength.empty() && !parse_gain(options.strength, requested_gain))
        return fail("invalid --edit-strength");
    if (pack.geo.n_embd != kEditWidth || pack.geo.n_layers != kEditLayers) return fail("width or layer count");
    uint64_t size = 0;
    if (!platform::file_size(options.path, size) || !size || size > kMaxBytes) return fail("missing or oversized file");
    std::vector<uint8_t> bytes(size);
    int fd = platform::open_fd_utf8(options.path);
    const bool ok = fd >= 0 && platform::pread_all(fd, bytes.data(), size, 0);
    if (fd >= 0) platform::close_fd(fd);
    if (!ok || size < 8) return fail("failed to read file");
    uint64_t n = 0;
    std::memcpy(&n, bytes.data(), 8);
    if (n > size - 8 || n % 8) return fail("bad safetensors header length");
    core::Json header;
    if (!core::parse_json(reinterpret_cast<const char*>(bytes.data() + 8), n, header, err)) return false;
    const uint8_t* payload = bytes.data() + 8 + n;
    const size_t payload_size = size - 8 - n;
    if (!header.is_object()) return fail("expected a safetensors header object");
    // Include auxiliary tensors in the layout check. Only V.layers.* supplies the edit.
    std::vector<std::pair<size_t, size_t>> ranges;
    size_t writer_tensors = 0;
    for (const auto& [key, item] : header.members) {
        if (key == "__metadata__") {
            if (!item.is_object()) return fail("invalid metadata");
            for (const auto& entry : item.members)
                if (!entry.second.is_string()) return fail("non-string metadata value");
            continue;
        }
        size_t lo, hi;
        if (!f32_tensor(item, payload_size, lo, hi)) return fail("invalid F32 tensor " + key);
        ranges.emplace_back(lo, hi);
        if (key.starts_with("V.layers.")) ++writer_tensors;
    }
    if (writer_tensors != (size_t) kEditLayers * 4) return fail("unexpected number of V.layers tensors");
    std::sort(ranges.begin(), ranges.end());
    size_t end = 0;
    for (const auto& [lo, hi] : ranges) {
        if (lo != end) return fail("overlapping or discontiguous tensors");
        end = hi;
    }
    if (end != payload_size) return fail("trailing data");

    Edit out;
    out.data.resize((size_t) kEditLayers * kEditStride);
    bool active = false;
    auto tensor = [&](const std::string& key, float* dst, size_t count) {
        const auto* item = header.get(key);
        if (!item) return false;
        const auto& shape = item->get("shape")->items;
        const bool vector = count == kEditWidth;
        if (shape.size() != (vector ? 2u : 1u) || shape[0].u64() != count || (vector && shape[1].u64() != 1))
            return false;
        const size_t lo = item->get("data_offsets")->items[0].u64();
        std::memcpy(dst, payload + lo, count * sizeof(float));
        for (size_t i = 0; i < count; ++i) if (!std::isfinite(dst[i])) return false;
        return true;
    };
    for (int layer = 0; layer < kEditLayers; ++layer) {
        float* base = out.data.data() + (size_t) layer * kEditStride;
        for (int kind = 0; kind < 2; ++kind) {
            const char* name = kind == 0 ? "attn" : "mlp";
            const std::string prefix = "V.layers." + std::to_string(layer) + "." + name;
            float* v = base + kind * (kEditWidth + 1);
            if (!tensor(prefix + ".V", v, kEditWidth) || !tensor(prefix + ".s", v + kEditWidth, 1))
                return fail("missing or invalid " + prefix);
            float& gain = v[kEditWidth];
            if (gain < 0.f || gain > 2.f) return fail("gain outside [0, 2] for " + prefix);
            double norm = 0;
            for (int i = 0; i < kEditWidth; ++i) norm += double(v[i]) * v[i];
            if (std::abs(norm - 1.0) > 1e-4) return fail("non-unit basis for " + prefix);
            if (!options.strength.empty()) gain = requested_gain;
            if (gain != 0.f) active = true;
        }
    }
    if (active) edit = std::move(out);
    return true;
}

}  // namespace granite::models::muse_glimmer
