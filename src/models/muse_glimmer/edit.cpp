#include "models/muse_glimmer/edit.hpp"

#include "granite/platform/file.hpp"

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
}  // namespace

bool read_edit(const Pack& pack, const EditOptions& options, Edit& edit, std::string& err) {
    auto fail = [&](const std::string& what) { err = "residual edit: " + what; return false; };
    if (options.path.empty()) { edit = {}; return true; }
    // Preserve the unedited execution path for an explicitly disabled edit.  In
    // particular, do not allocate or upload the residual bases when the gain is
    // zero.  This keeps the kernel's edit pointer null and avoids needless GPU
    // memory and work during baseline comparisons.
    float requested_gain = 1.0f;
    if (!options.strength.empty() && !parse_gain(options.strength, requested_gain))
        return fail("invalid --edit-strength");
    if (requested_gain == 0.0f) { edit = {}; return true; }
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
    Edit out;
    out.data.resize((size_t) kEditLayers * kEditStride);
    size_t tensors = 0;
    auto tensor = [&](const std::string& key, float* dst, size_t count) {
        const core::Json* item = header.get(key);
        const core::Json* type = item ? item->get("dtype") : nullptr;
        const core::Json* shape = item ? item->get("shape") : nullptr;
        const core::Json* offsets = item ? item->get("data_offsets") : nullptr;
        const bool vector = count == kEditWidth;
        if (!type || type->s != "F32" || !shape || !shape->is_array() ||
            shape->count != (vector ? 2u : 1u) || !offsets || !offsets->is_array() || offsets->count != 2 ||
            (vector ? (shape->items[0].u64() != count || shape->items[1].u64() != 1) : shape->items[0].u64() != 1))
            return false;
        const size_t lo = offsets->items[0].u64(), hi = offsets->items[1].u64();
        if (lo > hi || hi > payload_size || hi - lo != count * sizeof(float)) return false;
        std::memcpy(dst, payload + lo, hi - lo);
        for (size_t i = 0; i < count; ++i) if (!std::isfinite(dst[i])) return false;
        ++tensors;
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
            if (!options.strength.empty()) gain = requested_gain;
            double norm = 0;
            for (int i = 0; i < kEditWidth; ++i) norm += double(v[i]) * v[i];
            if (gain != 0 && (!(norm > 1e-12) || !std::isfinite(norm))) return fail("degenerate basis");
        }
    }
    if (tensors != (size_t) kEditLayers * 4) return fail("missing tensors");
    edit = std::move(out);
    return true;
}

}  // namespace granite::models::muse_glimmer
