#include "models/mistral5/edit.hpp"

#include "granite/platform/file.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>

namespace granite::models::mistral5 {
namespace {
constexpr size_t kMaxBytes = 2 << 20;

bool gains(const std::string& text, float* out) {
    const char* p = text.data();
    const char* end = p + text.size();
    for (int j = 0; j < 3; ++j) {
        auto r = std::from_chars(p, end, out[j]);
        if (r.ec != std::errc{}) return false;
        if (r.ptr == end) {
            if (j == 0) out[1] = out[2] = out[0];
            return j != 1;
        }
        if (*r.ptr != ',') return false;
        p = r.ptr + 1;
    }
    return false;
}
}  // namespace

bool parse_edit(const std::vector<uint8_t>& bytes, const Geometry& geo, const std::string& strength,
                Edit& edit, std::string& err) {
    auto fail = [&](const std::string& what) { err = "residual edit: " + what; return false; };
    if (geo.n_embd != kEditWidth || bytes.size() < 8 || bytes.size() > kMaxBytes) return fail("size or width");
    uint64_t n;
    std::memcpy(&n, bytes.data(), 8);
    if (n > bytes.size() - 8) return fail("bad safetensors header length");
    core::Json header;
    if (!core::parse_safetensors_header(reinterpret_cast<const char*>(bytes.data() + 8), n, header, err)) return false;
    const uint8_t* payload = bytes.data() + 8 + n;
    const size_t size = bytes.size() - 8 - n;
    std::vector<std::pair<size_t, size_t>> ranges;
    auto tensor = [&](const std::string& key, bool basis, float* out) {
        auto* item = header.get(key);
        if (!item) return false;
        auto* type = item->get("dtype");
        auto* shape = item->get("shape");
        auto* offsets = item->get("data_offsets");
        if (!type || type->s != "F32" || !shape || !shape->is_array() || shape->count != (basis ? 2u : 1u) ||
            !offsets || !offsets->is_array() || offsets->count != 2) return false;
        for (auto* a : {shape, offsets})
            for (const auto& v : a->items)
                if (v.type != core::Json::Type::Int || v.neg) return false;
        if (shape->items.back().u != 3 || (basis && shape->items.front().u != kEditWidth)) return false;
        const size_t lo = offsets->items[0].u, hi = offsets->items[1].u;
        const int rows = basis ? kEditWidth : 1;
        if (hi > size || lo > hi || hi - lo != rows * 3 * sizeof(float)) return false;
        ranges.emplace_back(lo, hi);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < 3; ++j) {
                float& v = out[j * rows + i];
                std::memcpy(&v, payload + lo + (3 * i + j) * sizeof(float), sizeof(float));
                if (!std::isfinite(v)) return false;
            }
        return true;
    };
    Edit tmp;
    int mixer = -1;
    for (const Block& b : geo.blocks) {
        if (b.kind != Kind::Mlp) ++mixer;
        tmp.offsets.push_back(mixer >= kEditFirst && mixer <= kEditLast ? (mixer-kEditFirst)*kEditStride : -1);
    }
    if (mixer != 39) return fail("expected 40 mixers");
    tmp.data.resize((kEditLast-kEditFirst+1)*kEditStride);
    for (int k = kEditFirst; k <= kEditLast; ++k) {
        float* b = tmp.data.data() + (k-kEditFirst)*kEditStride;
        float* s = b + 3*kEditWidth;
        const auto id = std::to_string(k);
        if (!tensor("B."+id, true, b) || !tensor("s."+id, false, s)) return fail("invalid B or s for mixer "+id);
        for (int i = 0; i < 3; ++i)
            if (s[i] < 0 || s[i] > 2) return fail("file strength outside [0,2]");
        if (!strength.empty() && !gains(strength, s)) return fail("expected --edit-strength S or S0,S1,S2");
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(s[i]) || s[i] < 0 || s[i] > 2) return fail("strength outside [0,2]");
            for (int j = 0; j <= i; ++j) {
                double dot = 0;
                for (int t = 0; t < kEditWidth; ++t)
                    dot += double(b[i*kEditWidth+t]) * b[j*kEditWidth+t];
                if (std::abs(dot - (i == j)) > 1e-4) return fail("non-orthonormal basis "+id);
            }
        }
        if (!s[0] && !s[1] && !s[2])
            for (int& offset : tmp.offsets)
                if (offset == (k-kEditFirst)*kEditStride) offset = -1;
    }
    std::sort(ranges.begin(), ranges.end());
    size_t next = 0;
    for (auto [lo, hi] : ranges) {
        if (lo != next) return fail("overlapping or missing data");
        next = hi;
    }
    if (next != size || header.members.size() != ranges.size() + (header.get("__metadata__") != nullptr))
        return fail("unexpected data");
    // No active block means no device upload and the unedited cache identity.
    const bool active = std::any_of(tmp.offsets.begin(), tmp.offsets.end(), [](int offset) { return offset >= 0; });
    edit = active ? std::move(tmp) : Edit{};
    return true;
}

bool read_edit(const Pack& pack, const EditOptions& options, Edit& edit, std::string& err) {
    const auto* section = pack.file.find("residual_edit");
    std::vector<uint8_t> bytes;
    if (section) {
        if (!options.path.empty() || section->bytes > kMaxBytes) {
            err = "duplicate or oversized residual edit";
            return false;
        }
        if (!pack.file.read("residual_edit", bytes, err)) return false;
    } else if (!options.path.empty()) {
        uint64_t size = 0;
        if (!platform::file_size(options.path, size) || !size || size > kMaxBytes) {
            err = "missing or invalid residual edit: " + options.path;
            return false;
        }
        bytes.resize(size);
        int fd = platform::open_fd_utf8(options.path);
        const bool ok = fd >= 0 && platform::pread_all(fd, bytes.data(), size, 0);
        if (fd >= 0) platform::close_fd(fd);
        if (!ok) { err = "failed to read residual edit"; return false; }
    } else {
        edit = {};
        if (options.strength.empty()) return true;
        err = "--edit-strength needs a residual edit";
        return false;
    }
    return parse_edit(bytes, pack.geo, options.strength, edit, err);
}

}  // namespace granite::models::mistral5
