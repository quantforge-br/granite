#pragma once
#include "granite/core/conversation_cache.hpp"
#include "granite/models/mistral5/kernels.hpp"

#include <algorithm>
#include <map>
#include <string>

namespace granite::models::mistral5 {

// The cards round their local sums before adding them. For whole experts, the primary card's share
// per layer depends on free memory at load time. The host/device split within one card is immaterial.
inline std::string cell_variant(KvFmt fmt, bool tp, const auto& primary) {
    std::string key = "kv " + std::to_string(int(fmt));
    if (tp) return key + " tp";
    key += " peer";
    std::map<int, int> counts;
    for (const auto& r : primary) counts[r.layer] += r.n;
    for (const auto& [layer, n] : counts) key += " " + std::to_string(layer) + "=" + std::to_string(n);
    return key;
}

// A parked conversation may be cut at any position. Each buffer must have a constant number
// of bytes per position, including the index tables whose unused tails stay on the device.
struct CellImage {
    using Image = std::vector<core::ConversationKv>;
    const std::vector<SdsaCache>& layers;

    // The KV rows of the positions `near` on lie apart (BasinKV): copy(position's byte, its address, n) for each side of
    // the bytes [off, off + n) of image i.
    template<class Side>
    bool sides(size_t i, size_t off, size_t n, Side side) const {
        const auto& c = layers.front();
        const size_t edge = i || !c.far ? off + n : size_t(c.near) * width(0);
        const size_t on = off < edge ? std::min(n, edge - off) : 0;
        if (on && !side(size_t(0), data(i) + off, on)) return false;
        return on == n || side(on, c.far + (off + on - edge), n - on);
    }

    size_t width(size_t i) const { return i ? kIdxRowBytes : kv_stride(layers.front()); }
    uint8_t* data(size_t i) const { return i ? layers[i-1].idx : layers.front().kv; }
    int format(size_t i) const { return i ? 573 : 570 + int(layers.front().fmt); }

    template<class Copy>
    bool save(Image& image, int64_t p, Copy copy) const {
        image.clear();
        image.resize(layers.size()+1);
        for (size_t i=0; i<image.size(); ++i) {
            auto& k = image[i];
            k.format=format(i); k.cells=p; k.page_size=1; k.head_dim=width(i);
            k.k.resize_for_overwrite(p * width(i));
            if (!k.k.visit(0, k.k.size(), [&](auto* out, size_t n, size_t off) {
                return sides(i, off, n, [&](size_t at, const uint8_t* cells, size_t m) {
                    return copy(reinterpret_cast<uint8_t*>(out)+at, cells, m);
                });
            })) return false;
        }
        return true;
    }

    bool compatible(const Image& image, int64_t p) const {
        if (image.size()!=layers.size()+1) return false;
        for (size_t i=0; i<image.size(); ++i) {
            const auto& k = image[i];
            if (k.format!=format(i) || k.cells!=p || k.page_size!=1 || k.head_dim!=int64_t(width(i)) ||
                k.k.size()<p*width(i)) return false;
        }
        return true;
    }

    // Validate the entire image before restoring either card.
    template<class Copy>
    bool restore(const Image& image, int64_t p, Copy copy) const {
        for (size_t i=0; i<image.size(); ++i) {
            if (!image[i].k.visit(0, p * width(i), [&](auto* in, size_t n, size_t off) {
                return sides(i, off, n, [&](size_t at, uint8_t* cells, size_t m) {
                    return copy(cells, reinterpret_cast<const uint8_t*>(in)+at, m);
                });
            })) return false;
        }
        return true;
    }
};
} // namespace granite::models::mistral5
