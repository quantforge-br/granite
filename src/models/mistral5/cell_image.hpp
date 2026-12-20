#pragma once
#include "granite/core/conversation_cache.hpp"
#include "granite/models/mistral5/kernels.hpp"

namespace granite::models::mistral5 {

// A parked conversation may be cut at any position. Each buffer must have a constant number
// of bytes per position, including the index tables whose unused tails stay on the device.
struct CellImage {
    using Image = std::vector<core::ConversationKv>;
    const std::vector<SdsaCache>& layers;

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
                return copy(out, data(i)+off, n);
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
                return copy(data(i)+off, in, n);
            })) return false;
        }
        return true;
    }
};
} // namespace granite::models::mistral5
