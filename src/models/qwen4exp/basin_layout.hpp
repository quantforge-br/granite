#pragma once

#include "granite/models/qwen4exp/kernels/basinkv.hpp"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"
#include "granite/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "models/qwen4exp/carve.hpp"

#include <algorithm>

namespace granite::models::qwen4exp {

// The arena starts zeroed. basin_init maps each layer's resident prefix
// after the shared CLOCK banks and marks the rest absent.
inline kernels::BasinKV basin_layout(Carve& c, int layers, int pages, int heads) {
    constexpr int slots = kernels::kBasinSlots;
    const int hot = std::min(16384, pages / 2);
    const uint64_t elements = (uint64_t) (slots + hot * layers) * 4 * heads * kHeadDim;
    kernels::BasinKV b;
    b.layers = layers;
    b.pages = pages;
    b.hot = hot;
    b.heads = heads;
    b.map = c.take<int32_t>((uint64_t) layers * pages);
    b.owner = c.take<int32_t>(slots);
    b.queue = c.take<int32_t>(slots);
    b.used = c.take<uint32_t>(slots / 32);
    b.protect = c.take<uint32_t>(slots / 32);
    b.state = c.take<int32_t>(3 * kernels::kBasinBanks);
    b.k = c.take<int8_t>(elements);
    b.v = c.take<int8_t>(elements);
    b.ks = c.take<uint16_t>(elements / kernels::KV_Q8_GROUP);
    b.vs = c.take<uint16_t>(elements / kernels::KV_Q8_GROUP);
    return b;
}

// Ordinary pools cover a whole layer on device or just its suffix on host.
// A window entirely in the resident prefix uses a direct view and identity
// page table. A crossing window routes each append by position.
struct KvHistory {
    kernels::BasinKV basin;
    int32_t* pages = nullptr;   // identity
    int8_t *k = nullptr, *v = nullptr;
    uint16_t *ks = nullptr, *vs = nullptr;
    uint64_t stride = 0;

    void lay(Carve& c, int layers, uint64_t layer_elements) {
        stride = layer_elements;
        const uint64_t n = layers * stride;
        k = c.take<int8_t>(n);
        v = c.take<int8_t>(n);
        ks = c.take<uint16_t>(n / kernels::KV_Q8_GROUP);
        vs = c.take<uint16_t>(n / kernels::KV_Q8_GROUP);
    }

    kernels::QsaAttnPools bind(kernels::QsaDecKvPost& post, int layer, bool paged) const {
        constexpr int group = kernels::KV_Q8_GROUP;
        const uint64_t off = stride * layer;
        post.page_table = pages;
        post.k_q = k + off;
        post.v_q = v + off;
        post.k_scale = ks + off / group;
        post.v_scale = vs + off / group;
        if (basin.hot) {
            const uint64_t start = (uint64_t) (kernels::kBasinSlots + layer * basin.hot) * 4 * basin.heads * kHeadDim;
            if (paged) {
                post.hot_cells = basin.hot_cells();
                post.k_hot = basin.k + start;
                post.v_hot = basin.v + start;
                post.ks_hot = basin.ks + start / group;
                post.vs_hot = basin.vs + start / group;
            } else {
                post.k_q = basin.k + start;
                post.v_q = basin.v + start;
                post.k_scale = basin.ks + start / group;
                post.v_scale = basin.vs + start / group;
            }
        }
        return {post.k_q, post.v_q, post.k_scale, post.v_scale, pages};
    }
};

}  // namespace granite::models::qwen4exp
