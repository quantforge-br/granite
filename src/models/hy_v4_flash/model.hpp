// src/models/hy_v4_flash/model.hpp - Hy4.1-flash on two cards in tensor parallel: each card's share of the weights and the
// model that loads them.
//
// A card has half of every layer's heads, half of the rows of each expert's gate and up projections and of the columns of its down
// projection, and half of the vocabulary, as embeddings and in the head. What makes the latents, chooses experts and positions
// and mixes the streams is small, and both have it whole.
#pragma once

#include "granite/core/loader.hpp"
#include "granite/model/adapter.hpp"
#include "granite/models/hy_v4_flash/kernels.hpp"
#include "models/hy_v4_flash/pack.hpp"
#include "models/hy_v4_flash/vision.hpp"

#include <cuda_runtime.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace granite::models::hy_v4_flash {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

/// A layer's weights on a card.
struct LayerWeights {
    bool window = false;                       ///< a sliding layer; else one that picks its rows
    int heads = 0;                             ///< the card's
    int engram = -1;                           ///< which of the n-gram layers it is
    int cache = 0;                             ///< its place among the layers of its kind
    Mix attn_mix, ffn_mix;
    const float *attn_norm = nullptr, *attn_post_norm = nullptr, *ffn_norm = nullptr, *ffn_post_norm = nullptr;
    LatentWeights latent;
    HeadWeights head;
    IndexWeights index;                        ///< a sparse layer's
    EngramWeights ngrams;                      ///< an n-gram layer's
    DenseWeights dense;                        ///< the first layer's
    ExpertWeights experts;                     ///< every other's
};

class HyModel final : public model::LoadedModel {
public:
    ~HyModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) override { return {}; }
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx; }

    /// A card, its share of the weights and the streams that work on it.
    struct Card {
        int id = -1, index = 0;
        cudaStream_t stream = nullptr;
        cudaStream_t link = nullptr;           ///< a prompt's parts on their way to the other card
        std::vector<void*> memory;
        uint8_t* block = nullptr;              ///< what is left of the allocation that small ones share
        size_t left = 0;
        std::vector<cudaEvent_t> events;
        struct Matrix { Tiles w; int64_t rows, cols; };
        std::vector<Matrix> tiles;             ///< as the pack has them: plan() has them turned around once they are read
        uint64_t weights = 0;                  ///< bytes
        const uint16_t* embd = nullptr;        ///< the embeddings of the card's half of the vocabulary, BF16
        Mix out_mix;
        const float* output_norm = nullptr;
        Tiles output;                          ///< the head's rows of that half
        std::vector<LayerWeights> layers;
        DraftWeights draft;                    ///< with `spec` above 1: the drafter's
        std::vector<DraftLayer> draft_layers;
        void* alloc(size_t bytes);             ///< the small ones share allocations, which the driver rounds up to pages of 2 MiB
        void* whole(size_t bytes);             ///< an allocation of its own
        template <class T>
        T* take(size_t n) { return static_cast<T*>(alloc(n * sizeof(T))); }
        cudaEvent_t event();
    };
    Card cards[kCards];
    Geometry geo;
    EngramHash hash;
    EngramTable table;
    ImageEncoder images;                       ///< --vision
    int32_t image_pad = -1;                    ///< the token that a picture's rows have in the text
    int64_t ctx = 0;
    int spec = 0;                              ///< the most rows of a window of drafts, 0: there is no drafter
    bool basin = false;                         ///< --kv basinkv: sparse cache suffix in mapped host memory
    bool tp_check = false;
    std::string dump;                          ///< --diag-dump: the directory of the streams (Session::dump), or empty

private:
    /// Queues tensors of a file for a card; each must have the type and the bytes that are asked for.
    struct Reader;
    void load(const Reader& r);
    void load_drafter(const Reader& r);
    bool turn_tiles(std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
};

std::unique_ptr<model::ModelSession> make_session(HyModel& m);

}  // namespace granite::models::hy_v4_flash
