// src/models/muse_glimmer/model.hpp - the Muse Glimmer model on two cards in tensor parallel: each card holds its share
// of every projection as the pack stores it, and the embedding and the norms whole.
#pragma once

#include "granite/core/loader.hpp"
#include "granite/model/adapter.hpp"
#include "granite/models/muse_glimmer/kernels.hpp"
#include "models/muse_glimmer/pack.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace granite::models::muse_glimmer {

/// The positions a window layer's ring holds: a window and a prompt chunk's rows, which are stored before any of them
/// attends.
constexpr int64_t ring_cap(int window) { return window + kChunk; }

/// A layer on a card. The input projection's rows are the card's query heads, their gates, its key head and its value
/// head; the output projection's columns the same heads. The MLP's first projection is the card's gate rows then its up
/// rows; its second the columns of the same hidden rows. The norms are the gains the model applies.
struct LayerWeights {
    Fq4 attn_in, attn_out, ffn_in, ffn_out;
    const float *attn_norm = nullptr, *attn_post_norm = nullptr, *ffn_norm = nullptr, *ffn_post_norm = nullptr;
    bool sliding = false;
    int state = 0;   ///< the layer's index among the window layers, or among the global ones
};

class MuseModel final : public model::LoadedModel {
public:
    ~MuseModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    struct Card {
        int id = -1, index = 0;
        cudaStream_t stream = nullptr;
        cudaEvent_t ready = nullptr;
        std::vector<void*> allocations;
        uint64_t bytes = 0;
        const uint8_t* embd = nullptr;          ///< the embedding's codes [n_vocab][n_embd / 2]
        const uint16_t *embd_scale = nullptr, *embd_offset = nullptr;
        std::vector<LayerWeights> layers;
        Fq4 head;                               ///< the card's half of the vocabulary's rows
        const float* output_norm = nullptr;
        void* alloc(size_t n);
        ~Card();
    };
    Card cards[2];
    Pack pack_;
    model::ModelDesc desc_;
    bool tp_check_ = false;
    int64_t ctx_ = 0;

    /// What a session allocates on a card for `ctx` positions.
    static uint64_t session_bytes(const Geometry& g, int64_t ctx);

private:
    void* read(Card& c, const std::string& name, int type, uint64_t bytes, std::vector<uint64_t> shape, core::LoadPlan& reads,
               int file);
    Fq4 share(Card& c, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file);
    void trunk(Card& c, core::LoadPlan& reads, int file);
};

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

std::unique_ptr<model::ModelSession> make_session(MuseModel& m);

}  // namespace granite::models::muse_glimmer
