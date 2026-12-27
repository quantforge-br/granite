// src/models/nemotron_h/model.hpp - Nemotron Cascade 3 on two cards in tensor parallel: each card's share of the weights
// (tools/convert/checkpoint_nemotron_h.py says which rows and columns) and the model that loads them.
#pragma once

#include "granite/core/loader.hpp"
#include "granite/model/adapter.hpp"
#include "granite/models/nemotron_h/kernels.hpp"
#include "models/nemotron_h/pack.hpp"

#include <cuda_runtime.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace granite::models::nemotron_h {

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

/// A block's weights on a card: its norm and what its kind has.
struct BlockWeights {
    Block kind = Block::Mamba;
    int index = 0;                       ///< among the blocks of its kind: its state's or its cache's
    const float* norm = nullptr;
    // Mamba
    const uint8_t *in = nullptr, *out = nullptr;   ///< 11-bit units; an attention's: Q8_0
    SsmWeights ssm;
    // experts
    const float *router = nullptr, *router_bias = nullptr;
    ExpertWeights experts;
};

/// A DFlash 2 drafter (tools/convert/nemotron_h_dflash2.py) on a card: its share of the products, the rest whole.
struct DraftWeights {
    struct Half {                              ///< of a layer: its attention, or its MLP
        const float *norm = nullptr, *base = nullptr;   ///< base: [input, output][kConvTaps][kEmbd]
        const uint8_t *conv = nullptr, *in = nullptr, *out = nullptr;
    };
    struct Layer {
        Half attn, ffn;
        const float* q_norm = nullptr;
    };
    std::vector<Layer> layers;
    const uint8_t *fc = nullptr, *context = nullptr;
    const float *hidden_norm = nullptr, *norm = nullptr, *k_norm = nullptr;
    const uint8_t* selector = nullptr;         ///< the first card alone, with its two tables
    const uint16_t *pred = nullptr, *succ = nullptr;
};
struct DraftGeometry {
    int layers = 0, block = 0, mask = 0, ff = 0;
    bool causal = false;
    float eps = 0.0f;
    double theta = 0.0;
    std::vector<int> targets, windows;         ///< the model's blocks whose residual it reads; a layer's window
};

class NemotronModel final : public model::LoadedModel {
public:
    ~NemotronModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx; }

    /// A card, its share of the weights and the streams that work on it.
    struct Card {
        int id = -1, index = 0;
        cudaStream_t stream = nullptr;
        cudaStream_t link = nullptr;      ///< a prompt's parts on their way to the other card
        cudaEvent_t ready = nullptr;      ///< what the other card or the link waits for
        cudaEvent_t arrived[2] = {};      ///< a wave's part is on the other card
        cudaEvent_t taken[2] = {};        ///< the other card's part of a wave has been read
        std::vector<void*> memory;
        uint64_t weights = 0;             ///< bytes
        const uint16_t* embd = nullptr;
        const float* output_norm = nullptr;
        const uint8_t* head = nullptr;    ///< half of the vocabulary's rows, Q8_0 units
        std::vector<BlockWeights> blocks;
        struct Staged {
            void* from;                   ///< of its own: freed when `to` is made
            uint8_t* to;
            int rows, cols;
        };
        std::vector<Staged> staged;       ///< Mamba's projections as they are in the pack
        void* alloc(size_t bytes);
        template <class T>
        T* take(size_t n) { return static_cast<T*>(alloc(n * sizeof(T))); }
    };
    Card cards[2];
    Geometry geo;
    int64_t ctx = 0;
    bool tp_check = false;
    int spec = 0;                         ///< the rows of a window of drafts
    DraftGeometry draft;                  ///< without layers: no drafter
    DraftWeights drafter[2];
    std::string dump;                     ///< --diag-dump: the directory of the residuals (Session::dump), or empty

private:
    /// Queues tensors of a file for a card; each must have the type and the bytes that are asked for.
    struct Reader;
    void load(const Reader& r);
    void load_drafter(const std::string& path, core::LoadPlan& reads);

    Pack pack_;
    model::ModelDesc desc_;
};

std::unique_ptr<model::ModelSession> make_session(NemotronModel& m);

}  // namespace granite::models::nemotron_h
