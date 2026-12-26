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
    const uint8_t *in = nullptr, *out = nullptr;   ///< BF16 units; an attention's: Q8_0 units
    SsmWeights ssm;
    // experts
    const float *router = nullptr, *router_bias = nullptr;
    ExpertWeights experts;
};

class NemotronModel final : public model::LoadedModel {
public:
    ~NemotronModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) override { return {}; }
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
        void* alloc(size_t bytes);
        template <class T>
        T* take(size_t n) { return static_cast<T*>(alloc(n * sizeof(T))); }
    };
    Card cards[2];
    Geometry geo;
    int64_t ctx = 0;
    bool tp_check = false;
    std::string dump;                     ///< --diag-dump: the directory of the residuals (Session::dump), or empty

private:
    /// Queues a tensor of the pack for the card; it must have this type and these bytes.
    const void* tensor(Card& c, const std::string& name, int type, uint64_t bytes, core::LoadPlan& reads, int file);
    void load(Card& c, core::LoadPlan& reads, int file);

    Pack pack_;
    model::ModelDesc desc_;
};

std::unique_ptr<model::ModelSession> make_session(NemotronModel& m);

}  // namespace granite::models::nemotron_h
