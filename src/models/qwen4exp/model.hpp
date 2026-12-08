// src/models/qwen4exp/model.hpp - a loaded Qwen4-35B-A3B pack: every weight on the card in the form the pack ships it
// (the dense pool's norms, gates and small BF16 matrices; the int8-row projections and head; the E4M3 hyper-connection
// matrices; the NVFP4 experts, each layer's 256 blobs in one run), the Q8_0 token embedding on the card, and the
// IQ4_NL n-gram table of the per-layer embeddings in page-locked host memory, which the card reads through its mapping.
#pragma once

#include "granite/core/weights.hpp"
#include "granite/model/adapter.hpp"
#include "granite/models/qwen4exp/kernels/ple_dev.hpp"
#include "models/qwen4exp/ngram.hpp"
#include "models/qwen4exp/pack.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace granite::models::qwen4exp {

constexpr int64_t kDefaultContext = 8192;

/// An int8-row matrix on the card: codes [out][in] then FP32 scales [out].
struct I8Dev {
    const int8_t* codes = nullptr;
    const float* scales = nullptr;
    int in = 0, out = 0;
    explicit operator bool() const { return codes != nullptr; }
};

/// An E4M3 matrix on the card: codes [rows][cols], one BF16 scale per row.
struct Fp8Dev {
    const uint8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
    int rows = 0, cols = 0;
    explicit operator bool() const { return codes != nullptr; }
};

/// One hyper-connection site (before the mixer, before the FFN, before the head).
struct HcWeights {
    const float* norm = nullptr;        ///< F32 [hc * n_embd]
    const uint16_t* inject = nullptr;   ///< BF16 [hc][hc * n_embd]; null for the head's
    Fp8Dev down;                        ///< [lr][hc * n_embd]
    Fp8Dev up;                          ///< [hc * n_embd][lr]
};

struct LayerWeights {
    HcWeights hc[2];                    ///< [0] before the mixer, [1] before the FFN
    // Gated DeltaNet
    I8Dev qkv, z, ssm_out;
    const uint16_t* alpha = nullptr;    ///< BF16 [v_heads][n_embd]
    const uint16_t* beta = nullptr;     ///< BF16 [v_heads][n_embd]
    const float* conv1d = nullptr;      ///< F32 [channels][4]
    const float* dt_bias = nullptr;     ///< F32 [v_heads]
    const float* ssm_a = nullptr;       ///< F32 [v_heads]
    const float* ssm_norm = nullptr;    ///< F32 [128]
    // sparse attention
    I8Dev q, k, v, o, idx_q_i8, idx_k_i8;
    const uint16_t* idx_q = nullptr;    ///< BF16 [idx_heads * idx_dim][n_embd]
    const uint16_t* idx_k = nullptr;    ///< BF16 [idx_dim][n_embd]
    const float *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    // feed-forward
    const uint16_t* router = nullptr;   ///< BF16 [n_expert][n_embd]
    const uint16_t* sh_gate_inp = nullptr;   ///< BF16 [n_embd]: the shared expert's sigmoid gate
    I8Dev sh_gate, sh_up, sh_down;
    const uint8_t* experts = nullptr;   ///< n_expert blobs of blob_bytes (NVFP4 or Q4_0)
    uint64_t blob_bytes = 0;
};

class QwenModel final : public model::LoadedModel {
public:
    QwenModel();
    ~QwenModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const HcWeights& head_hc() const { return head_hc_; }
    const I8Dev& head() const { return head_; }
    const uint8_t* embedding() const { return embd_; }   ///< Q8_0 [n_vocab] rows of n_embd
    const PleWeights& ple() const { return ple_; }
    /// The n-gram table as a card reads it (set once the load has pinned it).
    const PleDev& ple_dev() const { return ple_dev_; }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }

private:
    uint8_t* device_buf(uint64_t bytes);
    /// Resolves every layer's pointers once the regions are allocated (their bytes land with the plan).
    bool resolve(std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::vector<void*> dev_;
    core::WeightTable pool_;            ///< the dense pool's rows
    uint8_t* pool_base_ = nullptr;
    uint8_t* i8_base_ = nullptr;        ///< the dense_i8 section, as the file lays it out
    uint8_t* fp8_base_ = nullptr;       ///< the hc_fp8 section
    uint8_t* head_base_ = nullptr;      ///< the head_i8 section
    uint8_t* experts_base_ = nullptr;   ///< the experts section
    uint8_t* embd_ = nullptr;
    PleTable ple_table_;
    PleConsts ple_consts_{};
    PleDev ple_dev_;
    std::vector<LayerWeights> layers_;
    HcWeights head_hc_;
    I8Dev head_;
    PleWeights ple_;
};

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(QwenModel& model, std::string& err);

/// The device bytes a session takes for `context` positions.
uint64_t session_bytes(const Geometry& g, int64_t context);

}  // namespace granite::models::qwen4exp
