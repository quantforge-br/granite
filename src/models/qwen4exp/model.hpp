// src/models/qwen4exp/model.hpp - a loaded Qwen4-35B-A3B pack: every weight on the card in the form the pack ships it
// (the dense pool's norms, gates and small BF16 matrices; the int8-row projections; the int8 or int4 head; the E4M3
// hyper-connection matrices; the routed experts, each layer's 256 blobs in one run), the Q8_0 token embedding on
// the card, and the IQ4_NL or Q8_0 n-gram table shared across cards and page-locked host memory.
//
// Tensor parallelism on two cards (cards()): each card holds its share (card_geo()): half the GDN key heads and the value
// heads that read them, one sparse-attention key/value head and the query heads that read it, half the rows of every
// expert's and the shared expert's FFN, half the head's vocabulary; the indexer, the hyper-connections, the router, the
// n-gram embedding and the token embedding whole.
#pragma once

#include "granite/core/card_pair.hpp"
#include "granite/core/weights.hpp"
#include "granite/kernels/expert_halves.hpp"
#include "granite/model/adapter.hpp"
#include "granite/models/qwen4exp/kernels/expert_blob.hpp"
#include "granite/models/qwen4exp/kernels/ple_dev.hpp"
#include "models/qwen4exp/dflash2.hpp"
#include "models/qwen4exp/edit.hpp"
#include "models/qwen4exp/ngram.hpp"
#include "models/qwen4exp/pack.hpp"
#include "models/qwen4exp/vision_encoder.hpp"

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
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

/// A card's rows of the output head: a w8a8 plane (bits 8: int8 rows, FP32 row scales) or a w4a8 plane (bits 4: int4
/// groups of 32 with FP16 scales, the rows in blocks of 32), `out` rows of `in`.
struct HeadDev {
    const void* plane = nullptr;
    int in = 0, out = 0, bits = 8;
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
    const uint8_t* experts = nullptr;   ///< n_expert blobs of layout.bytes, the card's rows of each
    kernels::ExpertBlob layout{};
    // the residual edit of the layer's block outputs (pack.hpp ResidualEdit), or null
    const float* edit = nullptr;        ///< F32 [n_embd][kEditRank]
    float edit_scale = 0.f;
};

class PromptPath;

class QwenModel final : public model::LoadedModel {
public:
    explicit QwenModel(EditOptions edit = {});
    ~QwenModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    /// What one card holds: the GDN heads, the attention heads and the FFN rows of its share (the whole geometry on one
    /// card).
    const Geometry& card_geo() const { return card_geo_; }
    int cards() const { return cards_; }
    int card_device(int card) const { return card_dev_[card]; }
    /// On two cards: the link between them as copies measured it at the start.
    const core::PairLink& link() const { return link_; }
    const LayerWeights& layer(int l, int card = 0) const { return layers_[card][(size_t) l]; }
    const HcWeights& head_hc(int card = 0) const { return head_hc_[card]; }
    /// A card's rows of the head, vocabulary rows [head_first(card), head_first(card) + out).
    const HeadDev& head(int card = 0) const { return head_[card]; }
    int head_first(int card) const { return card == 0 ? 0 : head_[0].out; }
    const uint8_t* embedding(int card = 0) const { return embd_[card]; }   ///< Q8_0 [n_vocab] rows of n_embd
    const PleWeights& ple(int card = 0) const { return ple_[card]; }
    /// The n-gram table as both cards read it, set once all ranges are placed.
    const PleDev& ple_dev() const { return ple_dev_; }
    int device() const { return device_; }
    /// The DFlash 2 drafter on the first card (a start with --spec 2 or more), or null.
    const Dflash2Weights* drafter() const { return drafter_.get(); }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    /// The prompt path the sessions share (prompt.hpp), or null when the pack's layers have none.
    PromptPath* prompt() const { return prompt_.get(); }
    /// The image encoder on the first card: staged with --vision, else it refuses pictures. One per model; ENC runs
    /// between requests.
    ImageEncoder& encoder() { return vis_; }
    /// The runtime edit's bases (empty for the pack's own section, which the pack's bytes tell apart).
    const std::vector<uint8_t>& edit_bytes() const { return edit_.bytes; }
    /// The active residual edits: the runtime file's, else the pack's section, each by layer ascending.
    const std::vector<ResidualEdit>& edits() const { return edit_.layers.empty() ? pack_.edits : edit_.layers; }

private:
    /// A copy the load leaves for after its reads: a card's rows of a matrix that the file holds side by side.
    struct Gather {
        int device = 0;
        void* dst = nullptr;
        const void* src = nullptr;
        uint64_t dpitch = 0, spitch = 0, width = 0, height = 0;
    };

    uint8_t* device_buf(uint64_t bytes);
    model::Result place_table(int file, core::LoadPlan& reads);
    // the cards the request names; why two named cards cannot run the model together, empty when they can (or one is named)
    std::string plan_cards(const model::LoadRequest& req);
    /// The vocabulary row the second card's half of the head starts at (the vocabulary on one card).
    int head_split() const;
    model::Result place_head(int dev, int file, core::LoadPlan& reads, int first, int rows, HeadDev& out, uint64_t& on_card);
    model::Result place_card(int card, int file, core::LoadPlan& reads, const std::set<std::string>& skip, uint64_t& on_card);
    model::Result place_i8(int file, core::LoadPlan& reads, uint64_t (&on_card)[2]);
    /// Layer `e`'s blobs for a card that holds n_ff rows of them, as the kernels of the pack's format lay them out.
    kernels::ExpertBlob blob_of(const ExpertLayer& e, int64_t n_ff) const;
    /// Int4 experts take the order their kernels read, on every card, once they have landed.
    bool tile_experts(std::string& err);
    model::Result place_experts(int file, core::LoadPlan& reads, uint64_t (&on_card)[2]);
    /// Resolves card `card`'s pointers into the pool and the E4M3 section once they are allocated (their bytes land with
    /// the plan), and lays out its copies of the GDN rows the pool holds whole.
    bool resolve(int card, std::string& err);
    bool run_gathers(std::string& err);

    Pack pack_;
    EditOptions edit_options_;
    Edit edit_;                         ///< the runtime residual edit (--edit), placed on each card like a section
    Geometry card_geo_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    int device_ = 0, fd_ = -1;
    int cards_ = 1;
    int card_dev_[2] = {};
    core::PairLink link_;
    int64_t ctx_ = kDefaultContext;
    std::vector<void*> dev_;
    core::WeightTable pool_[2];         ///< the dense pool's rows, on each card
    uint8_t* fp8_base_[2] = {};         ///< the hc_fp8 section, on each card
    uint8_t* edit_base_[2] = {};        ///< the residual_edit section (when the pack has one), on each card
    uint8_t* embd_[2] = {};
    std::vector<std::unique_ptr<uint8_t[]>> stage_;   ///< matrices whose card rows are cut from RAM (gathers_)
    std::vector<Gather> gathers_;
    granite::kernels::DownHalves down_halves_;
    PleTable ple_table_;               ///< the suffix that occupies page-locked RAM
    uint8_t* ple_cards_[2] = {};
    uint64_t ple_rows_per_card_ = 0;
    PleConsts ple_consts_{};
    PleDev ple_dev_;
    std::vector<LayerWeights> layers_[2];
    HcWeights head_hc_[2];
    HeadDev head_[2];
    HeadDev draft_head_;                ///< with a drafter on two cards: the head's first kDraftLowRows rows, on the second
    std::unique_ptr<Dflash2Weights> drafter_;
    PleWeights ple_[2];
    std::unique_ptr<PromptPath> prompt_;
    ImageEncoder vis_;
};

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(QwenModel& model, std::string& err);
/// The sampler's long lists of a session that make_session gave: once the n-gram table has its share of the cards, from the
/// room that it leaves there. False with `err` set.
bool reserve_long_lists(model::ModelSession& session, std::string& err);

/// The device bytes a session takes on a card that holds `g` (card_geo()) for `context` positions.
uint64_t session_bytes(const Geometry& g, int64_t context, bool basin);

}  // namespace granite::models::qwen4exp
