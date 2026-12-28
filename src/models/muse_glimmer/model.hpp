// src/models/muse_glimmer/model.hpp - the Muse Glimmer model on two cards in tensor parallel: each card holds its share
// of every projection as the pack stores it, and the embedding and the norms whole. A long prompt crosses the layers in
// two stages, a card each, so a card also holds the other card's shares of its stage's layers.
#pragma once

#include "granite/core/loader.hpp"
#include "granite/model/adapter.hpp"
#include "granite/models/muse_glimmer/basinkv.hpp"
#include "granite/models/muse_glimmer/kernels.hpp"
#include "models/muse_glimmer/pack.hpp"
#include "models/muse_glimmer/edit.hpp"
#include "models/muse_glimmer/vision.hpp"

#include <cuda_runtime.h>

#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <utility>

namespace granite::models::muse_glimmer {

/// The positions a window layer's ring holds: a window and a prompt chunk's rows, which are stored before any of them
/// attends.
constexpr int64_t ring_cap(int window) { return window + kChunk; }
constexpr int kPiece = 1024;   ///< the most rows of a long prompt that a card takes through its layers at a time

/// A projection's share on a card: the INT4 release's codes, or up to four of a GGUF's tensors over the same input, their
/// rows one after the other, each of its own type.
struct Weight {
    Fq4 fq4;
    Iq part[4];
    int parts = 0;   ///< 0: fq4
    int64_t rows = 0;
    /// The columns of its input that a prompt's products take apart (kernels.hpp), or null: their map, and until
    /// settle_apart() has filled the map and the parts their numbers as the pack holds them.
    const uint16_t* map = nullptr;
    std::shared_ptr<std::vector<int32_t>> columns;
};
/// A product's input, rounded as its weights read it.
struct Input {
    Act act;
    IqAct iq;
    bool gguf = false;
    /// The bytes of T rows of K values, whole in one piece of memory, and that piece laid out.
    static size_t bytes(bool gguf, int64_t T, int64_t K);
    static Input at(bool gguf, void* p, int64_t T, int64_t K);
    void* data() const { return gguf ? static_cast<void*>(iq.frag) : static_cast<void*>(act.frag); }
};
/// `peer`: fq4_rows'.
void product(const Weight& w, const Input& a, int64_t T, float* y, int64_t ld, void* stream, float mult = 1.0f, float cap = 0.0f,
             void* peer = nullptr);
/// `map`: that of the weights which read the input. `other`: the update's other part, where one card holds both; `link`: the same
/// from the other card, of a window over the release's weights.
void residual_input(float* h, const float* upd, const float* post_gain, float post_eps, const float* gain, float eps, int64_t T,
                    int64_t E, const Input& a, void* stream, const uint16_t* map, const float* edit = nullptr, float edit_s = 0,
                    const float* other = nullptr, const PeerPart& link = {}, void* meet = nullptr);

/// The embedding: the release's 4-bit rows, or BF16 ones.
struct Embedding {
    const uint8_t* codes = nullptr;
    const uint16_t *scale = nullptr, *offset = nullptr, *bf16 = nullptr;
    void rows(const int32_t* tokens, int64_t T, int64_t E, float eps, float* h, void* stream, bool norm = true) const {
        if (bf16) embed_bf16(bf16, tokens, T, E, eps, h, stream, norm);
        else embed_rows(codes, scale, offset, tokens, T, E, eps, h, stream, norm);
    }
};

/// A layer on a card. The input projection's rows are the card's query heads, their gates, its key head and its value
/// head; the output projection's columns the same heads. The MLP's first projection is the card's gate rows then its up
/// rows; its second the columns of the same hidden rows. The norms are the gains the model applies.
struct LayerWeights {
    Weight attn_in, attn_out, ffn_in, ffn_out;
    Weight attn_kv;   ///< attn_in's key and value rows alone (MuseModel::keys_only)
    const float *attn_norm = nullptr, *attn_post_norm = nullptr, *ffn_norm = nullptr, *ffn_post_norm = nullptr;
    const float *edit_attn = nullptr, *edit_mlp = nullptr;
    float edit_attn_s = 0, edit_mlp_s = 0;
    bool sliding = false;
    int state = 0;   ///< the layer's index among the window layers, or among the global ones
};

/// The hidden rows of the drafter's MLP the second card runs, whole groups of them, the first card the rest: fewer than
/// half, since the second starts once the MLP's input has crossed, so that both parts end together.
inline int draft_peer_ff(const DraftGeometry& d) { return std::max(d.n_ff / kWGroup / 2 - 3, 1) * kWGroup; }

/// A layer of the pack's drafter: its projections whole (the queries', keys' and values' as one, qkv: q's rows, then k's,
/// then v's; kv is its keys' and values' rows) but the MLP's, which are two parts of its hidden rows, the first card's
/// and the second's (ffn_in[i]: the part's gate rows, then its up rows; ffn_out[i]: its columns), each convolution's
/// kernel projection (BF16 [4 groups][n_embd],
/// in bf16_rows' order once the model is attached) and base kernels ([2][2][n_embd]: the half before the products and
/// the half after, two taps each), its norms.
struct DraftLayer {
    Fq4 qkv, kv, o, ffn_in[2], ffn_out[2];
    const uint32_t *attn_conv = nullptr, *ffn_conv = nullptr;
    const float *attn_base = nullptr, *ffn_base = nullptr;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

/// The drafter on the first card, but the second part of each MLP. Its head is the model's, each card's half where the
/// model holds it.
struct DraftWeights {
    int ff[2] = {};        ///< the MLP's hidden rows of each part
    std::vector<Fq4> fc;   ///< the feature projection's columns, a share per target layer
    std::vector<Fq4> early;   ///< on the second card, the first of them again: of the layers it runs whole
    std::vector<DraftLayer> layers;
    Fq4 kv;                ///< the layers' key and value rows again, a layer after the other: a window's context is one product
    const float *hidden_norm = nullptr, *output_norm = nullptr;
    const uint32_t* selector = nullptr;                 ///< BF16 [rank][n_embd], in bf16_rows' order once attached
    const uint16_t *pred = nullptr, *succ = nullptr;    ///< BF16 [n_vocab][rank] each
    bool packed = false;                                ///< the BF16 projections are in bf16_rows' order
};

class MuseModel final : public model::LoadedModel {
public:
    explicit MuseModel(EditOptions edit) : edit_options_(std::move(edit)) {}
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
        float* edit = nullptr;   // layer by layer, the attention's vector and the MLP's: their scales stay on the host
        uint64_t bytes = 0;
        Embedding embd;
        std::vector<LayerWeights> layers;
        /// The layers [first, last) the card runs whole in a long prompt, all of them (MuseModel::turns_) or its stage's,
        /// with the other card's shares of their projections (`whole`, by layer - first). Of those layers, the window
        /// layers' first state and their count, and the global layers' the same.
        int first = 0, last = 0;
        std::vector<LayerWeights> whole;
        /// The first card's: the other card's share of the MLP the stages divide, the second card's last layer's.
        LayerWeights seam;
        int window_first = 0, windows = 0, global_first = 0, globals = 0;
        Weight head;                             ///< the card's half of the vocabulary's rows
        const float* output_norm = nullptr;
        void* alloc(size_t n);
        ~Card();
    };
    Card cards[2];
    Pack pack_;
    EditOptions edit_options_;
    Edit edit_;
    model::ModelDesc desc_;
    bool tp_check_ = false;
    bool far_copy_ = false;                 ///< --kv basinkv: a stage's cells of the other card's head in pinned RAM
    /// Every layer is whole on both cards, which then take the pieces of a long prompt in turn: the release's weights alone,
    /// where the memory is there. Otherwise each card has a stage of the layers, half of them, and a piece goes through one
    /// and then the other.
    bool turns_ = false;
    int64_t ctx_ = 0;
    std::unique_ptr<DraftWeights> draft_;   ///< a start that drafts
    /// The drafter's ffn_out of each layer as the pack holds it, codes and words, until settle_drafter() splits its
    /// columns between the cards: a tile of rows holds every column, so a part is not a range of the file.
    std::vector<std::vector<uint8_t>> draft_host_;
    int spec_ = 0;                          ///< the rows a window of its drafts may hold
    ImageEncoder encoder;                   ///< --vision: on the first card, a picture's region kept free for it

    /// Whether rows read with no logits stop at layer l's keys and values: the last layer's, whose residual nothing reads
    /// then, the drafter included.
    bool keys_only(int l) const {
        const Geometry& g = pack_.geo;
        return l + 1 == g.n_layers && (!spec_ || g.draft.targets.back() < l);
    }
    /// What a session allocates on card `c`.
    uint64_t session_bytes(const Card& c) const;
    /// How many of the layers the drafter reads the second card runs whole, its stage's last layer aside: their rows of a
    /// prompt's piece cross to the first card as one sum.
    int early_taps() const;

private:
    void range(const Card& c, const std::string& name, int type, uint64_t whole, std::vector<uint64_t> shape, uint64_t off,
               uint64_t bytes, void* dev, uint8_t* host, core::LoadPlan& reads, int file);
    void* read(Card& c, const std::string& name, int type, uint64_t bytes, std::vector<uint64_t> shape, core::LoadPlan& reads,
               int file, void* into = nullptr);
    Fq4 share(Card& c, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file);
    Fq4 joined(Card& c, const std::string& prefix, std::initializer_list<std::pair<const char*, int64_t>> parts, int64_t K,
               core::LoadPlan& reads, int file);
    Weight weight(Card& c, const std::string& prefix, const char* whole, std::initializer_list<std::pair<const char*, int64_t>> parts,
                  int64_t K, core::LoadPlan& reads, int file, const std::string& columns = {});
    void trunk(Card& c, core::LoadPlan& reads, int file);
    void split(bool turns);
    uint64_t stage_bytes(const Card& c, const Card& other) const;
    void stage(Card& c, const Card& other, core::LoadPlan& reads);
    void drafter(core::LoadPlan& reads, int file);
    void settle_drafter();
    void settle_apart();
};

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

std::unique_ptr<model::ModelSession> make_session(MuseModel& m);

}  // namespace granite::models::muse_glimmer
