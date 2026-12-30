#pragma once
#include "models/mistral5/vision.hpp"
#include "granite/model/adapter.hpp"
#include "granite/core/loader.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/edit.hpp"
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>
#include <vector>

namespace granite::models::mistral5 {
constexpr int kChunk = 2048;   ///< rows of a prompt chunk: its experts' weights are decoded once for all of them
/// The keys a chunk's rows are scored over at once. With more keys before them the indexer takes the rows in slices, so
/// its scores take the same room at any context.
constexpr int64_t kScoreKeys = 65536;
/// An MXFP8 (type 46) or MXFP6 (kMxfp6Type) matrix [rows][K] on a card: the card's rows of a matrix split by rows,
/// its columns of one split by columns. An array of two holds a matrix's halves for the cards, both on each card: a window's
/// rows run the card's own, a prompt's all on the card that has the rows.
struct Mx {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
    bool six = false;
};
/// A BF16 matrix [rows][K] of the pack, or several one below another, as int8 on the card (w8_order).
struct Int8 {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A BF16 matrix [rows][K] on the card.
struct Bf16 {
    const uint16_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A block's port on the residual streams: its read logits, its write logits and its retention logits (kStreams each).
struct Ports {
    const float *read = nullptr, *write = nullptr, *retain = nullptr;
};

struct SdsaWeights {
    Mx qkv, out, idx_q;
    Bf16 idx_kw;   ///< the indexer's key projection (kIdxDim rows), its head weights, zero rows to a multiple of 16
    const float *q_norm = nullptr, *q_norm_b = nullptr, *k_norm = nullptr, *k_norm_b = nullptr;
};
struct GdpWeights {
    Mx in, out;
    Bf16 ab[2];    ///< by card: its heads' decay inputs, then their steps' betas (heads x n)
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};
struct MoeWeights {
    int layer = -1;   ///< the experts' layer (the tier's index)
    const float *read = nullptr, *norm = nullptr, *bias = nullptr, *lat_norm = nullptr;
    Int8 route, lat_up;   ///< route: the router's rows, then those of the projection into the latent
    Mx sh_up[2], sh_down[2];
};
struct BlockWeights {
    Block b;
    int state = -1;   ///< the DeltaProduct's state index, or the sparse attention's cache index
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    Ports attn, ffn;
    GdpWeights gdp;
    SdsaWeights sdsa;
    Mx up[2], down[2];   ///< a dense MLP block's
    MoeWeights moe;   ///< layer -1: none
};
/// Rows of activations for the products of a matrix: int8 for MXFP6, else BF16. Both halves may be the same memory.
struct Act {
    uint16_t* b = nullptr;
    I8Rows i;
    Act() = default;
    /// Rows of `width` values in the memory of as many BF16 values.
    Act(uint16_t* p, int64_t rows, int width) : b(p), i{(uint32_t*) p, (float*) ((uint8_t*) p + rows * width)} {}
    /// The half that w's products read.
    Act of(const Mx& w) const {
        Act a = *this;
        if (w.six) a.b = nullptr;
        else a.i = {};
        return a;
    }
};
inline void round_rows(const Mx& w, const float* x, const Act& a, int rows, cudaStream_t s) {
    if (w.six) i8_rows(x, a.i, rows, (int) w.K, s);
    else bf16_rows(x, a.b, (int64_t) rows * w.K, s);
}
inline void product(const Mx& w, const Act& a, int rows, RowsOut y, cudaStream_t s, int64_t ld = 0) {
    if (w.six) mx6_mmvq(w.w, a.i, y, (int) w.K, (int) w.rows, rows, s, ld);
    else mxfp8_mmvq(w.w, a.b, y, (int) w.K, (int) w.rows, rows, s, ld);
}
/// The DFlash 2 drafter's shape (the drafter file's meta, dflash2.hpp).
struct DraftGeometry {
    int layers = 0, block = 0, mask_id = 0;
    int n_head = 0, n_kv = 0, n_ff = 0;
    bool causal = false;            ///< a block's row reads no row after it
    int conv_group = 0;             ///< channels that share a dynamic kernel
    int rank = 0, top_k = 0;        ///< the selector's width, the candidates it walks a row
    float eps = 0, theta = 0;
    std::vector<int> targets;       ///< a slot's mixer: the slot reads the residual after that mixer's block
    std::vector<int> windows;       ///< a layer's positions back from a row
    std::vector<int> rope;          ///< whether a layer rotates its heads
};
/// A card's half of a drafter layer: half the heads, half the MLP's hidden values, and half the values of a row that the
/// projections back and the kernel projections make.
struct DraftLayer {
    Mx qkv, kv, out;                ///< kv: qkv's key and value rows, what the context runs
    Mx gate_up, down;               ///< gate_up: the gate rows, then the up rows
    Bf16 attn_conv, ffn_conv;       ///< the kernels of the attention's convolutions, of the MLP's: [2 sides][taps][groups] a row
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *attn_base = nullptr, *ffn_base = nullptr;   ///< [2 sides][taps][n_embd]
};
struct DraftWeights {
    struct Side {
        Mx fc;                      ///< whole, [n_embd][slots * n_embd]
        const float *hidden_norm = nullptr, *norm = nullptr;
        std::vector<DraftLayer> layers;
        void* signs = nullptr;      ///< draft_signs of the card's half of the head; null for one that draft_screen does not take
    };
    DraftGeometry geo;
    Side sides[2];                  ///< by card
    Bf16 selector;                  ///< the second card's, like its tables
    const uint16_t *pred = nullptr, *succ = nullptr;   ///< the selector's tables, BF16 [n_vocab][rank]
};
class Mistral5Model final : public model::LoadedModel {
public:
    explicit Mistral5Model(bool tp, EditOptions edit) : tp_(tp), edit_options_(std::move(edit)) {}
    ~Mistral5Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    /// `n` experts of a layer (a card's parts of them under TP), one after another.
    struct ExpertRange {
        int layer, n;
        uint8_t* first;
    };
    /// Half `of` of the columns of an MXFP tensor, which place_split() puts at `to`.
    struct Columns {
        const core::PackTensor* from;
        uint8_t* to;
        int of;
        int64_t rows;
    };
    /// BF16 rows of the pack that attach() rounds to int8 at `w`.
    struct Rounded {
        const core::PackTensor* from;
        uint8_t* w;
        int64_t rows, K;
    };
    /// A card of the pair and its share of the model. Both hold what reads the residual streams, routes, indexes and the
    /// MLPs whole; each has half the DeltaProduct heads, half the attention's query heads (with the one key and value head),
    /// half the rows of the head and of every expert's up projection, and half the columns of the mixers' and the experts'
    /// projections back.
    struct Card {
        int id = -1, index = 0;
        cudaStream_t stream = nullptr;
        cudaEvent_t ready = nullptr;
        cudaStream_t routed = nullptr;      ///< the routed experts, beside `stream`
        cudaStream_t link = nullptr;        ///< a prompt's rows on their way to the other card
        cudaEvent_t ahead = nullptr;        ///< what another of its streams starts from is there
        cudaEvent_t routed_sums = nullptr;  ///< the routed experts' sums are there, a prompt's also on the other card
        // a prompt's rows from this card, on the other one
        cudaEvent_t inputs = nullptr;       ///< the mixer's input of its wave
        cudaEvent_t sides = nullptr;        ///< what else the mixer takes of its wave
        cudaEvent_t routes = nullptr;       ///< its wave's experts and latents
        cudaEvent_t part = nullptr;         ///< its part of the mixer's update of the other card's wave
        std::vector<void*> allocations;
        std::vector<Mx> six;     ///< its MXFP6 matrices, which attach() puts in the kernels' order
        std::vector<Rounded> rounded;
        std::vector<Columns> columns;
        float* edit = nullptr;
        unsigned long long* table = nullptr;
        uint64_t bytes = 0;
        std::vector<ExpertRange> experts;
        std::vector<BlockWeights> blocks;
        Mx head;                 ///< the card's half of the vocabulary's rows
        float *readout = nullptr, *output_norm = nullptr;
        void* alloc(size_t n);
        ~Card();
    };
    /// Parts of a tensor's leading dimension (first, count), in order.
    using Parts = std::vector<std::pair<int64_t, int64_t>>;
    Card cards[2];
    TokenTable embd;          ///< half the vocabulary's rows on each card, or whole in host memory
    bool tp_;
    EditOptions edit_options_;
    Edit edit_;
    bool tp_check_ = false;
    std::vector<void*> pinned;
    void* pin(size_t bytes);
    void place(core::LoadPlan& reads, int file, int reserve);
    /// A step of the plan: the matrices split by columns, then under TP each card's part of every expert.
    bool place_split(std::string& err);
    void* part(Card& c, const core::PackTensor& t, uint64_t unit, const Parts& parts, core::LoadPlan& reads, int file);
    /// A tensor of the pack by name, or `t` of the plan's file `file` (null: missing) with `name` for the error.
    float* small(Card& c, const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err,
                 uint64_t unit = 1, const Parts& parts = {});
    float* small(Card& c, const core::PackTensor* t, const std::string& name, uint64_t floats, core::LoadPlan& reads, int file,
                 std::string& err, uint64_t unit = 1, const Parts& parts = {});
    bool mx(Card& c, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx& m,
             std::string& err, const Parts& parts = {});
    bool mx(Card& c, const core::PackTensor* t, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
             Mx& m, std::string& err, const Parts& parts = {});
    /// Card `of`'s half of the columns, on card c.
    bool mx_cols(Card& c, int of, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, Mx& m, std::string& err);
    bool bf16(Card& c, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
              std::string& err, const Parts& parts = {});
    bool bf16(Card& c, const core::PackTensor* t, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
              Bf16& m, std::string& err, const Parts& parts = {});
    bool ports(Card& c, const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err);
    bool sdsa(Card& c, const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err);
    bool mlp(Card& c, const std::string& up, const std::string& down, int64_t n_ff, core::LoadPlan& reads, int file, Mx (&ups)[2],
             Mx (&downs)[2], std::string& err);
    bool moe(Card& c, const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err);
    bool trunk(Card& c, core::LoadPlan& reads, int file, std::string& err);

    Pack pack_;
    std::unique_ptr<DraftWeights> draft_;   ///< a start with --drafter: the DFlash 2 drafter's weights (dflash2.hpp)
    int spec_ = 0;                          ///< the rows a window of drafts may hold
    ImageEncoder encoder;
    size_t image_lend_ = 0;   ///< the first card's forward buffers a session lends an image encode, in bytes
    bool images_ = false;   ///< --vision or --vision-external: prompts may carry image rows
    model::ModelDesc desc_;
    std::string path_;
    std::vector<uint8_t> staged_;   ///< BF16 rows on their way to a card, in attach()
    KvFmt kv_ = KvFmt::Fp8;
    bool basin_ = false;      ///< --kv basinkv: the FP8 rows past the resident positions in pinned RAM (basinkv.hpp)
    int device_ = 0;
    int64_t ctx_ = 0;
};
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& m);
} // namespace granite::models::mistral5
