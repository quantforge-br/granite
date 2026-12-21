#pragma once
#include "models/mistral5/vision.hpp"
#include "granite/model/adapter.hpp"
#include "granite/core/loader.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/edit.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace granite::models::mistral5 {
constexpr int kChunk = 2048;   ///< rows of a prompt chunk: its experts' weights are decoded once for all of them
/// The keys a chunk's rows are scored over at once. With more keys before them the indexer takes the rows in slices, so
/// its scores take the same room at any context.
constexpr int64_t kScoreKeys = 65536;
/// An MXFP8 (type 46) or MXFP6 (kNativeMxfp6) matrix [rows][K] on a card: the card's rows of a matrix split by rows,
/// its columns of one split by columns.
struct Mx {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
    bool six = false;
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
    Bf16 ab;       ///< the decay inputs (heads) and the steps' betas (heads x n)
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};
struct MoeWeights {
    int layer = -1;   ///< the experts' layer (the tier's index)
    const float *read = nullptr, *norm = nullptr, *bias = nullptr, *lat_norm = nullptr;
    Bf16 router, lat_down, lat_up;
    Mx sh_up, sh_down;
};
struct BlockWeights {
    Block b;
    int state = -1;   ///< the DeltaProduct's state index, or the sparse attention's cache index
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    Ports attn, ffn;
    GdpWeights gdp;
    SdsaWeights sdsa;
    Mx up, down;     ///< a dense MLP block's
    MoeWeights moe;   ///< layer -1: none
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

    /// A card of the pair and its share of the model. Both cards read the residual streams, route and index whole; each
    /// holds half the DeltaProduct heads, half the attention's query heads (with the one key and value head), half the
    /// rows of every up projection and of the head, and half the columns of every projection back to the streams.
    struct Card {
        int id = -1, index = 0;
        cudaStream_t stream = nullptr;
        cudaEvent_t ready = nullptr;
        cudaStream_t routed = nullptr;
        cudaEvent_t route_input = nullptr, route_output = nullptr;
        std::vector<void*> allocations;
        float* edit = nullptr;
        unsigned long long* table = nullptr;
        uint64_t bytes = 0;
        std::vector<BlockWeights> blocks;
        const uint16_t* embd = nullptr;
        Mx head;                 ///< the card's half of the vocabulary's rows
        float *readout = nullptr, *output_norm = nullptr;
        void* alloc(size_t n);
        ~Card();
    };
    /// Parts of a tensor's leading dimension (first, count), in order.
    using Parts = std::vector<std::pair<int64_t, int64_t>>;
    Card cards[2];
    bool tp_;
    EditOptions edit_options_;
    Edit edit_;
    bool tp_check_ = false;
    std::vector<void*> pinned;
    void* pin(size_t bytes);
    void place(core::LoadPlan& reads, int file, int reserve);
    void* part(Card& c, const TensorRef& t, uint64_t unit, const Parts& parts, core::LoadPlan& reads, int file);
    float* small(Card& c, const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err,
                 uint64_t unit = 1, const Parts& parts = {});
    bool mx(Card& c, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx& m,
             std::string& err, const Parts& parts = {});
    bool mx_cols(Card& c, const std::string& name, int64_t rows, int64_t K, Mx& m, std::string& err);
    bool bf16(Card& c, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
              std::string& err, const Parts& parts = {});
    bool ports(Card& c, const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err);
    bool sdsa(Card& c, const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err);
    bool moe(Card& c, const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err);
    bool trunk(Card& c, core::LoadPlan& reads, int file, std::string& err);

    Pack pack_;
    ImageEncoder encoder;
    model::ModelDesc desc_;
    std::string path_;
    std::vector<uint8_t> staged_;   ///< a column-split matrix on its way to a card
    KvFmt kv_ = KvFmt::Fp8;
    int device_ = 0;
    int64_t ctx_ = 0;
};
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& m);
} // namespace granite::models::mistral5
