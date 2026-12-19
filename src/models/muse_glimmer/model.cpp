// src/models/muse_glimmer/model.cpp - loads the pack: every tensor is read straight into the card that runs it.
#include "models/muse_glimmer/model.hpp"

#include "granite/core/card_pair.hpp"
#include "granite/log.hpp"

#include <algorithm>

namespace granite::models::muse_glimmer {

// The tensor `name` whole in the card's memory; it throws when the pack holds another type, shape or size.
void* MuseModel::read(Card& c, const std::string& name, int type, uint64_t bytes, std::vector<uint64_t> shape,
                      core::LoadPlan& reads, int file) {
    const TensorRef* t = pack_.find(name);
    if (!t) throw std::runtime_error(name + " is missing");
    if (t->type != type || t->bytes != bytes || t->shape != shape)
        throw std::runtime_error(name + " is not the tensor this engine reads (type " + std::to_string(t->type) + ", " +
                                 std::to_string(t->bytes) + " bytes)");
    check(cudaSetDevice(c.id));
    void* p = c.alloc(bytes);
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = bytes;
    it.dev = p;
    it.device = c.id;
    reads.add(it);
    c.bytes += bytes;
    return p;
}

// The card's share `name` of a projection: `rows` by `K`, its codes and the words of its scales and offsets.
Fq4 MuseModel::share(Card& c, const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file) {
    if (rows <= 0 || rows % 16 || K <= 0 || K % kWGroup) throw std::runtime_error(name + ": not whole tiles and groups");
    const uint64_t r = (uint64_t) rows, k = (uint64_t) K;
    Fq4 m;
    m.w = static_cast<const uint32_t*>(read(c, name, kTypeFragCodes, r * k / 2, {k, r}, reads, file));
    m.s = static_cast<const uint32_t*>(read(c, name + ".s", kTypeFragScales, r * (k / kWGroup) * 4, {k / kWGroup, r}, reads, file));
    m.rows = rows;
    m.K = K;
    return m;
}

void MuseModel::trunk(Card& c, core::LoadPlan& reads, int file) {
    const Geometry& g = pack_.geo;
    const uint64_t E = (uint64_t) g.n_embd, V = (uint64_t) g.n_vocab;
    const int64_t qd = (int64_t) g.n_head / 2 * kHeadDim, hf = g.n_ff / 2;
    const std::string card = "." + std::to_string(c.index);
    auto gain = [&](const std::string& name) {
        return static_cast<const float*>(read(c, name, kTypeF32, E * 4, {E}, reads, file));
    };
    c.embd = static_cast<const uint8_t*>(read(c, "token_embd", kTypeRowCodes, V * E / 2, {E, V}, reads, file));
    c.embd_scale = static_cast<const uint16_t*>(read(c, "token_embd.scale", kTypeF16, V * (E / kWGroup) * 2, {E / kWGroup, V}, reads, file));
    c.embd_offset = static_cast<const uint16_t*>(read(c, "token_embd.offset", kTypeF16, V * (E / kWGroup) * 2, {E / kWGroup, V}, reads, file));
    c.layers.assign((size_t) g.n_layers, LayerWeights{});
    int n_window = 0, n_global = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = c.layers[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.sliding = g.sliding[(size_t) l];
        w.state = w.sliding ? n_window++ : n_global++;
        w.attn_norm = gain(b + "attn_norm");
        w.attn_post_norm = gain(b + "attn_post_norm");
        w.ffn_norm = gain(b + "ffn_norm");
        w.ffn_post_norm = gain(b + "ffn_post_norm");
        w.attn_in = share(c, b + "attn_in" + card, 2 * qd + 2 * kHeadDim, g.n_embd, reads, file);
        w.attn_out = share(c, b + "attn_out" + card, g.n_embd, qd, reads, file);
        w.ffn_in = share(c, b + "ffn_in" + card, 2 * hf, g.n_embd, reads, file);
        w.ffn_out = share(c, b + "ffn_out" + card, g.n_embd, hf, reads, file);
    }
    c.output_norm = gain("output_norm");
    c.head = share(c, "output" + card, g.n_vocab / 2, g.n_embd, reads, file);
}

uint64_t MuseModel::session_bytes(const Geometry& g, int64_t ctx) {
    const uint64_t E = (uint64_t) g.n_embd, qd = (uint64_t) g.n_head / 2 * kHeadDim, hf = (uint64_t) g.n_ff / 2;
    const uint64_t proj = 2 * qd + 2 * kHeadDim;
    // a chunk's rows: the residual, the update and both receive buffers, the projections, the heads, the activations
    const uint64_t rows = (4 * E + proj + 3 * qd + 3 * hf) * 4 + (E + qd + hf) * 9 / 8;
    return rows * kChunk + (uint64_t) g.window_layers() * 2 * (uint64_t) ring_cap(g.window) * kHeadDim * 2 +
           (uint64_t) g.global_layers() * kKvCell * (uint64_t) ctx + (uint64_t) kRows * (uint64_t) g.n_vocab * 4 * 2;
}

model::Result MuseModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                              std::vector<std::unique_ptr<model::ModelSession>>&) try {
    if (req.paths.empty()) return {model::Status::Error, "muse_glimmer: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "muse_glimmer: " + err};
    if (req.sessions != 1 || req.peer_devices.size() != 1 || req.spec > 1)
        return {model::Status::Error, "muse_glimmer requires two GPUs, one session, and --spec 0"};
    const Geometry& g = pack_.geo;
    ctx_ = req.max_context > 0 ? req.max_context : 32768;
    if (ctx_ > g.context_length) return {model::Status::Error, "muse_glimmer: the context exceeds the model's limit"};
    check(cudaGetDevice(&cards[0].id));
    cards[1].id = req.peer_devices[0];
    cards[1].index = 1;
    if (const std::string why = core::pair_cards(cards[0].id, cards[1].id); !why.empty())
        return {model::Status::Error, "muse_glimmer: the two cards cannot run tensor parallel: " + why};
    for (int i : {1, 0}) {
        Card& c = cards[i];
        check(cudaSetDevice(c.id));
        check(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&c.ready, cudaEventDisableTiming));
    }
    tp_check_ = req.diag_tp_check;
    desc_.arch = "muse_glimmer";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.context_length = g.context_length;

    const int file = reads.file(path);
    constexpr uint64_t MiB = 1 << 20;
    const uint64_t session = session_bytes(g, ctx_) + (uint64_t) std::max(req.vram_reserve_mib, 256) * MiB;
    for (int i : {1, 0}) {
        Card& c = cards[i];
        trunk(c, reads, file);
        check(cudaSetDevice(c.id));
        size_t free_b = 0, total_b = 0;
        check(cudaMemGetInfo(&free_b, &total_b));
        if (free_b < session)
            return {model::Status::Error, "muse_glimmer: card " + std::to_string(c.id) + " has " + std::to_string(free_b / MiB) +
                                              " MiB left for " + std::to_string(ctx_) + " positions, which take " +
                                              std::to_string(session / MiB) + " MiB"};
    }
    log::info("granite muse_glimmer", "tensor parallel: %llu + %llu MiB of weights, %llu MiB a card for %lld positions",
              (unsigned long long) (cards[0].bytes / MiB), (unsigned long long) (cards[1].bytes / MiB),
              (unsigned long long) (session_bytes(g, ctx_) / MiB), (long long) ctx_);
    check(cudaSetDevice(cards[0].id));
    return {};
} catch (const std::exception& e) {
    return {model::Status::Error, std::string("muse_glimmer: ") + e.what()};
}

model::Result MuseModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) try {
    sessions.push_back(make_session(*this));
    return {};
} catch (const std::exception& e) {
    return {model::Status::Error, std::string("muse_glimmer: ") + e.what()};
}

void* MuseModel::Card::alloc(size_t n) {
    void* p = nullptr;
    check(cudaMalloc(&p, std::max<size_t>(1, n)));
    allocations.push_back(p);
    return p;
}

MuseModel::Card::~Card() {
    if (id < 0) return;
    cudaSetDevice(id);
    if (stream) cudaStreamSynchronize(stream);
    for (void* p : allocations) cudaFree(p);
    if (ready) cudaEventDestroy(ready);
    if (stream) cudaStreamDestroy(stream);
}

MuseModel::~MuseModel() {
    for (Card& c : cards)
        if (c.stream) {
            cudaSetDevice(c.id);
            cudaStreamSynchronize(c.stream);
        }
}

}  // namespace granite::models::muse_glimmer
