// src/models/hy_v4_flash/model.cpp - what each card holds of Hy4.1-flash, read as the pack has it.
#include "models/hy_v4_flash/model.hpp"

#include "granite/core/card_pair.hpp"
#include "granite/core/on_device.hpp"
#include "granite/log.hpp"

#include <algorithm>
#include <utility>

namespace granite::models::hy_v4_flash {

namespace {
constexpr size_t kAlign = 512, kBlock = (size_t) 32 << 20;   // of what shares an allocation
size_t aligned(size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }
}  // namespace

void* HyModel::Card::alloc(size_t bytes) {
    bytes = aligned(std::max<size_t>(bytes, 1));
    if (bytes > kBlock / 4) return whole(bytes);
    if (bytes > left) block = static_cast<uint8_t*>(whole(kBlock)), left = kBlock;
    left -= bytes;
    return std::exchange(block, block + bytes);
}
void* HyModel::Card::whole(size_t bytes) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e == cudaErrorMemoryAllocation)
        throw std::runtime_error("the weights and the context do not fit on card " + std::to_string(id) + ": lower --max-context, or free the drafter's memory with --spec 0");
    check(e);
    memory.push_back(p);
    return p;
}
cudaEvent_t HyModel::Card::event() {
    cudaEvent_t e = nullptr;
    check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    events.push_back(e);
    return e;
}

HyModel::~HyModel() {
    for (Card& c : cards) {
        if (c.id < 0 || cudaSetDevice(c.id) != cudaSuccess) continue;
        for (cudaStream_t s : {c.stream, c.link})
            if (s) cudaStreamSynchronize(s);
        for (void* p : c.memory) cudaFree(p);
        for (cudaEvent_t e : c.events) cudaEventDestroy(e);
        for (cudaStream_t s : {c.stream, c.link})
            if (s) cudaStreamDestroy(s);
    }
}

// Places the weights of a card one after the other in one allocation: one for each tensor would round a thousand of them up to the
// driver's pages of 2 MiB. Without `room`, only counts what they take (Card::weights).
struct HyModel::Reader {
    Card& c;
    const core::PackTensors& from;
    core::LoadPlan& reads;
    int file;
    uint8_t* room;

    const core::PackTensor& find(const std::string& name) const {
        const core::PackTensor* t = from.get(name);
        if (!t) throw std::runtime_error(name + " is missing");
        return *t;
    }
    // Part `part` of `parts` equal ones of a tensor of `bytes` bytes. In `rows` rows, if they are to be `apart` bytes apart and not next to
    // each other.
    const void* take(const std::string& name, int type, uint64_t bytes, int part = 0, int parts = 1, int rows = 1, size_t apart = 0) const {
        const core::PackTensor& t = find(name);
        if (t.type != type || t.bytes != bytes || bytes % parts)
            throw std::runtime_error(name + " has type " + std::to_string(t.type) + " and " + std::to_string(t.bytes) + " bytes, not " +
                                     std::to_string(type) + " and " + std::to_string(bytes));
        const uint64_t mine = bytes / parts;
        if (apart * rows <= mine) rows = 1;
        const size_t at = c.weights;
        c.weights = at + aligned(rows > 1 ? apart * rows : mine);
        if (!room) return nullptr;
        for (int r = 0; r < rows; ++r) {
            core::LoadItem it;
            it.file = file;
            it.bytes = mine / rows;
            it.off = t.offset + mine * part + it.bytes * r;
            it.dev = room + at + apart * r;
            it.device = c.id;
            reads.add(it);
        }
        return room + at;
    }
    const float* floats(const std::string& name, uint64_t n) const { return static_cast<const float*>(take(name, kTypeF32, n * 4)); }
    /// BF16 units of `rows` by `cols`: whole, or the card's half of the rows.
    const uint8_t* units(const std::string& name, int rows, int cols, bool half = false) const {
        const int parts = half ? kCards : 1;
        return static_cast<const uint8_t*>(take(name, kTypeUnits + kTypeBf16, (uint64_t) rows * cols * 2, half ? c.index : 0, parts, rows / parts / 32, unit_row(cols)));
    }
    /// Tiles of `rows` by `cols` in whichever of the types a kernel takes: whole, or the card's half of the rows. Of the type that they will have.
    Tiles tiles(const std::string& name, int64_t rows, int64_t cols, bool half = false) const {
        Tiles t;
        t.type = find(name).type - kTypeTiles;
        if (tile_bytes(t.type) == 0) throw std::runtime_error(name + ": a type this engine has no kernel for");
        t.w = static_cast<const uint8_t*>(take(name, kTypeTiles + t.type, (uint64_t) (rows / kTileRows * (cols / kTileCols)) * tile_bytes(t.type),
                                               half ? c.index : 0, half ? kCards : 1));
        if (room) c.tiles.push_back({t, half ? rows / kCards : rows, cols});
        t.type = nibble_type(t.type);
        return t;
    }
    /// Of the attention at `b` with `all` heads, the latents' weights and the card's half of the heads.
    void attention(const std::string& b, int all, LatentWeights& latent, HeadWeights& head) const {
        latent.q_a = units(b + "q_a", kQueryRank, kEmbd);
        latent.kv_a = units(b + "kv_a", kKeyRow, kEmbd);
        latent.q_norm = floats(b + "q_a_norm", kQueryRank);
        latent.kv_norm = floats(b + "kv_a_norm", kLatent);
        head.q_b = tiles(b + "q_b", all * kHeadDim, kQueryRank, true);
        head.k_b = units(b + "k_b", all * kLatent, kPlain, true);
        head.v_b = units(b + "v_b", all * kHeadDim, kLatent, true);
        head.sinks = static_cast<const float*>(take(b + "sinks", kTypeF32, (uint64_t) all * 4, c.index, kCards));
        head.gate = tiles(b + "attn_gate", all * kHeadDim, kEmbd, true);
        head.out = tiles(b + "attn_out." + std::to_string(c.index), kEmbd, all / kCards * kHeadDim);
    }
    Mix mix(const std::string& name, int mixes) const {
        return {floats(name + "_fn", (uint64_t) mixes * kStreams * kEmbd), floats(name + "_base", (uint64_t) mixes),
                floats(name + "_scale", (uint64_t) mixes / kStreams)};
    }
};

void HyModel::load(const Reader& r) {
    Card& c = r.c;
    const std::string mine = "." + std::to_string(c.index);
    c.embd = static_cast<const uint16_t*>(r.take("token_embd", kTypeBf16, (uint64_t) kVocab * kEmbd * 2, c.index, kCards));
    c.out_mix = r.mix("output_hc", kStreams);
    c.output_norm = r.floats("output_norm", kEmbd);
    c.output = r.tiles("output", kVocab, kEmbd, true);
    int seen[2] = {};
    for (int l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const int all = geo.heads(l);
        LayerWeights w;
        w.window = geo.window[l];
        w.heads = all / kCards;
        w.engram = geo.engram[l];
        w.cache = seen[w.window]++;
        w.attn_mix = r.mix(b + "hc_attn", kMixes);
        w.ffn_mix = r.mix(b + "hc_ffn", kMixes);
        w.attn_norm = r.floats(b + "attn_norm", kEmbd);
        w.attn_post_norm = r.floats(b + "attn_post_norm", kEmbd);
        w.ffn_norm = r.floats(b + "ffn_norm", kEmbd);
        w.ffn_post_norm = r.floats(b + "ffn_post_norm", kEmbd);
        r.attention(b, all, w.latent, w.head);
        if (!w.window) {
            const std::string i = b + "index_";
            w.index.key = r.units(i + "key", kIndexDim, kEmbd);
            w.index.key_norm = r.floats(i + "key_norm", kIndexDim);
            w.index.query = r.units(i + "query", kIndexHeads * kIndexDim, kQueryRank);
            w.index.weight = r.floats(i + "weight", (uint64_t) kIndexHeads * kEmbd);
            w.index.value = r.units(i + "value", kIndexDim, kIndexDim);
            w.index.gate = r.units(i + "gate", kIndexDim, kIndexDim);
            w.index.place = r.floats(i + "place", kPool * kIndexDim);
            w.index.norm = r.floats(i + "norm", kIndexDim);
        }
        if (w.engram >= 0) {
            const std::string e = b + "engram_";
            w.ngrams.kv = r.units(e + "kv" + mine, (kStreams + 1) * kEmbd / kCards, kEngramIn);
            w.ngrams.kv_bias = r.floats(e + "kv_bias", (uint64_t) (kStreams + 1) * kEmbd);
            w.ngrams.row_norm = r.floats(e + "row_norm", kEngramIn);
            w.ngrams.gate = r.floats(e + "gate", (uint64_t) kStreams * kEmbd);
            w.ngrams.scale = r.floats(e + "scale", (uint64_t) kStreams * kEmbd);
            w.ngrams.gain = r.floats(e + "gain", kEmbd);
        }
        if (l == 0) {
            w.dense.gate = r.units(b + "ffn_gate", kDenseFf, kEmbd, true);
            w.dense.up = r.units(b + "ffn_up", kDenseFf, kEmbd, true);
            w.dense.down = r.units(b + "ffn_down" + mine, kEmbd, kDenseFf / kCards);
        } else {
            w.experts.router = r.units(b + "router", kExperts, kEmbd);
            w.experts.bias = r.floats(b + "router_bias", kExperts);
            w.experts.down = r.units(b + "routed_down", kExpertWidth, kEmbd, true);
            w.experts.up = r.units(b + "routed_up" + mine, kEmbd, kExpertWidth / kCards);
            w.experts.shared_in = r.tiles(b + "shared_in", 2 * kFf, kEmbd, true);
            w.experts.shared_out = r.tiles(b + "shared_out" + mine, kEmbd, kFfShare);
            w.experts.in = r.tiles(b + "expert_in" + mine, (int64_t) kExperts * 2 * kFfShare, kExpertWidth);
            w.experts.out = r.tiles(b + "expert_out" + mine, (int64_t) kExperts * kExpertWidth, kFfShare);
        }
        c.layers.push_back(w);
    }
}

void HyModel::load_drafter(const Reader& r) {
    Card& c = r.c;
    const std::string mine = "." + std::to_string(c.index);
    DraftWeights& d = c.draft;
    d.fuse = r.tiles("draft.fuse", kEmbd, 2 * kEmbd, true);
    d.token_norm = r.floats("draft.fuse_token_norm", kEmbd);
    d.state_norm = r.floats("draft.fuse_state_norm", kEmbd);
    for (int i = 0; i < kFusedRows; ++i) d.gate[i] = r.floats("draft.fuse_gate." + std::to_string(i), kEmbd);
    d.mask = static_cast<const uint16_t*>(r.take("token_embd", kTypeBf16, (uint64_t) kVocab * kEmbd * 2, geo.draft.mask, kVocab));
    d.output_norm = r.floats("draft.output_norm", kEmbd);
    d.correct_state_norm = r.floats("draft.correct_state_norm", kEmbd);
    d.correct_token_norm = r.floats("draft.correct_token_norm", kEmbd);
    d.correct_state = r.tiles("draft.correct_state", 2 * kEmbd, kEmbd, true);
    d.correct_token = r.tiles("draft.correct_token", 2 * kEmbd, kEmbd, true);
    d.down = r.units("draft.correct_down" + mine, kDraftRank, kEmbd / kCards);
    d.out = r.tiles("draft.correct_out", kVocab / 2, 2 * kDraftRank, true);   // a tile's halves are of 16 tokens each
    d.scale = r.floats("draft.correct_scale", kDrafts);
    d.confidence = r.floats("draft.confidence", kEmbd + kDraftRank);
    d.bias = r.floats("draft.confidence_bias", 1);
    for (int i = 0; i < kDraftLayers; ++i) {
        const std::string b = "draft.blk." + std::to_string(i) + ".";
        DraftLayer w;
        w.attn_norm = r.floats(b + "attn_norm", kEmbd);
        w.attn_post_norm = r.floats(b + "attn_post_norm", kEmbd);
        w.ffn_norm = r.floats(b + "ffn_norm", kEmbd);
        r.attention(b, kHeadsSparse, w.latent, w.head);
        w.in = r.tiles(b + "ffn_in", 2 * kDraftFf, kEmbd, true);
        w.out = r.tiles(b + "ffn_out" + mine, kEmbd, kDraftFf / kCards);
        c.draft_layers.push_back(w);
    }
}

bool HyModel::turn_tiles(std::string& err) try {
    for (Card& c : cards) {
        const core::OnDevice on(c.id);
        for (Card::Matrix& m : c.tiles) nibble_order(m.w, m.rows, m.cols, c.stream);
        c.tiles.clear();
        check(cudaStreamSynchronize(c.stream));
    }
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

model::Result HyModel::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) try {
    const auto fail = [](const std::string& why) { return model::Result{model::Status::Error, "hy_v4_flash: " + why}; };
    if (req.paths.empty()) return fail("no model path");
    std::string err;
    if (!open_pack(req.paths.front(), pack_, err)) return fail(err);
    geo = pack_.geo;
    hash = std::move(pack_.hash);
    if (req.sessions != 1 || req.peer_devices.size() != 1) return fail("it runs on two GPUs, one session");
    if (!req.kv.empty() && req.kv != "int8" && req.kv != "basinkv") return fail("--kv " + req.kv + ": expected int8 or basinkv");
    if (req.engram.empty()) return fail("--engram FILE is missing: the model's n-gram table (the release's Engram GGUF)");
    if (!table.open(req.engram, hash.table, err)) return fail("--engram: " + err);
    ctx = req.max_context > 0 ? req.max_context : 32768;
    if (ctx > (int64_t) kMostPools * kPool) return fail("--max-context is at most " + std::to_string((int64_t) kMostPools * kPool));
    if (ctx > geo.context_length) return fail("--max-context passes the model's " + std::to_string(geo.context_length));
    if (req.vision) {
        if (!pack_.file.load_meta(err)) return fail(err);
        image_pad = hy_v4_flash::image_pad(pack_.file.meta());
        if (image_pad < 0) return fail("--vision: the pack does not name the token of a picture's rows");
        if (!images.open(pack_.file.range("vision/mmproj"), kEmbd, err)) return fail("--vision: " + err);
    }
    if (req.spec > 1 && !geo.draft.present) return fail("--spec above 1: the pack has no drafter");
    spec = req.spec > 1 ? std::min(req.spec, kRows) : 0;
    basin = req.kv == "basinkv";
    tp_check = req.diag_tp_check;
    dump = req.diag_dump;
    check(cudaGetDevice(&cards[0].id));
    cards[1].id = req.peer_devices[0];
    cards[1].index = 1;
    if (const std::string why = core::pair_cards(cards[0].id, cards[1].id); !why.empty()) return fail("the two cards cannot run tensor parallel: " + why);
    desc_.arch = "hy_v4_flash";
    desc_.n_layers = kLayers;
    desc_.n_embd = kEmbd;
    desc_.n_vocab = kVocab;
    desc_.n_expert = kExperts;
    desc_.n_expert_used = kUsed;
    desc_.n_ff_exp = kFf;
    desc_.context_length = geo.context_length;
    const int file = reads.file(req.paths.front());
    for (int i : {1, 0}) {
        Card& c = cards[i];
        check(cudaSetDevice(c.id));
        check(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&c.link, cudaStreamNonBlocking));
        for (uint8_t* room = nullptr;;) {
            c.weights = 0;
            c.layers.clear();
            c.draft_layers.clear();
            const Reader r{c, pack_.tensors, reads, file, room};
            load(r);
            if (spec) load_drafter(r);
            if (room) break;
            room = static_cast<uint8_t*>(c.whole(c.weights));
        }
    }
    reads.after_reads([this](std::string& err) { return turn_tiles(err); });
    sessions.push_back(make_session(*this));
    size_t free = 0, total = 0;
    for (int i : {1, 0}) {
        check(cudaSetDevice(cards[i].id));
        check(cudaMemGetInfo(&free, &total));
        if (free < ((size_t) std::max(req.vram_reserve_mib, 0) << 20)) return fail("the weights and the context leave less than --vram-reserve on card " + std::to_string(cards[i].id));
    }
    log::info("granite hy_v4_flash", "%llu MiB of weights a card", (unsigned long long) (cards[0].weights >> 20));
    return {};
} catch (const std::exception& e) { return {model::Status::Error, std::string("hy_v4_flash: ") + e.what()}; }

}  // namespace granite::models::hy_v4_flash
