// src/models/nemotron_h/model.cpp - what each card holds of Nemotron Cascade 3, read as the pack has it.
#include "models/nemotron_h/model.hpp"

#include "granite/core/card_pair.hpp"
#include "granite/log.hpp"

#include <algorithm>

namespace granite::models::nemotron_h {

void* NemotronModel::Card::alloc(size_t bytes) {
    void* p = nullptr;
    check(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
    memory.push_back(p);
    return p;
}

NemotronModel::~NemotronModel() {
    for (Card& c : cards) {
        if (c.id < 0 || cudaSetDevice(c.id) != cudaSuccess) continue;
        for (cudaStream_t s : {c.stream, c.link})
            if (s) cudaStreamSynchronize(s);
        for (void* p : c.memory) cudaFree(p);
        for (const Card::Staged& s : c.staged) cudaFree(s.from);
        for (cudaEvent_t e : {c.ready, c.arrived[0], c.arrived[1], c.taken[0], c.taken[1]})
            if (e) cudaEventDestroy(e);
        for (cudaStream_t s : {c.stream, c.link})
            if (s) cudaStreamDestroy(s);
    }
}

struct NemotronModel::Reader {
    Card& c;
    const core::PackTensors& from;
    core::LoadPlan& reads;
    int file;

    /// Into `to`, or into memory of the card's.
    const void* take(const std::string& name, int type, uint64_t bytes, void* to = nullptr) const {
        const core::PackTensor* t = from.get(name);
        if (!t) throw std::runtime_error(name + " is missing");
        if (t->type != type || t->bytes != bytes)
            throw std::runtime_error(name + " has type " + std::to_string(t->type) + " and " + std::to_string(t->bytes) + " bytes, not " +
                                     std::to_string(type) + " and " + std::to_string(bytes));
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = bytes;
        it.dev = to ? to : c.alloc(bytes);
        it.device = c.id;
        reads.add(it);
        if (!to) c.weights += bytes;
        return it.dev;
    }
    const float* floats(const std::string& name, uint64_t n) const { return static_cast<const float*>(take(name, kTypeF32, n * 4)); }
    const uint16_t* table(const std::string& name, uint64_t n) const { return static_cast<const uint16_t*>(take(name, kTypeBf16, n * 2)); }
    const uint8_t* units(const std::string& name, Units u, int64_t rows, int64_t cols) const {
        return static_cast<const uint8_t*>(take(name, kTypeUnits + (int) u, units_bytes(u, rows, cols)));
    }
    /// BF16 units that attach() makes 11-bit ones of.
    const uint8_t* small(const std::string& name, int rows, int cols) const {
        const uint64_t bytes = (uint64_t) rows * cols * 2;
        Card::Staged s{nullptr, static_cast<uint8_t*>(c.alloc(small_bytes(rows, cols))), rows, cols};
        check(cudaMalloc(&s.from, bytes));
        c.staged.push_back(s);
        take(name, kTypeUnits + kTypeBf16, bytes, s.from);
        c.weights += small_bytes(rows, cols);
        return s.to;
    }
    const uint8_t* bf16(const std::string& name, int64_t rows, int64_t cols) const {
        return static_cast<const uint8_t*>(take(name, kTypeUnits + kTypeBf16, (uint64_t) (rows * cols * 2)));
    }
};

void NemotronModel::load(const Reader& r) {
    Card& c = r.c;
    const std::string mine = "." + std::to_string(c.index);
    const auto floats = [&](const std::string& name, uint64_t n) { return r.floats(name, n); };
    const auto units = [&](const std::string& name, Units u, int64_t rows, int64_t cols) { return r.units(name + mine, u, rows, cols); };
    const auto small = [&](const std::string& name, int rows, int cols) { return r.small(name + mine, rows, cols); };
    c.embd = r.table("token_embd", (uint64_t) kVocab * kEmbd);
    c.output_norm = floats("output_norm", kEmbd);
    c.head = units("output", Units::Q8_0, kVocab / kCards, kEmbd);
    int seen[3] = {};
    for (int l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        BlockWeights w;
        w.kind = geo.block[l];
        w.index = seen[(int) w.kind]++;
        w.norm = floats(b + "norm", kEmbd);
        if (w.kind == Block::Mamba) {
            w.in = small(b + "ssm_in", kSsmInRows, kEmbd);
            w.out = small(b + "ssm_out", kEmbd, kInnerShare);
            w.ssm.conv = floats(b + "ssm_conv" + mine, (uint64_t) kConvShare * kTaps);
            w.ssm.conv_bias = floats(b + "ssm_conv_bias" + mine, kConvShare);
            w.ssm.a = floats(b + "ssm_a" + mine, kSsmHeadsShare);
            w.ssm.d = floats(b + "ssm_d" + mine, kSsmHeadsShare);
            w.ssm.dt_bias = floats(b + "ssm_dt_bias" + mine, kSsmHeadsShare);
            w.ssm.norm = floats(b + "ssm_norm" + mine, kInnerShare);
        } else if (w.kind == Block::Attention) {
            w.in = units(b + "attn_in", Units::Q8_0, kAttnRows, kEmbd);
            w.out = units(b + "attn_out", Units::Q8_0, kEmbd, kQShare);
        } else {
            w.router = floats(b + "router", (uint64_t) kExperts * kEmbd);
            w.router_bias = floats(b + "router_bias", kExperts);
            const core::PackTensor* down = r.from.get(b + "down" + mine);
            w.experts.down_type = down && down->type == kTypeUnits + kQ5_0 ? Units::Q5_0 : Units::Q5_1;
            w.experts.up = units(b + "up", Units::Q5_0, (int64_t) kExperts * kFfShare, kEmbd);
            w.experts.down = units(b + "down", w.experts.down_type, (int64_t) kExperts * kEmbd, kFfShare);
            w.experts.shared_up = units(b + "shared_up", Units::Q8_0, kSharedShare, kEmbd);
            w.experts.shared_down = units(b + "shared_down", Units::Q8_0, kEmbd, kSharedShare);
        }
        c.blocks.push_back(w);
    }
}

void NemotronModel::load_drafter(const std::string& path, core::LoadPlan& reads) {
    const auto on = [&](bool ok, const std::string& why) {
        if (!ok) throw std::runtime_error("--drafter " + path + ": " + why);
    };
    core::ModelFile f;
    core::PackTensors tensors;
    std::string err;
    on(f.open(path, err) && f.load_meta(err), err);
    const core::Json *arch = f.meta().get("arch"), *shape = f.meta().get("dflash2");
    on(arch && arch->is_string() && arch->s == "nemotron_h.dflash2" && shape && shape->is_object(), "not a DFlash 2 drafter of this model");
    on(core::read_pack_tensors(f, "dflash2", tensors, err), err);
    const auto num = [&](const char* k) {
        const core::Json* j = shape->get(k);
        return j && j->is_number() ? j->num() : -1.0;
    };
    const auto list = [&](const char* k) {
        std::vector<int> v;
        if (const core::Json* j = shape->get(k); j && j->is_array())
            for (const core::Json& e : j->items) v.push_back((int) e.num());
        return v;
    };
    DraftGeometry d;
    d.layers = (int) num("layers"), d.block = (int) num("block"), d.mask = (int) num("mask_id"), d.ff = (int) num("n_ff");
    d.causal = num("causal") == 1, d.eps = (float) num("eps"), d.theta = num("rope_theta");
    d.targets = list("targets"), d.windows = list("windows");
    // the kernels are compiled for these
    bool ok = num("n_embd") == kEmbd && num("n_vocab") == kVocab && num("n_head") == kHeads && num("n_kv") == kKvHeads && num("head_dim") == kHeadDim &&
              num("conv_group") == kConvGroup && num("rank") == kSelector && num("top_k") == kDraftTop && (d.ff == 2 * kQShare || d.ff == 7168) &&
              d.layers >= 1 && d.layers <= DraftRings::kMost && (int) d.windows.size() == d.layers && d.block >= 2 && d.block <= kBlock && d.mask >= 0 &&
              d.mask < kVocab && d.eps > 0 && d.theta > 1 && (d.targets.size() == 5 || d.targets.size() == 6) && d.targets.front() >= 0 && d.targets.back() < kLayers;
    for (size_t i = 1; ok && i < d.targets.size(); ++i) ok = d.targets[i] > d.targets[i - 1];
    for (const int w : d.windows) ok = ok && w >= kChunk && w + kRows <= kDraftCells;
    on(ok, "a drafter this engine does not run");
    const int file = reads.file(path), hidden = d.ff / kCards;
    for (int i : {1, 0}) {
        check(cudaSetDevice(cards[i].id));
        const Reader r{cards[i], tensors, reads, file};
        const std::string mine = "." + std::to_string(i);
        DraftWeights& w = drafter[i];
        w.fc = r.units("fc", Units::Q8_0, kEmbd, (int64_t) d.targets.size() * kEmbd);
        w.context = r.units("context" + mine, Units::Q8_0, d.layers * 2 * kHeadDim, kEmbd);
        w.hidden_norm = r.floats("hidden_norm", kEmbd);
        w.norm = r.floats("norm", kEmbd);
        w.k_norm = r.floats("k_norm", (uint64_t) d.layers * kHeadDim);
        for (int l = 0; l < d.layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            DraftWeights::Layer to;
            to.q_norm = r.floats(b + "q_norm", kHeadDim);
            for (const bool attn : {true, false}) {
                DraftWeights::Half& h = attn ? to.attn : to.ffn;
                const std::string n = b + (attn ? "attn" : "ffn");
                const int cols = attn ? kQShare : hidden;
                h.norm = r.floats(n + "_norm", kEmbd);
                h.base = r.floats(n + "_base", 2 * kConvTaps * kEmbd);
                h.conv = r.bf16(n + "_conv", kConvRows, kEmbd);
                h.in = r.units(n + "_in" + mine, Units::Q8_0, attn ? kAttnRows : 2 * hidden, kEmbd);
                h.out = r.units(n + "_out" + mine, Units::Q8_0, kEmbd, cols);
            }
            w.layers.push_back(to);
        }
        if (i) continue;
        w.selector = r.bf16("selector", kSelector, kEmbd);
        w.pred = r.table("selector_pred", (uint64_t) kVocab * kSelector);
        w.succ = r.table("selector_succ", (uint64_t) kVocab * kSelector);
    }
    draft = std::move(d);
}

model::Result NemotronModel::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) try {
    const auto fail = [](const std::string& why) { return model::Result{model::Status::Error, "nemotron_h: " + why}; };
    if (req.paths.empty()) return fail("no model path");
    std::string err;
    if (!open_pack(req.paths.front(), pack_, err)) return fail(err);
    geo = pack_.geo;
    if (req.sessions != 1 || req.peer_devices.size() != 1) return fail("it runs on two GPUs, one session");
    if (req.spec > 1 && req.drafter.empty()) return fail("--spec above 1 takes the drafter's file (--drafter)");
    spec = req.spec;
    ctx = req.max_context > 0 ? req.max_context : 32768;
    if (ctx > geo.context_length) return fail("--max-context passes the model's " + std::to_string(geo.context_length));
    tp_check = req.diag_tp_check;
    dump = req.diag_dump;
    check(cudaGetDevice(&cards[0].id));
    cards[1].id = req.peer_devices[0];
    cards[1].index = 1;
    if (const std::string why = core::pair_cards(cards[0].id, cards[1].id); !why.empty()) return fail("the two cards cannot run tensor parallel: " + why);
    desc_.arch = "nemotron_h";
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
        for (cudaEvent_t* e : {&c.ready, &c.arrived[0], &c.arrived[1], &c.taken[0], &c.taken[1]}) check(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        load({c, pack_.tensors, reads, file});
    }
    if (spec > 1) load_drafter(req.drafter, reads);
    sessions.push_back(make_session(*this));
    size_t free = 0, total = 0;
    for (int i : {1, 0}) {
        check(cudaSetDevice(cards[i].id));
        check(cudaMemGetInfo(&free, &total));
        for (const Card::Staged& s : cards[i].staged) free += (size_t) s.rows * s.cols * 2;
        if (free < ((size_t) std::max(req.vram_reserve_mib, 0) << 20)) return fail("the weights and the context leave less than --vram-reserve on card " + std::to_string(cards[i].id));
    }
    log::info("granite nemotron_h", "%llu MiB of weights a card", (unsigned long long) (cards[0].weights >> 20));
    return {};
} catch (const std::exception& e) { return {model::Status::Error, std::string("nemotron_h: ") + e.what()}; }

model::Result NemotronModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) try {
    for (int i : {1, 0}) {   // the first card stays the current one
        Card& c = cards[i];
        check(cudaSetDevice(c.id));
        uint32_t* const beyond = c.take<uint32_t>(1);
        check(cudaMemsetAsync(beyond, 0, sizeof(uint32_t), c.stream));
        for (const Card::Staged& s : c.staged) small_units(static_cast<const uint8_t*>(s.from), s.rows, s.cols, s.to, beyond, c.stream);
        uint32_t units = 0;
        check(cudaMemcpyAsync(&units, beyond, sizeof units, cudaMemcpyDeviceToHost, c.stream));
        check(cudaStreamSynchronize(c.stream));
        for (const Card::Staged& s : c.staged) check(cudaFree(s.from));
        c.staged.clear();
        if (units) return {model::Status::Error, "nemotron_h: a projection of Mamba's has values that are not below 2 in size"};
    }
    return {};
} catch (const std::exception& e) { return {model::Status::Error, std::string("nemotron_h: ") + e.what()}; }

}  // namespace granite::models::nemotron_h
