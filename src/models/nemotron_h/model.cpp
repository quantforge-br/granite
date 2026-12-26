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
        for (cudaEvent_t e : {c.ready, c.arrived[0], c.arrived[1], c.taken[0], c.taken[1]})
            if (e) cudaEventDestroy(e);
        for (cudaStream_t s : {c.stream, c.link})
            if (s) cudaStreamDestroy(s);
    }
}

const void* NemotronModel::tensor(Card& c, const std::string& name, int type, uint64_t bytes, core::LoadPlan& reads, int file) {
    const TensorRef* t = pack_.find(name);
    if (!t) throw std::runtime_error(name + " is missing");
    if (t->type != type || t->bytes != bytes)
        throw std::runtime_error(name + " has type " + std::to_string(t->type) + " and " + std::to_string(t->bytes) + " bytes, not " +
                                 std::to_string(type) + " and " + std::to_string(bytes));
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = bytes;
    it.dev = c.alloc(bytes);
    it.device = c.id;
    reads.add(it);
    c.weights += bytes;
    return it.dev;
}

void NemotronModel::load(Card& c, core::LoadPlan& reads, int file) {
    const std::string mine = "." + std::to_string(c.index);
    const auto floats = [&](const std::string& name, uint64_t n) { return static_cast<const float*>(tensor(c, name, kTypeF32, n * 4, reads, file)); };
    const auto units = [&](const std::string& name, Units u, int64_t rows, int64_t cols) {
        return static_cast<const uint8_t*>(tensor(c, name + mine, kTypeUnits + (int) u, units_bytes(u, rows, cols), reads, file));
    };
    const auto bf16 = [&](const std::string& name, int64_t rows, int64_t cols) {
        return static_cast<const uint8_t*>(tensor(c, name + mine, kTypeUnits + kTypeBf16, (uint64_t) (rows * cols * 2), reads, file));
    };
    c.embd = static_cast<const uint16_t*>(tensor(c, "token_embd", kTypeBf16, (uint64_t) kVocab * kEmbd * 2, reads, file));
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
            w.in = bf16(b + "ssm_in", kSsmInRows, kEmbd);
            w.out = bf16(b + "ssm_out", kEmbd, kInnerShare);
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
            const TensorRef* down = pack_.find(b + "down" + mine);
            w.experts.down_type = down && down->type == kTypeUnits + kQ5_0 ? Units::Q5_0 : Units::Q5_1;
            w.experts.up = units(b + "up", Units::Q5_0, (int64_t) kExperts * kFfShare, kEmbd);
            w.experts.down = units(b + "down", w.experts.down_type, (int64_t) kExperts * kEmbd, kFfShare);
            w.experts.shared_up = units(b + "shared_up", Units::Q8_0, kSharedShare, kEmbd);
            w.experts.shared_down = units(b + "shared_down", Units::Q8_0, kEmbd, kSharedShare);
        }
        c.blocks.push_back(w);
    }
}

model::Result NemotronModel::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>& sessions) try {
    const auto fail = [](const std::string& why) { return model::Result{model::Status::Error, "nemotron_h: " + why}; };
    if (req.paths.empty()) return fail("no model path");
    std::string err;
    if (!open_pack(req.paths.front(), pack_, err)) return fail(err);
    geo = pack_.geo;
    if (req.sessions != 1 || req.peer_devices.size() != 1) return fail("it runs on two GPUs, one session");
    if (req.spec > 1) return fail("this build has no drafter for it: --spec 0");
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
        load(c, reads, file);
    }
    sessions.push_back(make_session(*this));
    size_t free = 0, total = 0;
    for (int i : {1, 0}) {
        check(cudaSetDevice(cards[i].id));
        check(cudaMemGetInfo(&free, &total));
        if (free < ((size_t) std::max(req.vram_reserve_mib, 0) << 20)) return fail("the weights and the context leave less than --vram-reserve on card " + std::to_string(cards[i].id));
    }
    log::info("granite nemotron_h", "%llu MiB of weights a card", (unsigned long long) (cards[0].weights >> 20));
    return {};
} catch (const std::exception& e) { return {model::Status::Error, std::string("nemotron_h: ") + e.what()}; }

}  // namespace granite::models::nemotron_h
