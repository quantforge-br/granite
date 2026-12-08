// src/models/qwen4exp/model.cpp - places a Qwen4-35B-A3B pack: the sections the kernels read as the file lays them out
// (int8 projections, int8 head, E4M3 hyper-connection matrices, NVFP4 experts) each in one card allocation, the dense
// pool through its index, the token embedding on the card and the n-gram table in page-locked host memory.
#include "models/qwen4exp/model.hpp"

#include "granite/core/loader.hpp"
#include "granite/log.hpp"
#include "granite/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <set>
#include <sstream>

namespace granite::models::qwen4exp {
namespace {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
/// What the card keeps free beyond the weights and the sessions: the kernels' modules, cuBLAS-free workspaces and the
/// driver's own rounding.
constexpr uint64_t kCardSpare = 768 * kMiB;

model::Result fail(const std::string& e) { return {model::Status::Error, "qwen4exp: " + e}; }

/// The dense pool's rows another form serves (the int8 copies, the GGUF section's): their index row carries a code
/// width and no destination bytes.
bool shape_only_rows(const core::PackFiles& pack, std::set<std::string>& skip, std::string& err) {
    std::vector<uint8_t> index;
    if (!core::read_range(pack.index, index, err)) return false;
    std::istringstream in(std::string((const char*) index.data(), index.size()));
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream f(line);
        std::string name;
        uint64_t v[9] = {};
        f >> name;
        for (uint64_t& x : v) f >> x;
        if (v[8] != 0 && v[5] == 0) skip.insert(name);
    }
    return true;
}

}  // namespace

QwenModel::QwenModel() = default;

QwenModel::~QwenModel() {
    for (void* p : dev_) cudaFree(p);
    ple_table_.close();
    if (fd_ >= 0) platform::close_fd(fd_);
}

uint8_t* QwenModel::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back(p);
    return static_cast<uint8_t*>(p);
}

model::Result QwenModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                              std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return fail("no model path");
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return fail(err);
    if (!req.kv.empty() && req.kv != "int8") return fail("--kv " + req.kv + ": the attention caches are int8");
    flags_ = req;
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    const int file = reads.file_fd(fd_);

    // whole sections, one allocation each, read as the file lays them out
    const auto section = [&](const char* name, uint8_t*& base) -> model::Result {
        const core::ModelFile::Section* s = pack_.file.find(name);
        if (!s) return fail(std::string("the pack has no ") + name + " section");
        if (!(base = device_buf(s->bytes))) return fail(std::string("out of device memory for the ") + name + " section");
        core::LoadItem it;
        it.file = file;
        it.off = s->offset;
        it.bytes = s->bytes;
        it.dev = base;
        it.device = device_;
        reads.add(it);
        return {};
    };
    uint64_t on_card = 0;
    for (const auto& [name, base] : {std::pair<const char*, uint8_t**>{"dense_i8", &i8_base_}, {"head_i8", &head_base_},
                                     {"hc_fp8", &fp8_base_}, {"experts", &experts_base_}}) {
        if (model::Result r = section(name, *base); !r.ok()) return r;
        on_card += pack_.file.find(name)->bytes;
    }

    // the dense pool: every row its index places (the projections' rows are their int8 copies')
    const core::PackFiles pf = core::PackFiles::from(pack_.src);
    std::set<std::string> skip;
    uint64_t pool_bytes = 0;
    if (!shape_only_rows(pf, skip, err) || !core::WeightTable::pool_bytes(pf, pool_bytes, err, &skip)) return fail("dense pool: " + err);
    if (!(pool_base_ = device_buf(pool_bytes))) return fail("out of device memory for the dense pool");
    if (!pool_.load(pf, pool_base_, pool_bytes, err, &skip, true, &reads)) return fail("dense pool: " + err);
    on_card += pool_bytes;

    // the token embedding, Q8_0 rows on the card
    {
        if (!(embd_ = device_buf(pack_.token_embd.bytes))) return fail("out of device memory for the token embedding");
        core::LoadItem it;
        it.file = file;
        it.off = pack_.token_embd.offset;
        it.bytes = pack_.token_embd.bytes;
        it.dev = embd_;
        it.device = device_;
        reads.add(it);
        on_card += pack_.token_embd.bytes;
    }
    // the n-gram table in page-locked host memory, read with the rest and pinned with a mapped alias the window's gather
    // reads; the hash's constants as the meta states them
    if (g.ple_multipliers.size() != NGRAM_SIZE || g.ple_head_rows.size() != PLE_N_HEADS || g.ple_head_offsets.size() != PLE_N_HEADS)
        return fail("the n-gram hash's constants are not the engine's shape");
    for (int i = 0; i < NGRAM_SIZE; ++i) ple_consts_.mult[i] = g.ple_multipliers[(size_t) i];
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        ple_consts_.vocab[h] = g.ple_head_rows[(size_t) h];
        ple_consts_.offset[h] = g.ple_head_offsets[(size_t) h];
    }
    if (g.ple_eos >= 0) ple_consts_.eos = g.ple_eos;
    if (!ple_table_.open(path, err, {PleIo::Ram, &reads})) return fail("n-gram table: " + err);
    if (!resolve(err)) return fail(err);

    // the context: what the weights leave, less the card's spare
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const uint64_t need = session_bytes(g, want) * n_sess + kCardSpare;
    if (need > free_b)
        return fail("--max-context " + std::to_string(want) + " needs " + std::to_string(need / kMiB) + " MiB beside the weights, " +
                    std::to_string(free_b / kMiB) + " MiB are free");
    ctx_ = want;
    granite::log::info("granite qwen4exp", "weights on the GPU: %.2f GiB; the n-gram table in host memory (%.2f GiB)",
                       (double) on_card / (double) kGiB, (double) pack_.ple_table.bytes / (double) kGiB);
    for (uint64_t i = 0; i < n_sess; ++i) {
        std::unique_ptr<model::ModelSession> s = make_session(*this, err);
        if (!s) return fail(err);
        sessions.push_back(std::move(s));
    }
    return {};
}

bool QwenModel::resolve(std::string& err) {
    const Geometry& g = pack_.geo;
    const core::ModelFile::Section* i8s = pack_.file.find("dense_i8");
    const core::ModelFile::Section* fps = pack_.file.find("hc_fp8");
    const core::ModelFile::Section* hs = pack_.file.find("head_i8");
    const auto pool = [&](const std::string& name, uint64_t values, int kind) -> const void* {
        const core::WeightRef* w = pool_.find(name);
        if (!w || !w->resident || w->data == nullptr || (uint64_t) w->elements != values || (kind >= 0 && (int) w->kind != kind)) {
            if (err.empty()) err = name + (w ? " is not the dense row the kernels read" : " is missing from the dense pool");
            return nullptr;
        }
        return w->data;
    };
    const int kF32 = (int) core::WeightKind::F32, kBf16 = (int) core::WeightKind::Bf16InF32;
    const auto f32 = [&](const std::string& n, uint64_t v) { return (const float*) pool(n, v, kF32); };
    const auto bf16 = [&](const std::string& n, uint64_t v) { return (const uint16_t*) pool(n, v, kBf16); };
    const auto i8 = [&](const std::string& n, int in, int out) {
        I8Dev d;
        const I8Matrix* m = pack_.i8(n);
        if (!m || m->in != in || m->out != out) {
            if (err.empty()) err = n + (m ? " is not int8 [" + std::to_string(out) + "][" + std::to_string(in) + "]" : " has no int8 copy");
            return d;
        }
        d.codes = (const int8_t*) (i8_base_ + (m->codes - i8s->offset));
        d.scales = (const float*) (i8_base_ + (m->scales - i8s->offset));
        d.in = in;
        d.out = out;
        return d;
    };
    const auto fp8 = [&](const std::string& n, int rows, int cols) {
        Fp8Dev d;
        const core::HcFp8Copy* c = core::hc_fp8_find(n, rows, cols);
        if (!c) {
            if (err.empty()) err = n + " has no E4M3 copy of [" + std::to_string(rows) + "][" + std::to_string(cols) + "]";
            return d;
        }
        d.codes = fp8_base_ + (c->codes - fps->offset);
        d.scales = (const uint16_t*) (fp8_base_ + (c->scales - fps->offset));
        d.rows = rows;
        d.cols = cols;
        return d;
    };
    const int N = g.n_embd, HN = g.hc * g.n_embd, LR = g.hc_lr;
    layers_.assign((size_t) g.n_layers, {});
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const char* site[2] = {"hc_attn_", "hc_ffn_"};
        for (int h = 0; h < 2; ++h) {
            const std::string p = std::string(site[h]);
            w.hc[h].norm = f32(blk(l, (p + "norm.weight").c_str()), (uint64_t) HN);
            w.hc[h].inject = bf16(blk(l, (p + "inject.weight").c_str()), (uint64_t) g.hc * HN);
            w.hc[h].down = fp8(blk(l, (p + "down.weight").c_str()), LR, HN);
            w.hc[h].up = fp8(blk(l, (p + "up.weight").c_str()), HN, LR);
        }
        if (g.is_qsa(l)) {
            const int Q = g.n_head * g.head_dim * 2, KV = g.n_head_kv * g.head_dim;
            w.q = i8(blk(l, "attn_q.weight"), N, Q);
            w.k = i8(blk(l, "attn_k.weight"), N, KV);
            w.v = i8(blk(l, "attn_v.weight"), N, KV);
            w.o = i8(blk(l, "attn_output.weight"), g.n_head * g.head_dim, N);
            w.q_norm = f32(blk(l, "attn_q_norm.weight"), (uint64_t) g.head_dim);
            w.k_norm = f32(blk(l, "attn_k_norm.weight"), (uint64_t) g.head_dim);
            w.idx_q = bf16(blk(l, "indexer.q_proj.weight"), (uint64_t) g.idx_heads * g.idx_dim * N);
            w.idx_k = bf16(blk(l, "indexer.k_proj.weight"), (uint64_t) g.idx_dim * N);
            w.idx_q_i8 = i8(blk(l, "indexer.q_proj.weight"), N, g.idx_heads * g.idx_dim);
            w.idx_k_i8 = i8(blk(l, "indexer.k_proj.weight"), N, g.idx_dim);
            w.idx_q_norm = f32(blk(l, "indexer.q_norm.weight"), (uint64_t) g.idx_dim);
            w.idx_k_norm = f32(blk(l, "indexer.k_norm.weight"), (uint64_t) g.idx_dim);
        } else {
            const int C = g.conv_channels(), V = g.value_dim();
            w.qkv = i8(blk(l, "attn_qkv.weight"), N, C);
            w.z = i8(blk(l, "attn_gate.weight"), N, V);
            w.ssm_out = i8(blk(l, "ssm_out.weight"), V, N);
            w.alpha = bf16(blk(l, "ssm_alpha.weight"), (uint64_t) g.ssm_v_heads * N);
            w.beta = bf16(blk(l, "ssm_beta.weight"), (uint64_t) g.ssm_v_heads * N);
            w.conv1d = f32(blk(l, "ssm_conv1d.weight"), (uint64_t) C * g.ssm_conv);
            w.dt_bias = f32(blk(l, "ssm_dt.bias"), (uint64_t) g.ssm_v_heads);
            w.ssm_a = f32(blk(l, "ssm_a"), (uint64_t) g.ssm_v_heads);
            w.ssm_norm = f32(blk(l, "ssm_norm.weight"), (uint64_t) g.ssm_state);
        }
        w.router = bf16(blk(l, "ffn_gate_inp.weight"), (uint64_t) g.n_expert * N);
        w.sh_gate_inp = bf16(blk(l, "ffn_gate_inp_shexp.weight"), (uint64_t) N);
        w.sh_gate = i8(blk(l, "ffn_gate_shexp.weight"), N, g.n_ff);
        w.sh_up = i8(blk(l, "ffn_up_shexp.weight"), N, g.n_ff);
        w.sh_down = i8(blk(l, "ffn_down_shexp.weight"), g.n_ff, N);
        const ExpertLayer& e = pack_.experts[(size_t) l];
        w.experts = experts_base_ + (e.offset - pack_.file.find("experts")->offset);
        w.blob_bytes = e.blob_bytes;
    }
    head_hc_.norm = f32("output_hc_norm.weight", (uint64_t) HN);
    head_hc_.down = fp8("output_hc_down.weight", LR, HN);
    head_hc_.up = fp8("output_hc_up.weight", HN, LR);
    head_.codes = (const int8_t*) head_base_;
    head_.scales = (const float*) (head_base_ + (pack_.head.scales - hs->offset));
    head_.in = pack_.head.in;
    head_.out = pack_.head.out;
    const int P = g.ple_layer;
    ple_.key_bf16 = bf16(blk(P, "ple_key.weight"), (uint64_t) HN * N);
    ple_.value_bf16 = bf16(blk(P, "ple_value.weight"), (uint64_t) N * N);
    ple_.norm_query = f32(blk(P, "ple_norm_query.weight"), (uint64_t) HN);
    ple_.norm_key = f32(blk(P, "ple_norm_key.weight"), (uint64_t) HN);
    ple_.norm_conv = f32(blk(P, "ple_norm_conv.weight"), (uint64_t) HN);
    // F16 taps, two bytes each on the card
    if (const core::WeightRef* c = pool_.find(blk(P, "ple_conv1d.weight"));
        c && c->resident && (uint64_t) c->elements == (uint64_t) HN * PLE_CONV_KERNEL && c->bytes == (uint64_t) HN * PLE_CONV_KERNEL * 2) {
        ple_.conv1d_f16 = (const uint16_t*) c->data;
    } else if (err.empty()) {
        err = blk(P, "ple_conv1d.weight") + " is not the F16 row the kernels read";
    }
    return err.empty();
}

model::Result QwenModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    // every weight is in place once the plan has run, the n-gram table pinned; the sessions made their own buffers in plan
    if (cudaDeviceSynchronize() != cudaSuccess) return fail("the load left the card in an error");
    PleHostView v;
    std::string why;
    if (!ple_table_.host_view(v) || !ple_dev_get(v, ple_consts_, ple_dev_, why))
        return fail("the card cannot read the n-gram table in host memory" + (why.empty() ? std::string() : ": " + why));
    return {};
}

}  // namespace granite::models::qwen4exp
