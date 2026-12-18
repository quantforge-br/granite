#include "granite/platform/file.hpp"
#include <cstring>
#include "models/mistral5/model.hpp"
#include "granite/log.hpp"
#include <algorithm>

namespace granite::models::mistral5 {
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp8 = 46;

uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

void* Mistral5Model::device_buf(uint64_t bytes) { return cards[0].alloc(bytes); }
float* Mistral5Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool Mistral5Model::mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                        std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->shape != std::vector<uint64_t>{(uint64_t)K,(uint64_t)rows} || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K)) {
        err = name + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint8_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
                         std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->shape != std::vector<uint64_t>{(uint64_t)K,(uint64_t)rows} || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint16_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err) {
    const std::string n = b + port;
    return (p.read = small(n + "_read", kStreams, reads, file, err)) && (p.write = small(n + "_write", kStreams, reads, file, err)) &&
           (p.retain = small(n + "_retain", kStreams, reads, file, err));
}

bool Mistral5Model::sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return mx8(b + "attn_qkv", qd + 2 * g.head_dim, E, reads, file, w.qkv, err) && mx8(b + "attn_out", E, qd, reads, file, w.out, err) &&
           mx8(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
           bf16(b + "idx_kw", kw_rows, E, reads, file, w.idx_kw, err) &&
           (w.q_norm = small(b + "idx_q_norm", (uint64_t) E, reads, file, err)) &&
           (w.q_norm_b = small(b + "idx_q_norm_b", (uint64_t) E, reads, file, err)) &&
           (w.k_norm = small(b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, err)) &&
           (w.k_norm_b = small(b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, err));
}

bool Mistral5Model::moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const TensorRef* up = pack_.find(b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    if (sf <= 0 || sf > 32768) { err = "invalid shared expert width"; return false; }
    return (w.norm = small(b + "moe_norm", (uint64_t) E, reads, file, err)) &&
           (w.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, err)) &&
           (w.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, reads, file, err)) &&
           bf16(b + "moe_router", g.n_expert, E, reads, file, w.router, err) &&
           bf16(b + "moe_lat_down", LT, E, reads, file, w.lat_down, err) && bf16(b + "moe_lat_up", E, LT, reads, file, w.lat_up, err) &&
           mx8(b + "shexp_up", sf, E, reads, file, w.sh_up, err) && mx8(b + "shexp_down", E, sf, reads, file, w.sh_down, err);
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>&) try {
    if (req.paths.empty()) return {model::Status::Error, "mistral5: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};

    if (req.sessions != 1 || req.peer_devices.size() != 1 || req.spec > 1)
        return {model::Status::Error, "mistral5 requires two GPUs, one session, and --spec 0"};
    ctx_ = req.max_context > 0 ? req.max_context : 32768;
    if (ctx_ > pack_.geo.context_length) return {model::Status::Error, "context exceeds model limit"};
    check(cudaGetDevice(&device_));
    cards[0].id = device_;
    cards[1].id = req.peer_devices[0];
    for (int i : {1,0}) {
        auto& c = cards[i];
        int access = 0;
        check(cudaDeviceCanAccessPeer(&access, c.id, cards[1-i].id));
        if (!access) throw std::runtime_error("P2P is unavailable");
        check(cudaSetDevice(c.id));
        check(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&c.ready, cudaEventDisableTiming));
    }
    // the MTP block's experts are the pack's last layer: without the drafter nothing reads them, so the tier leaves them out
    if (req.spec < 2) pack_.experts.resize(pack_.geo.n_moe);
    kv_ = req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const Geometry& g = pack_.geo;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }

    const int file = reads.file(path);
    const int64_t E = g.n_embd, V = g.n_vocab;

    // the token embedding: BF16 rows in mapped host memory, gathered by the card
    {
        const TensorRef* t = pack_.find("token_embd");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) return fail("token_embd is not BF16 [n_vocab][n_embd]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;

        it.host = static_cast<uint8_t*>(pin(it.bytes));
        embd_dev_ = reinterpret_cast<uint16_t*>(it.host);
        reads.add(it);
    }
    if (!mx8("output", V, E, reads, file, head_, err) || !(output_norm_ = small("output_norm", (uint64_t) E, reads, file, err)) ||
        !(readout_ = small("readout", kStreams, reads, file, err)))
        return fail(err);

    const GdpShape& gs = g.gdp;
    int n_gdp = 0, n_sdsa = 0;
    blocks_.assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w = blocks_[i];
        w.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (w.b.kind == Kind::Mlp) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !mx8(b + "ffn_up", g.n_ff, E, reads, file, w.up, err) || !mx8(b + "ffn_down", E, g.n_ff, reads, file, w.down, err))
                return fail(err);
            continue;
        }
        if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(b, "attn", reads, file, w.attn, err)) return fail(err);
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            GdpWeights& d = w.gdp;
            const int64_t in_rows = gs.conv_cols() + gs.out_cols();
            if (!mx8(b + "gdp_in", in_rows, E, reads, file, d.in, err) || !mx8(b + "gdp_out", E, gs.out_cols(), reads, file, d.out, err) ||
                !bf16(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, reads, file, d.ab, err) ||
                !(d.conv = S("gdp_conv", (uint64_t) gs.conv_cols() * gs.conv)) || !(d.a_log = S("gdp_a_log", (uint64_t) gs.heads)) ||
                !(d.dt_bias = S("gdp_dt_bias", (uint64_t) gs.heads)) || !(d.norm = S("gdp_norm", (uint64_t) gs.out_cols())))
                return fail(err);
        } else {
            w.state = n_sdsa++;
            if (!sdsa(b, reads, file, w.sdsa, err)) return fail(err);
        }
        if (w.b.moe >= 0) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !(w.moe.read = S("moe_read", kStreams)) || !moe(b, w.b.moe, reads, file, w.moe, err))
                return fail(err);
        }
    }
    // the MTP block: drafts with --spec 2 or more
    if (g.mtp_layers > 0 && req.spec >= 2) {
        MtpWeights& m = mtp_w_;
        const std::string b = "mtp.";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (!(m.enorm = S("enorm", (uint64_t) E)) || !(m.hnorm = S("hnorm", (uint64_t) E)) || !(m.norm = S("norm", (uint64_t) E)) ||
            !(m.attn_norm = S("attn_norm", (uint64_t) E)) || !(m.ffn_norm = S("ffn_norm", (uint64_t) E)) ||
            !mx8(b + "eh_proj", E, 2 * E, reads, file, m.eh, err) || !sdsa(b, reads, file, m.sdsa, err) ||
            !moe(b, g.n_moe, reads, file, m.moe, err))
            return fail(err);
        mtp_ = true;

    }
    if (req.vision) {
        if (!g.vision || !req.mmproj.empty()) return fail("vision requires the embedded Pixtral encoder");
        if (req.spec>1) return fail("image input requires --spec 0");
        struct File {
            int fd;
            ~File(){ if(fd>=0) platform::close_fd(fd); }
        } f{platform::open_fd_utf8(path)};
        if (f.fd<0 || !encoder.stage(pack_,f.fd,err)) return fail("vision: "+err);
        log::info("granite mistral5","Pixtral: %zu MiB pinned, up to %zu MiB scratch",encoder.weights_bytes()>>20,encoder.region_bytes()>>20);
    }
    place(reads, file, req.vram_reserve_mib);
    return {};
} catch (const std::exception& e) { return {model::Status::Error,e.what()}; }

model::Result Mistral5Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) try {
    sessions.push_back(make_session(*this));
    return {};
} catch (const std::exception& e) { return {model::Status::Error,e.what()}; }

void* Mistral5Model::Card::alloc(size_t n) {
    void* p;
    check(cudaMalloc(&p,std::max<size_t>(1,n)));
    allocations.push_back(p);
    return p;
}
Mistral5Model::Card::~Card() {
    if (id < 0) return;
    cudaSetDevice(id);
    if (stream) cudaStreamSynchronize(stream);
    for (auto p:allocations) cudaFree(p);
    if (ready) cudaEventDestroy(ready);
    if (stream) cudaStreamDestroy(stream);
}
void* Mistral5Model::pin(size_t bytes) {
    void* p;
    check(cudaHostAlloc(&p,bytes,cudaHostAllocPortable|cudaHostAllocMapped));
    pinned.push_back(p);
    return p;
}
Mistral5Model::~Mistral5Model() {
    for(auto& c: cards) if(c.stream) {cudaSetDevice(c.id);cudaStreamSynchronize(c.stream);}
    for(auto p:pinned) cudaFreeHost(p);
}

void Mistral5Model::place(core::LoadPlan& reads, int file, int reserve) {
    constexpr size_t MiB = 1<<20;
    const auto& layers=pack_.experts;
    size_t budget[2], host=0;
    for(int i:{1,0}) {
        check(cudaSetDevice(cards[i].id));
        size_t free,total;
        check(cudaMemGetInfo(&free,&total));
        size_t need=(i ? 384 : 800)*MiB + std::max(reserve,256)*MiB;
        if(!i) need+=encoder.region_bytes()+ctx_*(672*(8+mtp_)+4*kChunk);
        if(free<=need) throw std::runtime_error("insufficient space for session and KV");
        budget[i]=free-need;
    }
    // Peer assigns whole experts. TP partitions up by row and down by blocks of columns.
    std::vector<unsigned long long> table[2];
    for(auto& t:table)t.resize(layers.size()*512);
    std::vector<uint8_t> buf,part;
    std::string err;
    if(tp_) { buf.resize(16*layers.front().blob_bytes);part.resize(buf.size()/2); }
    for(size_t l=0;l<layers.size();++l) {
        const auto& layer=layers[l];
        size_t unit=layer.blob_bytes/(tp_?2:1);
        const int n0=tp_?512:std::min<int>(256,budget[0]/((layers.size()-l)*unit));
        for(int i:{0,1}) {
            auto& c=cards[i];
            check(cudaSetDevice(c.id));
            const int base=tp_||!i?0:n0, count=tp_?512:i?512-n0:n0;
            const int on=std::min<int>(count,budget[i]/((layers.size()-l)*unit));
            for(int start=0;start<count;) {
                const bool gpu=start<on;
                int n=(gpu?on:count)-start;
                size_t bytes=n*unit;
                auto* dest=(uint8_t*)(gpu?c.alloc(bytes):pin(bytes));
                if(gpu){c.bytes+=bytes; budget[i]-=bytes;} else host+=bytes;
                for(int j=0;j<n;++j)table[i][l*512+base+start+j]=(unsigned long long)(dest+j*unit);
                const auto off=layer.offset+(base+start)*layer.blob_bytes;
                if(!tp_) {
                    core::LoadItem item;
                    item.file=file;item.off=pack_.experts_range.offset+off;item.bytes=bytes;
                    if(gpu){item.dev=dest;item.device=c.id;}else item.host=dest;
                    reads.add(item);
                } else {
                    buf.resize(32*unit); part.resize(16*unit);
                    for(int b=0;b<n;b+=16) {
                        const int batch=std::min(16,n-b);
                        if(!core::read_range_at(pack_.experts_range,off+2*unit*b,buf.data(),2*unit*batch,err))
                            throw std::runtime_error(err);
                        for(int j=0;j<batch;++j) {
                            auto* src=buf.data()+2*unit*j;
                            auto* dst=part.data()+unit*j;
                            std::memcpy(dst,src+i*unit/2,unit/2);
                            const auto pitch=unit/768;
                            for(int row=0;row<768;++row)
                                std::memcpy(dst+unit/2+row*pitch/2,src+unit+row*pitch+i*pitch/2,pitch/2);
                        }
                        if(gpu)check(cudaMemcpy(dest+b*unit,part.data(),batch*unit,cudaMemcpyHostToDevice));
                        else std::memcpy(dest+b*unit,part.data(),batch*unit);
                    }
                }
                start+=n;
            }
        }
    }
    for(int i:{1,0}) {
        auto& c=cards[i];check(cudaSetDevice(c.id));
        size_t bytes=table[i].size()*8;
        c.table=(unsigned long long*)c.alloc(bytes);
        check(cudaMemcpy(c.table,table[i].data(),bytes,cudaMemcpyHostToDevice));
    }
    log::info("granite mistral5","%s experts: %zu + %zu MiB device, %zu MiB mapped host",tp_?"tp":"peer",
              cards[0].bytes/MiB,cards[1].bytes/MiB,host/MiB);
}
} // namespace granite::models::mistral5
