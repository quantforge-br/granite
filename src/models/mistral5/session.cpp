#include "models/mistral5/model.hpp"
#include "granite/core/checkpoint_regions.hpp"
#include "granite/core/conversation_cache.hpp"
#include "granite/core/diag.hpp"
#include "granite/core/stage_clock.hpp"
#include "granite/kernels/bf16_gemv.hpp"
#include "granite/kernels/expert_plan.hpp"
#include "granite/kernels/iq_kernels.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/kernels/router.hpp"
#include "granite/kernels/row_norm.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/log.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>

namespace granite::models::mistral5 {
namespace bk = granite::kernels;
namespace {
using model::Result;
using model::Status;
constexpr int E=3072,L=768,K=10,NE=512,F=4096,P=kChunk*K;
using Card=Mistral5Model::Card;
// --profile: the stages a forward's stamps close on each card. A wait stage holds the time a card's stream stands
// still for the other card.
enum Stage {
    kEmbed,kStep,kRouter,kLatDown,kMixIn,kGdp,kIdx,kAttend,kMixOut,kMlpUp,kMlpDown,kExperts,kPeerWait,kCombine,kHead,
    kXferIn,kXferOut,kStages
};
const std::vector<std::string> kStageNames{"embed","step","router","lat-down","mixer-in","gdp","indexer","attend",
    "mixer-out","mlp-up","mlp-down","experts","peer-wait","combine","head","xfer-in","xfer-out"};
const std::vector<bool> kStageWaits{false,false,false,false,false,false,false,false,false,false,false,false,true,false,
    false,false,false};
constexpr int kStamps=2048,kDecodeEvery=200,kChunkEvery=16;

struct Experts {
    float *lat,*hidden,*out;
    void *xq,*hq;
    unsigned long long* ptr;
    int *ids,*start,*ng,*dst,*tok;
    void init(Card& c) {
        lat=(float*)c.alloc(kChunk*L*4);
        hidden=(float*)c.alloc(P*F*4);
        out=(float*)c.alloc(P*L*4);
        hq=c.alloc(P*F/32*36);
        xq=c.alloc(kChunk*L/32*36);
        ptr=(unsigned long long*)c.alloc(NE*8);
        ids=(int*)c.alloc(P*4);
        start=(int*)c.alloc((P+2)*4);
        ng=(int*)c.alloc(4);
        dst=(int*)c.alloc(P*4);
        tok=(int*)c.alloc(P*4);
    }
    void run(Card& c,int layer,int type,int rows,float cap,bool tp) {
        const int pairs=rows*K;
        auto st=c.stream;
        if(!tp) check(cudaMemsetAsync(out,0,pairs*L*4,st));
        bk::native_quantize_q8_1(lat,xq,L,rows,st);
        bk::moe_plan(ids,rows,K,NE,c.table+layer*NE,ptr,start,ng,dst,tok,st);
        auto layout=bk::native_expert_layout(type,type,L,tp?F/2:F);
        bk::native_gateless(layout,ptr,start,ng,dst,tok,std::min(pairs,NE),pairs,xq,hidden,hq,out,cap,st);
    }
};

class Session final:public model::ModelSession {
    Mistral5Model& m;
    const Geometry& g;
    Card &a,&b;
    cudaStream_t st;
    Experts local,peer;
    float *remote,*combined,*latn,*routed,*rw,*rlog;
    float *streams,*xa,*xr,*xf,*upd,*ff,*hn,*proj,*conv,*ab,*go,*gn;
    float *states,*cst,*kw,*xln,*iq,*qf,*qw,*scores,*att;
    int *sel,*tokens,*pos,*picks;
    std::vector<SdsaCache> caches;
    void *top_scr,*att_scr,*xq;
    uint8_t* cells;
    size_t state_bytes,conv_bytes,cell_stride;
    float *logits,*bias,*mask,*lp;
    int *history=nullptr;
    size_t history_cap=0;
    int hist_len=0,heads=0;
    int64_t at=0;
    bk::SamplerParams sampling;
    bool biased=false;
    std::vector<int> staging;
    core::StageClock clocks[2];   // decode windows, prompt chunks
    core::StageClock* clock=nullptr;
    void mark(int stage){if(clock)clock->stamp(0,stage,st);}
    void mark_peer(int stage){if(clock)clock->stamp(1,stage,b.stream);}
    float* floats(size_t count){return (float*)a.alloc(count*4);}
    float* rows(int width){return floats(kChunk*width);}
    void mx(const Mx8& w,const float* x,int n,float* y) {
        bk::native_quantize_q8_1(x,xq,w.K,n,st);
        bk::native_mxfp8_mmvq(w.w,xq,y,w.K,w.rows,n,st);
    }
    void bf(const Bf16& w,const float* x,int n,float* y) {
        for(int i=0;i<n;i+=8)
            bk::bf16_gemv_fp32_mmvf_multi(x+i*w.K,w.K,w.w,y+i*w.rows,w.rows,w.K,w.rows,std::min(8,n-i),st);
    }
    void gdp(const BlockWeights& w,int n) {
        const auto& d=w.gdp;
        const auto& s=g.gdp;
        const int cc=s.conv_cols(),ld=d.in.rows;
        float* state=states+w.state*s.heads*kGdpV*kGdpK;
        float* history=cst+w.state*(s.conv-1)*cc;
        mx(d.in,xa,n,proj);
        mark(kMixIn);
        bf(d.ab,xa,n,ab);
        gdp_conv_prep(proj,ld,d.conv,history,n,s,conv,nullptr,ab,d.ab.rows,d.a_log,d.dt_bias,st);
        gdp_conv_commit(proj,ld,0,history,1,n,s,st);
        gdp_scan(conv,ab,d.ab.rows,state,state,n,s,go,st);
        gdp_gate_norm(go,proj+cc,ld,d.norm,g.rms_eps,n,s,gn,nullptr,st);
        mark(kGdp);
        mx(d.out,gn,n,upd);
        mark(kMixOut);
    }
    void sdsa(const SdsaWeights& w,const SdsaCache& c,int n,int keys) {
        const int qd=g.n_head*g.head_dim,ld=w.qkv.rows;
        mx(w.qkv,xa,n,proj);
        mark(kMixIn);
        bf(w.idx_kw,xa,n,kw);
        bk::layernorm_rows(xa,w.q_norm,w.q_norm_b,n,E,g.idx_eps,xln,st);
        mx(w.idx_q,xln,n,iq);
        kv_store(proj+qd,proj+qd+g.head_dim,ld,pos,n,c,st);
        idx_prepare(iq,kw,w.idx_kw.rows,w.k_norm,w.k_norm_b,g.idx_eps,pos,n,g.idx_heads,
                    1.f/std::sqrt(float(g.idx_dim*g.idx_heads)),c,qf,qw,st);
        idx_scores(qf,qw,pos,n,g.idx_heads,g.top_k,c,keys,scores,keys,st);
        idx_topk(scores,keys,pos,n,g.top_k,keys,sel,top_scr,st);
        mark(kIdx);
        if(n<=kRows) sdsa_attend(proj,ld,pos,sel,n,g.n_head,g.top_k,1.f/16,c,keys,att_scr,att,st);
        else sdsa_attend_rows(proj,ld,pos,sel,n,g.n_head,g.top_k,1.f/16,c,att,st);
        mark(kAttend);
        mx(w.out,att,n,upd);
        mark(kMixOut);
    }
    // Transfer only the choices and latent rows, then merge in router order.
    void route(const MoeWeights& w,int n) {
        bk::RouterArgs ra{NE,E,K,g.routed_scale,bk::RouterGate::Sigmoid};
        bf(w.router,xr,n,rlog);
        bk::router_select(rlog,w.bias,n,ra,local.ids,rw,st);
        mark(kRouter);
        bf(w.lat_down,xr,n,local.lat);
        mark(kLatDown);
        const int type=m.pack_.experts[w.layer].gu_type;
        check(cudaEventRecord(a.ready,st));
        check(cudaSetDevice(b.id));
        check(cudaStreamWaitEvent(b.stream,a.ready));
        mark_peer(kPeerWait);
        check(cudaMemcpyPeerAsync(peer.ids,b.id,local.ids,a.id,n*K*4,b.stream));
        check(cudaMemcpyPeerAsync(peer.lat,b.id,local.lat,a.id,n*L*4,b.stream));
        mark_peer(kXferIn);
        peer.run(b,w.layer,type,n,g.clamp,m.tp_);
        mark_peer(kExperts);
        check(cudaMemcpyPeerAsync(remote,a.id,peer.out,b.id,n*K*L*4,b.stream));
        mark_peer(kXferOut);
        check(cudaEventRecord(b.ready,b.stream));
        check(cudaSetDevice(a.id));
        local.run(a,w.layer,type,n,g.clamp,m.tp_);
        mark(kExperts);
    }
    void finish(const MoeWeights& w,int n) {
        check(cudaStreamWaitEvent(st,b.ready));
        mark(kPeerWait);
        add(local.out,remote,combined,n*K*L,st);
        latent_combine(combined,rw,n,K,L,w.lat_norm,g.rms_eps,latn,st);
        bf(w.lat_up,latn,n,routed);
        mark(kCombine);
    }
    void mlp(const Mx8& up,const Mx8& down,int n) {
        mx(up,xf,n,ff);
        relu2(ff,ff,n*up.rows,g.clamp,st);
        mark(kMlpUp);
        mx(down,ff,n,upd);
        mark(kMlpDown);
    }
    void forward(const int* ids,int n,int head,const float* image=nullptr) {
        clock=clocks[n>kRows].on()?&clocks[n>kRows]:nullptr;
        if(clock){
            clock->record(n);
            check(cudaSetDevice(b.id));
            mark_peer(-1);
            check(cudaSetDevice(a.id));
            mark(-1);
        }
        staging.resize(2*n);
        std::copy_n(ids,n,staging.begin());
        std::iota(staging.begin()+n,staging.end(),int(at));
        check(cudaMemcpyAsync(tokens,staging.data(),n*4,cudaMemcpyHostToDevice,st));
        check(cudaMemcpyAsync(pos,staging.data()+n,n*4,cudaMemcpyHostToDevice,st));
        if(image) {
            check(cudaMemcpyAsync(xa,image,n*E*4,cudaMemcpyHostToDevice,st));
            replicate_streams(xa,n,E,streams,st);
        } else embed_streams(m.embd_dev_,tokens,n,E,streams,st);
        mark(kEmbed);
        Ports pending{};
        bool dual=false;
        auto step=[&](StreamRead x,StreamRead y={}) {
            StreamRead rd[]={x,y};
            stream_step(streams,pending.write?upd:nullptr,dual?routed:nullptr,pending.write,pending.retain,
                        g.max_forget,rd,y.out?2:1,g.rms_eps,n,E,st);
            dual=false;
            mark(kStep);
        };
        for(const auto& w:m.blocks_) {
            if(w.b.kind==Kind::Mlp) {
                step({w.ffn.read,w.ffn_norm,xf});
                mlp(w.up,w.down,n);
                pending=w.ffn;
                continue;
            }
            const auto& r=w.moe;
            if(r.layer>=0){
                step({r.read,r.norm,xr},{w.attn.read,w.attn_norm,xa});
                route(r,n);
            } else step({w.attn.read,w.attn_norm,xa});
            if(w.b.kind==Kind::Gdp) gdp(w,n);
            else sdsa(w.sdsa,caches[w.state],n,at+n);
            pending=w.attn;
            if(r.layer<0)continue;
            step({w.ffn.read,w.ffn_norm,xf});
            mlp(r.sh_up,r.sh_down,n);
            finish(r,n);
            pending=w.ffn;
            dual=true;
        }
        step({m.readout_,m.output_norm_,hn});
        if(head) mx(m.head_,hn+(n-head)*E,head,logits);
        mark(kHead);
        heads=head;
        at+=n;
        check(cudaStreamSynchronize(st));
        if(clock) clock->collect(n,n,"granite mistral5",n>kRows?kChunkEvery:kDecodeEvery);
    }
public:
    explicit Session(Mistral5Model& model):m(model),g(m.pack_.geo),a(m.cards[0]),b(m.cards[1]),st(a.stream) {
        check(cudaSetDevice(b.id));peer.init(b);
        check(cudaSetDevice(a.id));local.init(a);
        remote=rows(K*L);combined=rows(K*L);latn=rows(L);routed=rows(E);rw=rows(K);rlog=rows(NE);
        streams=rows(3*E);xa=rows(E);xr=rows(E);xf=rows(E);upd=rows(E);
        ff=rows(32768);hn=rows(E);proj=rows(18432);conv=rows(g.gdp.conv_cols());
        ab=rows(96);go=rows(1536);gn=rows(1536);kw=rows(144);xln=rows(E);
        iq=rows(512);qf=rows(512);qw=rows(4);scores=rows(m.ctx_);att=rows(4096);
        sel=(int*)a.alloc(kChunk*g.top_k*4);tokens=(int*)a.alloc(kChunk*4);pos=(int*)a.alloc(kChunk*4);
        picks=(int*)a.alloc(kRows*4);
        top_scr=a.alloc(idx_topk_scratch_bytes(kChunk,g.top_k,m.ctx_));
        att_scr=a.alloc(attn_scratch_bytes(kRows,g.n_head,g.top_k,m.ctx_));
        xq=a.alloc(kChunk*32768/32*36);
        state_bytes=g.gdp_layers()*g.gdp.heads*kGdpV*kGdpK*4;
        conv_bytes=g.gdp_layers()*(g.gdp.conv-1)*g.gdp.conv_cols()*4;
        states=(float*)a.alloc(state_bytes);
        cst=(float*)a.alloc(conv_bytes);
        cell_stride=672*(g.sdsa_layers()+m.mtp_);
        cells=(uint8_t*)a.alloc(cell_stride*m.ctx_);
        for(int j=0;j<g.sdsa_layers()+m.mtp_;++j) {
            auto* p=cells+j*672;
            caches.push_back({p,p+kv_row_bytes(m.kv_),m.kv_,(int64_t)cell_stride});
        }
        logits=floats(kRows*g.n_vocab);
        bias=floats(g.n_vocab);mask=floats(g.n_vocab);
        lp=floats(bk::row_logprobs_scratch_floats(kRows,g.n_vocab)+kRows*bk::kLogprobStride);
        if(core::diagnostics().profile) {
            std::string err;
            for(auto& c:clocks) if(!c.init({a.id,b.id},kStageNames,kStageWaits,kStamps,err)) throw std::runtime_error(err);
        }
    }
    ~Session() override {
        for(auto& c:clocks) if(c.on()) c.report("granite mistral5");
    }
    Result begin(const int* ids,int n,int64_t p) {
        if(!ids || p<0 || n<=0 || p>m.ctx_-n)return {Status::Refused,"invalid token range or context exhausted"};
        if(std::any_of(ids,ids+n,[&](int t){return t<0||t>=g.n_vocab;}))return {Status::Refused,"invalid token id"};
        check(cudaSetDevice(a.id));
        if(!p) {
            check(cudaMemsetAsync(states,0,state_bytes,st));
            check(cudaMemsetAsync(cst,0,conv_bytes,st));
            at=0;
        }
        if(at!=p)return {Status::Refused,"restore the recurrent state before changing position"};
        return {};
    }
    Result encode_image(const uint8_t* data,size_t bytes,std::vector<float>& out,int& n,model::ImageGrid& grid) override try {
        if(!m.encoder.staged())return {Status::Refused,"start mistral5 with --vision for images"};
        check(cudaSetDevice(a.id));
        grid={};
        std::vector<float> brk(E),end(E);
        for(int i=0;i<E;++i){
            brk[i]=std::bit_cast<float>(uint32_t(m.embd_dev_[g.img_break*E+i])<<16);
            end[i]=std::bit_cast<float>(uint32_t(m.embd_dev_[g.img_end*E+i])<<16);
        }
        std::string err;
        if(!m.encoder.encode(data,bytes,brk.data(),end.data(),out,n,err))return {Status::Error,err};
        return {};
    } catch(const std::exception& e){return {Status::Error,e.what()};}
    Result prefill_embeddings(const float* image,int n,int64_t p,model::ImageGrid) override try {
        if(!image||!m.encoder.staged()||n<1||p<0||p>m.ctx_-n)return {Status::Refused,"invalid Pixtral input or context exhausted"};
        const int zero=0;
        if(auto z=begin(&zero,1,p);!z.ok())return z;
        std::vector<int> pads(kChunk,g.img_token);
        for(int i=0;i<n;i+=kChunk)forward(pads.data(),std::min(kChunk,n-i),0,image+i*E);
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result prefill_chunk(const model::PrefillRequest& r) override try {
        if(auto z=begin(r.tokens,r.n_tokens,r.pos);!z.ok())return z;
        for(int i=0;i<r.n_tokens;i+=kChunk){
            int n=std::min(kChunk,r.n_tokens-i);
            forward(r.tokens+i,n,0);
            if(r.progress)r.progress(i+n);
            if(r.stop && r.stop())break;
        }
        return {};
    } catch(const std::exception& e){return {Status::Error,e.what()};}
    Result decode_window(const model::DecodeRequest& r) override try {
        if(auto z=begin(r.tokens,r.n_tokens,r.pos);!z.ok())return z;
        for(int i=0;i<r.n_tokens;i+=kRows) {
            int n=std::min(kRows,r.n_tokens-i);
            const bool last=i+n==r.n_tokens;
            forward(r.tokens+i,n,r.row_tokens?n:last&&(r.next_token||r.logits)?1:0);
            if(!heads)continue;
            sampling=r.sampling?*r.sampling:bk::SamplerParams{};
            if(!r.sampling){sampling.greedy=true;sampling.temperature=0;}
            sampling.counter+=i;
            sampling.logit_bias=biased?bias:nullptr;
            hist_len=r.history?r.history_len:0;
            if(hist_len>0) {
                size_t bytes=(size_t)hist_len*heads*4;
                if(bytes>history_cap){history=(int*)a.alloc(bytes);history_cap=bytes;}
                check(cudaMemcpyAsync(history,r.history+(size_t)i*hist_len,bytes,cudaMemcpyHostToDevice,st));
            }
            bk::sample_tokens(logits,heads,g.n_vocab,hist_len?history:nullptr,hist_len,sampling,picks,st);
            if(r.row_tokens)check(cudaMemcpyAsync(r.row_tokens+i,picks,n*4,cudaMemcpyDeviceToHost,st));
            if(last&&r.next_token)check(cudaMemcpyAsync(r.next_token,picks+heads-1,4,cudaMemcpyDeviceToHost,st));
            if(last&&r.logits)check(cudaMemcpyAsync(r.logits,logits+(heads-1)*g.n_vocab,g.n_vocab*4,cudaMemcpyDeviceToHost,st));
            check(cudaStreamSynchronize(st));
        }
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result set_logit_bias(const float* src) override try {
        biased=src!=nullptr;
        if(src)check(cudaMemcpy(bias,src,g.n_vocab*4,cudaMemcpyHostToDevice));
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result resample_row(int row,const float* src,int32_t& token) override try {
        if(row<0||row>=heads)return {Status::Error,"no logits for row"};
        auto sp=sampling;
        sp.counter+=row;
        if(src){check(cudaMemcpyAsync(mask,src,g.n_vocab*4,cudaMemcpyHostToDevice,st));sp.logit_bias=mask;}
        bk::sample_tokens(logits+row*g.n_vocab,1,g.n_vocab,hist_len?history+row*hist_len:nullptr,hist_len,sp,picks,st);
        check(cudaMemcpyAsync(&token,picks,4,cudaMemcpyDeviceToHost,st));
        check(cudaStreamSynchronize(st));
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result copy_logits(int row,float* out) override try {
        if(row<0||row>=heads)return {Status::Error,"no logits for row"};
        check(cudaMemcpy(out,logits+row*g.n_vocab,g.n_vocab*4,cudaMemcpyDeviceToHost));
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result row_logprobs(int row,int n,const int* ids,int top,float* out) override try {
        if(row<0||n<1||row+n>heads||top<0||top>bk::kLogprobMaxTop)return {Status::Error,"invalid logprob range"};
        check(cudaMemcpyAsync(picks,ids,n*4,cudaMemcpyHostToDevice,st));
        auto* dest=lp+bk::row_logprobs_scratch_floats(n,g.n_vocab);
        bk::row_logprobs(logits+row*g.n_vocab,n,g.n_vocab,picks,top,dest,lp,st);
        check(cudaMemcpyAsync(out,dest,n*bk::kLogprobStride*4,cudaMemcpyDeviceToHost,st));
        check(cudaStreamSynchronize(st));
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    size_t running_bytes()const override{return state_bytes+conv_bytes;}
    Result running_state(int64_t p,bool save,core::RunningState& r) override {
        if(p<0||p>m.ctx_||(save&&p!=at))return {Status::Error,"invalid checkpoint position"};
        r.regions={{states,state_bytes},{cst,conv_bytes}};
        r.stream=st;
        return {};
    }
    Result running_restored(int64_t p,const uint8_t*)override{at=p;heads=0;return {};}
    size_t cells_bytes(int64_t p)const override{return p*cell_stride;}
    Result save_cells(std::vector<core::ConversationKv>& kv,int64_t p) override {
        if(p<0||p>at)return {Status::Error,"invalid cache position"};
        kv.clear();kv.emplace_back();
        auto& k=kv.back();
        k.format=550+int(m.kv_);k.cells=p;k.page_size=1;k.head_dim=cell_stride;
        k.k.resize_for_overwrite(cells_bytes(p));
        if(!k.k.visit(0,k.k.size(),[&](auto* out,size_t n,size_t off){
            return cudaMemcpy(out,cells+off,n,cudaMemcpyDeviceToHost)==cudaSuccess;
        }))return {Status::Error,"cache save failed"};
        return {};
    }
    Result restore_cells(const std::vector<core::ConversationKv>& kv,int64_t p) override {
        if(p<0||p>m.ctx_||kv.size()!=1||kv[0].format!=550+int(m.kv_)||kv[0].cells!=p||
            kv[0].head_dim!=int64_t(cell_stride)||kv[0].k.size()<cells_bytes(p))return {Status::Error,"incompatible cache"};
        if(!kv[0].k.visit(0,cells_bytes(p),[&](auto* in,size_t n,size_t off){
            return cudaMemcpy(cells+off,in,n,cudaMemcpyHostToDevice)==cudaSuccess;
        }))return {Status::Error,"cache restore failed"};
        return {};
    }
    int64_t kv_bytes()const override{return running_bytes()+cells_bytes(m.ctx_);}
};
}
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& m){return std::make_unique<Session>(m);}
} // namespace granite::models::mistral5
