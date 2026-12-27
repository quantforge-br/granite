// src/models/mistral5/session.cpp - a Mistral 5 conversation on two cards in tensor parallel.
//
// Each card runs every block on the same rows with its own state: the residual streams, the router, the projection into
// the latent, the indexer and the attention's caches whole (so both select the same experts and keys), and its share of
// the rest (model.hpp Card). A projection back to the streams and the experts' weighted latent sum are each card's part
// of the rows, and what reads them adds the two, each rounded to FP16, so both cards hold the same bits of the streams. A
// window's parts cross inside the kernel that reads them (share); a prompt chunk's are written as FP16 and copied to the
// other card (exchange), a longer prompt in two waves of rows so that a card computes while the other wave's rows cross.
// Each card scores its half of the vocabulary into the first card's logits; the draws are the first card's.
//
// A block's routed experts run beside its mixer on a stream of their own (Card::routed), from the read that makes both their
// inputs until the shared expert's rows have been computed; the next read adds what they made.
//
// A start with a drafter (dflash2.hpp) runs windows of drafts: the drafter reads the first card's rows of a forward, a
// decode window all of them and a prompt the last ones a block can reach. A window leaves the DeltaProduct states it starts
// from as they are and keeps each layer's projected rows, so the rows kept of it run again from there without a forward.
#include "models/mistral5/model.hpp"
#include "models/mistral5/cell_image.hpp"
#include "models/mistral5/dflash2.hpp"
#include "granite/models/mistral5/basinkv.hpp"
#include "granite/platform/memory.hpp"
#include "granite/core/card_pair.hpp"
#include "granite/core/checkpoint_regions.hpp"
#include "granite/core/conversation_cache.hpp"
#include "granite/core/diag.hpp"
#include "granite/core/graph.hpp"
#include "granite/core/stage_clock.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/pair_sum.hpp"
#include "granite/kernels/router.hpp"
#include "granite/kernels/row_norm.hpp"
#include "granite/kernels/sampler.hpp"
#include "granite/log.hpp"
#include "granite/model/batch_window.hpp"
#include "granite/program/expert_spill.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <numeric>
#include <set>

namespace granite::models::mistral5 {
namespace bk = granite::kernels;
namespace {
using model::Result;
using model::Status;
constexpr int E=3072,L=768,K=10,NE=512,F=4096,kMost=2*kChunk,P=kMost*K;   // kMost: a forward's rows
using Card=Mistral5Model::Card;
// --profile: the stages a forward's stamps close on each card. A wait stage holds the time a card's stream stands
// still for the other card.
enum Stage {
    kEmbed,kStep,kRouter,kExperts,kCombine,kMixIn,kGdp,kIdx,kAttend,kMixOut,kMlpUp,kMlpDown,kExchange,kHead,kStages
};
const std::vector<std::string> kStageNames{"embed","step","router","experts","combine","mixer-in","gdp","indexer",
    "attend","mixer-out","mlp-up","mlp-down","exchange","head"};
const std::vector<bool> kStageWaits{false,false,false,false,false,false,false,false,false,false,false,false,true,false};
constexpr int kStamps=2048,kDecodeEvery=200,kChunkEvery=16;

// A card's buffers that only a forward writes and reads: one allocation carved in order, so that between forwards the
// whole of it can be lent (encode_image). A pass with no base sizes it.
struct Work {
    uint8_t* base=nullptr;
    size_t bytes=0;
    void* take(size_t n){void* p=base?base+bytes:nullptr;bytes+=(n+4095)&~size_t(4095);return p;}
};

// Room for `rows` rows of `width` int8 activations.
I8Rows i8(Work& w,size_t rows,int width) {
    return {(uint32_t*)w.take(rows*width),(float*)w.take(rows*(width/128)*4)};
}

struct Experts {
    float *lat,*out;
    I8Rows x8,h8;
    unsigned long long* ptr;
    int *ids,*start,*ng,*dst,*tok;
    // A call's buffers.
    void carve(Work& w,bool tp) {
        lat=(float*)w.take(kMost*L*4);
        out=(float*)w.take(P*L*4);
        x8=i8(w,kMost,L);
        h8=i8(w,P,tp?F/2:F);
        ptr=(unsigned long long*)w.take(NE*8);
        ids=(int*)w.take(P*4);
        start=(int*)w.take((P+2)*4);
        ng=(int*)w.take(4);
        dst=(int*)w.take(P*4);
        tok=(int*)w.take(P*4);
    }
    // The card's part of every chosen expert: a row a (row, slot) pair, zero where the card holds none of the expert.
    void run(Card& c,const ExpertLayer& formats,int layer,int rows,float cap,bool tp,cudaStream_t st) {
        const int pairs=rows*K;
        if(!tp) check(cudaMemsetAsync(out,0,pairs*L*4,st));
        moe_plan(ids,rows,K,NE,c.table+layer*NE,ptr,start,ng,dst,tok,st);
        i8_rows(lat,x8,rows,L,st);
        ExpertRun r;
        r.ptr=ptr;r.start=start;r.n_groups=ng;r.tok=tok;r.dst=dst;
        r.groups=std::min(pairs,NE);r.entries=pairs;r.n_embd=L;r.n_ff=tp?F/2:F;r.cap=cap;
        r.up_type=formats.up_type;r.down_type=formats.down_type;
        expert_rows(r,x8,h8,out,st);
    }
};

// A card's side of the conversation: its buffers and its share of the state.
struct Lane {
    Card* c=nullptr;
    cudaStream_t st=nullptr;
    Experts ex;
    Work work;   // the forward's buffers: the experts' and the lane's rows, halves and scratch
    float *streams,*xa,*upd,*routed,*ff,*proj,*ab,*go;
    void* blocks;   // gdp_prompt's
    uint16_t *xab,*xrb,*hnb;   // activations their producers leave as BF16
    I8Rows xai,hni;            // the same rows as int8
    Act xf,ffa,gna,xba;        // a product's activations, in the form its matrix takes
    float *states[2],*hist[2];   // the DeltaProduct's states and convolution histories: Session::now names the present ones
    float *win,*wab;             // the last window's rows of every DeltaProduct layer: as projected, their decay and step inputs
    float *kw,*xln,*iq,*qf,*qw,*scores,*att,*rw,*rlog,*logits;
    uint16_t *sent[2],*recv[2];   // a wave's update and routed sums as FP16: the card's part and the other card's
    // A window's exchanges, on low-latency words: the sublayers' updates and the routed experts' sums, by the parity of
    // each kind's count.
    enum Kind { kUpdate, kRouted };
    uint32_t* words[2][2];
    unsigned shares[2]={};
    uint16_t* lb;     // the routed sums, normed
    int32_t* lists;   // a window's candidates by span of the vocabulary (sample_part): the first card's hold every list of a row
    int *sel,*tokens,*pos;
    std::vector<SdsaCache> caches;
    BasinKV basin;        // --kv basinkv: the cache rows are its own, and `caches` name them
    int* placed=nullptr;  // where each selected row is on the card
    BasinCount* counts=nullptr;
    void *top_scr,*att_scr;
    uint16_t* xb;
    uint8_t* cells;
    uint8_t* idx_cells;
    // A wave of a prompt call: the rows that live from a block to the next while the card runs the other wave's block.
    struct Wave {
        float* streams;
        int *tokens,*pos;
    } waves[2];
    int wave=0;
    void turn(int w) {
        wave=w;
        streams=waves[w].streams;tokens=waves[w].tokens;pos=waves[w].pos;
    }
    float* rows(int width){return (float*)work.take((size_t)kChunk*width*4);}
    uint16_t* halves(int width){return (uint16_t*)work.take((size_t)kChunk*width*2);}
};
// The pending write of the streams: a block's port (its mixer's or its FFN's), with the routed experts' sum beside an FFN's.
struct Write {
    int block=-1;
    bool ffn=false,routed=false;
};

class Session final:public model::ModelSession {
    Mistral5Model& m;
    const Geometry& g;
    Lane lanes[2];
    Lane& a;          // the first card's: the logits and the draws
    cudaStream_t st;
    core::PairWords words;
    GdpShape gs;      // a card's DeltaProduct heads
    int nh;           // a card's query heads
    size_t state_floats,hist_floats;   // a DeltaProduct layer's
    size_t state_bytes,conv_bytes,cell_stride,idx_layer_stride;
    float *logits,*bias,*mask,*lp;
    int *picks;
    int *history=nullptr;
    size_t history_cap=0;
    int hist_len=0,heads=0;
    int skipped=0;   // the last window's rows before those with logits
    int row_lists=0,list_len=0;   // the lists a row has over both halves of the vocabulary; the entries of the last window's
    int apart=0;                  // the last window's rows whose second half of the logits is on the second card alone
    cudaEvent_t picked=nullptr;   // a window's picks are in host memory
    int64_t at=0;
    int now=0;                   // which of Lane::states and hist is the state at `at`
    int64_t held_at=-1;          // the position the other one is the state of; -1: no droppable row is pending
    bk::SamplerParams sampling;
    bool biased=false;
    std::vector<int> staging;
    std::vector<BasinCount> batch;
    void* history_ram=nullptr;   // --kv basinkv: the rows past the resident positions, one copy for both cards
    std::vector<uint8_t> seen[2];   // --diag-tp-check: a card's bytes read back
    core::StageClock clocks[2];   // decode windows, prompt chunks
    core::StageClock* clock=nullptr;
    std::unique_ptr<Drafter> draft;   // a start that drafts
    int64_t tap_from=0;               // the drafter reads a forward's rows from this position on
    bool window=false;                // the forward's rows are a window's
    bool beside=false;                // its routed experts and its small products run beside the forward, on Card::routed
    int abw=0;                        // a card's decays and betas a row
    int waves=1;                      // the forward's
    bool even=false;                  // a window's exchanges of each kind are even in number, so that it starts from the same words
    // The kernels of a window by its shape (rows, rows with logits, `now`, keys), a graph a card: some 6 MiB of each card's
    // memory, which the driver keeps for the next ones. `direct`: the shapes seen.
    using Shape=std::vector<uint64_t>;
    model::GraphLru<std::array<core::CapturedGraph,2>> graphs{0};
    std::set<Shape> direct;
    bool room=true;                   // for more graphs
    double once=0;                    // ms of the last decode_window that went into graphs
    // Each card in turn, its device current; the first card's is current after.
    template<class Fn> void each(Fn&& f) {
        for(int i:{1,0}){check(cudaSetDevice(lanes[i].c->id));f(lanes[i]);}
    }
    // Launches `body`, a window's work, by replaying its shape's graphs: a kernel starts sooner after the one it waits for than
    // on a stream. A shape's first window runs direct and its second is captured.
    template<class Fn> void replay(const Shape& shape,Fn&& body) {
        std::array<core::CapturedGraph,2>* of=graphs.find(shape);
        if(!of&&room&&!direct.insert(shape).second) {
            const auto from=std::chrono::steady_clock::now();
            of=capture(shape,body);
            once+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-from).count();
        }
        if(!of) return body();
        std::string err;
        each([&](Lane& l){if(!(*of)[l.c->index].launch(l.st,err)) throw std::runtime_error("a window's graph: "+err);});
    }
    // Both cards' graphs of `body` at once; none, and none after them, when the driver has no memory for them.
    template<class Fn> std::array<core::CapturedGraph,2>* capture(const Shape& shape,Fn&& body) {
        std::array<core::CapturedGraph,2> made;
        std::string err;
        const auto on=[&](bool ok){if(!ok) throw std::runtime_error("a window's graph: "+err);};
        try {
            each([&](Lane& l){on(made[l.c->index].begin(l.st,err));});
            body();
            each([&](Lane& l){on(made[l.c->index].close(l.st,err));});
        } catch(...) {
            each([&](Lane& l) {   // of a stream that records nothing: an error, and no graph
                cudaGraph_t dropped=nullptr;
                cudaStreamEndCapture(l.st,&dropped);
                if(dropped) cudaGraphDestroy(dropped);
            });
            throw;
        }
        each([&](Lane& l){room=room&&made[l.c->index].build(err);});
        if(room) return &graphs.insert(shape,std::move(made));
        log::warn("granite mistral5","%s: windows of new shapes run without graphs",err.c_str());
        return nullptr;
    }
    void mark(Lane& l,int stage){if(clock)clock->stamp(l.c->index,stage,l.st);}
    // w's product of x's rows, rounded in the lane's scratch.
    void mx(Lane& l,const Mx& w,const float* x,int n,RowsOut y) {
        round_rows(w,x,l.xba,n,l.st);
        product(w,l.xba,n,y,l.st);
    }
    // xab's rows as w's product takes them.
    static Act mixer_in(const Lane& l,const Mx& w) {
        Act a;
        a.b=l.xab;a.i=l.xai;
        return a.of(w);
    }
    void bf(cudaStream_t stream,const Bf16& w,const uint16_t* x,int n,float* y) {
        bf16_mmv(w.w,x,y,w.K,w.rows,n,stream);
    }
    LlShare share(Lane& l,Lane::Kind kind) {
        const int i=l.c->index,parity=l.shares[kind]++&1;
        return {lanes[1-i].words[kind][parity],l.words[kind][parity],words.of(i).abort};
    }
    // Where the card's part of a sublayer's update goes: a window's rows are summed inside the kernel that reads them, a
    // chunk's once exchange() has brought the other card's part.
    RowsOut update(Lane& l) const{return window?RowsOut(l.upd):RowsOut(l.sent[l.wave]);}
    static HalfShare both(const Lane& l,size_t from=0){return {l.sent[l.wave]+from,l.recv[l.wave]+from};}
    // The card's part of the wave's update, to the other card; with `routed`, its routed sums too, once they are there.
    void exchange(Lane& l,int n,bool routed=false) {
        const Lane& peer=lanes[1-l.c->index];
        const int w=l.wave;
        check(cudaEventRecord(l.c->route_input,l.st));
        check(cudaStreamWaitEvent(l.c->link,l.c->route_input));
        check(cudaStreamWaitEvent(l.c->link,peer.c->taken[w]));
        const auto send=[&](size_t at,size_t count) {
            check(cudaMemcpyPeerAsync(peer.recv[w]+at,peer.c->id,l.sent[w]+at,l.c->id,count*2,l.c->link));
        };
        const size_t rows=(size_t)n;
        if(routed&&beside) {
            send(0,rows*E);
            check(cudaStreamWaitEvent(l.c->link,l.c->route_output[w]));
            send(rows*E,rows*L);
        } else send(0,rows*(routed?E+L:E));
        check(cudaEventRecord(l.c->arrived[w],l.c->link));
    }
    // The kept rows, states and histories from DeltaProduct layer `first` on, from the present ones into the others.
    GdpWindow layer_rows(const Lane& l,int first) const {
        GdpWindow x;
        x.ld=gs.conv_cols()+gs.out_cols();x.ld_ab=abw;x.in_stride=kRows*x.ld;x.ab_stride=kRows*x.ld_ab;
        x.in=l.win+first*x.in_stride;x.ab=l.wab+first*x.ab_stride;
        x.state=l.states[now]+first*state_floats;x.state_out=l.states[!now]+first*state_floats;
        x.hist=l.hist[now]+first*hist_floats;x.hist_out=l.hist[!now]+first*hist_floats;
        x.heads=gs.heads;
        return x;
    }
    // The rows' products with a block's BF16 matrices: the mixer's (its decay and step inputs or the indexer's keys), and the
    // router's and the projection into the latent, which begin route(): all in one launch, or these beside the mixer, whose own
    // is launched first so that it does not wait for a card they fill. The rows are the forward's from r0 on.
    void first_products(Lane& l,const BlockWeights& w,int n,int r0) {
        const bool gdp=w.b.kind==Kind::Gdp;
        const Bf16Part own=gdp?Bf16Part{w.gdp.ab.w,l.xab,window?l.wab+(size_t)w.state*kRows*abw:l.ab,abw}:Bf16Part{w.sdsa.idx_kw.w,l.xab,l.kw,w.sdsa.idx_kw.rows};
        const bool moe=w.b.moe>=0;
        const Bf16Part router=moe?Bf16Part{w.moe.router.w,l.xrb,l.rlog+(size_t)r0*NE,w.moe.router.rows}:Bf16Part{},
                       down=moe?Bf16Part{w.moe.lat_down.w,l.xrb,l.ex.lat+(size_t)r0*L,w.moe.lat_down.rows}:Bf16Part{};
        if(!beside||!moe) {
            const Bf16Part parts[kBf16Parts]={own,router,down};
            bf16_mmv_parts(parts,E,n,l.st);
        } else {
            const cudaStream_t routed=l.c->routed;
            check(cudaEventRecord(l.c->route_input,l.st));
            check(cudaStreamWaitEvent(routed,l.c->route_input));
            bf16_mmv(own.w,own.x,own.y,E,own.rows,n,l.st);
            const Bf16Part parts[kBf16Parts]={router,down};
            bf16_mmv_parts(parts,E,n,routed);
            if(!window) check(cudaEventRecord(l.c->route_read,routed));
        }
        mark(l,kRouter);
    }
    void gdp(Lane& l,const BlockWeights& w,int n) {
        const auto& d=w.gdp;
        const int cc=gs.conv_cols(),ld=d.in.rows;
        float* const in=window?l.win+(size_t)w.state*kRows*ld:l.proj;
        product(d.in,mixer_in(l,d.in),n,in,l.st);
        mark(l,kMixIn);
        if(window) {
            GdpWindow x=layer_rows(l,w.state);
            x.layer[0]={d.conv,d.a_log,d.dt_bias};
            x.rows=n;x.out=l.go;
            gdp_window(x,1,gs,l.st);
        } else {
            float *state=l.states[now]+w.state*state_floats, *history=l.hist[now]+w.state*hist_floats;
            GdpPrompt x;
            x.in=in;x.ab=l.ab;x.ld=ld;x.ld_ab=abw;x.conv=d.conv;x.a_log=d.a_log;x.dt_bias=d.dt_bias;
            x.hist=history;x.state=x.state_out=state;x.out=l.go;
            gdp_prompt(x,n,gs,l.blocks,l.st);
            gdp_conv_commit(in,ld,0,history,1,n,gs,l.st);
        }
        const Act go=l.gna.of(d.out);
        gdp_gate_norm(l.go,in+cc,ld,d.norm,g.rms_eps,n,gs,nullptr,go.b,go.i,l.st);
        mark(l,kGdp);
        product(d.out,go,n,update(l),l.st);
        mark(l,kMixOut);
    }
    // The attention of `n` rows of which some lie past the resident positions: the rows their selection reads come to
    // the card, for as many rows at a time as have room whatever they select.
    void attend_paged(Lane& l,int layer,int64_t ld,int n,int keys) {
        SdsaCache c=l.caches[layer];
        c.kv=l.basin.rows;
        c.cs=(int64_t)kv_row_bytes(c.fmt);
        c.far=nullptr;
        basin_written(l.basin,layer,l.pos,n,l.st);
        if(n<=kRows) {
            basin_gather(l.basin,layer,l.sel,n,l.placed,l.st);
            sdsa_attend(l.proj,ld,l.pos,l.placed,n,nh,g.top_k,1.f/16,c,keys,l.att_scr,l.att,l.st);
            return;
        }
        const bool whole=l.basin.holds(keys);
        if(!whole) {
            batch.resize(n);
            basin_count(l.basin,l.sel,n,l.counts,l.st);
            check(cudaMemcpyAsync(batch.data(),l.counts,n*sizeof(BasinCount),cudaMemcpyDeviceToHost,l.st));
            check(cudaStreamSynchronize(l.st));
        }
        for(int r=0,m=n;r<n;r+=m) {
            if(!whole) m=basin_take(batch.data(),r,n);
            int* at=l.placed+(size_t)r*g.top_k;
            basin_gather(l.basin,layer,l.sel+(size_t)r*g.top_k,m,at,l.st);
            sdsa_attend_rows(l.proj+(size_t)r*ld,ld,l.pos+r,at,m,nh,g.top_k,1.f/16,c,l.att+(size_t)r*nh*g.head_dim,l.st);
        }
    }
    // The keys a window's kernels are launched for, `end` of them there: twice as many at each step, so that few shapes of window
    // come up, and more than the resident ones only when some of them are not. A row reads its own.
    int window_keys(int64_t end) const {
        const BasinKV& b=a.basin;
        const int64_t most=b.host&&!b.paged(end)?b.hot:m.ctx_;
        return (int)std::min<int64_t>(most,std::bit_ceil((uint64_t)std::max<int64_t>(end,g.top_k)));
    }
    int64_t score_floats() const { return kChunk*((std::min<int64_t>(m.ctx_,kScoreKeys)+15)/16*16); }
    void sdsa(Lane& l,const SdsaWeights& w,int layer,int n,int keys) {
        const SdsaCache& c=l.caches[layer];
        const int qd=nh*g.head_dim,ld=w.qkv.rows;
        product(w.qkv,mixer_in(l,w.qkv),n,l.proj,l.st);
        mark(l,kMixIn);
        bk::layernorm_rows(l.xa,w.q_norm,w.q_norm_b,n,E,g.idx_eps,l.xln,l.st);
        mx(l,w.idx_q,l.xln,n,l.iq);
        kv_store(l.proj+qd,l.proj+qd+g.head_dim,ld,l.pos,n,c,l.st);
        idx_prepare(l.iq,l.kw,w.idx_kw.rows,w.k_norm,w.k_norm_b,g.idx_eps,l.pos,n,g.idx_heads,
                    1.f/std::sqrt(float(g.idx_dim*g.idx_heads)),c,l.qf,l.qw,l.st);
        const int64_t row=(keys+15)/16*16;   // a row of scores
        const int slice=(int)std::min<int64_t>(n,score_floats()/row), qd_idx=g.idx_heads*kIdxDim;
        for(int r=0;r<n;r+=slice) {   // rows whose scores over every key fit the scratch
            const int rows=std::min(slice,n-r);
            idx_scores(l.qf+(size_t)r*qd_idx,l.qw+(size_t)r*g.idx_heads,l.pos+r,rows,g.idx_heads,g.top_k,c,keys,l.scores,row,l.st);
            idx_topk(l.scores,row,l.pos+r,rows,g.top_k,keys,l.sel+(size_t)r*g.top_k,l.top_scr,l.st);
        }
        mark(l,kIdx);
        if(l.basin.host&&l.basin.paged(keys)) attend_paged(l,layer,ld,n,keys);
        else if(n<=kRows) sdsa_attend(l.proj,ld,l.pos,l.sel,n,nh,g.top_k,1.f/16,c,keys,l.att_scr,l.att,l.st);
        else sdsa_attend_rows(l.proj,ld,l.pos,l.sel,n,nh,g.top_k,1.f/16,c,l.att,l.st);
        mark(l,kAttend);
        mx(l,w.out,l.att,n,update(l));
        mark(l,kMixOut);
    }
    // The routed experts of the forward's rows, both waves' in one plan: an expert's weights are decoded once for all of them.
    void route(Lane& l,const MoeWeights& w,const int (&from)[3],cudaStream_t stream) {
        const int total=from[waves];
        bk::RouterArgs ra{NE,E,K,g.routed_scale,bk::RouterGate::Sigmoid};
        bk::router_select(l.rlog,w.bias,total,ra,l.ex.ids,l.rw,stream);
        mark(l,kRouter);
        l.ex.run(*l.c,m.pack_.experts[w.layer],w.layer,total,g.clamp,m.tp_,stream);
        // the card's part of a chunk's weighted sums, behind its rows' updates: the shared expert's exchange carries both
        for(int i=0;i<waves&&!window;++i) {
            const int n=from[i+1]-from[i];
            const size_t at=(size_t)from[i]*K;
            latent_sum(l.ex.out+at*L,l.rw+at,n,K,L,l.sent[i]+(size_t)n*E,stream);
            if(beside) check(cudaEventRecord(l.c->route_output[i],stream));
        }
        mark(l,kExperts);
    }
    // A window's routed sum: its kernel waits on the card for the other card's experts, so it is launched once both cards'
    // are. The first launch of a kernel can wait until the card is idle, and between the two it never would be.
    void finish_window(Lane& l,const MoeWeights& w,int n,cudaStream_t stream) {
        latent_norm_window(l.ex.out,l.rw,n,K,L,share(l,Lane::kRouted),w.lat_norm,g.rms_eps,l.lb,stream);
        bf(stream,w.lat_up,l.lb,n,l.routed);
        mark(l,kCombine);
        if(beside) check(cudaEventRecord(l.c->route_output[0],stream));
    }
    // A chunk's routed sum, once both cards' parts of it are in.
    void finish(Lane& l,const MoeWeights& w,int n) {
        latent_norm(both(l,(size_t)n*E),w.lat_norm,g.rms_eps,n,L,l.lb,l.st);
        bf(l.st,w.lat_up,l.lb,n,l.routed);
        mark(l,kCombine);
    }
    void mlp(Lane& l,const Mx& up,const Mx& down,int n) {
        product(up,l.xf,n,l.ff,l.st);
        const Act hidden=l.ffa.of(down);
        relu2(l.ff,nullptr,hidden.b,hidden.i,(int64_t)n*up.rows,g.clamp,l.st);
        mark(l,kMlpUp);
        product(down,hidden,n,update(l),l.st);
        mark(l,kMlpDown);
    }
    // Up to two waves of rows, each a chunk: a card runs a block of one while the exchange of the other's crosses the link.
    // With `lists`, how a window's rows are drawn, the head leaves each half's candidates (sample_part) in place of whole rows.
    // A window with picks ends in decode_window: nothing waits for the cards here.
    void forward(const int* ids,int total,int head,const float* image=nullptr,const bk::SamplerParams* lists=nullptr) {
        clock=clocks[total>kRows].on()?&clocks[total>kRows]:nullptr;
        waves=total>kChunk?2:1;
        const int cut=waves>1?(total/2+15)/16*16:total;
        const int from[3]={0,cut,total};   // its last wave ends at from[waves]
        int n=total;
        window=total<=kRows;   // its exchanges are inside the kernels that read their rows
        // Each wave in turn: both cards' read of the streams (step below), once the wave's last update is in, then the rest of
        // the block, whose exchange waits until the other card has read what it writes over.
        Write pending;
        auto run=[&](auto&& read,auto&& rest) {
            for(int w=0;w<waves;++w) {
                n=from[w+1]-from[w];
                each([&](Lane& l) {
                    l.turn(w);
                    if(pending.block>=0&&!window) {   // the other card's part is here, and the card's own has left
                        for(const Card& c:m.cards) check(cudaStreamWaitEvent(l.st,c.arrived[w]));
                        mark(l,kExchange);
                    }
                    if(pending.routed&&!window) finish(l,l.c->blocks[pending.block].moe,n);
                    read(l);
                });
                each([&](Lane& l){rest(l,from[w]);});
            }
            n=total;
        };
        if(clock) clock->record(n);
        staging.resize(2*n);
        std::copy_n(ids,n,staging.begin());
        std::iota(staging.begin()+n,staging.end(),int(at));
        run([](Lane&){},[&](Lane& l,int r0) {
            mark(l,-1);
            check(cudaMemcpyAsync(l.tokens,staging.data()+r0,n*4,cudaMemcpyHostToDevice,l.st));
            check(cudaMemcpyAsync(l.pos,staging.data()+total+r0,n*4,cudaMemcpyHostToDevice,l.st));
            if(image) {
                check(cudaMemcpyAsync(l.xa,image+(size_t)r0*E,(size_t)n*E*4,cudaMemcpyHostToDevice,l.st));
                replicate_streams(l.xa,n,E,l.streams,l.st);
            } else embed_streams(l.c->embd,l.tokens,n,E,l.streams,l.st);
            mark(l,kEmbed);
        });
        beside=m.tp_&&!clock;
        // the drafter reads the first card's rows from `first` on: the mixers' inputs its slots name, then the head's
        const int first=draft?(int)std::clamp<int64_t>(tap_from-at,0,n):n;
        int mixer=0;
        auto step=[&](Lane& l,StreamRead x,StreamRead y={}) {
            const Ports* port=nullptr;
            if(pending.block>=0) {
                const auto& w=l.c->blocks[pending.block];
                port=pending.ffn?&w.ffn:&w.attn;
            }
            StreamRead rd[]={x,y};
            const int edit_offset = pending.block >= 0 && pending.block < (int) m.edit_.offsets.size()
                                      ? m.edit_.offsets[pending.block] : -1;
            const float* edit = l.c->edit && edit_offset >= 0 ? l.c->edit + edit_offset : nullptr;
            stream_step(l.streams,port&&window?l.upd:nullptr,pending.routed?l.routed:nullptr,port?port->write:nullptr,
                        port?port->retain:nullptr,g.max_forget,rd,y.logit?2:1,g.rms_eps,n,E,l.st,edit,
                        port&&window?share(l,Lane::kUpdate):LlShare{},port&&!window?both(l):HalfShare{});
            if(port&&!window) check(cudaEventRecord(l.c->taken[l.wave],l.st));
            mark(l,kStep);
        };
        const auto readout=[&](Lane& l){step(l,{l.c->readout,l.c->output_norm,nullptr,l.hnb,l.hni});};
        const int keys=window?window_keys(at+n):0;
        const auto blocks=[&] {
            for(int k=0;k<(int)g.blocks.size();++k) {
                const Block& b=g.blocks[k];
                if(b.kind==Kind::Mlp) {
                    run([&](Lane& l) {
                        const auto& w=l.c->blocks[k];
                        const Act in=l.xf.of(w.up);
                        step(l,{w.ffn.read,w.ffn_norm,nullptr,in.b,in.i});
                    },[&](Lane& l,int) {
                        const auto& w=l.c->blocks[k];
                        mlp(l,w.up,w.down,n);
                        if(!window) exchange(l,n);
                    });
                    pending={k,true,false};
                    continue;
                }
                const int mixer_at=mixer++;
                run([&](Lane& l) {
                    const auto& w=l.c->blocks[k];
                    // the sparse attention's indexer also normalizes the read itself
                    const StreamRead mixer{w.attn.read,w.attn_norm,b.kind==Kind::Gdp?nullptr:l.xa,l.xab,l.xai};
                    if(b.moe>=0&&beside&&!window) check(cudaStreamWaitEvent(l.st,l.c->route_read));   // the other wave's rows
                    if(b.moe>=0) step(l,{w.moe.read,w.moe.norm,nullptr,l.xrb},mixer);
                    else step(l,mixer);
                },[&](Lane& l,int r0) {
                    const auto& w=l.c->blocks[k];
                    first_products(l,w,n,r0);
                    if(b.moe>=0&&r0+n==total) route(l,w.moe,from,beside?l.c->routed:l.st);
                    if(const int f=std::max(first-r0,0);f<n&&!l.c->index)
                        if(const int slot=draft->slot_before(mixer_at);slot>=0) draft->tap(slot,l.xab+(size_t)f*E,l.xai.from(f,E),n-f,r0+f-first);
                    if(b.kind==Kind::Gdp) gdp(l,w,n);
                    else sdsa(l,w.sdsa,w.state,n,window?keys:at+r0+n);
                    if(!window) exchange(l,n);
                });
                pending={k,false,false};
                if(b.moe<0) continue;
                if(window) each([&](Lane& l){finish_window(l,l.c->blocks[k].moe,n,beside?l.c->routed:l.st);});
                run([&](Lane& l) {
                    const auto& w=l.c->blocks[k];
                    const Act in=l.xf.of(w.moe.sh_up);
                    step(l,{w.ffn.read,w.ffn_norm,nullptr,in.b,in.i});
                },[&](Lane& l,int) {
                    const auto& w=l.c->blocks[k];
                    mlp(l,w.moe.sh_up,w.moe.sh_down,n);
                    if(!window) exchange(l,n,true);
                    else if(beside) check(cudaStreamWaitEvent(l.st,l.c->route_output[0]));
                });
                pending={k,true,true};
            }
            if(window) run(readout,[&](Lane& l,int) {
                if(!head) return;
                Act last;
                last.b=l.hnb+(size_t)(n-head)*E;last.i=l.hni.from(n-head,E);
                product(l.c->head,last,head,l.logits,l.st,l.c->index?g.n_vocab/2:g.n_vocab);
            });
        };
        if(window&&head&&beside&&even) replay({(uint64_t)n,(uint64_t)head,(uint64_t)now,(uint64_t)keys},blocks);
        else blocks();
        // the second card's half of the vocabulary lands in the first card's logits before the first card's stream ends, or its
        // lists in the first card's
        const int64_t V=g.n_vocab,half=V/2;
        const int own=bk::sampler_part_lists(int(V-half));   // the second card's lists, after the first's
        list_len=lists?bk::sampler_part_entries(*lists,(int)V):0;
        const size_t entry=(size_t)list_len*8;   // a list's bytes
        run([&](Lane& l){if(!window) readout(l);},[&](Lane& l,int r0) {
            if(head) {
                if(lists) {
                    if(l.c->index) bk::sample_part(l.logits,half,head,int(V-half),(int)half,(int)V,*lists,l.lists,own,0,l.st);
                    else bk::sample_part(l.logits,V,head,(int)half,0,(int)V,*lists,l.lists,row_lists,0,l.st);
                }
                if(l.c->index) {
                    if(lists) check(cudaMemcpy2DAsync(a.lists+(size_t)(row_lists-own)*list_len*2,row_lists*entry,l.lists,own*entry,own*entry,head,
                                                      cudaMemcpyDefault,l.st));
                    else check(cudaMemcpy2DAsync(logits+half,V*4,l.logits,half*4,half*4,head,cudaMemcpyDefault,l.st));
                    check(cudaEventRecord(l.c->ready,l.st));
                } else check(cudaStreamWaitEvent(l.st,lanes[1].c->ready));
            }
            mark(l,kHead);
            if(const int f=std::max(first-r0,0);f<n&&!l.c->index&&!(window&&head)) feed(f,n-f,r0+f-first,r0+n==total?total-first:0,at+first);
        });
        heads=head;
        apart=lists?head:0;
        at+=n;
        now^=window;
        if(first<n) draft->note(at-n+first,n-first);
        if(!(window&&head)) finished(n,total-from[waves-1]);
    }
    // The head's input of `n` rows from the forward's row `row` on as the drafter's last slot; with the forward's last of them,
    // `total` rows' keys and values go into its rings, the first at `pos`.
    void feed(int row,int n,int slot_row,int total,int64_t pos) {
        draft->tap(draft->slots()-1,a.hnb+(size_t)row*E,a.hni.from(row,E),n,slot_row);
        if(total) draft->commit(pos,total,{a.xa,a.xln,a.xba,a.proj});
    }
    // Waits for the cards after a forward of n rows, the last wave's `tail`.
    void finished(int n,int tail) {
        each([&](Lane& l){check(cudaStreamSynchronize(l.st));});
        if(words.aborted()) throw std::runtime_error("an exchange between the cards timed out");
        if(clock) clock->collect(n,n,"granite mistral5",n>kRows?kChunkEvery:kDecodeEvery);
        if(m.tp_check_) cards_agree(tail);
    }
    // Whether a window's picks can come from the cards' lists (sampler.hpp, sample_part): a greedy request or a narrow list, with
    // no bias and no penalty, whose caller reads no row of logits with the picks. `sp` is then what the lists are made by.
    bool lists_ok(const model::DecodeRequest& r,bk::SamplerParams& sp) const {
        if(biased||r.logits||(r.history&&r.history_len>0)) return false;
        sp=r.sampling?*r.sampling:bk::SamplerParams{};
        if(!r.sampling){sp.greedy=true;sp.temperature=0;}
        sp.logit_bias=nullptr;
        return bk::sampler_parts_ok(sp,g.n_vocab);
    }
    // The last window's logits whole, for a read of them by row.
    void join_logits() {
        if(!apart) return;
        Lane& l=lanes[1];
        const size_t V=g.n_vocab,half=V/2;
        check(cudaSetDevice(l.c->id));
        check(cudaMemcpy2DAsync(logits+half,V*4,l.logits,half*4,half*4,apart,cudaMemcpyDefault,l.st));
        check(cudaStreamSynchronize(l.st));
        check(cudaSetDevice(a.c->id));
        apart=0;
    }
    // --diag-tp-check, both cards synced: what both run whole holds the same bits on each (the last forward's rows of
    // the streams and of the head's input, the cache rows it stored), and each card's DeltaProduct states are finite.
    void cards_agree(int n) {
        auto read=[&](int i,const void* p,size_t bytes) {
            seen[i].resize(bytes);
            check(cudaSetDevice(lanes[i].c->id));
            check(cudaMemcpy(seen[i].data(),p,bytes,cudaMemcpyDeviceToHost));
        };
        auto same=[&](const char* what,const void* p0,const void* p1,size_t bytes) {
            read(1,p1,bytes);
            read(0,p0,bytes);
            const auto d=std::mismatch(seen[0].begin(),seen[0].end(),seen[1].begin()).first;
            if(d!=seen[0].end())
                throw std::runtime_error(std::string("tensor parallelism: the cards' ")+what+" differ at byte "+
                                         std::to_string(d-seen[0].begin())+" before position "+std::to_string(at));
        };
        const Lane &x=lanes[0],&y=lanes[1];
        same("residual streams",x.streams,y.streams,(size_t)n*kStreams*E*4);
        same("head input",x.hnb,y.hnb,(size_t)n*E*2);
        // BasinKV's rows past the resident positions are one copy
        const int64_t kept=std::min<int64_t>(x.basin.host?x.basin.hot:at,at)-(at-n);
        if(kept>0) same("attention caches",x.cells+(at-n)*cell_stride,y.cells+(at-n)*cell_stride,kept*cell_stride);
        for(int j=0;j<g.sdsa_layers();++j)
            same("indexer caches",x.idx_cells+(size_t)j*idx_layer_stride+(size_t)(at-n)*kIdxRowBytes,
                 y.idx_cells+(size_t)j*idx_layer_stride+(size_t)(at-n)*kIdxRowBytes,(size_t)n*kIdxRowBytes);
        for(int i:{1,0}) {
            read(i,lanes[i].states[now],state_bytes);
            const auto* f=reinterpret_cast<const float*>(seen[i].data());
            if(!std::all_of(f,f+state_bytes/4,[](float v){return std::isfinite(v);}))
                throw std::runtime_error("tensor parallelism: a card's DeltaProduct states hold a non-finite value before position "+
                                         std::to_string(at));
        }
    }
public:
    explicit Session(Mistral5Model& model):m(model),g(m.pack_.geo),a(lanes[0]),st(m.cards[0].stream) {
        gs=g.gdp;
        gs.heads/=2;
        nh=g.n_head/2;
        const auto moes=std::count_if(g.blocks.begin(),g.blocks.end(),[](const Block& b){return b.moe>=0;});
        even=moes%2==0&&((int64_t)g.blocks.size()+moes)%2==0;
        abw=gs.heads*(1+gs.n);
        state_floats=(size_t)gs.heads*kGdpV*kGdpK;
        hist_floats=(size_t)(gs.conv-1)*gs.conv_cols();
        state_bytes=g.gdp_layers()*state_floats*4;
        conv_bytes=g.gdp_layers()*hist_floats*4;
        // KV rows remain interleaved by position so checkpoint copies stay coalesced. Indexer
        // keys use a separate contiguous table, which removes the long per-layer cell stride
        // from idx_scores' global loads.
        cell_stride=kv_row_bytes(m.kv_)*g.sdsa_layers();
        idx_layer_stride=(size_t)m.ctx_*kIdxRowBytes;
        int ffw=0,projw=0;
        for(const auto& w:m.cards[0].blocks) {
            ffw=std::max<int>(ffw,std::max(w.up.rows,w.moe.sh_up.rows));
            projw=std::max<int>(projw,std::max(w.gdp.in.rows,w.sdsa.qkv.rows));
        }
        const int devices[2]={m.cards[0].id,m.cards[1].id};
        std::string err;
        if(!words.init(devices,err)) throw std::runtime_error(err);
        for(int i:{0,1}){lanes[i].c=&m.cards[i];lanes[i].st=m.cards[i].stream;}
        if(m.basin_) plan_basin();
        auto carve=[&](Lane& l) {
            l.work.bytes=0;
            l.ex.carve(l.work,m.tp_);
            for(auto& w:l.waves) {
                w.streams=l.rows(kStreams*E);
                w.tokens=(int*)l.work.take(kChunk*4);w.pos=(int*)l.work.take(kChunk*4);
            }
            l.turn(0);
            l.xa=l.rows(E);l.routed=l.rows(E);l.upd=(float*)l.work.take(kRows*E*4);
            l.proj=l.rows(projw);l.xln=l.rows(E);
            l.xab=l.halves(E);l.xrb=l.halves(E);l.hnb=l.halves(E);
            l.xai=i8(l.work,kChunk,E);l.hni=i8(l.work,kChunk,E);
            l.xf={l.halves(E),kChunk,E};
            l.rw=(float*)l.work.take(P*4);l.rlog=(float*)l.work.take((size_t)kMost*NE*4);
            for(int w:{0,1}) l.sent[w]=l.halves(E+L),l.recv[w]=l.halves(E+L);
            l.lb=l.halves(L);
            // What only a DeltaProduct, only a sparse attention or only an MLP reads and writes, each within itself and on the
            // lane's stream: one place for the three.
            const size_t from=l.work.bytes;
            size_t end=from;
            const auto only=[&](auto&& take) {
                l.work.bytes=from;
                take();
                end=std::max(end,l.work.bytes);
            };
            only([&] {
                l.blocks=l.work.take(gdp_prompt_bytes(kChunk,gs));
                l.ab=l.rows(abw);l.go=l.rows(gs.out_cols());
                l.gna={l.halves(gs.out_cols()),kChunk,gs.out_cols()};
            });
            only([&]{l.ff=l.rows(ffw);l.ffa={l.halves(ffw),kChunk,ffw};});
            only([&] {
                l.kw=l.rows(144);l.iq=l.rows(512);l.qf=l.rows(512);l.qw=l.rows(4);l.scores=(float*)l.work.take((size_t)score_floats()*4);
                l.att=l.rows(nh*g.head_dim);
                l.sel=(int*)l.work.take((size_t)kChunk*g.top_k*4);
                l.top_scr=l.work.take(idx_topk_scratch_bytes(kChunk,g.top_k,m.ctx_));
                l.att_scr=l.work.take(attn_scratch_bytes(kRows,nh,g.top_k,m.ctx_));
                if(l.basin.host) {
                    l.placed=(int*)l.work.take((size_t)kChunk*g.top_k*4);
                    l.counts=(BasinCount*)l.work.take(kChunk*sizeof(BasinCount));
                }
            });
            l.work.bytes=end;
            l.xb=l.halves(E);
            l.xba={l.xb,kChunk,E};
        };
        each([&](Lane& l) {
            Card& c=*l.c;
            carve(l);
            l.work.base=(uint8_t*)c.alloc(l.work.bytes);
            carve(l);
            for(int k:{0,1}) for(auto& w:l.words[k]) {
                const size_t bytes=(size_t)kRows*(k==Lane::kUpdate?E:L)*2;
                w=(uint32_t*)c.alloc(bytes);
                check(cudaMemsetAsync(w,0,bytes,l.st));
            }
            check(cudaStreamSynchronize(l.st));   // the other card writes them on its own stream
            for(int k:{0,1}) {
                l.states[k]=(float*)c.alloc(state_bytes);
                l.hist[k]=(float*)c.alloc(conv_bytes);
            }
            const size_t kept=(size_t)g.gdp_layers()*kRows*4;
            l.win=(float*)c.alloc(kept*(gs.conv_cols()+gs.out_cols()));
            l.wab=(float*)c.alloc(kept*abw);
            if(m.basin_) {
                l.basin.rows=(uint8_t*)c.alloc(l.basin.device_bytes());
                l.cells=l.basin.rows;
                if(l.basin.host) {
                    auto& k=l.basin.clock;
                    k.map=(int32_t*)c.alloc((size_t)l.basin.layers*m.ctx_*4);
                    k.owner=(int32_t*)c.alloc(kBasinSlots*4);
                    k.queue=(int32_t*)c.alloc(kBasinSlots*4);
                    k.used=(uint32_t*)c.alloc(kBasinSlots/8);
                    k.protect=(uint32_t*)c.alloc(kBasinSlots/8);
                    k.state=(int32_t*)c.alloc(kBasinBanks*granite::kernels::kBasinState*4);
                    basin_reset(l.basin,l.st);
                }
            } else l.cells=(uint8_t*)c.alloc(cell_stride*m.ctx_);
            l.idx_cells=(uint8_t*)c.alloc(idx_layer_stride*g.sdsa_layers());
            for(int j=0;j<g.sdsa_layers();++j) {
                auto* p=l.cells+j*kv_row_bytes(m.kv_);
                auto* idx=l.idx_cells+(size_t)j*idx_layer_stride;
                SdsaCache cache;
                cache.kv=p;
                cache.idx=idx;
                cache.fmt=m.kv_;
                cache.cs=(int64_t)cell_stride;
                cache.idx_cs=(int64_t)kIdxRowBytes;
                if(l.basin.host) {
                    cache.far=l.basin.host+j*kv_row_bytes(m.kv_);
                    cache.near=l.basin.hot;
                }
                l.caches.push_back(cache);
            }
            l.logits=(float*)c.alloc((size_t)kRows*(c.index?g.n_vocab/2:g.n_vocab)*4);
            const int own=bk::sampler_part_lists(int(g.n_vocab-g.n_vocab/2));
            row_lists=bk::sampler_part_lists(int(g.n_vocab/2))+own;
            l.lists=(int32_t*)c.alloc((size_t)kRows*(c.index?own:row_lists)*bk::kSamplerNarrowMax*8);
        });
        logits=a.logits;
        m.image_lend_=a.work.bytes;
        if(m.draft_) {
            if(projw<2*m.draft_->geo.n_kv*kDraftHeadDim) throw std::runtime_error("the drafter's keys and values pass the session's rows");
            draft=std::make_unique<Drafter>(m,lanes[0].st,lanes[1].st);
        }
        auto floats=[&](size_t count){return (float*)a.c->alloc(count*4);};
        bias=floats(g.n_vocab);mask=floats(g.n_vocab);
        lp=floats(bk::row_logprobs_scratch_floats(kRows,g.n_vocab)+kRows*bk::kLogprobStride);
        picks=(int*)a.c->alloc(kRows*4);
        check(cudaEventCreateWithFlags(&picked,cudaEventDisableTiming));
        graphs=decltype(graphs)(2*(size_t)max_window()+2);   // every size of window by its two states, and a prompt's last rows
        if(core::diagnostics().profile)
            for(auto& c:clocks) if(!c.init({devices[0],devices[1]},kStageNames,kStageWaits,kStamps,err)) throw std::runtime_error(err);
    }
    ~Session() override {
        if(picked) cudaEventDestroy(picked);
        for(auto& c:clocks) if(c.on()) c.report("granite mistral5");
        if(history_ram) {
            for(auto& l:lanes) if(!cudaSetDevice(l.c->id)) cudaStreamSynchronize(l.st);
            cudaFreeHost(history_ram);
        }
    }
    // --kv basinkv: which positions stay on the cards, and the pinned rows of the rest. Both cards hold the same bits of
    // every row, so there is one copy: each card writes a row before it reads it, and what the other one writes there
    // is the same.
    void plan_basin() {
        BasinKV b;
        b.layers=g.sdsa_layers();
        b.ctx=(int)m.ctx_;
        b.hot=BasinKV::hot_of(m.ctx_,kChunk);
        b.fmt=m.kv_;
        if(g.top_k!=kBasinTopK) throw std::runtime_error("--kv basinkv: the indexer selects "+std::to_string(g.top_k)+" keys a row");
        if(b.hot<b.ctx) {
            bool known=false;
            const uint64_t budget=platform::ram_budget(&known);
            if(known&&b.host_bytes()>budget)
                throw std::runtime_error("BasinKV needs "+std::to_string(b.host_bytes()>>20)+" MiB of pinned RAM, only "+
                                         std::to_string(budget>>20)+" MiB available after the RAM reserve");
            void* mapped=nullptr;
            if(cudaHostAlloc(&history_ram,b.host_bytes(),cudaHostAllocMapped|cudaHostAllocPortable)!=cudaSuccess||
               cudaHostGetDevicePointer(&mapped,history_ram,0)!=cudaSuccess)
                throw std::runtime_error("cannot pin BasinKV's "+std::to_string(b.host_bytes()>>20)+" MiB of host memory");
            b.host=(uint8_t*)mapped;
        }
        for(auto& l:lanes) l.basin=b;
        log::info("granite mistral5","BasinKV: %zu MiB pinned for both cards, %d resident positions, %zu MiB of rows a card",
                  b.host?b.host_bytes()>>20:0,b.hot,b.device_bytes()>>20);
    }
    // Leaves the last window's droppable rows: kept when the conversation goes on after them, dropped from `p` on when it
    // goes on at one of their positions. The rows before it run again from the state the window started from, by the rows
    // each DeltaProduct layer kept of them, every layer at once: the states and the histories a forward of them leaves.
    // Their cache rows are the window's own.
    void settle(int64_t p) {
        const bool drop=p<at&&goes_back_to(p);
        const int64_t from=held_at;
        held_at=-1;
        if(!drop) return;
        now^=1;
        at=p;
        if(p==from) return;
        each([&](Lane& l) {
            GdpWindow x=layer_rows(l,0);
            for(const auto& w:l.c->blocks)
                if(w.b.kind==Kind::Gdp) x.layer[w.state]={w.gdp.conv,w.gdp.a_log,w.gdp.dt_bias};
            x.rows=(int)(p-from);
            gdp_window(x,g.gdp_layers(),gs,l.st);
        });
        now^=1;
        heads=0;
    }
    bool reads_ahead() const override{return true;}
    double once_ms() const override{return once;}
    bool goes_back_to(int64_t p) const override{return p==at||(held_at>=0&&p>=held_at&&p<at);}
    Result begin(const int* ids,int n,int64_t p) {
        if(!ids || p<0 || n<=0 || p>m.ctx_-n)return {Status::Refused,"invalid token range or context exhausted"};
        if(std::any_of(ids,ids+n,[&](int t){return t<0||t>=g.n_vocab;}))return {Status::Refused,"invalid token id"};
        settle(p);
        if(!p) {
            each([&](Lane& l) {
                check(cudaMemsetAsync(l.states[now],0,state_bytes,l.st));
                check(cudaMemsetAsync(l.hist[now],0,conv_bytes,l.st));
            });
            at=0;
        }
        check(cudaSetDevice(a.c->id));
        if(at!=p)return {Status::Refused,"restore the recurrent state before changing position"};
        if(draft) draft->rewind(p);
        return {};
    }
    // the drafter's block capped by --spec
    int max_window() const override{return draft?std::clamp(m.spec_,1,kRows):1;}
    Result draft_begin(int32_t anchor,int64_t pos,int n) override try {
        if(!draft)return {Status::NotImplemented,"this start has no drafter"};
        check(cudaSetDevice(a.c->id));
        return draft->begin(anchor,pos,n);
    } catch(const std::exception& e){return {Status::Error,e.what()};}
    bool drafts_drawn() const override{return draft&&draft->drawn();}
    Result draft_end(int32_t* ids,float* conf,int max_n,int& n,const DraftNeed&) override {
        n=0;
        if(!draft)return {Status::NotImplemented,"this start has no drafter"};
        return draft->end(ids,conf,max_n,n);
    }
    Result encode_image(const uint8_t* data,size_t bytes,std::vector<float>& out,int& n,model::ImageGrid& grid) override try {
        if(!m.encoder.staged())return {Status::Refused,"start mistral5 with --vision for images"};
        check(cudaSetDevice(a.c->id));
        grid={};
        std::vector<float> brk(E),end(E);
        std::vector<uint16_t> row(E);
        auto read=[&](int token,float* dst){
            check(cudaMemcpy(row.data(),a.c->embd+(size_t)token*E,E*2,cudaMemcpyDefault));
            for(int i=0;i<E;++i)dst[i]=std::bit_cast<float>(uint32_t(row[i])<<16);
        };
        read(g.img_break,brk.data());
        read(g.img_end,end.data());
        std::string err;
        // No forward runs: the first card's forward buffers are the encoder's for the call.
        check(cudaStreamSynchronize(a.st));
        if(a.c->routed) check(cudaStreamSynchronize(a.c->routed));
        if(!m.encoder.encode(data,bytes,brk.data(),end.data(),out,n,err,{a.work.base,a.work.bytes}))return {Status::Error,err};
        return {};
    } catch(const std::exception& e){return {Status::Error,e.what()};}
    Result prefill_embeddings(const float* image,int n,int64_t p,model::ImageGrid) override try {
        if(!m.images_)return {Status::Refused,"start mistral5 with --vision or --vision-external for images"};
        if(!image||n<1||p<0||p>m.ctx_-n)return {Status::Refused,"invalid Pixtral input or context exhausted"};
        const int zero=0;
        if(auto z=begin(&zero,1,p);!z.ok())return z;
        tap_from=0;
        std::vector<int> pads(kChunk,g.img_token);
        for(int i=0;i<n;i+=kChunk)forward(pads.data(),std::min(kChunk,n-i),0,image+(size_t)i*E);
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result prefill_chunk(const model::PrefillRequest& r) override try {
        if(auto z=begin(r.tokens,r.n_tokens,r.pos);!z.ok())return z;
        if(draft) tap_from=r.pos+r.n_tokens-draft->reach();   // the positions a block after the prompt can reach
        // two waves a call, unless the stage clock times them or the drafter reads more rows than it has room for
        const int most=clocks[1].on()||(draft&&draft->reach()>kChunk)?kChunk:2*kChunk;
        for(int i=0,n;i<r.n_tokens;i+=n){
            n=std::min(most,r.n_tokens-i);
            forward(r.tokens+i,n,0);
            if(r.progress)r.progress(i+n);
            if(r.stop && r.stop())break;
        }
        return {};
    } catch(const std::exception& e){return {Status::Error,e.what()};}
    int prompt_tail_rows() const override{return kRows;}
    bool takes_guess() const override{return true;}
    Result decode_window(const model::DecodeRequest& r) override try {
        if(r.ahead&&r.n_tokens>kRows)return {Status::Refused,"more rows read ahead than a window holds"};
        if(auto z=begin(r.tokens,r.n_tokens,r.pos);!z.ok())return z;
        tap_from=0;
        once=0;
        for(int i=0;i<r.n_tokens;i+=kRows) {
            int n=std::min(kRows,r.n_tokens-i);
            const bool last=i+n==r.n_tokens;
            // a window of drafts is dropped from the first draft the picks do not keep
            if(last&&(r.guess||r.ahead||(draft&&r.row_tokens&&n>1))) held_at=at;
            const int skip=std::clamp(r.forced-i,0,n-1);
            bk::SamplerParams by;
            const int picks_of=r.row_tokens?n-skip:last&&(r.next_token||r.logits)?1:0;
            forward(r.tokens+i,n,picks_of,nullptr,picks_of&&lists_ok(r,by)?&by:nullptr);
            if(!heads)continue;
            skipped=n-heads;
            sampling=r.sampling?*r.sampling:bk::SamplerParams{};
            if(!r.sampling){sampling.greedy=true;sampling.temperature=0;}
            sampling.counter+=i+skipped;
            sampling.logit_bias=biased?bias:nullptr;
            // Speculative sampling (sampler.hpp): for a sampled request on the narrow lists that gives no seed, the
            // drafter draws its next drafts from its own distribution and a window of them keeps each by
            // min(1, p / q), else draws the residual, so the tokens are distributed as the model's.
            if(draft) {
                const bool draws=!sampling.greedy&&sampling.temperature>0.0f&&sampling.draw_drafts&&
                                 bk::sampler_list_len(sampling.top_k,g.n_vocab)<=bk::kSamplerNarrowMax;
                if(draws&&r.drawn_drafts&&draft->drawn()&&i==0&&skipped==0&&heads>1) {
                    sampling.drafts=draft->draft_ids();
                    sampling.q_ids=draft->proposal_ids();
                    sampling.q_p=draft->proposal();
                    sampling.q_n=draft->candidates();
                    sampling.n_drawn=heads-1;
                }
                draft->set_draw(draws?sampling.temperature:0.0f,sampling.seed);
            }
            hist_len=r.history?r.history_len:0;
            if(hist_len>0) {
                size_t bytes=(size_t)hist_len*heads*4;
                if(bytes>history_cap){history=(int*)a.c->alloc(bytes);history_cap=bytes;}
                check(cudaMemcpyAsync(history,r.history+(size_t)(i+skipped)*hist_len,bytes,cudaMemcpyHostToDevice,st));
            }
            if(apart) bk::sample_parts(a.lists,row_lists,heads,g.n_vocab,sampling,picks,st);
            else bk::sample_tokens(logits,heads,g.n_vocab,hist_len?history:nullptr,hist_len,sampling,picks,st);
            if(r.row_tokens)check(cudaMemcpyAsync(r.row_tokens+i+skipped,picks,heads*4,cudaMemcpyDeviceToHost,st));
            if(last&&r.next_token)check(cudaMemcpyAsync(r.next_token,picks+heads-1,4,cudaMemcpyDeviceToHost,st));
            if(last&&r.logits)check(cudaMemcpyAsync(r.logits,logits+(heads-1)*g.n_vocab,g.n_vocab*4,cudaMemcpyDeviceToHost,st));
            check(cudaEventRecord(picked,st));
            if(draft) feed(0,n,0,n,at-n);   // while the host reads the picks
            check(cudaEventSynchronize(picked));
            if(words.aborted()) throw std::runtime_error("an exchange between the cards timed out");
            if(clock||m.tp_check_) finished(n,n);
        }
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result set_logit_bias(const float* src) override try {
        biased=src!=nullptr;
        if(src)check(cudaMemcpy(bias,src,g.n_vocab*4,cudaMemcpyHostToDevice));
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result resample_row(int row,const float* src,int32_t& token) override try {
        row-=skipped;
        if(row<0||row>=heads)return {Status::Error,"no logits for row"};
        join_logits();
        auto sp=sampling;
        sp.counter+=row;
        sp.n_drawn=0;   // the row is drawn again, whatever its draft was
        if(src){check(cudaMemcpyAsync(mask,src,g.n_vocab*4,cudaMemcpyHostToDevice,st));sp.logit_bias=mask;}
        bk::sample_tokens(logits+row*g.n_vocab,1,g.n_vocab,hist_len?history+row*hist_len:nullptr,hist_len,sp,picks,st);
        check(cudaMemcpyAsync(&token,picks,4,cudaMemcpyDeviceToHost,st));
        check(cudaStreamSynchronize(st));
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result copy_logits(int row,float* out) override try {
        row-=skipped;
        if(row<0||row>=heads)return {Status::Error,"no logits for row"};
        join_logits();
        check(cudaMemcpy(out,logits+row*g.n_vocab,g.n_vocab*4,cudaMemcpyDeviceToHost));
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result row_logprobs(int row,int n,const int* ids,int top,float* out) override try {
        row-=skipped;
        if(row<0||n<1||row+n>heads||top<0||top>bk::kLogprobMaxTop)return {Status::Error,"invalid logprob range"};
        join_logits();
        check(cudaMemcpyAsync(picks,ids,n*4,cudaMemcpyHostToDevice,st));
        auto* dest=lp+bk::row_logprobs_scratch_floats(n,g.n_vocab);
        bk::row_logprobs(logits+row*g.n_vocab,n,g.n_vocab,picks,top,dest,lp,st);
        check(cudaMemcpyAsync(out,dest,n*bk::kLogprobStride*4,cudaMemcpyDeviceToHost,st));
        check(cudaStreamSynchronize(st));
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    size_t running_bytes()const override{return 2*(state_bytes+conv_bytes);}
    Result running_state(int64_t p,bool save,core::RunningState& r) override try {
        settle(save?p:-1);
        if(p<0||p>m.ctx_||(save&&p!=at))return {Status::Error,"invalid checkpoint position"};
        r.regions={{lanes[0].states[now],state_bytes},{lanes[0].hist[now],conv_bytes}};
        r.stream=lanes[0].st;
        r.peer_regions={{lanes[1].states[now],state_bytes},{lanes[1].hist[now],conv_bytes}};
        r.peer_stream=lanes[1].st;
        r.peer_device=lanes[1].c->id;
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result running_restored(int64_t p,const uint8_t*)override {
        at=p;
        heads=0;
        if(draft) draft->forget(p);
        return {};
    }
    size_t cells_bytes(int64_t p)const override{return (size_t)p*cell_stride+(size_t)p*kIdxRowBytes*g.sdsa_layers();}
    Result save_cells(std::vector<core::ConversationKv>& kv,int64_t p) override try {
        if(p<0||p>at)return {Status::Error,"invalid cache position"};
        if(!CellImage{a.caches}.save(kv,p,[](auto* out,auto* in,size_t n){
            return cudaMemcpy(out,in,n,cudaMemcpyDefault)==cudaSuccess;
        }))return {Status::Error,"cache save failed"};
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result restore_cells(const std::vector<core::ConversationKv>& kv,int64_t p) override try {
        if(p<0||p>m.ctx_||!CellImage{a.caches}.compatible(kv,p))return {Status::Error,"incompatible cache"};
        bool ok=true;
        each([&](Lane& l) {
            const uint8_t* ram=l.basin.host;
            ok=ok&&CellImage{l.caches}.restore(kv,p,[&](uint8_t* out,const uint8_t* in,size_t n){
                if(ram&&l.c->index==0&&out>=ram&&out<ram+l.basin.host_bytes()) return true;   // the other card's pass wrote it
                return cudaMemcpy(out,in,n,cudaMemcpyDefault)==cudaSuccess;
            });
            if(ram) basin_reset(l.basin,l.st);
        });
        if(!ok)return {Status::Error,"cache restore failed"};
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    int64_t kv_bytes()const override{return running_bytes()+cells_bytes(m.ctx_);}
    // an expert the cards have no room for is in mapped host memory
    std::string info_words()const override{
        return std::string("kv=")+(m.basin_?"basinkv":m.kv_==KvFmt::Int8?"int8":"fp8")+" "+
               program::spill_words({0,(int64_t)m.pack_.experts.size()*g.n_expert,0});
    }
};
}
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& m){return std::make_unique<Session>(m);}
} // namespace granite::models::mistral5
