// src/models/mistral5/session.cpp - a Mistral 5 conversation on two cards in tensor parallel.
//
// Both cards run the mixers and the routed experts on every row, each with its state and its share of the weights (model.hpp
// Card). The mixers' projection back to the streams and the experts' weighted latent sum are each card's part of the rows, and
// what reads them adds the two, each rounded to FP16.
//
// In a window (forward) both cards also run the rest on every row: the residual streams, the router, the latents and the
// indexer whole, and their half of the MLPs, whose parts are added like the mixers'. The parts cross inside the kernel that
// reads them (share), so both cards hold the same bits of the streams. Each card scores its half of the vocabulary into the
// first card's logits; the draws are the first card's.
//
// A prompt's rows (chunk) go in two waves, and each card runs the rest of one wave alone, on both halves of the MLPs: it alone
// has the wave's streams. It sends the other card what the mixers and the experts take of its rows, and gets the other's part of
// what they make of them, while either computes the other wave. A row's bits are a window's.
//
// A block's routed experts run beside its mixer on a stream of their own (Card::routed), from the read that makes both their
// inputs until the shared expert's rows have been computed; the next read adds what they made.
//
// A start with a drafter (dflash2.hpp) runs windows of drafts: the drafter reads both cards' rows of a forward, a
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
#include "granite/core/conversation_store.hpp"
#include "granite/core/diag.hpp"
#include "granite/core/graph.hpp"
#include "granite/core/stage_clock.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/pair_sum.hpp"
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
    float* out;
    I8Rows x8,h8;
    unsigned long long* ptr;
    int *ids,*start,*ng,*dst,*tok;
    void carve(Work& w,bool tp) {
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
    static const unsigned long long* blobs(const Card& c,int layer){return c.table+layer*NE;}
    void plan(const Card& c,int layer,int rows,cudaStream_t st){moe_plan(ids,rows,K,NE,blobs(c,layer),ptr,start,ng,dst,tok,st);}
    // The card's part of every chosen expert, once they are planned: a row a (row, slot) pair, zero where the card holds none of
    // the expert.
    void run(const ExpertLayer& formats,int rows,float cap,bool tp,cudaStream_t st) {
        const int pairs=rows*K;
        if(!tp) check(cudaMemsetAsync(out,0,pairs*L*4,st));
        ExpertRun r;
        r.ptr=ptr;r.start=start;r.n_groups=ng;r.tok=tok;r.dst=dst;
        r.groups=std::min(pairs,NE);r.entries=pairs;r.n_embd=L;r.n_ff=tp?F/2:F;r.cap=cap;
        r.up_type=formats.up_type;r.down_type=formats.down_type;
        expert_rows(r,x8,h8,out,st);
    }
};

// A card's side of the conversation: its buffers and its share of the state. What there is one of for each wave of a prompt is
// at the wave's number; a card's own wave, whose place a window's rows take, is that of its index.
struct Lane {
    Card* c=nullptr;
    cudaStream_t st=nullptr;
    int own=0;
    Experts ex;
    Work work;   // the forward's buffers: the experts' and the lane's rows, halves and scratch
    float *streams,*xa,*upd,*routed,*ff,*proj,*go;
    void* blocks;   // gdp_prompt's
    uint16_t* hnb;        // what the head reads, as its producer leaves it
    I8Rows hni;           // hnb's rows as int8
    Act x[2];             // the mixers' inputs: the own rows in both forms, the other card's in those that are read of them
    float *ab[2],*ab_out;       // the card's decays and betas of the rows; the other card's of the own ones
    float *iq[2],*kw[2];        // the indexer's queries and keys
    int *tokens,*pos[2];
    Act xf,ffa,gna,xba;         // a product's activations, in the form its matrix takes
    float *states[2],*hist[2];   // the DeltaProduct's states and convolution histories: Session::now names the present ones
    float *win,*wab;             // the last window's rows of every DeltaProduct layer: as projected, their decay and step inputs
    I8Rows xr;            // what the router reads
    float* route;         // its scores of a row, then the row's latent
    float *xln,*qf,*qw,*scores,*att,*rw,*logits;
    uint16_t *part[2],*other;   // a wave's update and routed sums as FP16: the card's part, and the other card's of the own rows
    // A window's exchanges, on low-latency words: the sublayers' updates and the routed experts' sums, by the parity of
    // each kind's count.
    enum Kind { kUpdate, kRouted };
    uint32_t* words[2][2];
    unsigned shares[2]={};
    uint32_t* routes_done;   // route_rows', on the stream of a window's experts
    I8Rows lat;       // the routed sums, normed
    int32_t* lists;   // a window's candidates by span of the vocabulary (sample_part): the first card's hold every list of a row
    int* sel;
    std::vector<SdsaCache> caches;
    BasinKV basin;        // --kv basinkv: the cache rows are its own, and `caches` name them
    int* placed=nullptr;  // where each selected row is on the card
    BasinCount* counts=nullptr;
    void *top_scr,*att_scr;
    uint16_t* xb;
    uint8_t* cells;
    uint8_t* idx_cells;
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
    bool halves_cross=false;          // the other card's mixers, or the drafter, read a wave's rows as BF16
    int abw=0;                        // a card's decays and betas a row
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
    void bf(cudaStream_t stream,const Bf16& w,const uint16_t* x,int n,float* y) {
        bf16_mmv(w.w,x,y,w.K,w.rows,n,stream);
    }
    LlShare share(Lane& l,Lane::Kind kind) {
        const int i=l.c->index,parity=l.shares[kind]++&1;
        return {lanes[1-i].words[kind][parity],l.words[kind][parity],words.of(i).abort};
    }
    // Where the card's part of a mixer's update goes: a window's rows are summed inside the kernel that reads them, a prompt's
    // once the owner of their wave has the other card's part.
    RowsOut update(Lane& l,int wave) const{return window?RowsOut(l.upd):RowsOut(l.part[wave]);}
    static HalfShare both(const Lane& l,size_t from=0){return {l.part[l.own]+from,l.other+from};}
    // `count` values from the card's memory into the other card's.
    template<class T> void send(const Lane& l,T* to,const T* from,size_t count,cudaStream_t stream) {
        check(cudaMemcpyPeerAsync(to,lanes[!l.own].c->id,from,l.c->id,count*sizeof(T),stream));
    }
    // `stream` goes on once what the card's own stream has so far is done.
    void after(Lane& l,cudaStream_t stream) {
        if(stream==l.st) return;
        check(cudaEventRecord(l.c->ahead,l.st));
        check(cudaStreamWaitEvent(stream,l.c->ahead));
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
    // A window's first products of a block: the mixer's with its BF16 matrix (its decay and step inputs or the indexer's keys), and
    // the router's, which begins route(). Beside the mixer it is launched second, so that the mixer's does not wait for a card
    // it fills.
    void first_products(Lane& l,const BlockWeights& w,int n) {
        const uint16_t* const x=l.x[l.own].b;
        const cudaStream_t stream=beside?l.c->routed:l.st;
        if(w.b.moe>=0) after(l,stream);
        if(w.b.kind==Kind::Gdp) bf(l.st,w.gdp.ab[l.own],x,n,l.wab+(size_t)w.state*kRows*abw);
        else bf(l.st,w.sdsa.idx_kw,x,n,l.kw[l.own]);
        if(w.b.moe>=0) scores(l,w.moe,n,stream);
        mark(l,kRouter);
    }
    // The router's scores and the latents of `n` rows.
    static void scores(Lane& l,const MoeWeights& w,int n,cudaStream_t stream){w8_mmvq(w.route.w,l.xr,l.route,E,NE+L,n,stream);}
    void gdp(Lane& l,const BlockWeights& w,int wave,int n) {
        const auto& d=w.gdp;
        const int cc=gs.conv_cols(),ld=d.in.rows;
        float* const in=window?l.win+(size_t)w.state*kRows*ld:l.proj;
        product(d.in,l.x[wave].of(d.in),n,in,l.st);
        mark(l,kMixIn);
        if(window) {
            GdpWindow x=layer_rows(l,w.state);
            x.layer[0]={d.conv,d.a_log,d.dt_bias};
            x.rows=n;x.out=l.go;
            gdp_window(x,1,gs,l.st);
        } else {
            sides(l,wave);
            float *state=l.states[now]+w.state*state_floats, *history=l.hist[now]+w.state*hist_floats;
            GdpPrompt x;
            x.in=in;x.ab=l.ab[wave];x.ld=ld;x.ld_ab=abw;x.conv=d.conv;x.a_log=d.a_log;x.dt_bias=d.dt_bias;
            x.hist=history;x.state=x.state_out=state;x.out=l.go;
            gdp_prompt(x,n,gs,l.blocks,l.st);
            gdp_conv_commit(in,ld,0,history,1,n,gs,l.st);
        }
        const Act go=l.gna.of(d.out);
        gdp_gate_norm(l.go,in+cc,ld,d.norm,g.rms_eps,n,gs,nullptr,go.b,go.i,l.st);
        mark(l,kGdp);
        product(d.out,go,n,update(l,wave),l.st);
        mark(l,kMixOut);
    }
    // The attention of `n` rows of which some lie past the resident positions: the rows their selection reads come to
    // the card, for as many rows at a time as have room whatever they select. A prompt's rows wait here for select()'s counts.
    void attend_paged(Lane& l,int layer,int64_t ld,const int* pos,int n,int keys) {
        SdsaCache c=l.caches[layer];
        c.kv=l.basin.rows;
        c.cs=(int64_t)kv_row_bytes(c.fmt);
        c.far=nullptr;
        if(window) {
            basin_gather(l.basin,layer,l.sel,n,l.placed,l.st);
            sdsa_attend(l.proj,ld,pos,l.placed,n,nh,g.top_k,1.f/16,c,keys,l.att_scr,l.att,l.st);
            return;
        }
        const bool whole=l.basin.holds(keys);
        if(!whole) {
            batch.resize(n);
            check(cudaMemcpyAsync(batch.data(),l.counts,n*sizeof(BasinCount),cudaMemcpyDeviceToHost,l.st));
            check(cudaStreamSynchronize(l.st));
        }
        for(int r=0,m=n;r<n;r+=m) {
            if(!whole) m=basin_take(batch.data(),r,n);
            int* at=l.placed+(size_t)r*g.top_k;
            basin_gather(l.basin,layer,l.sel+(size_t)r*g.top_k,m,at,l.st);
            sdsa_attend_rows(l.proj+(size_t)r*ld,ld,pos+r,at,m,nh,g.top_k,1.f/16,c,l.att+(size_t)r*nh*g.head_dim,l.st);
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
    // The indexer's queries of the card's own rows.
    void queries(Lane& l,const SdsaWeights& w,int n) {
        bk::layernorm_rows(l.xa,w.q_norm,w.q_norm_b,n,E,g.idx_eps,l.xln,l.st);
        mx(l,w.idx_q,l.xln,n,l.iq[l.own]);
    }
    static bool paged(const Lane& l,int keys){return l.basin.host&&l.basin.paged(keys);}
    // A sparse attention's keys and values and what each row selects of them.
    void select(Lane& l,const SdsaWeights& w,int layer,int wave,int n,int keys) {
        const SdsaCache& c=l.caches[layer];
        const int qd=nh*g.head_dim,ld=w.qkv.rows;
        const int* const pos=l.pos[wave];
        product(w.qkv,l.x[wave].of(w.qkv),n,l.proj,l.st);
        mark(l,kMixIn);
        if(window) queries(l,w,n);
        else sides(l,wave);
        kv_store(l.proj+qd,l.proj+qd+g.head_dim,ld,pos,n,c,l.st);
        idx_prepare(l.iq[wave],l.kw[wave],w.idx_kw.rows,w.k_norm,w.k_norm_b,g.idx_eps,pos,n,g.idx_heads,
                    1.f/std::sqrt(float(g.idx_dim*g.idx_heads)),c,l.qf,l.qw,l.st);
        const int64_t row=(keys+15)/16*16;   // a row of scores
        const int slice=(int)std::min<int64_t>(n,score_floats()/row), qd_idx=g.idx_heads*kIdxDim;
        for(int r=0;r<n;r+=slice) {   // rows whose scores over every key fit the scratch
            const int rows=std::min(slice,n-r);
            idx_scores(l.qf+(size_t)r*qd_idx,l.qw+(size_t)r*g.idx_heads,pos+r,rows,g.idx_heads,g.top_k,c,keys,l.scores,row,l.st);
            idx_topk(l.scores,row,pos+r,rows,g.top_k,keys,l.sel+(size_t)r*g.top_k,l.top_scr,l.st);
        }
        if(paged(l,keys)) {
            basin_written(l.basin,layer,pos,n,l.st);
            if(!window&&!l.basin.holds(keys)) basin_count(l.basin,l.sel,n,l.counts,l.st);
        }
        mark(l,kIdx);
    }
    // The attention over what select() chose, and its projection back.
    void attend(Lane& l,const SdsaWeights& w,int layer,int wave,int n,int keys) {
        const SdsaCache& c=l.caches[layer];
        const int ld=w.qkv.rows;
        const int* const pos=l.pos[wave];
        if(paged(l,keys)) attend_paged(l,layer,ld,pos,n,keys);
        else if(window) sdsa_attend(l.proj,ld,pos,l.sel,n,nh,g.top_k,1.f/16,c,keys,l.att_scr,l.att,l.st);
        else sdsa_attend_rows(l.proj,ld,pos,l.sel,n,nh,g.top_k,1.f/16,c,l.att,l.st);
        mark(l,kAttend);
        mx(l,w.out,l.att,n,update(l,wave));
        mark(l,kMixOut);
    }
    // The choice of experts and the int8 latents of the rows that scores() took, the forward's from r0 on.
    RouteArgs choice(Lane& l,const MoeWeights& w,int r0) const {
        RouteArgs r;
        r.rows=l.route;r.bias=w.bias;r.k=K;r.width=L;r.scale=g.routed_scale;
        r.ids=l.ex.ids+(size_t)r0*K;r.weights=l.rw+(size_t)r0*K;r.x=l.ex.x8.from(r0,L);
        return r;
    }
    void experts(Lane& l,const MoeWeights& w,int total,cudaStream_t stream) {
        l.ex.plan(*l.c,w.layer,total,stream);
        l.ex.run(m.pack_.experts[w.layer],total,g.clamp,m.tp_,stream);
        mark(l,kExperts);
    }
    // A window's rows through the experts, their choice in one launch with the plan.
    void route(Lane& l,const MoeWeights& w,int n,cudaStream_t stream) {
        Experts& x=l.ex;
        RouteArgs r=choice(l,w,0);
        r.blobs=x.blobs(*l.c,w.layer);r.ptr=x.ptr;r.start=x.start;r.n_groups=x.ng;r.dst=x.dst;r.tok=x.tok;r.done=l.routes_done;
        route_rows(r,n,stream);
        mark(l,kRouter);
        x.run(m.pack_.experts[w.layer],n,g.clamp,m.tp_,stream);
        mark(l,kExperts);
    }
    // A window's routed sum: its kernel waits on the card for the other card's experts, so it is launched once both cards'
    // are. The first launch of a kernel can wait until the card is idle, and between the two it never would be.
    void finish_window(Lane& l,const MoeWeights& w,int n,cudaStream_t stream) {
        latent_norm_window(l.ex.out,l.rw,n,K,L,share(l,Lane::kRouted),w.lat_norm,g.rms_eps,l.lat,stream);
        w8_mmvq(w.lat_up.w,l.lat,l.routed,L,E,n,stream);
        mark(l,kCombine);
        if(beside) check(cudaEventRecord(l.c->routed_sums,stream));
    }
    // The routed sum of the card's own wave, once both cards' parts of it are in.
    void finish(Lane& l,const MoeWeights& w,int n) {
        for(const Card& c:m.cards) check(cudaStreamWaitEvent(l.st,c.routed_sums));
        latent_norm(both(l,(size_t)n*E),w.lat_norm,g.rms_eps,n,L,l.lat,l.st);
        w8_mmvq(w.lat_up.w,l.lat,l.routed,L,E,n,l.st);
        mark(l,kCombine);
    }
    void mlp(Lane& l,const Mx& up,const Mx& down,int n,RowsOut out) {
        const Act hidden=l.ffa.of(down);
        if(up.six&&down.six) mx6_relu2(up.w,l.xf.i,hidden.i,up.K,up.rows,n,g.clamp,l.ff,l.st);
        else {
            product(up,l.xf,n,l.ff,l.st);
            relu2(l.ff,nullptr,hidden.b,hidden.i,(int64_t)n*up.rows,g.clamp,l.st);
        }
        mark(l,kMlpUp);
        product(down,hidden,n,out,l.st);
        mark(l,kMlpDown);
    }
    // `done`'s update into the streams of `n` rows, then up to two reads of them.
    void step(Lane& l,const Write& done,int n,StreamRead x,StreamRead y={}) {
        const Ports* port=nullptr;
        if(done.block>=0) {
            const auto& w=l.c->blocks[done.block];
            port=done.ffn?&w.ffn:&w.attn;
        }
        StreamRead rd[]={x,y};
        const int edit_offset=done.block>=0&&done.block<(int)m.edit_.offsets.size()?m.edit_.offsets[done.block]:-1;
        const float* edit=l.c->edit&&edit_offset>=0?l.c->edit+edit_offset:nullptr;
        stream_step(l.streams,port&&window?l.upd:nullptr,done.routed?l.routed:nullptr,port?port->write:nullptr,
                    port?port->retain:nullptr,g.max_forget,rd,y.logit?2:1,g.rms_eps,n,E,l.st,edit,
                    port&&window?share(l,Lane::kUpdate):LlShare{},port&&!window?both(l):HalfShare{});
        mark(l,kStep);
    }
    // What a block's first sublayer reads of the streams: its mixer's input, and with experts the router's.
    void read_mixer(Lane& l,const Write& done,const BlockWeights& w,int n) {
        const Act& x=l.x[l.own];
        // the sparse attention's indexer also normalizes the read itself
        const StreamRead mixer{w.attn.read,w.attn_norm,w.b.kind==Kind::Gdp?nullptr:l.xa,x.b,x.i};
        if(w.b.moe>=0) step(l,done,n,{w.moe.read,w.moe.norm,nullptr,nullptr,l.xr},mixer);
        else step(l,done,n,mixer);
    }
    void read_mlp(Lane& l,const Write& done,const BlockWeights& w,int n) {
        const Act in=l.xf.of(w.b.moe>=0?w.moe.sh_up[0]:w.up[0]);
        step(l,done,n,{w.ffn.read,w.ffn_norm,nullptr,in.b,in.i});
    }
    void read_head(Lane& l,const Write& done,int n){step(l,done,n,{l.c->readout,l.c->output_norm,nullptr,l.hnb,l.hni});}
    // The streams of `n` rows from their tokens at `ids`, or from their embeddings.
    void embed(Lane& l,const int* ids,int n,const float* image) {
        mark(l,-1);
        check(cudaMemcpyAsync(l.tokens,ids,n*4,cudaMemcpyHostToDevice,l.st));
        if(image) {
            check(cudaMemcpyAsync(l.xa,image,(size_t)n*E*4,cudaMemcpyHostToDevice,l.st));
            replicate_streams(l.xa,n,E,l.streams,l.st);
        } else embed_streams(m.embd,l.tokens,n,E,l.streams,l.st);
        mark(l,kEmbed);
    }
    // The drafter reads the mixers' inputs its slots name, of a wave's rows from `f` on, row `to` of its own.
    void tap(Lane& l,int mixer,int wave,int f,int n,int to) {
        if(!draft||f>=n) return;
        const int slot=draft->slot_before(mixer);
        if(slot<0) return;
        const Act& x=l.x[wave];
        draft->tap(l.own,slot,x.b?x.b+(size_t)f*E:nullptr,x.i.from(f,E),n-f,to);
    }
    // The first of a forward's rows that the drafter reads.
    int first_tapped(int n) const{return draft?(int)std::clamp<int64_t>(tap_from-at,0,n):n;}
    void begin_forward(const int* ids,int n) {
        window=n<=kRows;   // its exchanges are inside the kernels that read their rows
        clock=clocks[!window].on()?&clocks[!window]:nullptr;
        beside=m.tp_&&!clock;
        if(clock) clock->record(n);
        staging.resize(2*n);
        std::copy_n(ids,n,staging.begin());
        std::iota(staging.begin()+n,staging.end(),int(at));
    }
    // A window. With `lists`, how its rows are drawn, the head leaves each half's candidates (sample_part) in place of whole
    // rows. One with picks ends in decode_window: nothing waits for the cards here.
    void forward(const int* ids,int n,int head,const float* image=nullptr,const bk::SamplerParams* lists=nullptr) {
        begin_forward(ids,n);
        each([&](Lane& l) {
            embed(l,staging.data(),n,image);
            check(cudaMemcpyAsync(l.pos[l.own],staging.data()+n,n*4,cudaMemcpyHostToDevice,l.st));
        });
        const int first=first_tapped(n), keys=window_keys(at+n);
        const auto blocks=[&] {
            Write done;
            int mixer=0;
            for(int k=0;k<(int)g.blocks.size();++k) {
                const Block& b=g.blocks[k];
                const auto weights=[&](Lane& l)->const BlockWeights&{return l.c->blocks[k];};
                if(b.kind==Kind::Mlp) {
                    each([&](Lane& l){read_mlp(l,done,weights(l),n);});
                    each([&](Lane& l){mlp(l,weights(l).up[l.own],weights(l).down[l.own],n,l.upd);});
                    done={k,true,false};
                    continue;
                }
                each([&](Lane& l){read_mixer(l,done,weights(l),n);});
                each([&](Lane& l) {
                    const auto& w=weights(l);
                    const cudaStream_t routed=beside?l.c->routed:l.st;
                    first_products(l,w,n);
                    if(b.moe>=0) route(l,w.moe,n,routed);
                    tap(l,mixer,l.own,first,n,0);
                    if(b.kind==Kind::Gdp) gdp(l,w,l.own,n);
                    else select(l,w.sdsa,w.state,l.own,n,keys),attend(l,w.sdsa,w.state,l.own,n,keys);
                });
                ++mixer;
                done={k,false,false};
                if(b.moe<0) continue;
                each([&](Lane& l){finish_window(l,weights(l).moe,n,beside?l.c->routed:l.st);});
                each([&](Lane& l){read_mlp(l,done,weights(l),n);});
                each([&](Lane& l) {
                    const auto& w=weights(l).moe;
                    mlp(l,w.sh_up[l.own],w.sh_down[l.own],n,l.upd);
                    if(beside) check(cudaStreamWaitEvent(l.st,l.c->routed_sums));
                });
                done={k,true,true};
            }
            each([&](Lane& l){read_head(l,done,n);});
            if(head) each([&](Lane& l) {
                Act last;
                last.b=l.hnb+(size_t)(n-head)*E;last.i=l.hni.from(n-head,E);
                product(l.c->head,last,head,l.logits,l.st,l.c->index?g.n_vocab/2:g.n_vocab);
            });
        };
        if(head&&beside&&even) replay({(uint64_t)n,(uint64_t)head,(uint64_t)now,(uint64_t)keys},blocks);
        else blocks();
        // the second card's half of the vocabulary lands in the first card's logits before the first card's stream ends, or its
        // lists in the first card's
        const int64_t V=g.n_vocab,half=V/2;
        const int own=bk::sampler_part_lists(int(V-half));   // the second card's lists, after the first's
        list_len=lists?bk::sampler_part_entries(*lists,(int)V):0;
        const size_t entry=(size_t)list_len*8;   // a list's bytes
        each([&](Lane& l) {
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
            if(!head&&first<n) feed(l,l.hnb,l.hni,first,n-first,0);
        });
        if(!head&&first<n) commit(at+first,n-first);
        heads=head;
        apart=lists?head:0;
        at+=n;
        now^=1;
        if(first<n) draft->note(at-n+first,n-first);
        if(!head) finished(n);
    }
    // The other card gets the mixer's input of the card's own wave, in the forms its mixers and the drafter read.
    void give(Lane& l,int n) {
        const Act &x=l.x[l.own],&to=lanes[!l.own].x[l.own];
        const cudaStream_t link=l.c->link;
        const size_t values=(size_t)n*E;
        after(l,link);
        if(to.b) send(l,to.b,x.b,values,link);
        send(l,to.i.q,x.i.q,values/4,link);
        send(l,to.i.s,x.i.s,values/128,link);
        check(cudaEventRecord(l.c->inputs,link));
    }
    // What a mixer takes of the own rows beside its input, for each card: the decays and betas of its heads, or the indexer's
    // queries and keys.
    void give_sides(Lane& l,const BlockWeights& w,int n) {
        const Lane& peer=lanes[!l.own];
        const cudaStream_t link=l.c->link;
        const uint16_t* const x=l.x[l.own].b;
        if(w.b.kind==Kind::Gdp) {
            const Bf16Part parts[kBf16Parts]={{w.gdp.ab[l.own].w,x,l.ab[l.own],abw},{w.gdp.ab[!l.own].w,x,l.ab_out,abw}};
            bf16_mmv_parts(parts,E,n,l.st);
            after(l,link);
            send(l,peer.ab[l.own],l.ab_out,(size_t)n*abw,link);
        } else {
            const Bf16& kw=w.sdsa.idx_kw;
            bf16_mmv(kw.w,x,l.kw[l.own],E,kw.rows,n,l.st);
            queries(l,w.sdsa,n);
            after(l,link);
            send(l,peer.kw[l.own],l.kw[l.own],(size_t)n*kw.rows,link);
            send(l,peer.iq[l.own],l.iq[l.own],(size_t)n*w.sdsa.idx_q.rows,link);
        }
        check(cudaEventRecord(l.c->sides,link));
        mark(l,kRouter);
    }
    // The rows of `wave` have what give_sides made.
    void sides(Lane& l,int wave){if(wave!=l.own) check(cudaStreamWaitEvent(l.st,lanes[wave].c->sides));}
    // The experts and the latents of the card's own rows, on both cards.
    void give_routes(Lane& l,const MoeWeights& w,int r0,int n,cudaStream_t stream) {
        const Experts &from=l.ex,&to=lanes[!l.own].ex;
        const size_t at=(size_t)r0*K,pairs=(size_t)n*K;
        after(l,stream);
        scores(l,w,n,stream);
        route_rows(choice(l,w,r0),n,stream);
        mark(l,kRouter);
        const I8Rows x=from.x8.from(r0,L),y=to.x8.from(r0,L);
        send(l,to.ids+at,from.ids+at,pairs,stream);
        send(l,lanes[!l.own].rw+at,l.rw+at,pairs,stream);
        send(l,y.q,x.q,(size_t)n*L/4,stream);
        send(l,y.s,x.s,(size_t)n*L/128,stream);
        check(cudaEventRecord(l.c->routes,stream));
    }
    // A prompt's rows, more than a window's: from[w] on are wave w's, card w's own. The cards wait for each other's rows by the
    // events a copy leaves (Card). A buffer another card writes is free by then: what the writer sends follows from what the
    // reader sent after it had read the last.
    void chunk(const int* ids,int total,const float* image=nullptr) {
        begin_forward(ids,total);
        const int from[3]={0,(total/2+15)/16*16,total};
        const auto count=[&](int wave){return from[wave+1]-from[wave];};
        each([&](Lane& l) {
            const int r0=from[l.own];
            embed(l,staging.data()+r0,count(l.own),image?image+(size_t)r0*E:nullptr);
            for(int w:{0,1}) check(cudaMemcpyAsync(l.pos[w],staging.data()+total+from[w],count(w)*4,cudaMemcpyHostToDevice,l.st));
        });
        const int first=first_tapped(total);
        // both halves of an MLP over the card's own rows, each rounded as a card's part
        const auto whole_mlp=[&](Lane& l,const Mx (&up)[2],const Mx (&down)[2]) {
            uint16_t* const out[2]={l.part[l.own],l.other};
            for(int i:{0,1}) mlp(l,up[i],down[i],count(l.own),out[i]);
        };
        // the owner reads the streams, once the pending update is whole
        Write done;
        const auto ready=[&](Lane& l) {
            if(done.routed) finish(l,l.c->blocks[done.block].moe,count(l.own));
            if(done.block>=0&&!done.ffn) check(cudaStreamWaitEvent(l.st,lanes[!l.own].c->part));
            mark(l,kExchange);
        };
        int mixer=0;
        for(int k=0;k<(int)g.blocks.size();++k) {
            const Block& b=g.blocks[k];
            if(b.kind==Kind::Mlp) {
                each([&](Lane& l) {
                    const auto& w=l.c->blocks[k];
                    ready(l);
                    read_mlp(l,done,w,count(l.own));
                    whole_mlp(l,w.up,w.down);
                });
                done={k,true,false};
                continue;
            }
            each([&](Lane& l) {
                const auto& w=l.c->blocks[k];
                const int n=count(l.own);
                ready(l);
                read_mixer(l,done,w,n);
                give(l,n);
                if(b.moe>=0) give_routes(l,w.moe,from[l.own],n,beside?l.c->routed:l.st);
                give_sides(l,w,n);
            });
            if(b.moe>=0) each([&](Lane& l) {
                const auto& w=l.c->blocks[k].moe;
                const cudaStream_t stream=beside?l.c->routed:l.st;
                check(cudaStreamWaitEvent(stream,lanes[!l.own].c->routes));
                experts(l,w,total,stream);
                for(int v:{0,1}) {   // the weighted sums, behind the rows' updates
                    const size_t n=count(v),at=(size_t)from[v]*K;
                    latent_sum(l.ex.out+at*L,l.rw+at,(int)n,K,L,l.part[v]+n*E,stream);
                    if(v!=l.own) send(l,lanes[v].other+n*E,l.part[v]+n*E,n*L,stream);
                }
                check(cudaEventRecord(l.c->routed_sums,stream));
            });
            for(int v:{0,1}) {
                const int n=count(v), keys=at+from[v+1];
                each([&](Lane& l) {
                    const auto& w=l.c->blocks[k];
                    if(v!=l.own) check(cudaStreamWaitEvent(l.st,lanes[v].c->inputs));
                    tap(l,mixer,v,std::max(first-from[v],0),n,std::max(from[v]-first,0));
                    if(b.kind==Kind::Gdp) gdp(l,w,v,n);
                    else select(l,w.sdsa,w.state,v,n,keys);
                });
                each([&](Lane& l) {   // the attention may wait for its card, by when the other has work
                    const auto& w=l.c->blocks[k];
                    if(b.kind!=Kind::Gdp) attend(l,w.sdsa,w.state,v,n,keys);
                    if(v==l.own) return;
                    after(l,l.c->link);
                    send(l,lanes[v].other,l.part[v],(size_t)n*E,l.c->link);
                    check(cudaEventRecord(l.c->part,l.c->link));
                });
            }
            ++mixer;
            done={k,false,false};
            if(b.moe<0) continue;
            each([&](Lane& l) {
                const auto& w=l.c->blocks[k];
                ready(l);
                read_mlp(l,done,w,count(l.own));
                whole_mlp(l,w.moe.sh_up,w.moe.sh_down);
            });
            done={k,true,true};
        }
        if(first<total) {   // the drafter's last slot, and the rows' keys and values into its rings
            const auto read=[&](int wave){return first<from[wave+1];};
            each([&](Lane& l) {
                if(!read(l.own)) return;
                const size_t values=(size_t)count(l.own)*E;
                const Act& to=lanes[!l.own].x[l.own];   // where the mixers' inputs came: the last mixer has read them
                ready(l);
                read_head(l,done,count(l.own));
                after(l,l.c->link);
                if(to.b) send(l,to.b,l.hnb,values,l.c->link);
                send(l,to.i.q,l.hni.q,values/4,l.c->link);
                send(l,to.i.s,l.hni.s,values/128,l.c->link);
                check(cudaEventRecord(l.c->inputs,l.c->link));
            });
            each([&](Lane& l) {
                for(int w:{0,1}) {
                    if(!read(w)) continue;
                    if(w!=l.own) check(cudaStreamWaitEvent(l.st,lanes[w].c->inputs));
                    const int f=std::max(first-from[w],0);
                    feed(l,w==l.own?l.hnb:l.x[w].b,w==l.own?l.hni:l.x[w].i,f,count(w)-f,from[w]+f-first);
                }
            });
            commit(at+first,total-first);
        }
        heads=apart=0;
        at+=total;
        if(first<total) draft->note(at-total+first,total-first);
        finished(total);
    }
    // Rows of which none is drawn from.
    void prompt(const int* ids,int n,const float* image=nullptr) {
        if(n>kRows) chunk(ids,n,image);
        else forward(ids,n,0,image);
    }
    // The head's input, rows `row` on of b and i, as the drafter's last slot.
    void feed(Lane& l,const uint16_t* b,const I8Rows& i,int row,int n,int slot_row) {
        draft->tap(l.own,draft->slots()-1,b?b+(size_t)row*E:nullptr,i.from(row,E),n,slot_row);
    }
    // The keys and values of the rows the drafter has read into its rings, the first at `pos`.
    void commit(int64_t pos,int rows) {
        const auto room=[](const Lane& l){return Drafter::Scratch{l.xa,l.xln,l.xba,l.proj};};
        draft->commit(pos,rows,{room(lanes[0]),room(lanes[1])});
    }
    // Waits for the cards after a forward of n rows.
    void finished(int n) {
        each([&](Lane& l){for(cudaStream_t s:{l.st,l.c->routed,l.c->link}) check(cudaStreamSynchronize(s));});
        if(words.aborted()) throw std::runtime_error("an exchange between the cards timed out");
        if(clock) clock->collect(n,n,"granite mistral5",n>kRows?kChunkEvery:kDecodeEvery);
        if(m.tp_check_) cards_agree(n);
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
    // --diag-tp-check, both cards synced: what both hold is the same bits on each (a window's rows of the streams and of the
    // head's input, the cache rows of the forward's last n rows), and each card's DeltaProduct states are finite.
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
        if(window) {
            same("residual streams",x.streams,y.streams,(size_t)n*kStreams*E*4);
            same("head input",x.hnb,y.hnb,(size_t)n*E*2);
        }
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
            ffw=std::max<int>(ffw,std::max(w.up[0].rows,w.moe.sh_up[0].rows));
            projw=std::max<int>(projw,std::max(w.gdp.in.rows,w.sdsa.qkv.rows));
            halves_cross=halves_cross||!(w.b.kind==Kind::Gdp?w.gdp.in.six:w.b.kind==Kind::Mlp||w.sdsa.qkv.six);
        }
        if(m.draft_) halves_cross=halves_cross||!m.draft_->sides[0].fc.six;
        const int devices[2]={m.cards[0].id,m.cards[1].id};
        std::string err;
        if(!words.init(devices,err)) throw std::runtime_error(err);
        for(int i:{0,1}){lanes[i].c=&m.cards[i];lanes[i].st=m.cards[i].stream;lanes[i].own=i;}
        if(m.basin_) plan_basin();
        auto carve=[&](Lane& l) {
            l.work.bytes=0;
            l.ex.carve(l.work,m.tp_);
            l.streams=l.rows(kStreams*E);
            l.tokens=(int*)l.work.take(kChunk*4);
            for(int w:{0,1}) {
                l.pos[w]=(int*)l.work.take(kChunk*4);
                l.x[w].b=w==l.own||halves_cross?l.halves(E):nullptr;l.x[w].i=i8(l.work,kChunk,E);
                l.ab[w]=l.rows(abw);l.iq[w]=l.rows(512);l.kw[w]=l.rows(144);
                l.part[w]=l.halves(E+L);
            }
            l.ab_out=l.rows(abw);
            l.other=l.halves(E+L);
            l.xa=l.rows(E);l.routed=l.rows(E);l.upd=(float*)l.work.take(kRows*E*4);
            l.proj=l.rows(projw);l.xln=l.rows(E);
            l.hnb=l.halves(E);
            l.xr=i8(l.work,kChunk,E);
            l.hni=i8(l.work,kChunk,E);
            l.xf={l.halves(E),kChunk,E};
            l.rw=(float*)l.work.take(P*4);
            l.route=l.rows(NE+L);
            l.lat=i8(l.work,kChunk,L);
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
                l.go=l.rows(gs.out_cols());
                l.gna={l.halves(gs.out_cols()),kChunk,gs.out_cols()};
            });
            only([&]{l.ff=l.rows(ffw);l.ffa={l.halves(ffw),kChunk,ffw};});
            only([&] {
                l.qf=l.rows(512);l.qw=l.rows(4);l.scores=(float*)l.work.take((size_t)score_floats()*4);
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
            l.routes_done=(uint32_t*)c.alloc(4);
            check(cudaMemsetAsync(l.routes_done,0,4,l.st));
            check(cudaStreamSynchronize(l.st));   // the other card writes the words on its own stream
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
            draft=std::make_unique<Drafter>(m,lanes[0].st,lanes[1].st,words.of(0).abort,words.of(1).abort);
            if(projw<draft->kv_cols()) throw std::runtime_error("the drafter's keys and values pass the session's rows");
        }
        auto floats=[&](size_t count){return (float*)a.c->alloc(count*4);};
        bias=floats(g.n_vocab);mask=floats(g.n_vocab);
        lp=floats(bk::row_logprobs_scratch_floats(kRows,g.n_vocab)+kRows*bk::kLogprobStride);
        picks=(int*)a.c->alloc(kRows*4);
        history=(int*)a.c->alloc((size_t)kRows*model::kMostHistory*4);
        if(!bk::sampler_wide_reserve(g.n_vocab,st)) throw std::runtime_error("no memory for the sampler's long lists");
        check(cudaEventCreateWithFlags(&picked,cudaEventDisableTiming));
        graphs=decltype(graphs)(2*(size_t)max_window()+3);   // every size of window by its two states, a prompt's last rows, the drafter's block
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
    uint64_t edit_identity() const override {
        const std::vector<float>& e=m.edit_.data;
        return e.empty()?0:core::conversation_store_hash(e.data(),e.size()*sizeof(float),0);
    }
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
        if(draft->begin(anchor,pos,n)) {
            replay({},[&]{draft->block();});
            draft->walk();
            check(cudaGetLastError());
        }
        return {};
    } catch(const std::exception& e){return {Status::Error,e.what()};}
    bool drafts_drawn() const override{return draft&&draft->drawn();}
    Result draft_end(int32_t* ids,float* conf,int max_n,int& n,const DraftNeed&) override try {
        n=0;
        if(!draft)return {Status::NotImplemented,"this start has no drafter"};
        draft->end(ids,conf,max_n,n);
        if(words.aborted()) throw std::runtime_error("an exchange between the cards timed out");
        return {};
    } catch(const std::exception& e){return {Status::Error,e.what()};}
    Result encode_image(const uint8_t* data,size_t bytes,std::vector<float>& out,int& n,model::ImageGrid& grid) override try {
        if(!m.encoder.staged())return {Status::Refused,"start mistral5 with --vision for images"};
        check(cudaSetDevice(a.c->id));
        grid={};
        std::vector<float> brk(E),end(E);
        std::vector<uint16_t> row(E);
        auto read=[&](int token,float* dst){
            const bool second=token>=m.embd.split;
            check(cudaMemcpy(row.data(),m.embd.part[second]+(size_t)(token-second*m.embd.split)*E,E*2,cudaMemcpyDefault));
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
        for(int i=0,most;i<n;i+=most) {
            most=std::min(kChunk,n-i);
            prompt(pads.data(),most,image+(size_t)i*E);
        }
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result prefill_chunk(const model::PrefillRequest& r) override try {
        if(auto z=begin(r.tokens,r.n_tokens,r.pos);!z.ok())return z;
        if(draft) tap_from=r.pos+r.n_tokens-draft->reach();   // the positions a block after the prompt can reach
        const int most=draft&&draft->reach()>kChunk?kChunk:kMost;   // the drafter has room for a chunk's rows
        for(int i=0,n;i<r.n_tokens;i+=n){
            n=std::min(most,r.n_tokens-i);
            prompt(r.tokens+i,n);
            if(r.progress)r.progress(i+n);
            if(r.stop && r.stop())break;
        }
        return {};
    } catch(const std::exception& e){return {Status::Error,e.what()};}
    int prompt_tail_rows() const override{return kRows;}
    bool takes_guess() const override{return true;}
    Result decode_window(const model::DecodeRequest& r) override try {
        if(r.ahead&&r.n_tokens>kRows)return {Status::Refused,"more rows read ahead than a window holds"};
        if(r.history&&r.history_len>model::kMostHistory)return {Status::Refused, "the penalties look back over more tokens than a session holds"};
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
                check(cudaMemcpyAsync(history,r.history+(size_t)(i+skipped)*hist_len,bytes,cudaMemcpyHostToDevice,st));
            }
            if(apart) bk::sample_parts(a.lists,row_lists,heads,g.n_vocab,sampling,picks,st);
            else bk::sample_tokens(logits,heads,g.n_vocab,hist_len?history:nullptr,hist_len,sampling,picks,st);
            if(r.row_tokens)check(cudaMemcpyAsync(r.row_tokens+i+skipped,picks,heads*4,cudaMemcpyDeviceToHost,st));
            if(last&&r.next_token)check(cudaMemcpyAsync(r.next_token,picks+heads-1,4,cudaMemcpyDeviceToHost,st));
            if(last&&r.logits)check(cudaMemcpyAsync(r.logits,logits+(heads-1)*g.n_vocab,g.n_vocab*4,cudaMemcpyDeviceToHost,st));
            check(cudaEventRecord(picked,st));
            if(draft) {   // while the host reads the picks
                each([&](Lane& l){feed(l,l.hnb,l.hni,0,n,0);});
                commit(at-n,n);
            }
            check(cudaEventSynchronize(picked));
            if(words.aborted()) throw std::runtime_error("an exchange between the cards timed out");
            if(clock||m.tp_check_) finished(n);
        }
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result set_logit_bias(const float* src) override try {
        biased=src!=nullptr;
        if(src)check(cudaMemcpyAsync(bias,src,g.n_vocab*4,cudaMemcpyHostToDevice,st));   // in the order of the windows that read it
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
            check(cudaStreamSynchronize(nullptr));   // a copy from pageable memory returns before the card holds all of it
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
