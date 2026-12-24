// src/models/mistral5/session.cpp - a Mistral 5 conversation on two cards in tensor parallel.
//
// Each card runs every block on the same rows with its own state: the residual streams, the router, the projection into
// the latent, the indexer and the attention's caches whole (so both select the same experts and keys), and its share of
// the rest (model.hpp Card). A projection back to the streams and the experts' weighted latent sum are each card's part
// of the rows: pair_sum_half adds the two, each rounded to FP16, on both cards before the next read, so both hold the
// same bits of the streams. Each card scores its half of the vocabulary into the first card's logits; the draws are the
// first card's.
//
// A start with a drafter (dflash2.hpp) runs windows of drafts: the drafter reads the first card's rows of a forward, a
// decode window all of them and a prompt the last ones a block can reach. A window whose rows may be dropped keeps each
// DeltaProduct layer's prepared rows, so the rows kept of it are scanned again from the held state without a forward.
#include "models/mistral5/model.hpp"
#include "models/mistral5/cell_image.hpp"
#include "models/mistral5/dflash2.hpp"
#include "granite/models/mistral5/basinkv.hpp"
#include "granite/platform/memory.hpp"
#include "granite/core/card_pair.hpp"
#include "granite/core/checkpoint_regions.hpp"
#include "granite/core/conversation_cache.hpp"
#include "granite/core/diag.hpp"
#include "granite/core/stage_clock.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/pair_sum.hpp"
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

struct Experts {
    float *lat,*out;
    void* table;
    uint16_t *x16,*h16;
    unsigned long long* ptr;
    int *ids,*start,*ng,*dst,*tok;
    // A call's buffers.
    void carve(Work& w,bool tp) {
        lat=(float*)w.take(kChunk*L*4);
        out=(float*)w.take(P*L*4);
        x16=(uint16_t*)w.take(kChunk*L*2);
        h16=(uint16_t*)w.take((size_t)P*(tp?F/2:F)*2);
        ptr=(unsigned long long*)w.take(NE*8);
        ids=(int*)w.take(P*4);
        start=(int*)w.take((P+2)*4);
        ng=(int*)w.take(4);
        dst=(int*)w.take(P*4);
        tok=(int*)w.take(P*4);
    }
    void init(Card& c) {
        table=c.alloc(kExpertTableBytes);
        expert_table(table,c.stream);
    }
    // The card's part of every chosen expert: a row a (row, slot) pair, zero where the card holds none of the expert.
    void run(Card& c,const ExpertLayer& formats,int layer,int rows,float cap,bool tp,cudaStream_t st) {
        const int pairs=rows*K;
        if(!tp) check(cudaMemsetAsync(out,0,pairs*L*4,st));
        moe_plan(ids,rows,K,NE,c.table+layer*NE,ptr,start,ng,dst,tok,st);
        half_rows(lat,x16,(int64_t)rows*L,st);
        ExpertRun r;
        r.ptr=ptr;r.start=start;r.n_groups=ng;r.tok=tok;r.dst=dst;
        r.groups=std::min(pairs,NE);r.n_embd=L;r.n_ff=tp?F/2:F;r.cap=cap;r.table=table;
        r.up_type=formats.up_type;r.down_type=formats.down_type;
        expert_rows(r,x16,h16,out,st);
    }
};

// A card's side of the conversation: its buffers and its share of the state.
struct Lane {
    Card* c=nullptr;
    cudaStream_t st=nullptr;
    Experts ex;
    Work work;   // the forward's buffers: the experts' and the lane's rows, halves and scratch
    float *streams,*xa,*upd,*routed,*ff,*proj,*conv,*ab,*go;
    uint16_t *xab,*xrb,*xfb,*ffb,*hnb,*gnb;   // the products' activations their producers leave as BF16
    float *states,*cst,*held,*kw,*xln,*iq,*qf,*qw,*scores,*att,*rw,*rlog,*logits;
    // a droppable window's rows of every DeltaProduct layer: the convolution's inputs, its prepared rows, their decays and betas
    float *rin=nullptr,*rconv=nullptr,*rab=nullptr;
    float* recv[2];   // the other card's parts as FP16, by the exchange's parity
    int *sel,*tokens,*pos;
    std::vector<SdsaCache> caches;
    BasinKV basin;        // --kv basinkv: the cache rows are its own, and `caches` name them
    int* placed=nullptr;  // where each selected row is on the card
    BasinCount* counts=nullptr;
    void *top_scr,*att_scr;
    uint16_t* xb;
    uint8_t* cells;
    uint8_t* idx_cells;
    unsigned exchanges=0;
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
    size_t state_bytes,conv_bytes,cell_stride,idx_layer_stride;
    float *logits,*bias,*mask,*lp;
    int *picks;
    int *history=nullptr;
    size_t history_cap=0;
    int hist_len=0,heads=0;
    int skipped=0;   // the last window's rows before those with logits
    int64_t at=0;
    int64_t held_at=-1;          // the position `held` is the state of; -1: no droppable row is pending
    std::vector<int> held_ids;   // the rows read from there that a later call may keep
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
    bool rec=false;                   // the forward keeps its DeltaProduct rows (Lane::rconv)
    int abw=0;                        // a card's decays and betas a row
    // Each card in turn, its device current; the first card's is current after.
    template<class Fn> void each(Fn&& f) {
        for(int i:{1,0}){check(cudaSetDevice(lanes[i].c->id));f(lanes[i]);}
    }
    void mark(Lane& l,int stage){if(clock)clock->stamp(l.c->index,stage,l.st);}
    // The products' activations: x's values rounded to BF16, until the lane's next call.
    const uint16_t* b16(Lane& l,const float* x,int64_t count) {
        bf16_rows(x,l.xb,count,l.st);
        return l.xb;
    }
    void mx(Lane& l,const Mx& w,const uint16_t* x,int n,float* y,int64_t ld=0) {
        if(w.six) mxfp6_mmvq(w.w,x,y,w.K,w.rows,n,l.st,ld);
        else mxfp8_mmvq(w.w,x,y,w.K,w.rows,n,l.st,ld);
    }
    void bf(cudaStream_t stream,const Bf16& w,const uint16_t* x,int n,float* y) {
        bf16_mmv(w.w,x,y,w.K,w.rows,n,stream);
    }
    // y's `count` floats summed with the other card's part of them, each as FP16, on both cards.
    void exchange(Lane& l,float* y,int64_t count) {
        const int i=l.c->index,parity=l.exchanges++&1;
        bk::PairSum x;
        x.y=y;
        x.recv=l.recv[parity];
        x.peer_recv=lanes[1-i].recv[parity];
        x.n=count;
        x.x=words.of(i);
        x.sent=words.sent(i);
        x.arrivals=words.arrivals(i);
        bk::pair_sum_half(x,l.st);
        mark(l,kExchange);
    }
    void gdp(Lane& l,const BlockWeights& w,int n) {
        const auto& d=w.gdp;
        const int cc=gs.conv_cols(),ld=d.in.rows;
        float* state=l.states+w.state*gs.heads*kGdpV*kGdpK;
        float* history=l.cst+w.state*(gs.conv-1)*cc;
        float *conv=rec?l.rconv+(size_t)w.state*kRows*cc:l.conv, *ab=rec?l.rab+(size_t)w.state*kRows*abw:l.ab;
        mx(l,d.in,l.xab,n,l.proj);
        mark(l,kMixIn);
        bf(l.st,d.ab,l.xab,n,ab);
        gdp_conv_prep(l.proj,ld,d.conv,history,n,gs,conv,rec?l.rin+(size_t)w.state*kRows*cc:nullptr,ab,d.ab.rows,d.a_log,d.dt_bias,l.st);
        gdp_conv_commit(l.proj,ld,0,history,1,n,gs,l.st);
        gdp_scan(conv,ab,d.ab.rows,state,state,n,gs,l.go,l.st);
        gdp_gate_norm(l.go,l.proj+cc,ld,d.norm,g.rms_eps,n,gs,nullptr,l.gnb,l.st);
        mark(l,kGdp);
        mx(l,d.out,l.gnb,n,l.upd);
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
    void sdsa(Lane& l,const SdsaWeights& w,int layer,int n,int keys) {
        const SdsaCache& c=l.caches[layer];
        const int qd=nh*g.head_dim,ld=w.qkv.rows;
        mx(l,w.qkv,l.xab,n,l.proj);
        mark(l,kMixIn);
        bf(l.st,w.idx_kw,l.xab,n,l.kw);
        bk::layernorm_rows(l.xa,w.q_norm,w.q_norm_b,n,E,g.idx_eps,l.xln,l.st);
        mx(l,w.idx_q,b16(l,l.xln,(int64_t)n*E),n,l.iq);
        kv_store(l.proj+qd,l.proj+qd+g.head_dim,ld,l.pos,n,c,l.st);
        idx_prepare(l.iq,l.kw,w.idx_kw.rows,w.k_norm,w.k_norm_b,g.idx_eps,l.pos,n,g.idx_heads,
                    1.f/std::sqrt(float(g.idx_dim*g.idx_heads)),c,l.qf,l.qw,l.st);
        const int slice=(int)std::min<int64_t>(n,kChunk*kScoreKeys/std::max(keys,1)), qd_idx=g.idx_heads*kIdxDim;
        for(int r=0;r<n;r+=slice) {   // rows whose scores over every key fit the scratch
            const int rows=std::min(slice,n-r);
            idx_scores(l.qf+(size_t)r*qd_idx,l.qw+(size_t)r*g.idx_heads,l.pos+r,rows,g.idx_heads,g.top_k,c,keys,l.scores,keys,l.st);
            idx_topk(l.scores,keys,l.pos+r,rows,g.top_k,keys,l.sel+(size_t)r*g.top_k,l.top_scr,l.st);
        }
        mark(l,kIdx);
        if(l.basin.host&&l.basin.paged(keys)) attend_paged(l,layer,ld,n,keys);
        else if(n<=kRows) sdsa_attend(l.proj,ld,l.pos,l.sel,n,nh,g.top_k,1.f/16,c,keys,l.att_scr,l.att,l.st);
        else sdsa_attend_rows(l.proj,ld,l.pos,l.sel,n,nh,g.top_k,1.f/16,c,l.att,l.st);
        mark(l,kAttend);
        mx(l,w.out,b16(l,l.att,(int64_t)n*w.out.K),n,l.upd);
        mark(l,kMixOut);
    }
    // The card's part of the chosen experts' weighted latent sum, behind the rows' updates: the shared expert's
    // exchange carries both.
    float* latent(Lane& l,int n){return l.upd+(size_t)n*E;}
    void route(Lane& l,const MoeWeights& w,int n,cudaStream_t stream) {
        bk::RouterArgs ra{NE,E,K,g.routed_scale,bk::RouterGate::Sigmoid};
        bf(stream,w.router,l.xrb,n,l.rlog);
        bk::router_select(l.rlog,w.bias,n,ra,l.ex.ids,l.rw,stream);
        bf(stream,w.lat_down,l.xrb,n,l.ex.lat);
        mark(l,kRouter);
        l.ex.run(*l.c,m.pack_.experts[w.layer],w.layer,n,g.clamp,m.tp_,stream);
        latent_sum(l.ex.out,l.rw,n,K,L,latent(l,n),stream);
        mark(l,kExperts);
    }
    void finish(Lane& l,const MoeWeights& w,int n) {
        bk::rms_norm_bf16(latent(l,n),w.lat_norm,n,L,g.rms_eps,l.xb,l.st);
        bf(l.st,w.lat_up,l.xb,n,l.routed);
        mark(l,kCombine);
    }
    void mlp(Lane& l,const Mx& up,const Mx& down,int n) {
        mx(l,up,l.xfb,n,l.ff);
        relu2(l.ff,nullptr,l.ffb,(int64_t)n*up.rows,g.clamp,l.st);
        mark(l,kMlpUp);
        mx(l,down,l.ffb,n,l.upd);
        mark(l,kMlpDown);
    }
    void forward(const int* ids,int n,int head,const float* image=nullptr) {
        clock=clocks[n>kRows].on()?&clocks[n>kRows]:nullptr;
        if(clock) clock->record(n);
        staging.resize(2*n);
        std::copy_n(ids,n,staging.begin());
        std::iota(staging.begin()+n,staging.end(),int(at));
        each([&](Lane& l) {
            mark(l,-1);
            check(cudaMemcpyAsync(l.tokens,staging.data(),n*4,cudaMemcpyHostToDevice,l.st));
            check(cudaMemcpyAsync(l.pos,staging.data()+n,n*4,cudaMemcpyHostToDevice,l.st));
            if(image) {
                check(cudaMemcpyAsync(l.xa,image,(size_t)n*E*4,cudaMemcpyHostToDevice,l.st));
                replicate_streams(l.xa,n,E,l.streams,l.st);
            } else embed_streams(l.c->embd,l.tokens,n,E,l.streams,l.st);
            mark(l,kEmbed);
        });
        // The experts read xrb and write past the mixer's update. The shared MLP joins both
        // streams before exchanging the update and routed sum. The stage clock records serial work.
        const bool overlap = m.tp_ && n <= kRows && !clock;
        rec=draft&&n<=kRows;
        // the drafter reads the first card's rows from `first` on: the mixers' inputs its slots name, then the head's
        const int first=draft?(int)std::clamp<int64_t>(tap_from-at,0,n):n;
        int mixer=0;
        Write pending;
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
            stream_step(l.streams,port?l.upd:nullptr,pending.routed?l.routed:nullptr,port?port->write:nullptr,
                        port?port->retain:nullptr,g.max_forget,rd,y.logit?2:1,g.rms_eps,n,E,l.st,edit);
            mark(l,kStep);
        };
        for(int k=0;k<(int)g.blocks.size();++k) {
            const Block& b=g.blocks[k];
            if(b.kind==Kind::Mlp) {
                each([&](Lane& l) {
                    const auto& w=l.c->blocks[k];
                    step(l,{w.ffn.read,w.ffn_norm,nullptr,l.xfb});
                    mlp(l,w.up,w.down,n);
                    exchange(l,l.upd,(int64_t)n*E);
                });
                pending={k,true,false};
                continue;
            }
            const int mixer_at=mixer++;
            each([&](Lane& l) {
                const auto& w=l.c->blocks[k];
                // the sparse attention's indexer also normalizes the read itself
                const StreamRead mixer{w.attn.read,w.attn_norm,b.kind==Kind::Gdp?nullptr:l.xa,l.xab};
                if(b.moe>=0) {
                    step(l,{w.moe.read,w.moe.norm,nullptr,l.xrb},mixer);
                    if (overlap) {
                        check(cudaEventRecord(l.c->route_input,l.st));
                        check(cudaStreamWaitEvent(l.c->routed,l.c->route_input));
                        route(l,w.moe,n,l.c->routed);
                        check(cudaEventRecord(l.c->route_output,l.c->routed));
                    } else route(l,w.moe,n,l.st);
                } else step(l,mixer);
                if(first<n&&!l.c->index)
                    if(const int slot=draft->slot_before(mixer_at);slot>=0) draft->tap(slot,l.xab+(size_t)first*E,n-first);
                if(b.kind==Kind::Gdp) gdp(l,w,n);
                else sdsa(l,w.sdsa,w.state,n,at+n);
                exchange(l,l.upd,(int64_t)n*E);
            });
            pending={k,false,false};
            if(b.moe<0) continue;
            each([&](Lane& l) {
                const auto& w=l.c->blocks[k];
                step(l,{w.ffn.read,w.ffn_norm,nullptr,l.xfb});
                mlp(l,w.moe.sh_up,w.moe.sh_down,n);
                if (overlap) check(cudaStreamWaitEvent(l.st,l.c->route_output));
                exchange(l,l.upd,(int64_t)n*(E+L));
                finish(l,w.moe,n);
            });
            pending={k,true,true};
        }
        // the second card's half of the vocabulary lands in the first card's logits before the first card's stream ends
        const int64_t V=g.n_vocab,half=V/2;
        each([&](Lane& l) {
            step(l,{l.c->readout,l.c->output_norm,nullptr,l.hnb});
            if(head) {
                mx(l,l.c->head,l.hnb+(size_t)(n-head)*E,head,l.logits,l.c->index?half:V);
                if(l.c->index) {
                    check(cudaMemcpy2DAsync(logits+half,V*4,l.logits,half*4,half*4,head,cudaMemcpyDefault,l.st));
                    check(cudaEventRecord(l.c->ready,l.st));
                } else check(cudaStreamWaitEvent(l.st,lanes[1].c->ready));
            }
            mark(l,kHead);
            if(first<n&&!l.c->index) {   // the rows' keys and values into the drafter's rings, behind the head
                draft->tap(draft->slots()-1,l.hnb+(size_t)first*E,n-first);
                draft->commit(at+first,n-first,{l.xa,l.xb,l.proj});
            }
        });
        heads=head;
        at+=n;
        each([&](Lane& l){check(cudaStreamSynchronize(l.st));});
        if(words.aborted()) throw std::runtime_error("an exchange between the cards timed out");
        if(first<n) draft->note(at-n+first,n-first);
        if(clock) clock->collect(n,n,"granite mistral5",n>kRows?kChunkEvery:kDecodeEvery);
        if(m.tp_check_) cards_agree(n);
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
            read(i,lanes[i].states,state_bytes);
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
        state_bytes=(size_t)g.gdp_layers()*gs.heads*kGdpV*kGdpK*4;
        conv_bytes=(size_t)g.gdp_layers()*(gs.conv-1)*gs.conv_cols()*4;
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
            l.streams=l.rows(kStreams*E);l.xa=l.rows(E);l.upd=l.rows(E+L);l.routed=l.rows(E);
            l.ff=l.rows(ffw);l.proj=l.rows(projw);l.conv=l.rows(gs.conv_cols());
            l.ab=l.rows(gs.heads*(1+gs.n));l.go=l.rows(gs.out_cols());
            l.xab=l.halves(E);l.xrb=l.halves(E);l.xfb=l.halves(E);l.hnb=l.halves(E);
            l.ffb=l.halves(ffw);l.gnb=l.halves(gs.out_cols());
            l.kw=l.rows(144);l.xln=l.rows(E);l.iq=l.rows(512);l.qf=l.rows(512);l.qw=l.rows(4);l.scores=l.rows((int)std::min(m.ctx_,kScoreKeys));
            l.att=l.rows(nh*g.head_dim);l.rw=l.rows(K);l.rlog=l.rows(NE);
            for(auto& r:l.recv) r=(float*)l.halves(E+L);
            l.sel=(int*)l.work.take((size_t)kChunk*g.top_k*4);l.tokens=(int*)l.work.take(kChunk*4);l.pos=(int*)l.work.take(kChunk*4);
            l.top_scr=l.work.take(idx_topk_scratch_bytes(kChunk,g.top_k,m.ctx_));
            l.att_scr=l.work.take(attn_scratch_bytes(kRows,nh,g.top_k,m.ctx_));
            if(l.basin.host) {
                l.placed=(int*)l.work.take((size_t)kChunk*g.top_k*4);
                l.counts=(BasinCount*)l.work.take(kChunk*sizeof(BasinCount));
            }
            l.xb=l.halves(E);
        };
        each([&](Lane& l) {
            Card& c=*l.c;
            carve(l);
            l.work.base=(uint8_t*)c.alloc(l.work.bytes);
            carve(l);
            l.ex.init(c);
            l.states=(float*)c.alloc(state_bytes);
            l.cst=(float*)c.alloc(conv_bytes);
            l.held=(float*)c.alloc(state_bytes+conv_bytes);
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
        });
        logits=a.logits;
        m.image_lend_=a.work.bytes;
        if(m.draft_) {
            abw=gs.heads*(1+gs.n);
            if(projw<2*m.draft_->geo.n_kv*kDraftHeadDim) throw std::runtime_error("the drafter's keys and values pass the session's rows");
            each([&](Lane& l) {
                const size_t rows=(size_t)g.gdp_layers()*kRows;
                l.rin=(float*)l.c->alloc(rows*gs.conv_cols()*4);
                l.rconv=(float*)l.c->alloc(rows*gs.conv_cols()*4);
                l.rab=(float*)l.c->alloc(rows*abw*4);
            });
            draft=std::make_unique<Drafter>(m,lanes[0].st,lanes[1].st);
        }
        auto floats=[&](size_t count){return (float*)a.c->alloc(count*4);};
        bias=floats(g.n_vocab);mask=floats(g.n_vocab);
        lp=floats(bk::row_logprobs_scratch_floats(kRows,g.n_vocab)+kRows*bk::kLogprobStride);
        picks=(int*)a.c->alloc(kRows*4);
        if(core::diagnostics().profile)
            for(auto& c:clocks) if(!c.init({devices[0],devices[1]},kStageNames,kStageWaits,kStamps,err)) throw std::runtime_error(err);
    }
    ~Session() override {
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
    // The state as it is before `n` rows a later call may keep (a guess row after them, or the last of rows read ahead),
    // so that the rows can be dropped.
    void hold(const int* ids,int n) {
        each([&](Lane& l) {
            check(cudaMemcpyAsync(l.held,l.states,state_bytes,cudaMemcpyDeviceToDevice,l.st));
            check(cudaMemcpyAsync((char*)l.held+state_bytes,l.cst,conv_bytes,cudaMemcpyDeviceToDevice,l.st));
        });
        held_at=at;
        held_ids.assign(ids,ids+n);
    }
    // Leaves the pending droppable rows: kept when the conversation goes on after them, dropped from `p` on (the rows
    // before it read again from the held state) when it goes on at one of their positions.
    void settle(int64_t p) {
        const bool drop=p<at&&goes_back_to(p);
        const int64_t from=held_at;
        held_at=-1;
        if(!drop) return;
        each([&](Lane& l) {
            check(cudaMemcpyAsync(l.states,l.held,state_bytes,cudaMemcpyDeviceToDevice,l.st));
            check(cudaMemcpyAsync(l.cst,(char*)l.held+state_bytes,conv_bytes,cudaMemcpyDeviceToDevice,l.st));
        });
        at=from;
        if(p>from&&draft) replay((int)(p-from));
        else if(p>from) forward(held_ids.data(),(int)(p-from),0);
        heads=0;
    }
    // The held window's first `k` rows again from the held state, by the rows each DeltaProduct layer kept of them: the
    // states and the histories a forward of those rows leaves. Their cache rows are the window's own.
    void replay(int k) {
        const int cc=gs.conv_cols();
        each([&](Lane& l) {
            for(const auto& w:l.c->blocks) {
                if(w.b.kind!=Kind::Gdp) continue;
                float* state=l.states+w.state*gs.heads*kGdpV*kGdpK;
                gdp_scan(l.rconv+(size_t)w.state*kRows*cc,l.rab+(size_t)w.state*kRows*abw,abw,state,state,k,gs,nullptr,l.st);
                gdp_conv_commit(l.rin+(size_t)w.state*kRows*cc,cc,0,l.cst+w.state*(gs.conv-1)*cc,1,k,gs,l.st);
            }
        });
        at+=k;
    }
    bool reads_ahead() const override{return true;}
    bool goes_back_to(int64_t p) const override{return p==at||(held_at>=0&&p>=held_at&&p<at);}
    Result begin(const int* ids,int n,int64_t p) {
        if(!ids || p<0 || n<=0 || p>m.ctx_-n)return {Status::Refused,"invalid token range or context exhausted"};
        if(std::any_of(ids,ids+n,[&](int t){return t<0||t>=g.n_vocab;}))return {Status::Refused,"invalid token id"};
        settle(p);
        if(!p) {
            each([&](Lane& l) {
                check(cudaMemsetAsync(l.states,0,state_bytes,l.st));
                check(cudaMemsetAsync(l.cst,0,conv_bytes,l.st));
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
        for(int i=0;i<n;i+=kChunk)forward(pads.data(),std::min(kChunk,n-i),0,image+i*E);
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result prefill_chunk(const model::PrefillRequest& r) override try {
        if(auto z=begin(r.tokens,r.n_tokens,r.pos);!z.ok())return z;
        if(draft) tap_from=r.pos+r.n_tokens-draft->reach();   // the positions a block after the prompt can reach
        for(int i=0;i<r.n_tokens;i+=kChunk){
            int n=std::min(kChunk,r.n_tokens-i);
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
        for(int i=0;i<r.n_tokens;i+=kRows) {
            int n=std::min(kRows,r.n_tokens-i);
            const bool last=i+n==r.n_tokens;
            // a window of drafts is dropped from the first draft the picks do not keep
            if(last&&(r.guess||r.ahead||(draft&&r.row_tokens&&n>1))) hold(r.tokens+i,r.ahead?n:n-1);
            const int skip=std::clamp(r.forced-i,0,n-1);
            forward(r.tokens+i,n,r.row_tokens?n-skip:last&&(r.next_token||r.logits)?1:0);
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
            bk::sample_tokens(logits,heads,g.n_vocab,hist_len?history:nullptr,hist_len,sampling,picks,st);
            if(r.row_tokens)check(cudaMemcpyAsync(r.row_tokens+i+skipped,picks,heads*4,cudaMemcpyDeviceToHost,st));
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
        row-=skipped;
        if(row<0||row>=heads)return {Status::Error,"no logits for row"};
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
        check(cudaMemcpy(out,logits+row*g.n_vocab,g.n_vocab*4,cudaMemcpyDeviceToHost));
        return {};
    }catch(const std::exception& e){return {Status::Error,e.what()};}
    Result row_logprobs(int row,int n,const int* ids,int top,float* out) override try {
        row-=skipped;
        if(row<0||n<1||row+n>heads||top<0||top>bk::kLogprobMaxTop)return {Status::Error,"invalid logprob range"};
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
        r.regions={{lanes[0].states,state_bytes},{lanes[0].cst,conv_bytes}};
        r.stream=lanes[0].st;
        r.peer_regions={{lanes[1].states,state_bytes},{lanes[1].cst,conv_bytes}};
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
    Result save_cells(std::vector<core::ConversationKv>& kv,int64_t p) override {
        if(p<0||p>at)return {Status::Error,"invalid cache position"};
        if(!CellImage{a.caches}.save(kv,p,[](auto* out,auto* in,size_t n){
            return cudaMemcpy(out,in,n,cudaMemcpyDefault)==cudaSuccess;
        }))return {Status::Error,"cache save failed"};
        return {};
    }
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
};
}
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& m){return std::make_unique<Session>(m);}
} // namespace granite::models::mistral5
