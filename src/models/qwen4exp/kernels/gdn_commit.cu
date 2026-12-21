// src/models/qwen4exp/kernels/gdn_commit.cu - see include/granite/models/qwen4exp/kernels/gdn_commit.hpp.
//
// The plain commit (gdn_commit_layers, gdn_window.hpp) and the scheduled ones. The items and their arithmetic are
// gdn_commit.cuh's for all of them; only who claims them differs, so every schedule leaves the state bitwise what
// gdn_commit_layers leaves.
#include "granite/models/qwen4exp/kernels/gdn_commit.hpp"

#include "granite/models/qwen4exp/kernels/gdn_commit.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include "granite/log.hpp"

namespace granite::models::qwen4exp::kernels {
namespace {

using gdn_dev::commit_layers_body;
using gdn_dev::CommitPre;
using gdn_dev::commit_pre_load;
using gdn_dev::commit_pre_run;
using gdn_dev::gdn_conv_commit_n;
using gdn_dev::RG;
using gdn_dev::S;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { granite::log::error("granite", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

// ---- the plain commit: every block takes the items of its turn.
__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_pipe_kernel(GdnCommitLayers a, int conv_blocks) {
    const int n = min(*a.n_keep, kDecMaxT);
    if (n <= 0) return;
    commit_layers_body<kDecMaxT>(a, n, conv_blocks);
}


// ---- the commit's items claimed from a device counter: the commit kernel and the finisher share them.
// A counter set is four words on four lines: claim, done, started (the epoch whose begin kernel ran), pre (the epoch
// whose commit kernel has started, so the work ordered before it is complete).
constexpr int kCtlWords = 32;
constexpr int kLineEpoch = 8, kLineFinished = 9, kLineLazy = 10;
__device__ __forceinline__ uint32_t* ctl_word(CommitCtl* c, int set, int which) {
    return c->w + (size_t) (set * 4 + which) * kCtlWords;
}
__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned long long globaltimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// The finisher's bounded waits.  A wait that has run kPollNs looks at the abort word: set, it falls through; past
// kBoundNs it sets the word to its code (bit 63, waiter 2 at bits 56..62, the wait at 48..55, the block below) and falls
// through, so a commit that never ran ends the window with garbage instead of a hang.
constexpr unsigned long long kPollNs = 1000000ull;
constexpr unsigned long long kBoundNs = 2000000000ull;
__device__ __noinline__ bool give_up(unsigned long long* word, unsigned long long elapsed, int what) {
    if (word == nullptr) return elapsed > kBoundNs;
    volatile unsigned long long* w = word;
    if (*w != 0) return true;
    if (elapsed <= kBoundNs) return false;
    *w = (1ull << 63) | (2ull << 56) | ((unsigned long long) (what & 0xff) << 48) | (unsigned long long) blockIdx.x;
    __threadfence_system();
    return true;
}
// Block-wide wait until *p == want.
__device__ __forceinline__ void spin_until_eq(const uint32_t* p, uint32_t want, unsigned long long* abort, int what) {
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const unsigned long long t0 = globaltimer();
        while (ld_acquire(p) != want) {
            __nanosleep(64);
            const unsigned long long el = globaltimer() - t0;
            if (el > kPollNs && give_up(abort, el, what)) break;
        }
    }
    __syncthreads();
}

// The layers whose windows wrote them in place (GdnCommitLayers::in_place): every one (nothing left to claim), or the
// one item's layer
__device__ __forceinline__ bool all_in_place(const GdnCommitLayers& a) {
    if (a.in_place == nullptr) return false;
    for (int l = 0; l < a.n_layers; ++l)
        if (__ldcg(a.in_place + l) == 0) return false;
    return true;
}
__device__ __forceinline__ bool in_place_item(const GdnCommitLayers& a, int i, int per_layer) {
    return a.in_place != nullptr && __ldcg(a.in_place + i / per_layer) != 0;
}
__device__ __forceinline__ int commit_total(const GdnCommitLayers& a, int conv_blocks) {
    return all_in_place(a) ? 0 : (a.h_v * (S / 32) + conv_blocks) * a.n_layers;
}

// Items claimed one counter step ahead of the loads, which are one item ahead of the run: the next item's loads and the
// claim after it are in flight while this item computes.  Finished items are added to `done` four at a time (one fence
// per batch) and at the end.  The claim is handed over in two shared slots taken in turn: a conv item has no barrier, so
// the lead may write the next claim before every thread has read the last one.
__device__ __forceinline__ void commit_drain(const GdnCommitLayers& a, int n, int conv_blocks, uint32_t* claim,
                                             uint32_t* done) {
    const int per_state = a.h_v * (S / 32), per_layer = per_state + conv_blocks, total = commit_total(a, conv_blocks);
    if (total == 0) return;
    __shared__ uint32_t s_c[2];
    const bool lead = threadIdx.x == 0 && threadIdx.y == 0;
    if (lead) {
        s_c[0] = atomicAdd(claim, 1u);
        s_c[1] = atomicAdd(claim, 1u);
    }
    __syncthreads();
    int i = (int) s_c[0], in = (int) s_c[1];
    __syncthreads();
    CommitPre<kDecMaxT> cur, nxt;
    bool cur_state = i < total && i % per_layer < per_state && !in_place_item(a, i, per_layer);
    if (cur_state) commit_pre_load(a, per_layer, n, i, cur);
    int unpub = 0, slot = 0;
    while (i < total) {
        uint32_t nn = 0;
        if (lead) nn = atomicAdd(claim, 1u);
        const bool next_state = in < total && in % per_layer < per_state && !in_place_item(a, in, per_layer);
        if (next_state) commit_pre_load(a, per_layer, n, in, nxt);
        if (cur_state) {
            commit_pre_run(a, per_layer, n, i, cur);
        } else if (i % per_layer >= per_state && !in_place_item(a, i, per_layer)) {
            const int l = i / per_layer, j = i - l * per_layer;
            gdn_conv_commit_n(a.state + (size_t) l * a.state_stride + (size_t) S * a.h_v * S,
                              a.qkv + (size_t) l * a.h_stride, a.C, n,
                              (j - per_state) * 32 * RG + threadIdx.y * 32 + threadIdx.x);
        }
        const bool flush = ++unpub == 4;
        if (flush) __syncthreads();
        if (lead) {
            if (flush) {
                __threadfence();
                atomicAdd(done, 4u);
            }
            s_c[slot] = nn;
        }
        if (flush) unpub = 0;
        __syncthreads();
        i = in;
        in = (int) s_c[slot];
        slot ^= 1;
        cur_state = next_state;
        if (next_state) cur = nxt;
    }
    if (unpub > 0) {
        __syncthreads();
        if (lead) {
            __threadfence();
            atomicAdd(done, (uint32_t) unpub);
        }
    }
}

// The epoch's counters are reset here, before anything of the epoch is claimed; `started` publishes the epoch, and the
// host word `begun` tells the host that the device side knows it.
__global__ void gdn_commit_begin_kernel(CommitCtl* ctl, const int32_t* __restrict__ epoch_src, volatile uint32_t* begun) {
    const uint32_t e = (uint32_t) *(const volatile int32_t*) epoch_src;
    *ctl_word(ctl, (int) (e & 1u), 0) = 0;
    *ctl_word(ctl, (int) (e & 1u), 1) = 0;
    ctl->w[kCtlWords * kLineEpoch] = e;
    ctl->w[kCtlWords * kLineLazy] = 0;   // the lazy layers' claims (gdn_commit_lazy)
    __threadfence();
    st_release(ctl_word(ctl, (int) (e & 1u), 2), e);
    *begun = e;
}

__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_dyn_kernel(GdnCommitLayers a, int conv_blocks, CommitCtl* ctl) {
    const uint32_t e = ctl->w[kCtlWords * kLineEpoch];
    const int set = (int) (e & 1u);
    if (blockIdx.x == 0 && threadIdx.x == 0 && threadIdx.y == 0) st_release(ctl_word(ctl, set, 3), e);
    commit_drain(a, min(*a.n_keep, kDecMaxT), conv_blocks, ctl_word(ctl, set, 0), ctl_word(ctl, set, 1));
}

// The first node of a window: when the newest epoch has not been finished by a finisher yet, claims what the commit
// kernel has not and returns once every item of the epoch is done and the commit kernel has started; the epoch is then
// marked finished.  The host has seen the epoch's begin kernel run before it launches the window.
__global__ void __launch_bounds__(32 * RG) gdn_commit_finish_kernel(GdnCommitLayers a, int conv_blocks, CommitCtl* ctl,
                                                                     unsigned long long* abort) {
    __shared__ uint32_t s_e, s_f;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        s_e = ld_acquire(ctl->w + (size_t) kCtlWords * kLineEpoch);
        s_f = ld_acquire(ctl->w + (size_t) kCtlWords * kLineFinished);
    }
    __syncthreads();
    const uint32_t e = s_e;
    if (e == s_f) return;
    const int set = (int) (e & 1u);
    spin_until_eq(ctl_word(ctl, set, 2), e, abort, 1);
    const int n = min(__ldcg(a.n_keep), kDecMaxT);
    commit_drain(a, n, conv_blocks, ctl_word(ctl, set, 0), ctl_word(ctl, set, 1));
    const int total = commit_total(a, conv_blocks);
    spin_until_eq(ctl_word(ctl, set, 1), (uint32_t) total, abort, 2);
    spin_until_eq(ctl_word(ctl, set, 3), e, abort, 3);
    if (blockIdx.x == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        __threadfence();
        st_release(ctl->w + (size_t) kCtlWords * kLineFinished, e);
    }
}

// The lazy layers' items (layer-major), claimed from the epoch's lazy counter (reset by the begin kernel): every item of
// the first `must_layers`, then more while *stop != stop_value.  A block claims only after that check, and commits every
// item it claims.
__global__ void __launch_bounds__(32 * RG) gdn_commit_lazy_kernel(GdnCommitLayers a, int conv_blocks, CommitCtl* ctl,
                                                                  int must_layers, const uint32_t* stop, uint32_t stop_value) {
    const int per_state = a.h_v * (S / 32), per_layer = per_state + conv_blocks, total = commit_total(a, conv_blocks);
    const int must = per_layer * must_layers;
    uint32_t* const claim = ctl->w + (size_t) kCtlWords * kLineLazy;
    __shared__ int s_i;
    const bool lead = threadIdx.x == 0 && threadIdx.y == 0;
    const int n = min(__ldcg(a.n_keep), kDecMaxT);
    for (;;) {
        if (lead) {
            const int c = (int) min(__ldcg(claim), (uint32_t) total);
            const bool more = c < must || (stop != nullptr && ld_acquire(stop) != stop_value);
            s_i = c < total && more ? (int) atomicAdd(claim, 1u) : total;
        }
        __syncthreads();
        const int i = s_i;
        __syncthreads();
        if (i >= total) break;
        if (in_place_item(a, i, per_layer)) continue;   // its window wrote it
        const int l = i / per_layer, j = i - l * per_layer;
        if (j < per_state) {
            CommitPre<kDecMaxT> p;
            commit_pre_load(a, per_layer, n, i, p);
            commit_pre_run(a, per_layer, n, i, p);
        } else {
            gdn_conv_commit_n(a.state + (size_t) l * a.state_stride + (size_t) S * a.h_v * S,
                              a.qkv + (size_t) l * a.h_stride, a.C, n,
                              (j - per_state) * 32 * RG + threadIdx.y * 32 + threadIdx.x);
        }
    }
}

int conv_blocks_of(const GdnCommitLayers& a) { return (a.C + 32 * RG - 1) / (32 * RG); }
unsigned grid_of(int blocks) { return (unsigned) (blocks > 0 ? blocks : 1); }

}  // namespace

void gdn_commit_layers(const GdnCommitLayers& a, void* stream, int blocks) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    const dim3 grid((unsigned) (blocks > 0 ? blocks : 1)), block(32, RG);
    gdn_commit_layers_pipe_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    check("gdn_commit_layers");
}

void gdn_commit_begin(CommitCtl* ctl, const int32_t* epoch, uint32_t* begun, void* stream) {
    gdn_commit_begin_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(ctl, epoch, begun);
    check("gdn_commit_begin");
}

void gdn_commit_layers_dyn(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks) {
    if (a.n_layers <= 0) return;
    gdn_commit_layers_dyn_kernel<<<grid_of(blocks), dim3(32, RG), 0, (cudaStream_t) stream>>>(a, conv_blocks_of(a), ctl);
    check("gdn_commit_layers_dyn");
}

void gdn_commit_finish(const GdnCommitLayers& a, CommitCtl* ctl, unsigned long long* abort, void* stream, int blocks) {
    if (a.n_layers <= 0) return;
    gdn_commit_finish_kernel<<<grid_of(blocks), dim3(32, RG), 0, (cudaStream_t) stream>>>(a, conv_blocks_of(a), ctl, abort);
    check("gdn_commit_finish");
}

void gdn_commit_lazy(const GdnCommitLayers& a, CommitCtl* ctl, int must_layers, const uint32_t* stop,
                     uint32_t stop_value, void* stream, int blocks) {
    if (a.n_layers <= 0) return;
    gdn_commit_lazy_kernel<<<grid_of(blocks), dim3(32, RG), 0, (cudaStream_t) stream>>>(a, conv_blocks_of(a), ctl,
                                                                                         must_layers, stop, stop_value);
    check("gdn_commit_lazy");
}

bool gdn_commit_lazy_none(CommitCtl* ctl) {
    const uint32_t none = 0x40000000u;
    return cudaMemcpy(ctl->w + (size_t) kCtlWords * kLineLazy, &none, 4, cudaMemcpyHostToDevice) == cudaSuccess;
}

}  // namespace granite::models::qwen4exp::kernels
