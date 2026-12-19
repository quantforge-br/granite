// src/models/qwen4exp/kernels/hc_read.cu - the hyper-connection read (hc_read.hpp): one launch per window of up
// to eight rows, its stages in hc_read.cuh.
#include "granite/models/qwen4exp/kernels/hc_read.hpp"

#include "hc_read.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp {
namespace {

using namespace hc;

// `count`: the window's last launch, which counts a received exchange
__global__ void __launch_bounds__(kThreads, 1) hc_read_kernel(const HcReadArgs a, bool count) {
    __shared__ int s_item;
    const Scratch sc = scratch_of(a.scratch);
    const int n_enc = 2 * a.T, n_down = n_enc + kDownItems;
    // Exactly one ticket per block. A stage can wait only on lower tickets held by running blocks.
    if (threadIdx.x == 0) s_item = (int) atomicAdd(&sc.ctr->ticket, 1u);
    __syncthreads();
    const int item = s_item;
    if (item < n_enc)
        encode_stage(a, sc, item);
    else if (item < n_down)
        down_stage(a, sc, item - n_enc);
    else
        up_stage(a, sc, item - n_down);
    // Every up item has seen every producer's release. Only the up
    // items still access the counters. The next read is a later launch.
    if (item >= n_down && threadIdx.x == 0) {
        unsigned old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(&sc.ctr->exit) : "memory");
        if (old == kUpItems - 1) {   // every block is done with the counters
            sc.ctr->ticket = 0u;
            sc.ctr->enc = 0u;
            sc.ctr->down = 0u;
            sc.ctr->exit = 0u;
            if (count && a.peer_ll[0] != nullptr) *a.seq += 1u;
        }
    }
}

bool aligned(const void* p, size_t n) { return (reinterpret_cast<uintptr_t>(p) % n) == 0; }

void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("qwen4exp hc_read: ") + what);
}

}  // namespace

size_t hc_read_scratch_bytes() { return kScratchBytes; }

void hc_read(const HcReadArgs& a, void* stream) {
    need(a.T >= 1, "rows");
    need(a.R && aligned(a.R, 16) && a.mixed && a.w_norm && a.scratch && aligned(a.scratch, 16), "buffers");
    need(a.down_codes && aligned(a.down_codes, 16) && a.down_scales && a.up_codes && aligned(a.up_codes, 16) &&
             a.up_scales,
         "the matrices");
    need(!a.w_inject || (aligned(a.w_inject, 16) && a.inject_out), "the injection");
    need(!a.R_out || aligned(a.R_out, 16), "R_out");
    need(!a.xq || aligned(a.xq, 4), "xq");
    if (a.apply) {
        need(a.R_out && a.inj_prev, "the fold's R_out and gate");
        if (a.c_parts) {
            need(aligned(a.c_parts, 16) && a.c_w && a.c_k >= 1 && (!a.c_shared || aligned(a.c_shared, 16)),
                 "the combine");
        } else {
            need(a.bo_prev && aligned(a.bo_prev, 16), "bo_prev");
        }
    }
    need(!a.edit || (a.apply && aligned(a.edit, 16)), "the write's edit");
    need(!a.peer_ll[0] || (a.apply && !a.c_parts && aligned(a.peer_ll[0], 16) && a.peer_ll[1] && aligned(a.peer_ll[1], 16) &&
                           a.seq && a.abort),
         "the LL receive buffers and their words");
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    for (int t0 = 0; t0 < a.T; t0 += kHcReadRows) {
        HcReadArgs w = a;
        w.T = std::min(kHcReadRows, a.T - t0);
        const size_t t = (size_t) t0;
        w.R = a.R + t * kD;
        if (a.R_out) w.R_out = a.R_out + t * kD;
        if (a.bo_prev) w.bo_prev = a.bo_prev + t * kH;
        if (a.peer_ll[0])
            for (int p = 0; p < 2; ++p) w.peer_ll[p] = a.peer_ll[p] + t * kH;
        if (a.c_parts) w.c_parts = a.c_parts + t * a.c_k * kH;
        if (a.c_w) w.c_w = a.c_w + t * a.c_k;
        if (a.c_shared) w.c_shared = a.c_shared + t * kH;
        if (a.inj_prev) w.inj_prev = a.inj_prev + t * kS;
        if (a.inject_out) w.inject_out = a.inject_out + t * kS;
        w.mixed = a.mixed + t * kH;
        if (a.xq) w.xq = static_cast<uint8_t*>(a.xq) + t * (kH / 32) * 36;
        hc_read_kernel<<<2 * w.T + kDownItems + kUpItems, kThreads, 0, s>>>(w, t0 + w.T == a.T);
    }
    const cudaError_t e = stream ? cudaGetLastError() : cudaDeviceSynchronize();
    if (e != cudaSuccess) throw std::runtime_error(std::string("qwen4exp hc_read: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::qwen4exp
