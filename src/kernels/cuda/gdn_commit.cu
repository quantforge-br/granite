// src/kernels/cuda/gdn_commit.cu - the plain GDN commit: see include/granite/kernels/gdn_window.hpp.
#include "granite/kernels/gdn_commit.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include "granite/log.hpp"

namespace granite::kernels {
namespace {

using namespace gdn_dev;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { granite::log::error("granite", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_pipe_kernel(GdnCommitLayers a, int conv_blocks) {
    const int n = min(*a.n_keep, kDecMaxT);
    if (n <= 0) return;
    commit_layers_body<kDecMaxT>(a, n, conv_blocks);
}

}  // namespace

void gdn_commit_layers(const GdnCommitLayers& a, void* stream, int blocks) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    const dim3 grid((unsigned) (blocks > 0 ? blocks : 1)), block(32, RG);
    gdn_commit_layers_pipe_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    check("gdn_commit_layers");
}

}  // namespace granite::kernels
