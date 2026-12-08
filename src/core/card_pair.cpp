// src/core/card_pair.cpp - the card pair of tensor parallelism (card_pair.hpp).
#include "granite/core/card_pair.hpp"

#include <cuda_runtime.h>

namespace granite::core {

namespace {
constexpr int kWords = 3;
}  // namespace

std::string pair_cards(int a, int b) {
    const auto reach = [](int from, int to) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can || cudaSetDevice(from) != cudaSuccess) return false;
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
    };
    const bool linked = reach(a, b) && reach(b, a);
    cudaDeviceProp p0{}, p1{};
    const bool props = cudaGetDeviceProperties(&p0, a) == cudaSuccess && cudaGetDeviceProperties(&p1, b) == cudaSuccess;
    (void) cudaGetLastError();
    cudaSetDevice(a);
    if (!linked) return "no peer access between them";
    if (!props) return "their properties cannot be read";
    if (p0.multiProcessorCount != p1.multiProcessorCount || p0.sharedMemPerBlockOptin != p1.sharedMemPerBlockOptin)
        return "their SM counts or shared memory differ";
    return {};
}

PairWords::~PairWords() {
    for (int c = 0; c < 2; ++c)
        if (words_[c]) {
            cudaSetDevice(dev_[c]);
            cudaFree(words_[c]);
        }
    if (words_[0]) cudaSetDevice(dev_[0]);
    if (abort_) cudaFreeHost(abort_);
}

bool PairWords::init(const int devices[2], std::string& err) {
    bool ok = true;
    for (int c = 0; c < 2 && ok; ++c) {
        dev_[c] = devices[c];
        void* p = nullptr;
        ok = cudaSetDevice(devices[c]) == cudaSuccess && cudaMalloc(&p, kWords * sizeof(uint32_t)) == cudaSuccess &&
             cudaMemset(p, 0, kWords * sizeof(uint32_t)) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
        words_[c] = static_cast<uint32_t*>(p);
    }
    void* h = nullptr;
    ok = ok && cudaHostAlloc(&h, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
    if (h) {
        abort_ = static_cast<uint32_t*>(h);
        *(volatile uint32_t*) abort_ = 0;
    }
    cudaSetDevice(devices[0]);
    if (!ok) {
        (void) cudaGetLastError();
        err = "cannot allocate the cards' exchange words";
    }
    return ok;
}

kernels::Exchange PairWords::of(int card) const {
    kernels::Exchange e;
    e.sent = words_[card];
    e.box = words_[card] + 1;
    e.peer_box = words_[1 - card] + 1;
    e.abort = abort_;
    return e;
}

}  // namespace granite::core
