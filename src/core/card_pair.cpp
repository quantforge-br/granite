// src/core/card_pair.cpp - the card pair of tensor parallelism (card_pair.hpp).
#include "granite/core/card_pair.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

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

bool measure_pair_link(int a, int b, PairLink& link, std::string& err) {
    constexpr size_t kBig = 64ull << 20, kSmall = 8ull << 10;
    constexpr int kBigRuns = 5, kSmallRuns = 50;
    const int dev[2] = {a, b};
    void* buf[2] = {};
    cudaStream_t s[2] = {};
    cudaEvent_t ev[2][2] = {};
    bool ok = true;
    for (int c = 0; c < 2 && ok; ++c)
        ok = cudaSetDevice(dev[c]) == cudaSuccess && cudaMalloc(&buf[c], kBig) == cudaSuccess &&
             cudaStreamCreateWithFlags(&s[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreate(&ev[c][0]) == cudaSuccess && cudaEventCreate(&ev[c][1]) == cudaSuccess;
    // copy `bytes` from card `from` to the other `runs` times on `from`'s stream; the median, in ms
    const auto time = [&](int from, size_t bytes, int runs) {
        std::vector<float> ms;
        const int to = 1 - from;
        cudaSetDevice(dev[from]);
        for (int r = -1; r < runs && ok; ++r) {   // the first copy is a warm-up
            ok = cudaEventRecord(ev[from][0], s[from]) == cudaSuccess &&
                 cudaMemcpyPeerAsync(buf[to], dev[to], buf[from], dev[from], bytes, s[from]) == cudaSuccess &&
                 cudaEventRecord(ev[from][1], s[from]) == cudaSuccess && cudaEventSynchronize(ev[from][1]) == cudaSuccess;
            float t = 0;
            if (ok && r >= 0 && cudaEventElapsedTime(&t, ev[from][0], ev[from][1]) == cudaSuccess) ms.push_back(t);
        }
        if (ms.empty()) return 0.0;
        std::nth_element(ms.begin(), ms.begin() + (long) ms.size() / 2, ms.end());
        return (double) ms[ms.size() / 2];
    };
    for (int from = 0; from < 2 && ok; ++from) {
        const double big = time(from, kBig, kBigRuns), small = time(from, kSmall, kSmallRuns);
        link.gbps[from] = big > 0 ? (double) kBig / (big * 1e-3) / 1e9 : 0.0;
        link.us[from] = small * 1e3;
    }
    for (int c = 0; c < 2; ++c) {
        cudaSetDevice(dev[c]);
        for (cudaEvent_t e : ev[c])
            if (e) cudaEventDestroy(e);
        if (s[c]) cudaStreamDestroy(s[c]);
        if (buf[c]) cudaFree(buf[c]);
    }
    cudaSetDevice(a);
    if (!ok) {
        (void) cudaGetLastError();
        err = "the copies between the cards failed";
    }
    return ok;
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
