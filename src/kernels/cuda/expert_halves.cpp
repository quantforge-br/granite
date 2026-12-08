// src/kernels/cuda/expert_halves.cpp - two cards' halves of the routed experts (expert_halves.hpp).
#include "granite/kernels/expert_halves.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <new>

namespace granite::kernels {

namespace {
uint64_t down_bytes(const NativeExpertLayout& L) { return L.bytes - L.down_off; }
}  // namespace

bool DownHalves::reserve(const std::vector<Layer>& layers, std::string& err) {
    layers_ = layers;
    at_.assign(layers.size() + 1, 0);
    for (size_t l = 0; l < layers.size(); ++l) at_[l + 1] = at_[l] + (uint64_t) layers[l].n_expert * down_bytes(layers[l].whole);
    stage_.reset(new (std::nothrow) uint8_t[at_.back()]);
    if (!stage_) err = "cannot hold " + std::to_string(at_.back() >> 20) + " MiB of RAM to split the experts' down rows";
    return stage_ != nullptr;
}

uint8_t* DownHalves::expert(int l, int e) const {
    return stage_.get() + at_[(size_t) l] + (uint64_t) e * down_bytes(layers_[(size_t) l].whole);
}

bool DownHalves::place(const std::vector<Dest> (&dest)[2], int device, std::string& err) {
    // a layer's half down rows and tails of every expert at a time
    uint64_t slot = 0;
    for (const Layer& y : layers_) slot = std::max<uint64_t>(slot, (uint64_t) y.n_expert * down_bytes(y.half));
    uint8_t* pin = nullptr;
    if (cudaHostAlloc((void**) &pin, slot, cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "cannot pin " + std::to_string(slot >> 20) + " MiB of RAM to place the experts' down halves";
        return false;
    }
    cudaError_t e = cudaSuccess;
    for (int c = 0; e == cudaSuccess && c < 2; ++c)
        for (size_t l = 0; e == cudaSuccess && l < layers_.size(); ++l) {
            const Layer& y = layers_[l];
            const Dest& d = dest[c][l];
            const NativeExpertLayout &L = y.whole, &H = y.half;
            const uint64_t whole = down_bytes(L), half = down_bytes(H), rows = (uint64_t) L.n_embd;
            for (int x = 0; x < y.n_expert; ++x) {
                const uint8_t* b = expert((int) l, x);
                uint8_t* h = pin + (uint64_t) x * half;
                for (uint64_t r = 0; r < rows; ++r) std::memcpy(h + r * H.d_row, b + r * L.d_row + (uint64_t) c * H.d_row, H.d_row);
                std::memcpy(h + rows * H.d_row, b + rows * L.d_row, whole - rows * L.d_row);   // the tail
            }
            if ((e = cudaSetDevice(d.device)) == cudaSuccess)
                e = cudaMemcpy2D(d.experts + H.down_off, d.stride, pin, half, half, (size_t) y.n_expert, cudaMemcpyHostToDevice);
        }
    cudaFreeHost(pin);
    cudaSetDevice(device);
    stage_.reset();
    at_.clear();
    layers_.clear();
    if (e != cudaSuccess) err = std::string("placing the experts' down halves: ") + cudaGetErrorString(e);
    return e == cudaSuccess;
}

}  // namespace granite::kernels
