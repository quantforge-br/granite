// src/models/muse_glimmer/kernels/basinkv_parity.cpp - BasinKV (granite/models/muse_glimmer/basinkv.hpp) against a cache
// wholly on the card, for cells of 4 bits and of bytes. Bit for bit: a chunk's attention through segments of host memory at
// every split count, its first segment asked for early or not, and the cells attn_prepare leaves in host memory.
#include "granite/models/muse_glimmer/basinkv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace granite::models::muse_glimmer;

constexpr int kHeads = 16, kD = kHeadDim;
constexpr int64_t kLd = (2 * kHeads + 2) * kD, kSegment = (int64_t) BasinStage::kTiles * kBasinTile;

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T> T* make(size_t n) {
    void* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)));
    check(cudaMemset(p, 0, n * sizeof(T)));
    return static_cast<T*>(p);
}

// A layer's cells of `bits` for `ctx` positions, on the card and in host memory.
struct Test {
    const int bits;
    const int64_t ctx, width = kv_cell(bits);
    cudaStream_t st = nullptr;
    std::mt19937 rng{99};
    BasinStage stage;
    uint8_t *ram = nullptr, *mapped = nullptr, *whole = make<uint8_t>((size_t) (ctx * width));
    std::vector<float> values;
    float *in = make<float>((size_t) kChunk * kLd), *q = make<float>((size_t) kChunk * kHeads * kD),
          *ref = make<float>((size_t) kChunk * kHeads * kD), *got = make<float>((size_t) kChunk * kHeads * kD),
          *scratch = make<float>(attn_scratch_floats());
    int failures = 0;

    Test(int bits, int64_t ctx) : bits(bits), ctx(ctx) {
        check(cudaStreamCreate(&st));
        void *p = nullptr, *m = nullptr;
        check(cudaHostAlloc(&p, (size_t) (ctx * width), cudaHostAllocMapped));
        std::memset(p, 0, (size_t) (ctx * width));
        check(cudaHostGetDevicePointer(&m, p, 0));
        ram = static_cast<uint8_t*>(p);
        mapped = static_cast<uint8_t*>(m);
        stage.bits = bits;
        for (uint8_t*& x : stage.buffer) x = make<uint8_t>((size_t) (BasinStage::kTiles * BasinStage::tile_bytes(bits)));
        stage.sums = make<float>(basin_sums_floats());
        cudaStream_t copies;
        check(cudaStreamCreate(&copies));
        stage.copies = copies;
        for (void** e : {&stage.landed[0], &stage.landed[1], &stage.spent[0], &stage.spent[1]})
            check(cudaEventCreate(reinterpret_cast<cudaEvent_t*>(e)));
        std::normal_distribution<float> normal;
        values.resize((size_t) 2 * kChunk * kLd);
        for (float& v : values) v = normal(rng);
        for (int64_t at = 0; at < ctx; at += kChunk) rows(at, (int) std::min<int64_t>(kChunk, ctx - at));
    }
    ~Test() {
        check(cudaStreamSynchronize(st));
        for (void* e : {stage.landed[0], stage.landed[1], stage.spent[0], stage.spent[1]}) check(cudaEventDestroy(static_cast<cudaEvent_t>(e)));
        check(cudaStreamDestroy(static_cast<cudaStream_t>(stage.copies)));
        check(cudaStreamDestroy(st));
        for (void* p : {(void*) stage.buffer[0], (void*) stage.buffer[1], (void*) stage.sums, (void*) whole, (void*) in, (void*) q,
                        (void*) ref, (void*) got, (void*) scratch})
            check(cudaFree(p));
        check(cudaFreeHost(ram));
    }
    void expect(bool ok, const std::string& what) {
        std::printf("cells of %d bits: %s: %s\n", bits, what.c_str(), ok ? "ok" : "FAILED");
        failures += !ok;
    }
    CellCache on_card() const { return {whole, width, bits}; }
    // T rows' cells at pos0 into both caches and their queries into q.
    void rows(int64_t pos0, int T) {
        const size_t off = rng() % (values.size() - (size_t) T * kLd);
        check(cudaMemcpyAsync(in, values.data() + off, (size_t) T * kLd * 4, cudaMemcpyHostToDevice, st));
        for (const CellCache& to : {on_card(), CellCache{mapped, width, bits, true}})
            attn_prepare(in, kLd, T, kHeads, pos0, 1e-6f, 3.0f, nullptr, q, nullptr, &to, st);
    }
    bool same(int T) {
        check(cudaStreamSynchronize(st));
        const size_t n = (size_t) T * kHeads * kD;
        std::vector<float> x(n), y(n);
        check(cudaMemcpy(x.data(), ref, n * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y.data(), got, n * 4, cudaMemcpyDeviceToHost));
        return std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }) && std::memcmp(x.data(), y.data(), n * 4) == 0;
    }
    void chunk(int64_t pos0, int T, bool early = false) {
        const bool ahead = early && basin_prompt_ahead(stage, mapped, pos0);
        rows(pos0, T);
        cell_attn(q, on_card(), kHeads, pos0, T, scratch, ref, st);
        basin_prompt_attn(stage, mapped, q, kHeads, pos0, T, scratch, got, st, ahead);
        expect(same(T) && ahead == (early && pos0 >= kSegment),
               "a chunk of " + std::to_string(T) + " at " + std::to_string(pos0) + (early ? ", asked for early" : ""));
    }
    int run() {
        // one split and several; within the first segment, over its end and past it, ending inside a tile and a segment
        for (int T : {2048, 1000, 512, 384, 192, 128, 100, 17, 5}) {
            chunk(1000, T);
            chunk(kSegment - T / 2, T);
            chunk(2 * kSegment + 18931 + T, T);
            chunk(2 * kSegment + 18931, T, true);
        }
        for (int64_t at : {(int64_t) 0, kSegment - 1, kSegment, ctx - 512}) chunk(at, 512, true);
        check(cudaStreamSynchronize(st));
        std::vector<uint8_t> x((size_t) (ctx * width));
        check(cudaMemcpy(x.data(), whole, x.size(), cudaMemcpyDeviceToHost));
        expect(std::memcmp(x.data(), ram, x.size()) == 0, "host memory holds the card's");
        return failures;
    }
};

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("muse_glimmer_basinkv_parity: no CUDA device, skipped");
        return 77;
    }
    const int failures = Test(4, 512000).run() + Test(8, 200000).run();
    std::printf("muse_glimmer_basinkv_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
