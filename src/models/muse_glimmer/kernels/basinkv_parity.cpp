// src/models/muse_glimmer/kernels/basinkv_parity.cpp - BasinKV (granite/models/muse_glimmer/basinkv.hpp) against a cache
// wholly on the card. Bit for bit: a chunk's attention through segments of host memory at every split count, and a
// window's or a tree's while every tile fits. Past that, the tiles a window reads against the ones the host picks by the
// same bound, and its attention against cell_attn over a cache of those tiles alone, bit for bit.
#include "granite/models/muse_glimmer/basinkv.hpp"

#include <cuda_fp16.h>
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

constexpr int kLayers = 2, kTiles = 8000, kHeads = 16, kD = kHeadDim;
constexpr int64_t kCtx = (int64_t) kTiles * kBasinTile, kLd = (2 * kHeads + 2) * kD;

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
float half(uint16_t h) {
    __half v;
    std::memcpy(static_cast<void*>(&v), &h, sizeof v);
    return __half2float(v);
}

struct Test {
    cudaStream_t st = nullptr;
    std::mt19937 rng{99};
    BasinKV b;
    BasinStage stage;
    uint8_t *ram = nullptr, *whole = make<uint8_t>((size_t) kLayers * kCtx * kKvCell), *packed = nullptr;
    std::vector<float> values;
    float *in = make<float>((size_t) kChunk * kLd), *q = make<float>((size_t) kChunk * kHeads * kD),
          *ref = make<float>((size_t) kChunk * kHeads * kD), *got = make<float>((size_t) kChunk * kHeads * kD),
          *scratch = make<float>(attn_scratch_floats());
    int32_t* tree = make<int32_t>(kRows * kTreeSlots);
    int failures = 0;

    Test() {
        check(cudaStreamCreate(&st));
        b.layers = kLayers;
        b.tiles = kTiles;
        b.hot = kBasinHot;
        b.slots = kBasinSlots;
        b.ctx = kCtx;
        void *p = nullptr, *mapped = nullptr;
        check(cudaHostAlloc(&p, b.host_bytes(), cudaHostAllocMapped));
        std::memset(p, 0, b.host_bytes());
        check(cudaHostGetDevicePointer(&mapped, p, 0));
        ram = static_cast<uint8_t*>(p);
        b.host = static_cast<uint8_t*>(mapped);
        b.pool = make<uint8_t>(b.pool_bytes());
        b.index = make<uint16_t>(b.index_bytes() / 2);
        b.scores = make<float>(b.score_floats());
        b.list = make<int32_t>(b.hot + kBasinSlots);
        const size_t slots = (size_t) kLayers * kBasinSlots;
        b.clock = {make<int32_t>((size_t) kLayers * kTiles), make<int32_t>(slots), make<int32_t>(slots), make<uint32_t>(slots / 32),
                   make<uint32_t>(slots / 32), make<int32_t>((size_t) kLayers * granite::kernels::kBasinState)};
        basin_reset(b, st);
        for (uint8_t*& x : stage.buffer) x = make<uint8_t>((size_t) BasinStage::kTiles * kBasinTileBytes);
        stage.sums = make<float>(basin_sums_floats());
        cudaStream_t copies;
        check(cudaStreamCreate(&copies));
        stage.copies = copies;
        for (void** e : {&stage.landed[0], &stage.landed[1], &stage.spent[0], &stage.spent[1]})
            check(cudaEventCreate(reinterpret_cast<cudaEvent_t*>(e)));
        packed = make<uint8_t>((size_t) (b.hot + kBasinSlots) * kBasinTileBytes);
        std::normal_distribution<float> normal;
        values.resize((size_t) 2 * kChunk * kLd);
        for (float& v : values) v = normal(rng);
    }
    void expect(bool ok, const std::string& what) {
        std::printf("%s: %s\n", what.c_str(), ok ? "ok" : "FAILED");
        failures += !ok;
    }
    CellCache on_card(int l) const { return {whole + (size_t) l * kCtx * kKvCell, kKvCell}; }
    CellCache split(int l) const {
        CellCache c = b.resident(l);
        c.host = b.host_layer(l);
        c.resident = b.hot_cells();
        return c;
    }
    // T rows' cells at pos0 into both caches and their queries into q.
    void rows(int l, int64_t pos0, int T, const int32_t* tr = nullptr) {
        const size_t off = rng() % (values.size() - (size_t) T * kLd);
        check(cudaMemcpyAsync(in, values.data() + off, (size_t) T * kLd * 4, cudaMemcpyHostToDevice, st));
        const CellCache a = on_card(l), c = split(l);
        attn_prepare(in, kLd, T, kHeads, pos0, 1e-6f, 3.0f, nullptr, q, nullptr, &a, st, tr);
        attn_prepare(in, kLd, T, kHeads, pos0, 1e-6f, 3.0f, nullptr, q, nullptr, &c, st, tr);
    }
    bool same(int T) {
        check(cudaStreamSynchronize(st));
        const size_t n = (size_t) T * kHeads * kD;
        std::vector<float> x(n), y(n);
        check(cudaMemcpy(x.data(), ref, n * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y.data(), got, n * 4, cudaMemcpyDeviceToHost));
        return std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }) && std::memcmp(x.data(), y.data(), n * 4) == 0;
    }
    void chunk(int l, int64_t pos0, int T, bool near, bool early = false) {
        const bool ahead = early && basin_prompt_ahead(stage, b.host_layer(l), pos0);
        rows(l, pos0, T);
        cell_attn(q, on_card(l), kHeads, pos0, T, scratch, ref, st);
        basin_prompt_attn(stage, near ? b.resident(l).cells : nullptr, near ? b.hot_cells() : 0, b.host_layer(l), q, kHeads, pos0, T,
                          scratch, got, st, ahead);
        expect(same(T) && ahead == (early && pos0 >= 65536), "a chunk of " + std::to_string(T) + " at " + std::to_string(pos0) + (near ? "" : ", all from the host") + (early ? ", asked for early" : ""));
    }
    int indexed = 0;
    int window(int l, int64_t pos0, int T, const int32_t* tr = nullptr) {
        const int end = (int) ((pos0 + T - 1) / kBasinTile) + 1;
        basin_retire(b, (int) (pos0 / kBasinTile), st);
        rows(l, pos0, T, tr);
        basin_index(b, l, 0, end, pos0 + T, st);
        const int n = basin_select(b, l, q, kHeads, pos0, T, st);
        basin_attn(b, l, n, q, kHeads, pos0, T, scratch, got, st, tr);
        return n;
    }
    void exact(int l, int64_t pos0, int T, const std::string& what, const int32_t* tr = nullptr) {
        const int n = window(l, pos0, T, tr);
        cell_attn(q, on_card(l), kHeads, pos0, T, scratch, ref, st, tr);
        const bool bits = same(T);
        expect(bits && n == (int) ((pos0 + T - 1) / kBasinTile) + 1, what);
    }
    void picked(int l, int64_t pos0, int T, const int32_t* tr = nullptr) {
        const int n = window(l, pos0, T, tr), last = (int) ((pos0 + T - 1) / kBasinTile) + 1;
        check(cudaStreamSynchronize(st));
        std::vector<int32_t> list(n);
        check(cudaMemcpy(list.data(), b.list, n * 4, cudaMemcpyDeviceToHost));
        const int own = (int) (pos0 / kBasinTile), sure = own - kBasinRecent, take = kBasinPick - (last - sure);
        bool shape = n == b.hot + kBasinPick && std::is_sorted(list.begin(), list.end()) &&
                     std::adjacent_find(list.begin(), list.end()) == list.end();
        std::vector<char> in_list(last, 0);
        for (int t : list) shape = shape && t >= 0 && t < last && (in_list[t] = 1);
        for (int t = 0; t < last && shape; ++t) shape = (t >= b.hot && t < sure) || in_list[t];
        // the host's weights by the same bound
        std::vector<float> hq((size_t) T * kHeads * kD);
        check(cudaMemcpy(hq.data(), q, hq.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> mid((size_t) sure * kD), reach((size_t) sure * kD), weight(sure, -1e30), s(sure);
        for (int t = 0; t < sure; ++t)
            for (int d = 0; d < kD; ++d) {
                float lo = INFINITY, hi = -INFINITY;
                for (int i = 0; i < kBasinTile; ++i) {
                    const uint8_t* cell = ram + ((size_t) l * kCtx + (size_t) t * kBasinTile + i) * kKvCell;
                    uint16_t w[2];
                    std::memcpy(w, cell + kKvCodes + 4 * (d / kKvGroup), 4);
                    const float v = ((float) ((cell[d / 2] >> (4 * (d & 1))) & 15) + half(w[1])) * half(w[0]);
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
                mid[(size_t) t * kD + d] = 0.5 * (lo + hi);
                reach[(size_t) t * kD + d] = 0.5 * (hi - lo);
            }
        for (int r = 0; r < T * kHeads; ++r) {
            const float* x = hq.data() + (size_t) r * kD;
            double m = -1e30, sum = 0;
            for (int t = 0; t < sure; ++t) {
                double v = 0;
                for (int d = 0; d < kD; ++d) v += x[d] * mid[(size_t) t * kD + d] + kBasinReach * std::fabs(x[d]) * reach[(size_t) t * kD + d];
                s[t] = v / std::sqrt((double) kD) / std::log(2.0);
                m = std::max(m, s[t]);
            }
            for (int t = 0; t < sure; ++t) sum += std::exp2(s[t] - m);
            for (int t = 0; t < sure; ++t) weight[t] = std::max(weight[t], s[t] - m - std::log2(sum));
        }
        std::vector<double> open(weight.begin() + b.hot, weight.end());
        std::nth_element(open.begin(), open.begin() + take - 1, open.end(), std::greater<>());
        const double least = open[take - 1];
        double off = 0;   // how far on the wrong side of the host's threshold a tile's weight is, at most
        for (int t = b.hot; t < sure; ++t) off = std::max(off, in_list[t] ? least - weight[t] : weight[t] - least);
        expect(shape && off < 0.02, "a window of " + std::to_string(T) + " at " + std::to_string(pos0) + " picks " +
                                        std::to_string(take) + " of " + std::to_string(sure - b.hot) + " tiles (off by " +
                                        std::to_string(off) + " bits)");
        // the same tiles as a cache of their own: nothing in these layers knows a position's number
        for (int i = 0; i < n; ++i)
            check(cudaMemcpyAsync(packed + (size_t) i * kBasinTileBytes, on_card(l).cells + (size_t) list[i] * kBasinTileBytes,
                                  kBasinTileBytes, cudaMemcpyDeviceToDevice, st));
        const int64_t at = (int64_t) (n - (last - own)) * kBasinTile + pos0 % kBasinTile;
        cell_attn(q, {packed, kKvCell}, kHeads, at, T, scratch, ref, st, tr);
        expect(same(T), std::string("its attention over them") + (tr ? ", a tree" : ""));
    }
};

// basin_prompt_attn over cells of bytes, the host's and the resident ones, against cell_attn over the same on the card.
void byte_cells(Test& t) {
    constexpr int64_t n = 200000, width = kCellOf<8>, near = 70016;
    BasinStage s = t.stage;
    s.bits = 8;
    for (uint8_t*& x : s.buffer) x = make<uint8_t>((size_t) (BasinStage::kTiles * BasinStage::tile_bytes(8)));
    void *ram = nullptr, *mapped = nullptr;
    check(cudaHostAlloc(&ram, n * width, cudaHostAllocMapped));
    std::memset(ram, 0, n * width);
    check(cudaHostGetDevicePointer(&mapped, ram, 0));
    auto* host = static_cast<uint8_t*>(mapped);
    uint8_t *whole = make<uint8_t>(n * width), *part = make<uint8_t>(near * width);
    const CellCache a{whole, width, nullptr, 0, 8}, c{part, width, host, near, 8};
    const auto rows = [&](int64_t pos0, int T) {
        const size_t off = t.rng() % (t.values.size() - (size_t) T * kLd);
        check(cudaMemcpyAsync(t.in, t.values.data() + off, (size_t) T * kLd * 4, cudaMemcpyHostToDevice, t.st));
        for (const CellCache* to : {&a, &c}) attn_prepare(t.in, kLd, T, kHeads, pos0, 1e-6f, 3.0f, nullptr, t.q, nullptr, to, t.st);
    };
    for (int64_t p = 0; p < n; p += kChunk) rows(p, (int) std::min<int64_t>(kChunk, n - p));
    const auto chunk = [&](int64_t pos0, int T, bool resident, bool early) {
        const bool ahead = early && basin_prompt_ahead(s, host, pos0);
        rows(pos0, T);
        cell_attn(t.q, a, kHeads, pos0, T, t.scratch, t.ref, t.st);
        basin_prompt_attn(s, resident ? part : nullptr, resident ? near : 0, host, t.q, kHeads, pos0, T, t.scratch, t.got, t.st, ahead);
        t.expect(t.same(T) && ahead == early, "cells of bytes: a chunk of " + std::to_string(T) + " at " + std::to_string(pos0) +
                                                  (resident ? "" : ", all from the host") + (early ? ", asked for early" : ""));
    };
    for (int T : {2048, 1000, 100, 5}) {
        chunk(near - 700, T, true, false);
        chunk(190000 + T, T, true, false);
        chunk(150003, T, false, true);
    }
    chunk(1000, 512, false, false);
    check(cudaStreamSynchronize(t.st));
    std::vector<uint8_t> x((size_t) (n * width));
    check(cudaMemcpy(x.data(), whole, x.size(), cudaMemcpyDeviceToHost));
    t.expect(std::memcmp(x.data(), ram, x.size()) == 0, "cells of bytes: host memory holds the card's");
    for (uint8_t* x : {s.buffer[0], s.buffer[1], whole, part}) check(cudaFree(x));
    check(cudaFreeHost(ram));
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("muse_glimmer_basinkv_parity: no CUDA device, skipped");
        return 77;
    }
    Test t;
    for (int l = 0; l < kLayers; ++l)
        for (int64_t p = 0; p < kCtx; p += kChunk) t.rows(l, p, (int) std::min<int64_t>(kChunk, kCtx - p));
    const int64_t hot = t.b.hot_cells(), whole = t.b.whole();
    // chunks: one split and several, below, over and past the resident tiles, ending inside a tile and a segment
    for (int T : {2048, 1000, 512, 100, 17, 5}) {
        t.chunk(0, hot - 700, T, true);
        t.chunk(1, 300000 + T, T, true);
    }
    t.chunk(0, 1000, 512, true);
    t.chunk(1, 1000, 512, false);
    t.chunk(1, 250003, 512, false);
    for (int64_t p : {65535, 65536, 250003}) t.chunk(p == 65536, p, 512, false, true);
    t.chunk(0, 70000, 300, false, true);

    std::vector<int32_t> tab(kRows * kTreeSlots, 0);
    // two branches from the root: 0-1-2-..-7 and 0-8-9-..-15
    for (int r = 0; r < kRows; ++r) {
        int32_t* w = tab.data() + (size_t) r * kTreeSlots;
        w[0] = r < 8 ? r : r - 7;
        w[1] = 0;
        for (int j = 1; j <= w[0]; ++j) w[1 + j] = r < 8 ? j : 7 + j;
    }
    check(cudaMemcpy(t.tree, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
    for (int T : {1, 7, 16}) {
        t.exact(0, hot - 5, T, "a window of " + std::to_string(T) + " over the resident tiles' end");
        t.exact(1, whole - 16, T, "a window of " + std::to_string(T) + " at the last exact positions");
    }
    t.exact(0, whole - 40, 16, "a tree while every tile fits", t.tree);
    for (int T : {1, 16}) t.picked(0, kCtx - 100, T);
    t.picked(1, kCtx - 71, 16);   // its rows end in the next tile
    t.picked(1, kCtx - 71, 16, t.tree);
    t.picked(0, 450000, 3);
    t.exact(0, whole - 16, 16, "back at the last exact positions");

    // a tree's kept path in host memory and on the card
    TreePath path{{0, 8, 9, 10}, 4};
    for (int64_t p0 : {hot - 2, kCtx - 100}) {
        t.rows(0, p0, 16);
        basin_keep(t.b, p0, path, t.st);
        const int64_t cells = kCtx * kKvCell;
        tree_keep(reinterpret_cast<uint16_t*>(t.packed), 1, 64, t.whole, kKvCell, p0, path, t.st);
        check(cudaStreamSynchronize(t.st));
        std::vector<uint8_t> x(20 * kKvCell), y(x);
        const size_t at = (size_t) p0 * kKvCell;
        check(cudaMemcpy(x.data(), t.whole + at, std::min<size_t>(x.size(), cells - at), cudaMemcpyDeviceToHost));
        bool ok = std::memcmp(x.data(), t.ram + at, x.size()) == 0;
        if (p0 < hot) {
            check(cudaMemcpy(y.data(), t.b.resident(0).cells + at, 2 * kKvCell, cudaMemcpyDeviceToHost));
            ok = ok && std::memcmp(x.data(), y.data(), 2 * kKvCell) == 0;
        }
        t.expect(ok, "a tree's kept path at " + std::to_string(p0));
    }
    byte_cells(t);
    std::printf("muse_glimmer_basinkv_parity: %d failures\n", t.failures);
    return t.failures ? 1 : 0;
}
