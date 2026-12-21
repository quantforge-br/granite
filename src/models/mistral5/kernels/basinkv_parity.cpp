// src/models/mistral5/kernels/basinkv_parity.cpp - BasinKV (granite/models/mistral5/basinkv.hpp) against a cache wholly
// on the card, bit for bit: the rows written on both sides of the resident positions, decode windows and prompt chunks
// whose rows select near and far, all of one bank, disjoint from each other or past what the slots hold, rows rewritten
// as a dropped draft's are, and an emptied cache.
#include "granite/models/mistral5/basinkv.hpp"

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
using namespace granite::models::mistral5;

constexpr int kLayers = 3, kCtx = 400000, kHeads = 8, kChunkRows = 2048, kD = kSdsaHeadDim;
constexpr int64_t kLd = kHeads * kD + 2 * kD;   // a row: the queries, the key, the value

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

struct Test {
    cudaStream_t st = nullptr;
    std::mt19937 rng{4711};
    const size_t row = kv_row_bytes(KvFmt::Fp8);
    std::vector<SdsaCache> whole, split;
    BasinKV b;
    std::vector<float> values;   // a pool the calls' inputs are cut from
    float *in = make<float>(kChunkRows * kLd), *ref = make<float>((size_t) kChunkRows * kHeads * kD),
          *got = make<float>((size_t) kChunkRows * kHeads * kD);
    int32_t *pos = make<int32_t>(kChunkRows), *sel = make<int32_t>((size_t) kChunkRows * kBasinTopK),
            *at = make<int32_t>((size_t) kChunkRows * kBasinTopK);
    BasinCount* counts = make<BasinCount>(kChunkRows);
    uint8_t* scratch = make<uint8_t>(attn_scratch_bytes(kRows, kHeads, kBasinTopK, kCtx));
    std::vector<int32_t> hpos, hsel;
    int failures = 0, batches = 0;

    Test() {
        check(cudaStreamCreate(&st));
        b.layers = kLayers;
        b.ctx = kCtx;
        b.hot = BasinKV::hot_of(kCtx, kChunkRows);
        void* ram = nullptr;
        check(cudaHostAlloc(&ram, b.host_bytes(), cudaHostAllocMapped));
        std::memset(ram, 0, b.host_bytes());
        void* mapped = nullptr;
        check(cudaHostGetDevicePointer(&mapped, ram, 0));
        b.host = static_cast<uint8_t*>(mapped);
        b.rows = make<uint8_t>(b.device_bytes());
        b.clock = {make<int32_t>((size_t) kLayers * kCtx), make<int32_t>(kBasinSlots), make<int32_t>(kBasinSlots),
                   make<uint32_t>(kBasinSlots / 32), make<uint32_t>(kBasinSlots / 32),
                   make<int32_t>(kBasinBanks * granite::kernels::kBasinState)};
        basin_reset(b, st);
        uint8_t* cells = make<uint8_t>((size_t) kCtx * b.stride());
        for (int l = 0; l < kLayers; ++l) {
            SdsaCache c;
            c.kv = cells + l * row;
            c.cs = b.stride();
            whole.push_back(c);
            c.kv = b.rows + l * row;
            c.far = b.host + l * row;
            c.near = b.hot;
            split.push_back(c);
        }
        std::normal_distribution<float> normal;
        values.resize((size_t) 3 * kChunkRows * kLd);
        for (float& v : values) v = normal(rng);
        hsel.resize((size_t) kChunkRows * kBasinTopK);
    }
    void expect(bool ok, const std::string& what) {
        std::printf("%s: %s\n", what.c_str(), ok ? "ok" : "FAILED");
        failures += !ok;
    }
    void rows_at(int p0, int n) {
        hpos.resize(n);
        for (int r = 0; r < n; ++r) hpos[r] = p0 + r;
        check(cudaMemcpyAsync(pos, hpos.data(), n * 4, cudaMemcpyHostToDevice, st));
        const size_t off = rng() % (values.size() - (size_t) n * kLd);
        check(cudaMemcpyAsync(in, values.data() + off, (size_t) n * kLd * 4, cudaMemcpyHostToDevice, st));
        check(cudaStreamSynchronize(st));
    }
    // The rows' keys and values into both caches, as a call leaves them.
    void write(int layer, int p0, int n) {
        rows_at(p0, n);
        const float* k = in + kHeads * kD;
        kv_store(k, k + kD, kLd, pos, n, whole[layer], st);
        kv_store(k, k + kD, kLd, pos, n, split[layer], st);
        if (b.paged(p0 + n)) basin_written(b, layer, pos, n, st);
    }
    // Each row's selection by `pick`(row, i) made distinct, below its own position, and in order.
    template <class Pick> void select(int p0, int n, Pick pick) {
        std::vector<int32_t> s;
        for (int r = 0; r < n; ++r) {
            s.clear();
            for (int i = 0; i < kBasinTopK; ++i) s.push_back((int32_t) std::clamp<int64_t>(pick(r, i), 0, p0 + r));
            std::sort(s.begin(), s.end());
            s.erase(std::unique(s.begin(), s.end()), s.end());
            for (int p = p0 + r; (int) s.size() < kBasinTopK; --p)
                if (!std::binary_search(s.begin(), s.end(), p)) s.insert(std::lower_bound(s.begin(), s.end(), p), p);
            std::copy(s.begin(), s.end(), hsel.begin() + (size_t) r * kBasinTopK);
        }
        check(cudaMemcpy(sel, hsel.data(), (size_t) n * kBasinTopK * 4, cudaMemcpyHostToDevice));
    }
    void attend(int layer, int p0, int n, const std::string& what) {
        SdsaCache c = split[layer];
        c.kv = b.rows;
        c.cs = (int64_t) row;
        c.far = nullptr;
        if (n <= kRows) {
            sdsa_attend(in, kLd, pos, sel, n, kHeads, kBasinTopK, 1.f / 16, whole[layer], p0 + n, scratch, ref, st);
            basin_gather(b, layer, sel, n, at, st);
            sdsa_attend(in, kLd, pos, at, n, kHeads, kBasinTopK, 1.f / 16, c, p0 + n, scratch, got, st);
        } else {
            sdsa_attend_rows(in, kLd, pos, sel, n, kHeads, kBasinTopK, 1.f / 16, whole[layer], ref, st);
            std::vector<BasinCount> host(n);
            basin_count(b, sel, n, counts, st);
            check(cudaMemcpyAsync(host.data(), counts, n * sizeof(BasinCount), cudaMemcpyDeviceToHost, st));
            check(cudaStreamSynchronize(st));
            counted(host, n);
            batches = 0;
            for (int r = 0, m; r < n; r += m, ++batches) {
                m = b.holds(p0 + n) ? n : basin_take(host.data(), r, n);
                const size_t o = (size_t) r * kBasinTopK;
                basin_gather(b, layer, sel + o, m, at + o, st);
                sdsa_attend_rows(in + r * kLd, kLd, pos + r, at + o, m, kHeads, kBasinTopK, 1.f / 16, c,
                                 got + (size_t) r * kHeads * kD, st);
            }
        }
        check(cudaStreamSynchronize(st));
        const size_t m = (size_t) n * kHeads * kD;
        std::vector<float> x(m), y(m);
        check(cudaMemcpy(x.data(), ref, m * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y.data(), got, m * 4, cudaMemcpyDeviceToHost));
        const bool finite = std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); });
        expect(finite && std::memcmp(x.data(), y.data(), m * 4) == 0, what + (n > kRows ? " (" + std::to_string(batches) + " batches)" : ""));
    }
    void counted(const std::vector<BasinCount>& c, int n) {
        bool ok = true;
        for (int r = 0; r < n && ok; ++r) {
            BasinCount want{};
            const auto row_of = [&](int q) { return hsel.begin() + (size_t) q * kBasinTopK; };
            for (int i = 0; i < kBasinTopK; ++i) {
                const int p = row_of(r)[i];
                if (p < b.hot) continue;
                ++want.all[p % kBasinBanks];
                want.fresh[p % kBasinBanks] += r == 0 || !std::binary_search(row_of(r - 1), row_of(r), p);
            }
            ok = std::memcmp(&want, &c[r], sizeof want) == 0;
        }
        if (!ok) expect(false, "basin_count against the host");
    }
};

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("mistral5_basinkv_parity: no CUDA device, skipped");
        return 77;
    }
    Test t;
    t.expect(BasinKV::hot_of(1048576, 2048) == 65536 && BasinKV::hot_of(100000, 2048) == 50000 && BasinKV::hot_of(6000, 2048) == 6000 &&
             !t.b.paged(t.b.hot) && t.b.paged(t.b.hot + 1), "resident positions");
    const int hot = t.b.hot, end = kCtx - 64;
    for (int p = 0; p < end; p += kChunkRows)
        for (int l = 0; l < kLayers; ++l) t.write(l, p, std::min(kChunkRows, end - p));
    std::uniform_int_distribution<int> any(0, end - 1);
    const auto anywhere = [&](int, int) { return (int64_t) any(t.rng); };

    // a chunk over the edge of the resident positions, then chunks past what the slots hold
    t.write(1, hot - 700, kChunkRows);
    t.select(hot - 700, kChunkRows, [&](int, int i) { return (int64_t) hot - 1500 + 2 * i; });
    t.attend(1, hot - 700, kChunkRows, "a chunk over the edge");
    for (int l : {0, 2}) {
        t.write(l, end - kChunkRows, kChunkRows);
        t.select(end - kChunkRows, kChunkRows, anywhere);
        t.attend(l, end - kChunkRows, kChunkRows, "a chunk that selects anywhere, layer " + std::to_string(l));
    }
    t.select(end - kChunkRows, kChunkRows, [&](int r, int i) { return (int64_t) end - 60000 + 4 * r + 16 * i; });
    t.attend(2, end - kChunkRows, kChunkRows, "a chunk whose rows overlap");
    t.select(end - kChunkRows, kChunkRows, [&](int r, int i) { return (int64_t) hot + 4 * ((r % 24) * kBasinTopK + i); });
    t.attend(2, end - kChunkRows, kChunkRows, "a chunk of one bank, its rows disjoint");

    // decode windows; each draws the slots its layer's last one used, or another layer's
    for (int T : {1, 2, 7, 16}) {
        const int l = T % kLayers, p0 = end - 16;
        t.write(l, p0, T);
        t.select(p0, T, anywhere);
        t.attend(l, p0, T, "a window of " + std::to_string(T));
        t.attend(l, p0, T, "the same again");
        t.write(l, p0, T);   // a dropped draft: other rows at the same positions
        t.attend(l, p0, T, "its rows written again");
    }
    t.write(0, end - 16, 16);
    t.select(end - 16, 16, [&](int r, int i) { return (int64_t) hot + 4 * (r * kBasinTopK + i); });
    t.attend(0, end - 16, 16, "a window that fills a bank");
    basin_reset(t.b, t.st);
    t.attend(0, end - 16, 16, "the same from an empty cache");
    std::printf("mistral5_basinkv_parity: %d failures\n", t.failures);
    return t.failures ? 1 : 0;
}
