// Sparse paged attention vs resident INT8, including CUDA graph replay and tail rewrites.
#include "models/qwen4exp/basin_layout.hpp"
#include "granite/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace granite::models::qwen4exp;
using namespace granite::models::qwen4exp::kernels;

namespace {

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
void require(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); std::exit(1); }
}

struct Arena {
    std::vector<void*> buffers;
    template<class T> T* make(size_t n) {
        T* p;
        check(cudaMalloc(&p, n * sizeof(T)));
        buffers.push_back(p);
        return p;
    }
    ~Arena() { for (void* p : buffers) check(cudaFree(p)); }
};

void test(int cards) {
    constexpr int cells = 524288, pages = cells / 4, cap = kIdxTopK + 3, layers = 10;
    const QsaShapes s = qsa_shapes(cards);
    const int heads = (int) s.n_head_kv, width = (int) s.n_head * kHeadDim;
    const size_t elements = (size_t) cells * heads * kHeadDim;
    const size_t bytes = elements * 2 + elements / 16;
    Arena arena;
    cudaStream_t st;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    Carve count(nullptr);
    basin_layout(count, layers, pages, heads);
    auto* memory = arena.make<uint8_t>(count.bytes());
    Carve carve(memory);
    BasinKV b = basin_layout(carve, layers, pages, heads);
    check(cudaMemsetAsync(memory, 0, count.bytes(), st));
    require(basin_init(b, st), "initialization");
    require(b.hot_cells() == 65536 && !b.paged(65536) && b.paged(65537), "prefix range");
    require(basin_batch(3072, cells) == 3072 && basin_batch(3072, cells + 1) == kBasinBatch &&
            basin_batch(kBasinBatch + 1, 0) == kBasinBatch, "disjoint capacity");
    int8_t* host;
    check(cudaHostAlloc(&host, bytes, cudaHostAllocMapped));
    int8_t* mapped;
    check(cudaHostGetDevicePointer(&mapped, host, 0));
    auto* resident = arena.make<int8_t>(bytes);
    std::vector<int32_t> identity(pages);
    std::iota(identity.begin(), identity.end(), 0);
    auto* table = arena.make<int32_t>(pages);
    check(cudaMemcpyAsync(table, identity.data(), pages * 4, cudaMemcpyHostToDevice, st));
    auto pools = [&](int8_t* p) {
        auto* scales = reinterpret_cast<uint16_t*>(p + 2 * elements);
        return QsaAttnPools{p, p + elements, scales, scales + elements / 64, table};
    };
    std::mt19937 rng(137);
    for (size_t i = 0; i < 2 * elements; i += 4) {
        const uint32_t x = rng();
        std::memcpy(host + i, &x, 4);
    }
    auto* scales = reinterpret_cast<uint16_t*>(host + 2 * elements);
    for (size_t i = 0; i < elements / 32; ++i) scales[i] = 0x2000 + rng() % 1024;
    check(cudaMemcpyAsync(resident, host, bytes, cudaMemcpyHostToDevice, st));
    // The test layers share an immutable suffix until the graph test rewrites layer zero.
    // Every layer still has its own prefix and logical map.
    const size_t page_size = (size_t) 4 * heads * kHeadDim, prefix = b.hot * page_size;
    const auto full = pools(resident);
    KvHistory history;
    history.pages = table;
    history.basin = b;
    history.k = mapped + prefix;
    history.v = mapped + elements + prefix;
    history.ks = reinterpret_cast<uint16_t*>(mapped + 2 * elements) + prefix / KV_Q8_GROUP;
    history.vs = history.ks + elements / KV_Q8_GROUP;
    const QsaAttnPools suffix{history.k, history.v, history.ks, history.vs, table};
    for (int l : {0, layers - 1}) {
        QsaDecKvPost post;
        history.bind(post, l, false);
        const size_t n = prefix / KV_Q8_GROUP * sizeof(uint16_t);
        check(cudaMemcpyAsync(post.k_q, full.k_q, prefix, cudaMemcpyDeviceToDevice, st));
        check(cudaMemcpyAsync(post.v_q, full.v_q, prefix, cudaMemcpyDeviceToDevice, st));
        check(cudaMemcpyAsync(post.k_scale, full.k_scale, n, cudaMemcpyDeviceToDevice, st));
        check(cudaMemcpyAsync(post.v_scale, full.v_scale, n, cudaMemcpyDeviceToDevice, st));
    }
    constexpr int max_rows = 4096;
    auto* ids = arena.make<int32_t>(cap * max_rows);
    auto* steps = arena.make<int32_t>(kStepCount * max_rows);
    auto* q = arena.make<float>(max_rows * width);
    auto* qf = arena.make<float>(max_rows * width * 2);
    auto* ref = arena.make<int8_t>(max_rows * width);
    auto* got = arena.make<int8_t>(max_rows * width);
    auto *ref_s = arena.make<float>(max_rows), *got_s = arena.make<float>(max_rows);
    auto *window_ref = arena.make<float>(8 * width), *window = arena.make<float>(8 * width);
    auto* scratch = arena.make<float>(std::max(qsa_prompt_attn_scratch_floats(max_rows, cap, s),
                                               8 * qsa_decode_attn_scratch_floats(cap, s)));
    std::vector<float> input(max_rows * width * 2);
    for (float& x : input) x = (int(rng() % 2049) - 1024) / 2048.f;
    check(cudaMemcpyAsync(qf, input.data(), input.size() * 4, cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(q, input.data(), input.size() * 2, cudaMemcpyHostToDevice, st));
    std::vector<int32_t> positions(max_rows * kStepCount), selection(max_rows * cap);
    auto prepare = [&](int n, int start, int first, bool one_bank = false) {
        for (int r = 0; r < n; ++r) {
            const int pos = start + r;
            qsa_step_fill(&positions[r * kStepCount], pos, s);
            const int base = std::min(first + (r % 256) * 512, (pos - 2) / 4 - 512);
            auto* row = &selection[r * cap];
            for (int i = 0; i < cap; ++i) {
                if (pos < cap) row[i] = i;
                else if (i >= 2048) row[i] = pos - (cap - 1 - i);
                else if (one_bank) row[i] = 4 * (b.hot + kBasinBanks * (r * 512 + i / 4)) + i % 4;
                else row[i] = 4 * base + i;
            }
        }
        check(cudaMemcpyAsync(steps, positions.data(), n * kStepCount * 4, cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(ids, selection.data(), n * cap * 4, cudaMemcpyHostToDevice, st));
    };
    auto compare = [&](int n) {
        std::vector<int8_t> a(n * width), z(n * width);
        std::vector<float> as(n), zs(n);
        check(cudaStreamSynchronize(st));
        check(cudaMemcpy(a.data(), ref, a.size(), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(z.data(), got, z.size(), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(as.data(), ref_s, n * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(zs.data(), got_s, n * sizeof(float), cudaMemcpyDeviceToHost));
        require(a == z && std::memcmp(as.data(), zs.data(), n * sizeof(float)) == 0, "attention differs from resident INT8");
        require(std::all_of(zs.begin(), zs.end(), [](float x) { return std::isfinite(x) && x > 0.f; }), "nonfinite output");
    };
    auto compare_window = [&](int n) {
        std::vector<float> a(n * width), z(n * width);
        check(cudaStreamSynchronize(st));
        check(cudaMemcpy(a.data(), window_ref, a.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(z.data(), window, z.size() * 4, cudaMemcpyDeviceToHost));
        require(std::memcmp(a.data(), z.data(), a.size() * 4) == 0, "a window's attention differs from resident INT8");
        require(std::all_of(z.begin(), z.end(), [](float x) { return std::isfinite(x); }), "nonfinite output");
    };
    auto prompt = [&](int layer, int n, int end, bool one_bank = false) {
        prepare(n, end - n, 0, one_bank);
        const int reduction = n == max_rows ? 1024 : n;
        qsa_prompt_attn(q, qf, full, ids, steps, cap, s, scratch, ref, ref_s, n, st, reduction);
        const auto view = basin_gather(b, layer, suffix, ids, steps, cap, n, st, one_bank ? 0 : end);
        qsa_prompt_attn(q, qf, view, ids, steps, cap, s, scratch, got, got_s, n, st, reduction);
        compare(n);
    };
    // The first 256 disjoint ranges fill every nonresident page of one layer.
    // A second layer must evict some of those pages, never one of its own hits.
    std::vector<int32_t> map(layers * pages);
    auto check_map = [&](int layer) {
        check(cudaMemcpy(map.data(), b.map, map.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<bool> seen(b.slots());
        for (int i = 0; i < (int) map.size(); ++i) {
            const int page = i % pages, slot = map[i];
            if (i / pages == layer) require(slot >= 0, "missing page in full union");
            if (page < b.hot) require(slot == kBasinSlots + (i / pages) * b.hot + page, "resident page moved");
            else require(slot == -1 || (slot >= 0 && slot / kBasinBank == page % kBasinBanks), "bank or miss sentinel");
            if (slot < 0) continue;
            require(!seen[slot], "aliased page");
            seen[slot] = true;
        }
    };
    prompt(0, kBasinBatch, cells, true);
    prompt(0, 256, cells);
    check_map(0);
    prompt(layers - 1, 256, cells);
    check_map(layers - 1);
    require(std::count(map.begin(), map.begin() + pages, -1) > 0, "eviction was not exercised");
    for (int end : {131064, 131072, 131080, cells}) prompt(0, max_rows, end);
    prompt(layers - 1, 70, cells);
    // Append the same rows to the unsplit and routed pools, including on
    // replay. Compare all bytes of every touched page, including untouched
    // cells of a partially rewritten page and all four scale groups.
    granite::kernels::RopeScaling rope;
    rope.freq_base = qsa_freq_base();
    KvHistory plain;
    plain.pages = table;
    plain.k = resident;
    plain.v = resident + elements;
    plain.ks = reinterpret_cast<uint16_t*>(resident + 2 * elements);
    plain.vs = plain.ks + elements / KV_Q8_GROUP;
    auto* raw_key = arena.make<float>(8 * heads * kHeadDim);
    auto* key = arena.make<float>(8 * heads * kHeadDim);
    auto* key_ref = arena.make<float>(8 * heads * kHeadDim);
    auto* pos = arena.make<int32_t>(8 * heads);
    auto* norm = arena.make<float>(kHeadDim);
    std::vector<float> ones(kHeadDim, 1.f);
    check(cudaMemcpyAsync(norm, ones.data(), kHeadDim * 4, cudaMemcpyHostToDevice, st));
    auto post = [&](const KvHistory& store, float* kcur, bool paged, int n) {
        QsaDecKvPost a;
        const auto view = store.bind(a, 0, paged);
        a.kcur = kcur;
        a.vcur = qf;
        a.k_norm = norm;
        a.pos_k = pos;
        a.steps = steps;
        a.part = 1;
        qsa_dec_kv_post(a, n, s, rope, st);
        return view;
    };
    const auto same = [&](const void* x, const void* y, size_t size) {
        std::vector<uint8_t> a(size), z(size);
        check(cudaMemcpy(a.data(), x, size, cudaMemcpyDefault));
        check(cudaMemcpy(z.data(), y, size, cudaMemcpyDefault));
        require(a == z, "KV bytes or scales differ");
    };
    auto check_page = [&](int page) {
        QsaDecKvPost a;
        const bool cold = page >= b.hot;
        const auto view = history.bind(a, 0, cold);
        const size_t i = page * page_size, j = (cold ? page - b.hot : page) * page_size;
        const size_t scale_bytes = page_size / KV_Q8_GROUP * sizeof(uint16_t);
        same(full.k_q + i, view.k_q + j, page_size);
        same(full.v_q + i, view.v_q + j, page_size);
        same(full.k_scale + i / KV_Q8_GROUP, view.k_scale + j / KV_Q8_GROUP, scale_bytes);
        same(full.v_scale + i / KV_Q8_GROUP, view.v_scale + j / KV_Q8_GROUP, scale_bytes);
    };
    for (int n : {1, 8}) for (bool paged : {false, true}) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        // K is normalized and rotated in place. Restore the projection
        // on every replay, including those timed without a new host input.
        const size_t nk = n * heads * kHeadDim;
        check(cudaMemcpyAsync(key, raw_key, nk * 4, cudaMemcpyDeviceToDevice, st));
        auto view = post(history, key, paged, n);
        if (paged) {
            basin_written(b, 0, steps, n, st);
            view = basin_gather(b, 0, view, ids, steps, cap, n, st);
        }
        qsa_dec_attn(q, view, ids, steps, cap, s, scratch, window, n, st);
        check(cudaStreamEndCapture(st, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        std::vector<int32_t> rotary(n * heads);
        for (int j = 0; j < 24; ++j) {
            // Roll back 1-3 cells of a speculative tail. The first paged
            // window straddles the split, the next starts exactly on it.
            int start = j == 0 ? 0 : b.hot_cells() - n - j % 4;
            if (paged) start = j == 0 ? b.hot_cells() + 1 - n : j == 1 ? b.hot_cells() : cells - n - j % 4;
            require(b.paged(start + n) == paged, "wrong graph range");
            prepare(n, start, (j % 12) * 8192);
            for (int r = 0; r < n; ++r)
                std::fill_n(rotary.data() + r * heads, heads, start + r);
            check(cudaMemcpyAsync(pos, rotary.data(), rotary.size() * 4, cudaMemcpyHostToDevice, st));
            for (auto* dst : {raw_key, key_ref})
                check(cudaMemcpyAsync(dst, q + nk * j, nk * 4, cudaMemcpyDeviceToDevice, st));
            check(cudaMemcpyAsync(qf, q + nk * (j + 1), nk * 4, cudaMemcpyDeviceToDevice, st));
            post(plain, key_ref, false, n);
            qsa_dec_attn(q, full, ids, steps, cap, s, scratch, window_ref, n, st);
            check(cudaGraphLaunch(exec, st));
            compare_window(n);
            for (int page = start / 4; page <= (start + n - 1) / 4; ++page) check_page(page);
        }
        cudaEvent_t begin, end;
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        check(cudaEventRecord(begin, st));
        for (int i = 0; i < 100; ++i) check(cudaGraphLaunch(exec, st));
        check(cudaEventRecord(end, st));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, begin, end));
        std::printf("TP%d %d rows, %s replay with append and attention %.2f us, cache %.2f MiB vs %.2f MiB/card\n",
                    cards, n, paged ? "paged" : "resident", ms * 10, count.bytes() / 1048576., layers * bytes / 1048576.);
        compare_window(n);
        for (int page = positions[0] / 4; page <= (positions[0] + n - 1) / 4; ++page) check_page(page);
        check(cudaEventDestroy(begin));
        check(cudaEventDestroy(end));
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    check(cudaFreeHost(host));
    check(cudaStreamDestroy(st));
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    test(2);
    test(1);
    std::puts("BasinKV: bitwise identical prompt and decode, including eviction and CUDA graph replay");
}
