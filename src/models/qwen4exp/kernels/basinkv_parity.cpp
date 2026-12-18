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
    check(cudaMemsetAsync(b.map, 0xff, layers * pages * sizeof(int32_t), st));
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
    constexpr int max_rows = 1312;
    auto* ids = arena.make<int32_t>(cap * max_rows);
    auto* steps = arena.make<int32_t>(kStepCount * max_rows);
    auto* q = arena.make<float>(max_rows * width);
    auto* qf = arena.make<float>(max_rows * width * 2);
    auto* ref = arena.make<float>(max_rows * width);
    auto* got = arena.make<float>(max_rows * width);
    auto* scratch = arena.make<float>(std::max(qsa_prompt_attn_scratch_floats(max_rows, cap, s),
                                               8 * qsa_decode_attn_scratch_floats(cap, s)));
    std::vector<float> input(max_rows * width * 2);
    for (float& x : input) x = (int(rng() % 2049) - 1024) / 2048.f;
    check(cudaMemcpyAsync(qf, input.data(), input.size() * 4, cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(q, input.data(), input.size() * 2, cudaMemcpyHostToDevice, st));
    std::vector<int32_t> positions(max_rows * kStepCount), selection(max_rows * cap);
    auto prepare = [&](int n, int start, int first) {
        for (int r = 0; r < n; ++r) {
            qsa_step_fill(&positions[r * kStepCount], start + r, s);
            // Adjacent queries may choose entirely disjoint groups. Keep the last three cells
            // in every sparse row to exercise partial pages and cache hits across graph runs.
            const int base = first + (r % kBasinBatch) * 512;
            auto* row = &selection[r * cap];
            for (int i = 0; i < cap; ++i)
                row[i] = start < cap ? i : (i < 2048 ? 4 * base + i : start + r - (cap - 1 - i));
        }
        check(cudaMemcpyAsync(steps, positions.data(), n * kStepCount * 4, cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(ids, selection.data(), n * cap * 4, cudaMemcpyHostToDevice, st));
    };
    auto compare = [&](int n) {
        std::vector<float> a(n * width), z(n * width);
        check(cudaStreamSynchronize(st));
        check(cudaMemcpy(a.data(), ref, a.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(z.data(), got, z.size() * 4, cudaMemcpyDeviceToHost));
        require(std::memcmp(a.data(), z.data(), a.size() * 4) == 0, "attention differs from resident INT8");
        require(std::all_of(z.begin(), z.end(), [](float x) { return std::isfinite(x); }), "nonfinite output");
    };
    for (int n : {70, max_rows, 1024}) {
        const int end = n == 1024 ? 4 * kBasinSlots : cells;
        prepare(n, end - n, 17);
        qsa_prompt_attn(q, qf, pools(resident), ids, steps, cap, s, scratch, ref, n, st);
        for (int r = 0; r < n;) {
            const int rows = basin_batch(n - r, end);
            auto* sel = ids + r * cap;
            auto* pos = steps + r * kStepCount;
            const auto hot = basin_gather(b, 9, pools(mapped), sel, pos, cap, rows, st, end);
            qsa_prompt_attn(q + r * width, qf + r * width * 2, hot, sel, pos, cap, s, scratch,
                            got + r * width, rows, st, n);
            r += rows;
        }
        compare(n);
    }
    for (int n : {1, 8}) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        basin_written(b, 1, steps, n, st);
        const auto hot = basin_gather(b, 1, pools(mapped), ids, steps, cap, n, st);
        qsa_dec_attn(q, hot, ids, steps, cap, s, scratch, got, n, st);
        check(cudaStreamEndCapture(st, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        for (int j = 0; j < 24; ++j) {
            const int start = j == 0 ? 0 : cells - n - (j % 3);
            prepare(n, start, (j % 12) * 8192);
            // Rewind and change the selected tail. An incomplete page must not retain rejected values.
            const size_t at = elements + (size_t) (start / 4) * 4 * heads * kHeadDim;
            std::memset(host + at, j + 1, 4 * heads * kHeadDim);
            check(cudaMemcpyAsync(resident + at, host + at, 4 * heads * kHeadDim, cudaMemcpyHostToDevice, st));
            qsa_dec_attn(q, pools(resident), ids, steps, cap, s, scratch, ref, n, st);
            check(cudaGraphLaunch(exec, st));
            compare(n);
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
        std::printf("TP%d %d rows, warm replay including attention %.2f us, cache %.2f MiB vs %.2f MiB/card\n",
                    cards, n, ms * 10, count.bytes() / 1048576., layers * bytes / 1048576.);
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
