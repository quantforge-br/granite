// src/models/mistral5/kernels/basinkv.cu - BasinKV for the sparse MQA (granite/models/mistral5/basinkv.hpp).
#include "granite/models/mistral5/basinkv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

namespace bk = granite::kernels;

constexpr int kThreads = 256;
constexpr int kWords = kBasinBank / 32;
constexpr int kFillBlocks = 64;      // blocks a bank's missing rows are dealt to

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__global__ void __launch_bounds__(kThreads) reset_kernel(int32_t* __restrict__ map, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x; i < n; i += (int64_t) gridDim.x * kThreads) map[i] = -1;
}

__global__ void __launch_bounds__(kThreads) written_kernel(bk::BasinClock c, int base, int hot, const int32_t* __restrict__ pos,
                                                            int rows) {
    const int r = blockIdx.x * kThreads + threadIdx.x;
    if (r < rows && pos[r] >= hot) bk::clock_drop(c, base + pos[r]);
}

// Block per row: its selected positions past the resident ones by bank, and those the row before it did not select.
// Both rows are in position order.
__global__ void __launch_bounds__(kThreads) count_kernel(int hot, const int32_t* __restrict__ sel, BasinCount* __restrict__ counts) {
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int32_t* row = sel + (size_t) r * kBasinTopK;
    const int32_t* prev = row - kBasinTopK;
    __shared__ int part[2 * kBasinBanks][kThreads / 32];
    int all[kBasinBanks] = {}, fresh[kBasinBanks] = {};
    for (int i = threadIdx.x; i < kBasinTopK; i += kThreads) {
        const int p = row[i];
        if (p < hot) continue;
        ++all[p % kBasinBanks];
        bool seen = false;
        if (r > 0) {
            int lo = 0, hi = kBasinTopK;   // the first of prev at or past p
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (prev[mid] < p) lo = mid + 1;
                else hi = mid;
            }
            seen = lo < kBasinTopK && prev[lo] == p;
        }
        fresh[p % kBasinBanks] += !seen;
    }
#pragma unroll
    for (int b = 0; b < kBasinBanks; ++b) {
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            all[b] += __shfl_xor_sync(0xffffffffu, all[b], o);
            fresh[b] += __shfl_xor_sync(0xffffffffu, fresh[b], o);
        }
        if (lane == 0) {
            part[b][w] = all[b];
            part[kBasinBanks + b][w] = fresh[b];
        }
    }
    __syncthreads();
    if (threadIdx.x < 2 * kBasinBanks) {
        int s = 0;
        for (int j = 0; j < kThreads / 32; ++j) s += part[threadIdx.x][j];
        reinterpret_cast<int32_t*>(counts + r)[threadIdx.x] = s;
    }
}

__global__ void __launch_bounds__(kThreads) want_kernel(bk::BasinClock c, int base, int hot, const int32_t* __restrict__ sel,
                                                         int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const int p = sel[i];
    if (p < hot) return;
    const int bank = p % kBasinBanks;
    bk::clock_want(c, base + p, bank, bank * kBasinBank);
}

__global__ void __launch_bounds__(kWords) assign_kernel(bk::BasinClock c) { bk::clock_assign<kWords>(c, blockIdx.x); }

// Grid (block, bank): the bank's missing rows into their slots, 16 bytes a thread.
__global__ void __launch_bounds__(kThreads) fill_kernel(BasinKV b, int layer) {
    const int bank = blockIdx.y, words = (int) (kv_row_bytes(b.fmt) / 16);
    const int32_t* queue = b.clock.queue + bank * kBasinBank;
    const int n = b.clock.state[bk::kBasinState * bank + 1] * words, base = layer * b.ctx;
    uint4* slots = reinterpret_cast<uint4*>(b.rows + (size_t) b.hot * b.stride());
    const uint4* host = reinterpret_cast<const uint4*>(b.host + (size_t) layer * kv_row_bytes(b.fmt));
    const int64_t stride = b.stride() / 16;
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < n; i += kFillBlocks * kThreads) {
        const int page = queue[i / words], w = i % words;
        slots[(size_t) b.clock.map[page] * words + w] = host[(int64_t) (page - base - b.hot) * stride + w];
    }
}

__global__ void __launch_bounds__(kThreads) place_kernel(const int32_t* __restrict__ map, int layers, int layer, int hot,
                                                          const int32_t* __restrict__ sel, int32_t* __restrict__ at, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const int p = sel[i];
    at[i] = p < hot ? p * layers + layer : hot * layers + map[p];
}

unsigned blocks_of(int64_t n) { return (unsigned) ((n + kThreads - 1) / kThreads); }

}  // namespace

void basin_reset(const BasinKV& b, void* stream) {
    if (b.hot >= b.ctx) return;
    const auto st = (cudaStream_t) stream;
    const bk::BasinClock& c = b.clock;
    const int64_t pages = (int64_t) b.layers * b.ctx;
    cudaMemsetAsync(c.owner, 0, kBasinSlots * sizeof(int32_t), st);
    cudaMemsetAsync(c.used, 0, kBasinSlots / 8, st);
    cudaMemsetAsync(c.protect, 0, kBasinSlots / 8, st);
    cudaMemsetAsync(c.state, 0, kBasinBanks * bk::kBasinState * sizeof(int32_t), st);
    reset_kernel<<<std::min(blocks_of(pages), 4096u), kThreads, 0, st>>>(c.map, pages);
    check("basin_reset");
}

void basin_written(const BasinKV& b, int layer, const int32_t* pos, int rows, void* stream) {
    if (rows <= 0) return;
    written_kernel<<<blocks_of(rows), kThreads, 0, (cudaStream_t) stream>>>(b.clock, layer * b.ctx, b.hot, pos, rows);
    check("basin_written");
}

void basin_count(const BasinKV& b, const int32_t* sel, int rows, BasinCount* counts, void* stream) {
    if (rows <= 0) return;
    count_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(b.hot, sel, counts);
    check("basin_count");
}

int basin_take(const BasinCount* counts, int first, int rows) {
    int held[kBasinBanks];
    std::copy_n(counts[first].all, kBasinBanks, held);
    int n = 1;
    for (; first + n < rows; ++n) {
        bool fits = true;
        for (int b = 0; b < kBasinBanks; ++b) fits = fits && held[b] + counts[first + n].fresh[b] <= kBasinBank;
        if (!fits) break;
        for (int b = 0; b < kBasinBanks; ++b) held[b] += counts[first + n].fresh[b];
    }
    return n;
}

void basin_gather(const BasinKV& b, int layer, const int32_t* sel, int rows, int32_t* at, void* stream) {
    if (rows <= 0) return;
    if (layer < 0 || layer >= b.layers) throw std::runtime_error("mistral5 basin_gather: no such layer");
    const auto st = (cudaStream_t) stream;
    const int64_t n = (int64_t) rows * kBasinTopK;
    const int base = layer * b.ctx;
    want_kernel<<<blocks_of(n), kThreads, 0, st>>>(b.clock, base, b.hot, sel, n);
    assign_kernel<<<kBasinBanks, kWords, 0, st>>>(b.clock);
    fill_kernel<<<dim3(kFillBlocks, kBasinBanks), kThreads, 0, st>>>(b, layer);
    place_kernel<<<blocks_of(n), kThreads, 0, st>>>(b.clock.map + base, b.layers, layer, b.hot, sel, at, n);
    check("basin_gather");
}

}  // namespace granite::models::mistral5
