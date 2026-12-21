// QSA-guided BasinKV (https://github.com/zellige-ai/basinkv). Keep Granite's
// quantized rows and top-k order intact, changing only the physical page table.
#include "granite/models/qwen4exp/kernels/basinkv.hpp"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"
#include "granite/kernels/basin_clock.cuh"

#include <cuda_runtime.h>
#include <stdexcept>

namespace granite::models::qwen4exp::kernels {
namespace {

constexpr int Words = kBasinBank / 32;
static_assert(Words == 1024 && KV_Q8_GROUP == 64 && kHeadDim == 256);

__global__ void init_map(BasinKV b) {
    const int page = blockIdx.x * blockDim.x + threadIdx.x, layer = blockIdx.y;
    if (page < b.pages) b.map[layer * b.pages + page] = page < b.hot ? kBasinSlots + layer * b.hot + page : -1;
}

__global__ void invalidate(BasinKV b, int base, const int32_t* steps, int rows) {
    const int first = max(b.hot, steps[kStepPos] / 4);
    const int last = steps[(rows - 1) * kStepCount + kStepPos] / 4;
    for (int page = first + threadIdx.x; page <= last; page += blockDim.x) granite::kernels::clock_drop(b.clock(), base + page);
}

// Consecutive cells of a page are adjacent even when top-k truncates a tie.
// Hits must survive BOTH CLOCK sweeps. No CPU read of the union size.
__global__ void collect(BasinKV b, int base, const int32_t* ids, const int32_t* steps, int cap) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= steps[row * kStepCount + kStepWidth]) return;
    ids += row * cap;
    const int page = ids[i] / 4;
    if (page < b.hot || (i && ids[i - 1] / 4 == page)) return;
    const int bank = page % kBasinBanks;
    granite::kernels::clock_want(b.clock(), base + page, bank, bank * kBasinBank);
}

__global__ void assign_slots(BasinKV b) { granite::kernels::clock_assign<Words>(b.clock(), blockIdx.x); }

// A CTA copies one complete page at a time, including the original fp16 scale bits.
__global__ void fill(BasinKV b, int base, QsaAttnPools host) {
    const int bank = blockIdx.y;
    b.queue += bank * kBasinBank;
    const int n = b.state[bank * 3 + 1];
    const int vectors = b.heads * 4 * kHeadDim / 16;
    const int scales = b.heads * 4;
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int page = b.queue[i], src = page - base - b.hot, dst = b.map[page];
        for (int t = threadIdx.x; t < vectors; t += blockDim.x) {
            reinterpret_cast<uint4*>(b.k)[dst * vectors + t] = reinterpret_cast<const uint4*>(host.k_q)[src * vectors + t];
            reinterpret_cast<uint4*>(b.v)[dst * vectors + t] = reinterpret_cast<const uint4*>(host.v_q)[src * vectors + t];
        }
        const int j = threadIdx.x;
        if (j < scales) {
            reinterpret_cast<uint2*>(b.ks)[dst * scales + j] = reinterpret_cast<const uint2*>(host.k_scale)[src * scales + j];
            reinterpret_cast<uint2*>(b.vs)[dst * scales + j] = reinterpret_cast<const uint2*>(host.v_scale)[src * scales + j];
        }
    }
}

}  // namespace

bool basin_init(BasinKV b, void* stream) {
    init_map<<<dim3((b.pages + 255) / 256, b.layers), 256, 0, static_cast<cudaStream_t>(stream)>>>(b);
    return cudaGetLastError() == cudaSuccess;
}

void basin_written(BasinKV b, int layer, const int32_t* steps, int rows, void* stream) {
    invalidate<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(b, layer * b.pages, steps, rows);
}

QsaAttnPools basin_gather(BasinKV b, int layer, const QsaAttnPools& host, const int32_t* ids,
                          const int32_t* steps, int cap, int rows, void* stream, int prefix_cells) {
    if (layer < 0 || layer >= b.layers || rows < 1 || rows > basin_batch(rows, prefix_cells) || cap != kIdxTopK + 3)
        throw std::invalid_argument("invalid BasinKV selection shape");
    const auto s = static_cast<cudaStream_t>(stream);
    const int base = layer * b.pages;
    collect<<<dim3((cap + 255) / 256, rows), 256, 0, s>>>(b, base, ids, steps, cap);
    assign_slots<<<kBasinBanks, Words, 0, s>>>(b);
    fill<<<dim3(256 / kBasinBanks, kBasinBanks), 128, 0, s>>>(b, base, host);
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    return {b.k, b.v, b.ks, b.vs, b.map + base};
}

}  // namespace granite::models::qwen4exp::kernels
