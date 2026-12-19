// QSA-guided BasinKV (https://github.com/zellige-ai/basinkv). Keep Granite's
// quantized rows and top-k order intact, changing only the physical page table.
#include "granite/models/qwen4exp/kernels/basinkv.hpp"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"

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
    for (int page = first + threadIdx.x; page <= last; page += blockDim.x) {
        const int slot = b.map[base + page];
        if (slot >= 0) {
            b.owner[slot] = 0;
            b.map[base + page] = -1;
            atomicAnd(b.used + slot / 32, ~(1u << (slot % 32)));
        }
    }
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
    const int slot = atomicCAS(b.map + base + page, -1, -2);
    if (slot == -1) {
        const int bank = page % kBasinBanks;
        b.queue[bank * kBasinBank + atomicAdd(b.state + 3 * bank, 1)] = base + page;
    } else if (slot >= 0) atomicOr(b.protect + slot / 32, 1u << (slot % 32));
}

// Exclusive prefix of both sweep counts packed into one integer. Each fits in 16 bits.
__device__ unsigned prefix(unsigned v, unsigned* sums) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned sum = v;
    for (int d = 1; d < 32; d *= 2) {
        const unsigned x = __shfl_up_sync(0xffffffff, sum, d);
        if (lane >= d) sum += x;
    }
    if (lane == 31) sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        unsigned x = sums[lane];
        for (int d = 1; d < 32; d *= 2) {
            const unsigned y = __shfl_up_sync(0xffffffff, x, d);
            if (lane >= d) x += y;
        }
        sums[lane] = x;
    }
    __syncthreads();
    return sum - v + (warp ? sums[warp - 1] : 0);
}

__global__ void assign_slots(BasinKV b) {
    const int bank = blockIdx.x;
    b.state += 3 * bank;
    b.queue += bank * kBasinBank;
    __shared__ unsigned sums[32];
    __shared__ int misses, hand;
    if (threadIdx.x == 0) {
        misses = b.state[0];
        hand = b.state[2];
        b.state[1] = misses;
        b.state[0] = 0;
    }
    __syncthreads();
    const int word = bank * Words + (hand + threadIdx.x) % Words;
    const unsigned hits = b.protect[word], old = b.used[word];
    b.protect[word] = 0;
    const unsigned cold = ~(old | hits), warm = old & ~hits;
    const unsigned before = prefix(__popc(cold) + (__popc(warm) << 16), sums);
    const int total_cold = sums[31] & 65535;
    unsigned keep = hits;
    if (misses <= total_cold && (int)(before & 65535) >= misses) keep |= old;
    for (int sweep = 0; sweep < 2; ++sweep) {
        int rank = sweep ? total_cold + (before >> 16) : before & 65535;
        unsigned mask = sweep ? warm : cold;
        while (mask && rank < misses) {
            const int bit = __ffs(mask) - 1;
            mask &= mask - 1;
            const int slot = word * 32 + bit;
            const int victim = b.owner[slot], page = b.queue[rank++];
            if (victim) b.map[victim - 1] = -1;
            b.owner[slot] = page + 1;
            b.map[page] = slot;
            keep |= 1u << bit;
            if (rank == misses) b.state[2] = (word + 1) % Words;
        }
    }
    b.used[word] = keep;
}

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
