// src/models/hy_v4_flash/kernels/prompt_sparse.cu - what a sparse layer's heads read for a prompt's rows (granite/models/hy_v4_flash/kernels.hpp).
//
// A block has kTogether rows side by side for kBlockHeads heads and goes over the pools that one of the rows chose. The cells come
// from memory once for all of them; a row's product with sixteen that it did not choose is left out.
#include "prompt_heads.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kBlockHeads = kQueries / kTogether;
constexpr int kRowGroups = kBlockHeads / 8;                    // of queries, a row's
static_assert(kTogether <= 8 && kRowGroups * 8 * kTogether == kQueries);

struct ReadCells {
    const uint32_t* read;                                      // 256 times a pool plus a bit a row
    int first, end, many, chunks;
    __device__ __forceinline__ long place(const uint32_t* note, int chunk, int cell) const {
        const int i = (chunk * kCells + cell) / kPool;
        const long p = (long) (note[cell / kPool] >> 8) * kPool + cell % kPool;
        return i < many && p < end ? p : -1l;
    }
    __device__ __forceinline__ void ahead(int chunk, uint32_t* note) const {
        static_assert(kCells / kPool % 4 == 0 && kMostTogether % (kCells / kPool) == 0);
        if (const int i = 4 * (int) threadIdx.x; i < kCells / kPool && chunk < chunks) copy16(note + i, read + chunk * (kCells / kPool) + i);
    }
    __device__ __forceinline__ void settle(int chunk, uint32_t* note) const {
        if (const int i = 4 * (int) threadIdx.x; i < kCells / kPool)     // the thread that asked for them: nobody else knows that they are there
#pragma unroll
            for (int j = i; j < i + 4; ++j)
                if (chunk * (kCells / kPool) + j >= many) note[j] = 0u;
    }
    static constexpr bool kSkips = true;
    __device__ __forceinline__ bool any(const uint32_t* note, int, int tile, int group) const {
        static_assert(kPool == 4);
        const uint4 v = *reinterpret_cast<const uint4*>(note + 4 * tile);
        return (v.x | v.y | v.z | v.w) >> (group / kRowGroups) & 1u;
    }
    __device__ __forceinline__ bool sees(const uint32_t* note, int, int cell, int query) const {
        const uint32_t v = note[cell / kPool];
        const int row = query / kBlockHeads;
        return (v >> row & 1u) && (int) (v >> 8) * kPool + cell % kPool <= first + row;
    }
};

__global__ void __launch_bounds__(kHeadThreads) sparse_kernel(const float* __restrict__ sinks, int heads, const HeadQueries q, const LatentRows rows, const Place* at, int T,
                                                                const PromptSparse k) {
    extern __shared__ __align__(16) char shared[];
    HeadsMemory& S = *reinterpret_cast<HeadsMemory*>(shared);
    const int pos = at->pos, first = (pos / kTogether + blockIdx.y) * kTogether, from = blockIdx.x * kBlockHeads, many = k.many[blockIdx.y];
    if (many == 0) return;
    const auto place = [&](int e) {
        const int row = first + e / kBlockHeads;
        return row >= pos && row < pos + T ? (long) (row - pos) * heads + from + e % kBlockHeads : -1l;
    };
    bring_queries(S, q, place);
    const ReadCells cells{k.read + (size_t) blockIdx.y * kMostTogether, first, pos + T, many, (many * kPool + kCells - 1) / kCells};
    latent_means(S, rows, cells, [&](int e) { return __ldg(sinks + from + e % kBlockHeads); });
#pragma unroll 1
    for (int i = threadIdx.x; i < kQueries * kLatent / 8; i += kHeadThreads) {
        const int e = i / (kLatent / 8), piece = i % (kLatent / 8);
        if (const long to = place(e); to >= 0) reinterpret_cast<uint4*>(k.means + to * kLatent)[piece] = reinterpret_cast<const uint4*>(S.means[e])[piece];
    }
}

// A head's values of kEntries rows, a warp 32 of them.
constexpr int kStageUnits = 8;
__global__ void __launch_bounds__(kPromptThreads) values_kernel(const uint8_t* __restrict__ w, int heads, const uint16_t* __restrict__ means, const uint16_t* __restrict__ sigmoids,
                                                                int T, const Act8 out) {
    extern __shared__ __align__(16) char shared[];
    constexpr int kUnits = kLatent / 16;
    static_assert(kHeadDim == 32 * kPromptWarps && kUnits % kStageUnits == 0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, head = blockIdx.y, cols = heads * kHeadDim, col = head * kHeadDim + 32 * warp;
    const Pass rows(blockIdx.x, T);
    float f[kEights][8];
    unit_product(f, *reinterpret_cast<UnitRoom<kStageUnits>*>(shared), w + ((size_t) head * kPromptWarps + warp) * kUnits * kUnitBytes, kUnits, means, rows.n,
                 [&](int e) { return rows(e) * heads + head; });
#pragma unroll
    for (int n = 0; n < kEights; ++n) {
        if (8 * n >= rows.n) break;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 8 * n + 2 * t + i;
            const uint16_t* const open = sigmoids + (size_t) rows(e < rows.n ? e : 0) * cols + col + g;
#pragma unroll
            for (int r = 0; r < 4; ++r) f[n][2 * r + i] = e < rows.n ? __fmul_rn(f[n][2 * r + i], bk::half_value(open[8 * r])) : 0.0f;
        }
        round_unit(f[n], n, out, cols, col, [&](int e) { return e < rows.n ? (long) rows(e) : -1l; });
    }
}

bool prompt_rows(int T) { return T >= 1 && T <= kChunk; }

}  // namespace

void prompt_sparse(const HeadWeights& w, int heads, const HeadQueries& q, const SparseCache& c, const Place* at, int T, const PromptSparse& k, void* stream) {
    require(prompt_rows(T) && heads % kBlockHeads == 0, "prompt_sparse: rows");
    allow_shared(sparse_kernel, sizeof(HeadsMemory), "prompt_sparse");
    sparse_kernel<<<dim3(heads / kBlockHeads, prompt_unions(T)), kHeadThreads, sizeof(HeadsMemory), (cudaStream_t) stream>>>(w.sinks, heads, q, {c.latent, c.scale, c.rope}, at, T, k);
    check_launch("prompt_sparse");
}
void prompt_values(const HeadWeights& w, int heads, const uint16_t* sigmoids, int T, const PromptSparse& k, const Act8& out, void* stream) {
    require(prompt_rows(T), "prompt_values: rows");
    allow_shared(values_kernel, sizeof(UnitRoom<kStageUnits>), "prompt_values");
    values_kernel<<<dim3(passes(T), heads), kPromptThreads, sizeof(UnitRoom<kStageUnits>), (cudaStream_t) stream>>>(w.v_b, heads, k.means, sigmoids, T, out);
    check_launch("prompt_values");
}

}  // namespace granite::models::hy_v4_flash
