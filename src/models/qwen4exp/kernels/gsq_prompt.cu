// src/models/qwen4exp/kernels/gsq_prompt.cu - the routed experts of a prompt chunk (gsq_prompt.hpp): the plan, the
// activation blocks and the launch of a product's tiles.
//
// The activation rounding is llama.cpp's (ggml-cuda/quantize.cu, quantize_mmq_q8_1 with a scale per 32 values; MIT,
// llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d, Copyright (c) 2023-2026 The ggml authors, see
// THIRD_PARTY_LICENSES): the blocks hold the bytes that kernel writes.
#include "granite/models/qwen4exp/kernels/gsq_prompt.hpp"

#include "gsq_prompt.cuh"
#include "granite/kernels/half_bits.cuh"

#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp::kernels::gsq_prompt {
namespace {

constexpr int kSortPairs = 1024;   // pairs a counting block takes
constexpr int kMaxExpert = 512;
constexpr int kBlockValues = 128;  // values of an activation block
constexpr int kQuantThreads = 128;
constexpr int kGroup = 4;          // row tiles a block takes when a row tile is one pass

// 128 values of an activation row: a scale per 32 values, then the codes. The blocks lie block column by block
// column, each column holding one block of every row.
struct Q8Block {
    float d4[4];
    int8_t qs[kBlockValues];
};
static_assert(sizeof(Q8Block) == kYWords * sizeof(int), "an activation block is the tile's column of words");
static_assert(sizeof(Q8Block) % sizeof(uint4) == 0, "an activation block is whole 16-byte words");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gsq_prompt ") + what + ": " + cudaGetErrorString(e));
}

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }
unsigned blocks256(int64_t n) { return (unsigned) ((n + 255) / 256); }
int sort_blocks(int pairs) { return (pairs + kSortPairs - 1) / kSortPairs; }

// Block b counts the experts of pairs [b kSortPairs, (b + 1) kSortPairs).
__global__ void __launch_bounds__(256) sort_count_kernel(const int32_t* __restrict__ ids, int pairs, int n_expert,
                                                         int32_t* __restrict__ counts) {
    __shared__ int32_t hist[kMaxExpert];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) hist[e] = 0;
    __syncthreads();
    const int lo = blockIdx.x * kSortPairs, hi = min(pairs, lo + kSortPairs);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) atomicAdd(&hist[ids[i]], 1);
    __syncthreads();
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) counts[(size_t) blockIdx.x * n_expert + e] = hist[e];
}

// One block: each expert's first entry (bounds) and each counting block's first entry of each expert (counts, in place).
__global__ void __launch_bounds__(kMaxExpert) sort_scan_kernel(int32_t* __restrict__ counts, int n_blocks, int n_expert,
                                                               int pairs, int32_t* __restrict__ bounds) {
    __shared__ int32_t total[kMaxExpert];
    const int e = threadIdx.x;
    int run = 0;
    if (e < n_expert)
        for (int b = 0; b < n_blocks; ++b) {
            const int c = counts[(size_t) b * n_expert + e];
            counts[(size_t) b * n_expert + e] = run;
            run += c;
        }
    total[e] = e < n_expert ? run : 0;
    __syncthreads();
    if (e == 0) {
        int at = 0;
        for (int x = 0; x < n_expert; ++x) {
            const int t = total[x];
            total[x] = at;
            at += t;
        }
    }
    __syncthreads();
    if (e < n_expert) {
        bounds[e] = total[e];
        for (int b = 0; b < n_blocks; ++b) counts[(size_t) b * n_expert + e] += total[e];
    }
    if (e == 0) bounds[n_expert] = pairs;
}

// One warp a counting block: its pairs in order, 32 at a time; a pair's place is its expert's next entry plus the lanes
// before it with the same expert, so the entries of an expert keep the pairs' order.
__global__ void __launch_bounds__(32) sort_scatter_kernel(const int32_t* __restrict__ ids, int pairs, int k, int n_expert,
                                                          const int32_t* __restrict__ counts, int32_t* __restrict__ tok,
                                                          int32_t* __restrict__ dst, int32_t* __restrict__ exp) {
    __shared__ int32_t next[kMaxExpert];
    const int lane = threadIdx.x;
    for (int e = lane; e < n_expert; e += 32) next[e] = counts[(size_t) blockIdx.x * n_expert + e];
    __syncwarp();
    const int lo = blockIdx.x * kSortPairs, hi = min(pairs, lo + kSortPairs);
    for (int i0 = lo; i0 < hi; i0 += 32) {
        const int i = i0 + lane;
        const int e = i < hi ? ids[i] : -1;
        const unsigned same = __match_any_sync(0xffffffffu, e);
        const int rank = __popc(same & ((1u << lane) - 1u));
        if (e >= 0) {
            const int at = next[e] + rank;
            tok[at] = i / k;
            dst[at] = i;
            exp[at] = e;
        }
        __syncwarp();
        if (e >= 0 && rank == 0) next[e] += __popc(same);
        __syncwarp();
    }
}

// Block (row, y): 512 values of the row, four a thread; 8 threads share a scale.
template <class X>
__global__ void quantize_kernel(const X* __restrict__ x, Q8Block* __restrict__ y, const int64_t cols,
                                const int64_t padded, const int rows) {
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= padded) return;
    const int64_t base_idx = (int64_t) blockIdx.x * cols;
    const int64_t k_block = i0 / kBlockValues;   // the row's block
    const int64_t iqs = i0 % kBlockValues;       // the value in it

    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < cols) {
        if constexpr (sizeof(X) == 4) xi = *(const float4*) (x + base_idx + i0);
        else xi = granite::kernels::half_values(*(const uint2*) (x + base_idx + i0));
    }
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, 32));

    const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;   // a group of zeros has the scale zero
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d = amax > 0.0f ? 1.0f / d_inv : 0.0f;

    const int64_t ib = k_block * rows + blockIdx.x;
    char4* yqs4 = (char4*) y[ib].qs;
    yqs4[iqs / 4] = q;
    if (iqs % 32 == 0) y[ib].d4[iqs / 32] = d;
}

// Word `w` (16 bytes) of row blockIdx.x: its blocks out of row ids[blockIdx.x] of `src`.
__global__ void gather_kernel(const uint4* __restrict__ src, int64_t src_rows, const int32_t* __restrict__ ids,
                              uint4* __restrict__ dst, int64_t rows, int64_t words) {
    constexpr int64_t kWords = sizeof(Q8Block) / sizeof(uint4);
    const int64_t w = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (w >= words) return;
    const int64_t r = blockIdx.x, kb = w / kWords, j = w - kb * kWords;
    dst[(kb * rows + r) * kWords + j] = src[(kb * src_rows + ids[r]) * kWords + j];
}

// One block: the tiles of kCols entries each expert's entries take, in expert order, into map[0 .. ncomp); -1 after.
__global__ void tile_map_kernel(const int32_t* __restrict__ bounds, const int n_expert, const int ncomp,
                                int32_t* __restrict__ map) {
    __shared__ int scan[1024];
    const int t = threadIdx.x;
    int base = 0;
    for (int e0 = 0; e0 < n_expert; e0 += blockDim.x) {
        const int e = e0 + t;
        const int nt = e < n_expert ? (bounds[e + 1] - bounds[e] + kCols - 1) / kCols : 0;
        scan[t] = nt;
        __syncthreads();
        for (int off = 1; off < (int) blockDim.x; off <<= 1) {
            const int v = t >= off ? scan[t - off] : 0;
            __syncthreads();
            scan[t] += v;
            __syncthreads();
        }
        const int start = base + scan[t] - nt;
        for (int j = 0; j < nt && start + j < ncomp; ++j) map[start + j] = (e << 16) | j;
        base += scan[blockDim.x - 1];
        __syncthreads();
    }
    for (int i = base + t; i < ncomp; i += blockDim.x) map[i] = -1;
}

__global__ void swiglu_kernel(const float* __restrict__ gu, float* __restrict__ h, int64_t rows, int64_t n_ff) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i % n_ff;
    const float* row = gu + r * 2 * n_ff;
    const float g = row[k], u = row[n_ff + k];
    h[i] = g / (1.0f + __expf(-g)) * u;
}

__global__ void iota_kernel(int32_t* dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (int32_t) i;
}

template<class F> bool with_type(int type, F&& f) {
    switch (type) {
        case kIq1M: f(std::integral_constant<int, kIq1M>{}); return true;
        case kIq2Xxs: f(std::integral_constant<int, kIq2Xxs>{}); return true;
        case kIq2Xs: f(std::integral_constant<int, kIq2Xs>{}); return true;
        case kIq2S: f(std::integral_constant<int, kIq2S>{}); return true;
        case kIq3Xxs: f(std::integral_constant<int, kIq3Xxs>{}); return true;
        case kIq3S: f(std::integral_constant<int, kIq3S>{}); return true;
        default: return false;
    }
}

}  // namespace

bool supported(int type) {
    return with_type(type, [](auto) {});
}

bool warm() {
    bool ok = true;
    for (int type : {kIq1M, kIq2Xxs, kIq2Xs, kIq2S, kIq3Xxs, kIq3S})
        with_type(type, [&](auto c) { ok = warm_tiles<decltype(c)::value>() && ok; });
    cudaFuncAttributes f;
    ok = cudaFuncGetAttributes(&f, sort_count_kernel) == cudaSuccess && ok;
    ok = cudaFuncGetAttributes(&f, sort_scan_kernel) == cudaSuccess && ok;
    ok = cudaFuncGetAttributes(&f, sort_scatter_kernel) == cudaSuccess && ok;
    ok = cudaFuncGetAttributes(&f, quantize_kernel<float>) == cudaSuccess && cudaFuncGetAttributes(&f, quantize_kernel<uint16_t>) == cudaSuccess && ok;
    ok = cudaFuncGetAttributes(&f, gather_kernel) == cudaSuccess && ok;
    ok = cudaFuncGetAttributes(&f, tile_map_kernel) == cudaSuccess && ok;
    ok = cudaFuncGetAttributes(&f, swiglu_kernel) == cudaSuccess && ok;
    if (!ok) (void) cudaGetLastError();
    return ok;
}

size_t sort_scratch(int pairs, int n_expert) { return (size_t) sort_blocks(pairs) * (size_t) n_expert * sizeof(int32_t); }

void sort(const int32_t* ids, int rows, int k, int n_expert, void* scratch, int32_t* bounds, int32_t* tok, int32_t* dst,
          int32_t* exp, void* stream) {
    const int pairs = rows * k;
    if (pairs <= 0) return;
    if (n_expert > kMaxExpert) throw std::runtime_error("gsq_prompt sort: more than 512 experts");
    cudaStream_t s = (cudaStream_t) stream;
    int32_t* counts = static_cast<int32_t*>(scratch);
    const int nb = sort_blocks(pairs);
    sort_count_kernel<<<nb, 256, 0, s>>>(ids, pairs, n_expert, counts);
    check("sort/count");
    sort_scan_kernel<<<1, kMaxExpert, 0, s>>>(counts, nb, n_expert, pairs, bounds);
    check("sort/scan");
    sort_scatter_kernel<<<nb, 32, 0, s>>>(ids, pairs, k, n_expert, counts, tok, dst, exp);
    check("sort/scatter");
}

size_t q8_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) pad512(cols) * sizeof(Q8Block) / kBlockValues + 128 * sizeof(Q8Block);
}

template <class X>
static void quantize_rows(const X* x, void* xq, int64_t cols, int64_t rows, void* stream) {
    if (rows <= 0) return;
    if (cols % 4 != 0) throw std::runtime_error("gsq_prompt quantize: a row is not whole groups of four values");
    const int64_t padded = pad512(cols);
    const dim3 grid((unsigned) rows, (unsigned) ((padded + 4 * kQuantThreads - 1) / (4 * kQuantThreads)), 1);
    quantize_kernel<X><<<grid, kQuantThreads, 0, (cudaStream_t) stream>>>(x, (Q8Block*) xq, cols, padded, (int) rows);
    check("quantize");
}
void quantize(const float* x, void* xq, int64_t cols, int64_t rows, void* stream) { quantize_rows(x, xq, cols, rows, stream); }
void quantize(const uint16_t* x, void* xq, int64_t cols, int64_t rows, void* stream) { quantize_rows(x, xq, cols, rows, stream); }

void gather(const void* src, int64_t src_rows, const int32_t* ids, void* dst, int64_t rows, int64_t cols, void* stream) {
    if (rows <= 0) return;
    const int64_t words = pad512(cols) / kBlockValues * (int64_t) (sizeof(Q8Block) / sizeof(uint4));
    gather_kernel<<<dim3((unsigned) rows, (unsigned) ((words + 127) / 128)), 128, 0, (cudaStream_t) stream>>>(
        (const uint4*) src, src_rows, ids, (uint4*) dst, rows, words);
    check("gather");
}

size_t map_entries(int64_t total_rows, int n_expert) { return (size_t) ((total_rows + kCols - 1) / kCols) + (size_t) n_expert; }

void product(const Product& p, void* stream) {
    if (p.n_expert <= 0 || p.total_rows <= 0) return;
    if (p.w_rows <= 0 || p.w_rows % kRows != 0 || p.w_cols <= 0 || p.w_cols % kPassValues != 0)
        throw std::runtime_error("gsq_prompt product: the matrix is not whole tiles of 128 rows and 256 values");
    if ((((uintptr_t) p.w | (uintptr_t) p.xq | (uintptr_t) p.dst | p.expert_bytes) & 15) != 0 || p.ld_dst % 4 != 0)
        throw std::runtime_error("gsq_prompt product: the weights, the activations or the outputs are not on 16-byte words");
    if (p.n_expert >= (1 << 15) || (p.total_rows + kCols - 1) / kCols > 0xffff)
        throw std::runtime_error("gsq_prompt product: the chunk passes the tile map");
    const cudaStream_t s = (cudaStream_t) stream;
    const int ncomp = (int) map_entries(p.total_rows, p.n_expert);
    tile_map_kernel<<<1, 1024, 0, s>>>(p.bounds, p.n_expert, ncomp, p.map);
    check("product/map");
    // a block takes a row tile's passes; with one pass a row tile it takes kGroup row tiles on the same activations
    const int row_blocks = (int) (p.w_cols / kPassValues), group = row_blocks == 1 ? kGroup : 1;
    const TileArgs a{(const uint8_t*) p.w, p.expert_bytes, row_blocks, (int) (p.w_rows / kRows), group, (const int*) p.xq,
                     (int) p.total_rows, p.bounds, p.ids, p.map, p.dst, (int) p.ld_dst};
    if (ncomp > 0xffff) throw std::runtime_error("gsq_prompt product: the chunk passes the grid");
    if (!with_type(p.type, [&](auto c) { launch_tiles<decltype(c)::value>(a, (unsigned) ncomp, s); }))
        throw std::runtime_error("gsq_prompt product: type " + std::to_string(p.type) + " is not one of the pack's formats");
    check("product");
}

void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, void* stream) {
    if (rows <= 0) return;
    swiglu_kernel<<<blocks256(rows * n_ff), 256, 0, (cudaStream_t) stream>>>(gu, h, rows, n_ff);
    check("swiglu");
}

void iota(int32_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    iota_kernel<<<blocks256(n), 256, 0, (cudaStream_t) stream>>>(dst, n);
    check("iota");
}

}  // namespace granite::models::qwen4exp::kernels::gsq_prompt
