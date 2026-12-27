// src/models/nemotron_h/kernels/products.cu - a window's dense products (granite/models/nemotron_h/kernels.hpp): the attention's
// and the head in Q8_0, Mamba's two projections in 11 bits, two small ones of the drafter in BF16. A block has a tile of 32 rows and splits its columns between its
// warps; a part's sum goes along its columns, and the parts are added in their order.
#include "units.cuh"

#include "granite/kernels/peer_exchange.cuh"

#include <type_traits>

namespace granite::models::nemotron_h {
namespace {

namespace bk = granite::kernels;

// ---- where a tile's rows go ----
/// FP32 rows.
struct ToRows {
    float* y;
    int64_t ld;
    template <class V>
    __device__ __forceinline__ void put(const V& value, int tile, int first, int entries) const {
        const int lane = threadIdx.x & 31;
#pragma unroll 1
        for (int e = threadIdx.x >> 5; e < entries; e += blockDim.x / 32) y[(first + e) * ld + tile * kUnit + lane] = value(lane, e);
    }
};
/// Rows of a layer's ring, from the run's first position on.
struct ToRing {
    float* ring;
    const Place* at;
    template <class V>
    __device__ __forceinline__ void put(const V& value, int tile, int first, int entries) const {
        const int lane = threadIdx.x & 31, pos = at->pos;
#pragma unroll 1
        for (int e = threadIdx.x >> 5; e < entries; e += blockDim.x / 32)
            ring[(size_t) ((pos + first + e) % kRing) * kSsmInRows + tile * kUnit + lane] = value(lane, e);
    }
};
/// attn_in's: the queries, then the key and the value into the cache.
struct ToHeads {
    float* q;
    Cells cells;
    const Place* at;
    template <class V>
    __device__ __forceinline__ void put(const V& value, int tile, int first, int entries) const {
        constexpr int kHead = kHeadDim / kUnit, kKeys = kQShare / kUnit;
        const int lane = threadIdx.x & 31;
        const size_t pos = tile < kKeys ? 0 : (size_t) at->pos;
#pragma unroll 1
        for (int e = threadIdx.x >> 5; e < entries; e += blockDim.x / 32) {
            const float v = value(lane, e);
            if (tile < kKeys) {
                q[(size_t) (first + e) * kQShare + tile * kUnit + lane] = v;
            } else {
                const bool key = tile < kKeys + kHead;
                (key ? cells.k : cells.v)[(pos + first + e) * kHeadDim + (tile - kKeys - (key ? 0 : kHead)) * kUnit + lane] = (uint16_t) bk::half_bits(v);
            }
        }
    }
};
/// The card's part of an update: FP16 here and on the other card. A lane has eight of a tile's 32 rows.
struct ToBoth {
    uint16_t* own;
    Link link;
    template <class V>
    __device__ __forceinline__ void put(const V& value, int tile, int first, int entries) const {
#pragma unroll 1
        for (int i = threadIdx.x; i < 4 * entries; i += blockDim.x) {
            const int e = i >> 2, r = 8 * (i & 3);
            uint32_t v[8], w[4];
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = bk::half_bits(value(r + k, e));
#pragma unroll
            for (int k = 0; k < 4; ++k) w[k] = v[2 * k] | v[2 * k + 1] << 16;
            const size_t at = (size_t) (first + e) * kEmbd + tile * kUnit + r;
            *reinterpret_cast<uint4*>(own + at) = make_uint4(w[0], w[1], w[2], w[3]);
            if (link.to == nullptr) continue;
            const auto word = [](uint32_t x) { return x != 0xffffffffu ? ~x : 1u; };   // peer_exchange.cuh's ll_word
            bk::ll_send(link.to + at / 2, make_uint4(word(w[0]), word(w[1]), word(w[2]), word(w[3])));
        }
    }
};

constexpr int kQ8Parts = 4, kBfParts = 2, kSmallWarps = 2;

template <int STEPS, class Sink>
__global__ void __launch_bounds__(32 * kQ8Parts) q8_kernel(const uint8_t* __restrict__ w, const Act8 x, int tiles, int T, const Sink to) {
    __shared__ float part[kQ8Parts][4][2][32];
    constexpr int kSteps = STEPS / kQ8Parts;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll 1
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x)
#pragma unroll 1
        for (int first = 0; first < T; first += kPass) {
            const int n = min(T - first, kPass);
            Sums f;
            run<Units::Q8_0, false, kSteps>(f, w + (size_t) tile * STEPS * Unit<Units::Q8_0>::bytes, x, STEPS * kUnit, warp * kSteps, n, lane,
                                            [&](int e) { return first + e; });
#pragma unroll
            for (int r = 0; r < 4; ++r) part[warp][r][0][lane] = f.v[r][0], part[warp][r][1][lane] = f.v[r][1];
            __syncthreads();
            to.put([&](int r, int e) {
                float v = sum_at(part[0], r, e);
#pragma unroll
                for (int p = 1; p < kQ8Parts; ++p) v = __fadd_rn(v, sum_at(part[p], r, e));
                return v;
            }, tile, first, n);
            __syncthreads();
        }
}

template <int COLS, class Sink>
__global__ void __launch_bounds__(32 * kBfParts) bf16_kernel(const uint8_t* __restrict__ w, const uint16_t* __restrict__ x, int tiles, int T, const Sink to) {
    __shared__ float part[kBfParts][4][2][32];
    constexpr int kSteps = COLS / 16 / kBfParts;
    static_assert(kSteps % kAhead == 0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll 1
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x)
#pragma unroll 1
        for (int first = 0; first < T; first += kPass) {
            const int n = min(T - first, kPass);
            const uint8_t* const units = w + ((size_t) tile * COLS / 16 + warp * kSteps) * kBfUnit + 16 * lane;
            const uint16_t* const row = x + (size_t) (first + (g < n ? g : 0)) * COLS + warp * kSteps * 16 + 4 * t;
            Sums f;
            uint4 ahead[kAhead][2];
#pragma unroll
            for (int i = 0; i < kAhead; ++i) ahead[i][0] = weights4(units + kBfUnit * i), ahead[i][1] = weights4(units + kBfUnit * i + 512);
#pragma unroll 1
            for (int i = 0; i < kSteps; i += kAhead)
#pragma unroll
                for (int j = 0; j < kAhead; ++j) {
                    const uint2 b = g < n ? __ldg(reinterpret_cast<const uint2*>(row + 16 * (i + j))) : make_uint2(0u, 0u);
                    f.add(ahead[j], b);
                    if (i + kAhead < kSteps) {
                        const uint8_t* const next = units + (size_t) kBfUnit * (i + j + kAhead);
                        ahead[j][0] = weights4(next), ahead[j][1] = weights4(next + 512);
                    }
                }
#pragma unroll
            for (int r = 0; r < 4; ++r) part[warp][r][0][lane] = f.v[r][0], part[warp][r][1][lane] = f.v[r][1];
            __syncthreads();
            to.put([&](int r, int e) { return __fadd_rn(sum_at(part[0], r, e), sum_at(part[1], r, e)); }, tile, first, n);
            __syncthreads();
        }
}

/// Eleven-bit values against FP16 rows: a warp has 16 rows of the tile, all of their columns in one chain.
template <int COLS, class Sink>
__global__ void __launch_bounds__(32 * kSmallWarps) small_kernel(const uint8_t* __restrict__ w, const uint16_t* __restrict__ x, int T, const Sink to) {
    __shared__ float sum[kSmallWarps][2][2][32];
    constexpr int kUnits = COLS / Small::cols;
    static_assert(kSmallWarps * Small::rows == kUnit && COLS % Small::cols == 0 && kUnits >= kAhead);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, tile = blockIdx.x;
    const uint8_t* const units = w + (size_t) (tile * kSmallWarps + warp) * kUnits * Small::bytes;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
        const uint16_t* const row = x + (size_t) (first + (g < n ? g : 0)) * COLS + 4 * t;
        float f[2][2] = {};
        Small ahead[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) ahead[i].load(units + i * Small::bytes, lane);
#pragma unroll 1
        for (int i = 0; i < kUnits; i += kAhead)
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
                const int k = i + j;
                if (k >= kUnits) break;
#pragma unroll
                for (int step = 0; step < Small::steps; ++step) {
                    const uint2 b = g < n ? __ldg(reinterpret_cast<const uint2*>(row + Small::cols * k + 16 * step)) : make_uint2(0u, 0u);
                    uint32_t o[4];
                    ahead[j].operands(o, step);
                    mma_f16(f, o, b);
                }
                if (k + kAhead < kUnits) ahead[j].load(units + (size_t) (k + kAhead) * Small::bytes, lane);
            }
#pragma unroll
        for (int r = 0; r < 2; ++r) sum[warp][r][0][lane] = f[r][0], sum[warp][r][1][lane] = f[r][1];
        __syncthreads();
        to.put([&](int r, int e) { return __fmul_rn(sum[r >> 4][r >> 3 & 1][e & 1][4 * (r & 7) + (e >> 1)], kSmallScale); }, tile, first, n);
        __syncthreads();
    }
}

constexpr int kMostBlocks = 82 * 6;

/// As much of the runs that a kernel's warps start with as the memory gives while a residual is made.
Ahead ahead_of(const uint8_t* w, int runs, size_t run) {
    constexpr size_t kBytes = 5 << 19;
    return {w, runs, (int) (std::min(kBytes / runs, run) / 128), run};
}

}  // namespace

void q8_rows(const uint8_t* w, int rows, const Act8& x, int T, float* y, int64_t ld, void* stream) {
    const int tiles = rows / kUnit;
    if (T < 1 || T > kRows || rows % kUnit) throw std::runtime_error("nemotron_h q8_rows: rows");
    q8_kernel<kEmbd / kUnit><<<tiles < kMostBlocks ? tiles : kMostBlocks, 32 * kQ8Parts, 0, (cudaStream_t) stream>>>(w, x, tiles, T, ToRows{y, ld});
    check_launch("q8_rows");
}
void attn_in(const uint8_t* w, const Act8& x, int T, float* q, const Cells& cells, const Place* at, void* stream) {
    q8_kernel<kEmbd / kUnit><<<kAttnRows / kUnit, 32 * kQ8Parts, 0, (cudaStream_t) stream>>>(w, x, kAttnRows / kUnit, T, ToHeads{q, cells, at});
    check_launch("attn_in");
}
void attn_out(const uint8_t* w, const Act8& x, int T, uint16_t* own, const Link& link, void* stream) {
    q8_kernel<kQShare / kUnit><<<kEmbd / kUnit, 32 * kQ8Parts, 0, (cudaStream_t) stream>>>(w, x, kEmbd / kUnit, T, ToBoth{own, link});
    check_launch("attn_out");
}
void ssm_in(const uint8_t* w, const uint16_t* x, int T, const Place* at, float* ring, void* stream) {
    static_assert(kSsmInRows % kUnit == 0);
    small_kernel<kEmbd><<<kSsmInRows / kUnit, 32 * kSmallWarps, 0, (cudaStream_t) stream>>>(w, x, T, ToRing{ring, at});
    check_launch("ssm_in");
}
Ahead ssm_in_ahead(const uint8_t* w) {
    return ahead_of(w, kSsmInRows / Small::rows, small_bytes(Small::rows, kEmbd));
}
Ahead q8_ahead(const uint8_t* w, int rows, int cols) {
    return ahead_of(w, std::min(rows / kUnit, kMostBlocks) * kQ8Parts, units_bytes(Units::Q8_0, kUnit, cols) / kQ8Parts);
}
void draft_rows(const uint8_t* w, int rows, int cols, const Act8& x, int T, float* y, int64_t ld, void* stream) {
    if (T > kRows) return draft_rows_prompt(w, rows, cols, x, T, y, ld, stream);
    if (cols == kEmbd) return q8_rows(w, rows, x, T, y, ld, stream);
    const int tiles = rows / kUnit;
    const auto launch = [&](auto steps) {
        q8_kernel<decltype(steps)::value><<<tiles, 32 * kQ8Parts, 0, (cudaStream_t) stream>>>(w, x, tiles, T, ToRows{y, ld});
    };
    if (T < 1 || rows % kUnit || rows > kEmbd) throw std::runtime_error("nemotron_h draft_rows: rows");
    if (cols == 5 * kEmbd) launch(std::integral_constant<int, 5 * kEmbd / kUnit>{});
    else if (cols == 6 * kEmbd) launch(std::integral_constant<int, 6 * kEmbd / kUnit>{});
    else throw std::runtime_error("nemotron_h draft_rows: columns");
    check_launch("draft_rows");
}
void draft_part(const uint8_t* w, int cols, const Act8& x, int T, uint16_t* own, const Link& link, void* stream) {
    if (cols == kQShare) return attn_out(w, x, T, own, link, stream);
    if (cols != 3584) throw std::runtime_error("nemotron_h draft_part: columns");
    q8_kernel<3584 / kUnit><<<kEmbd / kUnit, 32 * kQ8Parts, 0, (cudaStream_t) stream>>>(w, x, kEmbd / kUnit, T, ToBoth{own, link});
    check_launch("draft_part");
}
void draft_bf16(const uint8_t* w, int rows, const uint16_t* x, int T, float* y, int64_t ld, void* stream) {
    if (T < 1 || T > kRows || rows % kUnit || rows > kEmbd) throw std::runtime_error("nemotron_h draft_bf16: rows");
    const int tiles = rows / kUnit;
    bf16_kernel<kEmbd><<<tiles, 32 * kBfParts, 0, (cudaStream_t) stream>>>(w, x, tiles, T, ToRows{y, ld});
    check_launch("draft_bf16");
}
void ssm_out(const uint8_t* w, const uint16_t* x, int T, uint16_t* own, const Link& link, void* stream) {
    small_kernel<kInnerShare><<<kEmbd / kUnit, 32 * kSmallWarps, 0, (cudaStream_t) stream>>>(w, x, T, ToBoth{own, link});
    check_launch("ssm_out");
}

}  // namespace granite::models::nemotron_h
