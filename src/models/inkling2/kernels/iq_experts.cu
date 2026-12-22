// src/models/inkling2/kernels/iq_experts.cu - a decode window's tiled experts and the tiles themselves (iq_experts.hpp).
//
// A block takes whole tiles of 16 rows, a warp each, for one expert and the (at most eight) rows of the window that chose
// it. The activations of those rows reach the warps through shared memory. A step of 32 columns is one tensor core
// product, an exact integer that is taken to fp32 with the weights' and the activation's scales; a warp adds its row's
// steps in column order, so an output depends on its own row and expert only.
#include "iq_experts.cuh"

#include "granite/kernels/q8_1_finite.hpp"
#include "granite/log.hpp"

#include <type_traits>

namespace granite::models::inkling2 {
namespace iqx {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        granite::log::error("granite", "inkling2 %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

namespace {

struct Q81 {   // ggml's block_q8_1
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36);

constexpr int kGuTiles = 4;       // two tiles of gate rows and the same rows of up: one q8_1 block of h an entry
constexpr int kGuSplit = 3;       // warps a tile's columns are split between
constexpr int kGuWarps = kGuTiles * kGuSplit;
constexpr int kDownWarps = 8;     // down tiles a block
constexpr int kGridGroups = 24;   // block rows a call launches; more groups stride

// The entries' activations for the lanes: x[e][k / 2][t] holds token e's columns 8 t .. + 7 of steps k and k + 1, s[e][k]
// step k's scale. kPairs: pairs of steps of a row.
template <int MT, int kPairs>
struct Acts {
    uint4 x[MT][kPairs][4];
    float s[MT][2 * kPairs];
    // entry e is row `row(e)` of `q`, `blocks` q8_1 blocks a row
    template <class Row>
    __device__ __forceinline__ void stage(const Q81* q, int blocks, int n, Row row) {
        for (int i = threadIdx.x; i < n * blocks * 4; i += blockDim.x) {
            const int t = i & 3, k = (i >> 2) % blocks, e = (i >> 2) / blocks;
            const Q81& b = q[(size_t) row(e) * blocks + k];
            const uint32_t* w = reinterpret_cast<const uint32_t*>(b.qs) + 2 * t;
            reinterpret_cast<uint2*>(&x[e][k >> 1][t])[k & 1] = make_uint2(w[0], w[1]);
            if (t == 0) s[e][k] = __low2float(b.ds);
        }
    }
};

// Value i of a q8_1 block, a lane each.
__device__ __forceinline__ void store_q8_1(float x, Q81* y) {
    float amax = fabsf(x), sum = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = granite::kernels::q8_1_finite(amax / 127.0f);
    const int lane = threadIdx.x & 31;
    y->qs[lane] = granite::kernels::q8_1_quant(x, d, amax);
    if (lane == 0) y->ds = granite::kernels::q8_1_ds(d, sum);
}

struct Plan {
    const unsigned long long* ptr;
    const int32_t* start;
    const int32_t* n_groups;
    const int32_t* dst;
    const int32_t* tok;
};

// One step of a block of 256 columns into the lane's sums of it. A lane 4 g + t brings token g's columns to the product and
// holds the sums of tokens 2 t and 2 t + 1: b0 and b1 are g's, the scales s0 and s1 those two's.
template <int S, class W>
__device__ __forceinline__ void gu_step(const W& w, const uint32_t* grid, int lane, uint32_t b0, uint32_t b1, float s0, float s1,
                                        float (&f)[4]) {
    uint32_t a[4];
    w.template step<S>(grid, a);
    int c[4] = {0, 0, 0, 0};
    mma_s8(c, a, b0, b1);
    if constexpr (W::kHalves == 1) {
        const int l0 = w.scale(2 * S, 0), l1 = w.scale(2 * S, 1);
        c[0] *= l0; c[1] *= l0; c[2] *= l1; c[3] *= l1;
    } else {   // the second 16 columns' scale times the step, and the difference times its first 16 (lanes t = 0, 1)
        const int l0 = w.scale(2 * S + 1, 0), l1 = w.scale(2 * S + 1, 1);
        const int d0 = w.scale(2 * S, 0) - l0, d1 = w.scale(2 * S, 1) - l1;
        const uint32_t keep = lane & 2 ? 0u : 0xffffffffu;
        int e[4] = {0, 0, 0, 0};
        mma_s8(e, a, b0 & keep, b1 & keep);
        c[0] = c[0] * l0 + e[0] * d0; c[1] = c[1] * l0 + e[1] * d0;
        c[2] = c[2] * l1 + e[2] * d1; c[3] = c[3] * l1 + e[3] * d1;
    }
    f[0] = __fmaf_rn((float) c[0], s0, f[0]); f[1] = __fmaf_rn((float) c[1], s1, f[1]);
    f[2] = __fmaf_rn((float) c[2], s0, f[2]); f[3] = __fmaf_rn((float) c[3], s1, f[3]);
}

// Block (x, y): rows 32 x .. + 31 of h for the groups y, y + gridDim.y, ..: tiles 0 and 1 their gate rows, 2 and 3 up. A
// tile's warps take a part of its columns each, and the parts are added in column order at any number of rows.
template <int TY, int MT>
__global__ void __launch_bounds__(32 * kGuWarps) gu_kernel(const Plan p, const Q81* __restrict__ xq, size_t up_off, int h_blocks,
                                                           float cg, float cu, Q81* __restrict__ hq) {
    const int ng = *p.n_groups;
    if ((int) blockIdx.y >= ng) return;
    __shared__ Acts<MT, kGroups * 4> act;
    __shared__ __align__(8) uint32_t grid[iq::Grid<TY>::kWords];
    __shared__ float sum[kGuTiles][kGuSplit][32][4];
    using W = iq::Iq<TY>;
    constexpr size_t kBytes = (size_t) iq::block_bytes(TY) * 16;
    constexpr int kPart = kGroups / kGuSplit;   // a warp's blocks of columns
    static_assert(kGroups % kGuSplit == 0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = lane & 3, tk = lane >> 2;
    const int tile = warp / kGuSplit, part = warp % kGuSplit;
    const size_t w_off = (tile & 2 ? up_off : 0) + ((size_t) (blockIdx.x * 2 + (tile & 1)) * kGroups + part * kPart) * kBytes;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = p.start[g], n = p.start[g + 1] - e0;
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(p.ptr[g]) + w_off;
        W b;
        b.load(wp, lane);
        if (g == (int) blockIdx.y) stage_grid<TY>(grid, 32 * kGuWarps);   // while the weights come
        act.stage(xq, kWidth / 32, n, [&](int e) { return p.tok[e0 + e]; });
        __syncthreads();
        float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool on = tk < n;
        for (int i = 0; i < kPart; ++i) {
            if (i > 0) b.load(wp + i * kBytes, lane);
            b.open(lane);
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const auto two = [&](auto j) {
                constexpr int J = decltype(j)::value;
                const int k = (part * kPart + i) * 4 + J;
                uint4 x = make_uint4(0, 0, 0, 0);
                if (on) x = act.x[tk][k][t];
                const float* s0 = act.s[2 * t < MT ? 2 * t : 0] + 2 * k;
                const float* s1 = act.s[2 * t < MT ? 2 * t + 1 : 1] + 2 * k;
                gu_step<2 * J>(b, grid, lane, x.x, x.y, s0[0], s1[0], s);
                gu_step<2 * J + 1>(b, grid, lane, x.z, x.w, s0[1], s1[1], s);
            };
            two(std::integral_constant<int, 0>{}); two(std::integral_constant<int, 1>{});
            two(std::integral_constant<int, 2>{}); two(std::integral_constant<int, 3>{});
#pragma unroll
            for (int j = 0; j < 4; ++j) f[j] = __fmaf_rn(b.d[j >> 1], s[j], f[j]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[tile][part][lane][j] = f[j];
        __syncthreads();
        // an entry's 32 rows are a warp's: row r of the block is tile r / 16, its row g = r % 8 or g + 8
        for (int e = warp; e < n; e += kGuWarps) {
            const int from = 4 * (lane & 7) + (e >> 1), j = 2 * ((lane >> 3) & 1) + (e & 1);
            const auto whole = [&](const float (&v)[kGuSplit][32][4]) {
                float a = v[0][from][j];
#pragma unroll
                for (int i = 1; i < kGuSplit; ++i) a = __fadd_rn(a, v[i][from][j]);
                return a;
            };
            const float h = softcap_glu(whole(sum[lane >> 4]), whole(sum[2 + (lane >> 4)]), cg, cu);
            store_q8_1(h, hq + (size_t) (e0 + e) * h_blocks + blockIdx.x);
        }
        __syncthreads();
    }
}

// Block (x, y): down rows 128 x .. + 127, a tile a warp, for the groups y, y + gridDim.y, ..
template <int TD, int MT, int FF>
__global__ void __launch_bounds__(32 * kDownWarps) down_kernel(const Plan p, const Q81* __restrict__ hq, size_t down_off,
                                                               float* __restrict__ out) {
    const int ng = *p.n_groups;
    if ((int) blockIdx.y >= ng) return;
    using U = Unit<TD>;
    constexpr int kUnits = FF / 64;
    __shared__ Acts<MT, kUnits> act;
    const int lane = threadIdx.x & 31, t = lane & 3, tk = lane >> 2, tile = blockIdx.x * kDownWarps + (threadIdx.x >> 5);
    const size_t w_off = down_off + (size_t) tile * kUnits * U::kBytes;
    const int row = tile * 16 + tk;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = p.start[g], n = p.start[g + 1] - e0;
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(p.ptr[g]) + w_off;
        constexpr int kAhead = 3;   // units a warp asks for at once
        static_assert(kUnits % kAhead == 0);
        U u[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) u[i].load(wp + i * U::kBytes, lane);
        act.stage(hq, FF / 32, n, [&](int e) { return e0 + e; });
        __syncthreads();
        float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool on = tk < n;
        for (int at = 0; at < kUnits; at += kAhead) {
            if (at > 0)
#pragma unroll
                for (int i = 0; i < kAhead; ++i) u[i].load(wp + (at + i) * U::kBytes, lane);
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                const int k = at + i;
                uint4 x = make_uint4(0, 0, 0, 0);
                if (on) x = act.x[tk][k][t];
                const float* s0 = act.s[2 * t < MT ? 2 * t : 0] + 2 * k;
                const float* s1 = act.s[2 * t < MT ? 2 * t + 1 : 1] + 2 * k;
                const auto one = [&](auto s) {
                    constexpr int S = decltype(s)::value;
                    uint32_t a[4];
                    u[i].template step<S>(a);
                    int c[4] = {0, 0, 0, 0};
                    mma_s8(c, a, S ? x.z : x.x, S ? x.w : x.y);
                    const uint32_t d = u[i].template scales<S>();
                    const float d0 = iq::h2f(d & 0xffffu), d1 = iq::h2f(d >> 16);
                    f[0] = __fmaf_rn(__fmul_rn(d0, s0[S]), (float) c[0], f[0]);
                    f[1] = __fmaf_rn(__fmul_rn(d0, s1[S]), (float) c[1], f[1]);
                    f[2] = __fmaf_rn(__fmul_rn(d1, s0[S]), (float) c[2], f[2]);
                    f[3] = __fmaf_rn(__fmul_rn(d1, s1[S]), (float) c[3], f[3]);
                };
                one(std::integral_constant<int, 0>{});
                one(std::integral_constant<int, 1>{});
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (2 * t + j >= n) continue;
            float* o = out + (size_t) p.dst[e0 + 2 * t + j] * kWidth + row;
            o[0] = f[j];
            o[8] = f[2 + j];
        }
        __syncthreads();   // the next group's activations take these ones' place
    }
}

// Tile x of blob y at `at` + x * tile bytes, in place: its rows are the same run of bytes in both orders.
template <int TY>
__global__ void tile_kernel(uint8_t* experts, size_t stride, size_t at, int units) {
    extern __shared__ uint32_t src[];
    constexpr iq::TileUnit U = iq::tile_unit(TY);
    const size_t bytes = (size_t) 16 * units * U.bytes;
    uint32_t* p = reinterpret_cast<uint32_t*>(experts + (size_t) blockIdx.y * stride + at + (size_t) blockIdx.x * bytes);
    for (size_t i = threadIdx.x; i < bytes / 4; i += blockDim.x) src[i] = p[i];
    __syncthreads();
    for (int u = threadIdx.x; u < units; u += blockDim.x)
        iq::pack_tile<TY>(reinterpret_cast<const uint8_t*>(src) + u * U.bytes, (size_t) units * U.bytes, p + (size_t) u * U.bytes * 4);
}

template <int TY>
void tile_rows(uint8_t* experts, size_t stride, size_t at, int rows, int cols, int n, cudaStream_t s) {
    constexpr iq::TileUnit U = iq::tile_unit(TY);
    const int units = cols / U.cols;
    tile_kernel<TY><<<dim3((unsigned) (rows / 16), (unsigned) n), 32, (size_t) 16 * units * U.bytes, s>>>(experts, stride, at, units);
    check("tile_experts");
}

template <int TY>
void launch_gu(const TiledExperts& L, const Plan& p, unsigned gy, int rows, const Q81* xq, Q81* hq, cudaStream_t s) {
    const dim3 grid((unsigned) (L.n_ff / 32), gy);
    const int hb = L.n_ff / 32;
    if (rows <= 4) gu_kernel<TY, 4><<<grid, 32 * kGuWarps, 0, s>>>(p, xq, L.up_off, hb, L.gate_softcap, L.up_softcap, hq);
    else gu_kernel<TY, 8><<<grid, 32 * kGuWarps, 0, s>>>(p, xq, L.up_off, hb, L.gate_softcap, L.up_softcap, hq);
}

template <int TD>
void launch_down(const TiledExperts& L, const Plan& p, unsigned gy, int rows, const Q81* hq, float* out, cudaStream_t s) {
    const dim3 grid((unsigned) (kWidth / (16 * kDownWarps)), gy);
    const auto go = [&](auto ff) {
        constexpr int FF = decltype(ff)::value;
        if (rows <= 4) down_kernel<TD, 4, FF><<<grid, 32 * kDownWarps, 0, s>>>(p, hq, L.down_off, out);
        else down_kernel<TD, 8, FF><<<grid, 32 * kDownWarps, 0, s>>>(p, hq, L.down_off, out);
    };
    if (L.n_ff == 576) go(std::integral_constant<int, 576>{});
    else go(std::integral_constant<int, 1152>{});
}
static_assert(kWidth % (16 * kDownWarps) == 0);

}  // namespace
}  // namespace iqx

#define GRANITE_INKLING2_GU_TYPES(X) X(16) X(17) X(18) X(19) X(21) X(22)
#define GRANITE_INKLING2_DOWN_TYPES(X) X(20) X(42)

bool tiled_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
#define GRANITE_IS(T) || gu_type == T
    const bool gu = false GRANITE_INKLING2_GU_TYPES(GRANITE_IS);
#undef GRANITE_IS
#define GRANITE_IS(T) || d_type == T
    const bool down = false GRANITE_INKLING2_DOWN_TYPES(GRANITE_IS);
#undef GRANITE_IS
    return gu && down && n_embd == kWidth && (n_ff == 576 || n_ff == 1152);
}

TiledExperts tiled_layout(int gu_type, int d_type, int64_t n_ff, float gate_softcap, float up_softcap) {
    const auto row = [](int ty, int64_t cols) {
        const granite::kernels::iq::TileUnit u = granite::kernels::iq::tile_unit(ty);
        return (size_t) (cols / u.cols) * (size_t) u.bytes;
    };
    TiledExperts L;
    if (!tiled_supported(gu_type, d_type, kWidth, n_ff)) return L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.n_ff = (int) n_ff;
    L.up_off = (size_t) n_ff * row(gu_type, kWidth);
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) kWidth * row(d_type, n_ff);
    L.gate_softcap = gate_softcap;
    L.up_softcap = up_softcap;
    return L;
}

void tile_experts(const TiledExperts& L, uint8_t* experts, size_t stride, int n, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    switch (L.gu_type) {   // the up rows follow the gate's
#define GRANITE_CASE(T) case T: iqx::tile_rows<T>(experts, stride, 0, 2 * L.n_ff, kWidth, n, s); break;
        GRANITE_INKLING2_GU_TYPES(GRANITE_CASE)
#undef GRANITE_CASE
    }
    switch (L.d_type) {
#define GRANITE_CASE(T) case T: iqx::tile_rows<T>(experts, stride, L.down_off, kWidth, L.n_ff, n, s); break;
        GRANITE_INKLING2_DOWN_TYPES(GRANITE_CASE)
#undef GRANITE_CASE
    }
}

size_t tiled_scratch_bytes(int64_t pairs, int64_t n_ff) { return (size_t) pairs * (size_t) (n_ff / 32) * sizeof(iqx::Q81); }

void tiled_experts(const TiledExperts& L, const unsigned long long* ptr, const int32_t* start, const int32_t* n_groups,
                   const int32_t* dst, const int32_t* tok, int cap_groups, int rows, const void* x_q8_1, void* scratch,
                   float* out, void* stream) {
    if (rows <= 0 || cap_groups <= 0) return;
    if (rows > kDecodeRows || L.gu_type < 0) {
        granite::log::error("granite", "inkling2 tiled_experts: %d rows of types %d and %d", rows, L.gu_type, L.d_type);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const iqx::Plan p{ptr, start, n_groups, dst, tok};
    const unsigned gy = (unsigned) (cap_groups < iqx::kGridGroups ? cap_groups : iqx::kGridGroups);
    const auto* xq = static_cast<const iqx::Q81*>(x_q8_1);
    auto* hq = static_cast<iqx::Q81*>(scratch);
    switch (L.gu_type) {
#define GRANITE_CASE(T) case T: iqx::launch_gu<T>(L, p, gy, rows, xq, hq, s); break;
        GRANITE_INKLING2_GU_TYPES(GRANITE_CASE)
#undef GRANITE_CASE
    }
    iqx::check("tiled_experts gate/up");
    switch (L.d_type) {
#define GRANITE_CASE(T) case T: iqx::launch_down<T>(L, p, gy, rows, hq, out, s); break;
        GRANITE_INKLING2_DOWN_TYPES(GRANITE_CASE)
#undef GRANITE_CASE
    }
    iqx::check("tiled_experts down");
}

}  // namespace granite::models::inkling2
