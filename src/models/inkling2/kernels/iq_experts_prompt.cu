// src/models/inkling2/kernels/iq_experts_prompt.cu - a prompt chunk's tiled experts (iq_experts.hpp).
//
// A block takes 192 rows of one expert (12 warps, a tile of 16 rows each) by up to 128 of its entries. A warp turns a step
// of 32 columns of its tile into fp16 operands once and multiplies them by every entry: two fp16 tensor core products a
// step and eight entries, summed in fp32 over the whole row in column order. The entries' activations come through shared
// memory, 128 columns at a time, the next ones on their way while these are multiplied. An output depends on its own
// entry and expert only. An NVFP4 weight without its matrix's scale is an fp16 number, so its operands round nothing.
#include "iq_experts.cuh"

#include "granite/log.hpp"

#include <type_traits>

namespace granite::models::inkling2 {
namespace iqx {
namespace {

constexpr int kWarps = 12, kThreads = 32 * kWarps;
constexpr int kNT = 16;                       // entry tiles of 8 a block
constexpr int kEntries = 8 * kNT;
constexpr int kSteps = 4;                     // steps of 32 columns a buffer of activations holds
constexpr int kStage = kNT * kSteps * 32;     // its words of 16 bytes
constexpr float kLift = 16.0f;                // the gate and up weights' fp16 operands are this many times their
constexpr float kDrop = 1.0f / kLift;         // value: finite for weights under 4094, and the blocks' small scales normal

// The blocks of a call in y: kEntries entries of one expert each, experts in order, those without entries left out.
struct Item {
    int expert = -1, first = 0, n = 0;
};
__device__ __forceinline__ Item item_of(const int32_t* bounds, int n_expert, int y) {
    Item it;
    int b0 = bounds[0];
    for (int e = 0; e < n_expert; ++e) {
        const int b1 = bounds[e + 1], tiles = (b1 - b0 + kEntries - 1) / kEntries;
        if (y < tiles) {
            it.expert = e;
            it.first = b0 + y * kEntries;
            it.n = min(kEntries, b1 - it.first);
            return it;
        }
        y -= tiles;
        b0 = b1;
    }
    return it;
}

// A buffer's activations from fp16 rows of `ld` words, entry i's at x + at[i] * ld.
struct Feed {
    static constexpr int kMine = (kNT * 8 * kSteps * 4 + kThreads - 1) / kThreads;
    const uint4* x;
    uint4* stage;
    int ld;
    int row[kMine];   // the rows of the words this thread brings, -1: none
    template <class Row>
    __device__ __forceinline__ Feed(const uint4* x_, uint4* stage_, int ld_, int n, Row at) : x(x_), stage(stage_), ld(ld_) {
#pragma unroll
        for (int i = 0; i < kMine; ++i) {
            const int e = (threadIdx.x + i * kThreads) >> 4;
            row[i] = e < n ? at(e) : -1;
        }
    }
    __device__ __forceinline__ void bring(int buf, int words) {   // `words` of an entry's 16 of this buffer
#pragma unroll
        for (int i = 0; i < kMine; ++i) {
            const int k = threadIdx.x + i * kThreads, e = k >> 4, q = k & 15;
            if (row[i] < 0 || q >= words) continue;
            const uint4* to = stage + (buf & 1) * kStage + ((e >> 3) * kSteps + (q >> 2)) * 32 + (e & 7) * 4 + (q & 3);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t) __cvta_generic_to_shared(to)),
                         "l"(x + (int64_t) row[i] * ld + buf * 16 + q) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    __device__ __forceinline__ static void ready() {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
};

__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ uint32_t bits(half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ half2 both(float v) { return __float2half2_rn(v); }

// Four int8 of a row as fp16 times the integer `l` (exact) and the scale `d` (rounded once): lo the first two, hi the
// others. 0x6400 + u is the fp16 of 1024 + u.
__device__ __forceinline__ void widen(uint32_t v, half2 l, half2 d, uint32_t& lo, uint32_t& hi) {
    const uint32_t u = v ^ 0x80808080u;
    const half2 off = as_half2(0xe480e480u);   // -(1024 + 128)
    lo = bits(__hmul2(__hmul2(__hadd2(as_half2(iq::prmt(u, 0x64u, 0x4140u)), off), l), d));
    hi = bits(__hmul2(__hmul2(__hadd2(as_half2(iq::prmt(u, 0x64u, 0x4342u)), off), l), d));
}
// iq_tile.cuh's operand words of a step as the two fp16 products' (columns 8 t + 0 .. 3, then + 4 .. 7).
__device__ __forceinline__ void operands(const uint32_t (&w)[4], half2 l0, half2 l1, half2 d0, half2 d1, uint32_t (&a)[8]) {
    widen(w[0], l0, d0, a[0], a[2]);
    widen(w[1], l1, d1, a[1], a[3]);
    widen(w[2], l0, d0, a[4], a[6]);
    widen(w[3], l1, d1, a[5], a[7]);
}

// A step of a unit of 64 columns as the two products' operands.
template <int S, int TY>
__device__ __forceinline__ void unit_operands(const Unit<TY>& u, int, uint32_t (&a)[8]) {
    uint32_t w[4];
    u.template step<S>(w);
    const uint32_t d = u.template scales<S>();
    const half2 one = both(1.0f);
    operands(w, one, one, both(iq::h2f(d & 0xffffu)), both(iq::h2f(d >> 16)), a);
}
// Four NVFP4 values, numbered as Unit::val takes them, times their scale: the values' fp16 has nothing in its low byte.
__device__ __forceinline__ void widen_nvfp4(uint32_t mag, uint32_t neg, half2 d, uint32_t& lo, uint32_t& hi) {
    const uint32_t v = iq::prmt(0x42403c00u, 0x4a484644u, mag & 0x7777u) | (neg & 0x80808080u);
    lo = bits(__hmul2(as_half2(iq::prmt(v, 0u, 0x1404u)), d));
    hi = bits(__hmul2(as_half2(iq::prmt(v, 0u, 0x3424u)), d));
}
template <int S>
__device__ __forceinline__ void unit_operands(const Unit<kNvfp4>& u, int lane, uint32_t (&a)[8]) {
    const int j = 2 * S + ((lane >> 1) & 1);
    // Unit::scale of rows g and g + 8 in fp16, exact there too
    const uint32_t d = bits(__hmul2(as_half2((u.code(j, 0) | u.code(j, 1) << 16) << 7), both(128.0f)));
    const half2 d0 = as_half2(iq::prmt(d, d, 0x1010u)), d1 = as_half2(iq::prmt(d, d, 0x3232u));
    const uint32_t w0 = u.template word<S>(0), w1 = u.template word<S>(1);
    widen_nvfp4(w0, w0, d0, a[0], a[2]);
    widen_nvfp4(w1, w1, d1, a[1], a[3]);
    widen_nvfp4(w0 >> 16, w0 << 4, d0, a[4], a[6]);
    widen_nvfp4(w1 >> 16, w1 << 4, d1, a[5], a[7]);
}

__device__ __forceinline__ void products(const uint32_t (&a)[8], const uint4* x, int step, int lane, int tiles, float (&f)[kNT][4]) {
#pragma unroll
    for (int i = 0; i < kNT; ++i) {
        if (i >= tiles) continue;
        const uint4 v = x[(i * kSteps + step) * 32 + lane];
        mma_f16(f[i], a, v.x, v.y);
        mma_f16(f[i], a + 4, v.z, v.w);
    }
}

// The rows of tile `tile` at `wp` over a whole gate or up row.
template <int TY>
__device__ __forceinline__ void run_gu(const uint8_t* wp, const uint32_t* grid, Feed& feed, int lane, int tiles, float (&f)[kNT][4]) {
    using W = iq::Iq<TY>;
    constexpr size_t kBytes = (size_t) iq::block_bytes(TY) * 16;
    W b, next;
    next.load(wp, lane);
    feed.bring(0, 16);
    for (int g = 0; g < kGroups; ++g) {
        b = next;
        b.open(lane);
        const half2 d0 = both(b.d[0] * kLift), d1 = both(b.d[1] * kLift);
        const auto half = [&](auto h) {
            constexpr int H = decltype(h)::value;
            const int buf = 2 * g + H;
            // the next block's words are asked for half a block ahead: with a whole one the lane runs out of registers
            if (H == 1 && g + 1 < kGroups) next.load(wp + (g + 1) * kBytes, lane);
            Feed::ready();   // these have landed, and every warp is done with the buffer before them
            if (buf + 1 < 2 * kGroups) feed.bring(buf + 1, 16);
            const uint4* x = feed.stage + (buf & 1) * kStage;
            const auto one = [&](auto s) {
                constexpr int S = 4 * H + decltype(s)::value;
                uint32_t w[4], a[8];
                b.template step<S>(grid, w);
                const int j = W::kHalves == 2 ? 2 * S + ((lane >> 1) & 1) : 2 * S;
                operands(w, both((float) b.scale(j, 0)), both((float) b.scale(j, 1)), d0, d1, a);
                products(a, x, S & 3, lane, tiles, f);
            };
            one(std::integral_constant<int, 0>{}); one(std::integral_constant<int, 1>{});
            one(std::integral_constant<int, 2>{}); one(std::integral_constant<int, 3>{});
        };
        half(std::integral_constant<int, 0>{});
        half(std::integral_constant<int, 1>{});
    }
}

// The rows of the tile at `wp` over `units` units of 64 columns.
template <int TY>
__device__ __forceinline__ void run_units(const uint8_t* wp, int units, Feed& feed, int lane, int tiles, float (&f)[kNT][4]) {
    using U = Unit<TY>;
    U next[2];
    next[0].load(wp, lane);
    next[1].load(wp + U::kBytes, lane);
    feed.bring(0, 16);
    for (int u = 0; u < units; u += 2) {   // two units a buffer; an odd count's last buffer holds one
        const U b[2] = {next[0], next[1]};
        if (u + 2 < units) next[0].load(wp + (u + 2) * U::kBytes, lane);
        if (u + 3 < units) next[1].load(wp + (u + 3) * U::kBytes, lane);
        Feed::ready();
        if (u + 2 < units) feed.bring(u / 2 + 1, u + 3 < units ? 16 : 8);
        const uint4* x = feed.stage + ((u >> 1) & 1) * kStage;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (u + i >= units) break;
            const auto one = [&](auto s) {
                constexpr int S = decltype(s)::value;
                uint32_t a[8];
                unit_operands<S>(b[i], lane, a);
                products(a, x, 2 * i + S, lane, tiles, f);
            };
            one(std::integral_constant<int, 0>{});
            one(std::integral_constant<int, 1>{});
        }
    }
}

constexpr int kGuRows = 16 * kWarps / 2;      // rows of h a block: six warps their gate rows, six their up rows
constexpr size_t kStageBytes = 2 * kStage * sizeof(uint4);
template <int TY> constexpr size_t kGuShared = kStageBytes + iq::Grid<TY>::kWords * sizeof(uint32_t);

// Block (x, y): h of rows kGuRows x .. for item y.
template <int TY>
__global__ void __launch_bounds__(kThreads) gu_prompt_kernel(const TiledExperts L, const uint8_t* experts, size_t stride, int n_expert,
                                                             const int32_t* bounds, const int32_t* tok, const uint4* x, uint16_t* h) {
    const Item it = item_of(bounds, n_expert, blockIdx.y);
    if (it.expert < 0) return;
    extern __shared__ __align__(16) uint4 stage[];
    uint32_t* grid = reinterpret_cast<uint32_t*>(stage + 2 * kStage);
    stage_grid<TY>(grid, kThreads);
    __syncthreads();
    constexpr int kHalf = kWarps / 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = lane & 3, gr = lane >> 2, tiles = (it.n + 7) / 8;
    const bool is_up = warp >= kHalf;
    const int tile = blockIdx.x * kHalf + warp % kHalf;
    Feed feed(x, stage, kWidth / 8, it.n, [&](int e) { return tok[it.first + e]; });
    float f[kNT][4];
#pragma unroll
    for (int i = 0; i < kNT; ++i) f[i][0] = f[i][1] = f[i][2] = f[i][3] = 0.0f;
    const uint8_t* blob = experts + it.expert * stride;
    const uint8_t* wp = blob + (is_up ? L.up_off : 0) + (size_t) tile * 16 * (kWidth / iq::tile_unit(TY).cols) * iq::tile_unit(TY).bytes;
    float sg = kDrop, su = kDrop;
    if constexpr (TY == kNvfp4) {
        const float* tail = reinterpret_cast<const float*>(blob + L.bytes - kNvfp4Tail);
        sg = tail[0];
        su = tail[1];
        run_units<TY>(wp, kWidth / 64, feed, lane, tiles, f);
    } else {
        run_gu<TY>(wp, grid, feed, lane, tiles, f);
    }
    __syncthreads();
    // the up warps hand their sums to the gate warps, which hold the same rows and entries; h goes out a run of rows at once
    constexpr int kPart = kNT / 2, kRun = kGuRows / 8;
    float* const up = reinterpret_cast<float*>(stage);                                     // [warp][lane][kPart * 4]
    uint16_t* const out = reinterpret_cast<uint16_t*>(up + kHalf * 32 * kPart * 4);        // [entry][row]
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        if (part * kPart >= tiles) break;
        float* const mine = up + ((warp % kHalf) * 32 + lane) * kPart * 4;
        if (is_up)
#pragma unroll
            for (int i = 0; i < kPart * 4; ++i) mine[i] = f[part * kPart + (i >> 2)][i & 3];
        __syncthreads();
        if (!is_up)
#pragma unroll
            for (int i = 0; i < kPart * 4; ++i) {
                const float v = softcap_glu(f[part * kPart + (i >> 2)][i & 3] * sg, mine[i] * su, L.gate_softcap, L.up_softcap);
                const int e = (i >> 2) * 8 + 2 * t + (i & 1), r = warp * 16 + gr + 8 * ((i >> 1) & 1);
                out[e * kGuRows + r] = __half_as_ushort(__float2half_rn(v));
            }
        __syncthreads();
        for (int i = threadIdx.x; i < kPart * 8 * kRun; i += kThreads) {
            const int e = i / kRun, r = i % kRun;
            if (part * kPart * 8 + e >= it.n) break;
            reinterpret_cast<uint4*>(h + (size_t) (it.first + part * kPart * 8 + e) * L.n_ff + blockIdx.x * kGuRows)[r] =
                reinterpret_cast<const uint4*>(out + e * kGuRows)[r];
        }
        __syncthreads();
    }
}
static_assert((6 * 32 * 32 * sizeof(float) + 64 * kGuRows * sizeof(uint16_t)) <= kStageBytes);

// Block (x, y): down rows 192 x .. for item y.
template <int TD>
__global__ void __launch_bounds__(kThreads) down_prompt_kernel(const TiledExperts L, const uint8_t* experts, size_t stride, int n_expert,
                                                               const int32_t* bounds, const int32_t* dst, const uint4* h, float* out) {
    const Item it = item_of(bounds, n_expert, blockIdx.y);
    if (it.expert < 0) return;
    extern __shared__ __align__(16) uint4 stage[];
    using U = Unit<TD>;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = lane & 3, gr = lane >> 2, tiles = (it.n + 7) / 8;
    const int tile = blockIdx.x * kWarps + warp, units = L.n_ff / 64;
    const uint8_t* blob = experts + it.expert * stride;
    Feed feed(h, stage, L.n_ff / 8, it.n, [&](int e) { return it.first + e; });
    float f[kNT][4];
#pragma unroll
    for (int i = 0; i < kNT; ++i) f[i][0] = f[i][1] = f[i][2] = f[i][3] = 0.0f;
    run_units<TD>(blob + L.down_off + (size_t) tile * units * U::kBytes, units, feed, lane, tiles, f);
    if constexpr (TD == kNvfp4) {
        const float sd = reinterpret_cast<const float*>(blob + L.bytes - kNvfp4Tail)[2];
#pragma unroll
        for (int i = 0; i < kNT * 4; ++i) f[i >> 2][i & 3] *= sd;
    }
    __syncthreads();
    constexpr int kPart = 4, kRows = 16 * kWarps, kRun = kRows / 4;   // entry tiles whose sums go out together
    float* const sums = reinterpret_cast<float*>(stage);               // [entry][row]
#pragma unroll
    for (int part = 0; part < kNT / kPart; ++part) {
        if (part * kPart >= tiles) break;
#pragma unroll
        for (int i = 0; i < kPart * 4; ++i)
            sums[((i >> 2) * 8 + 2 * t + (i & 1)) * kRows + warp * 16 + gr + 8 * ((i >> 1) & 1)] = f[part * kPart + (i >> 2)][i & 3];
        __syncthreads();
        for (int i = threadIdx.x; i < kPart * 8 * kRun; i += kThreads) {
            const int e = part * kPart * 8 + i / kRun, r = i % kRun;
            if (e >= it.n) break;
            reinterpret_cast<uint4*>(out + (size_t) dst[it.first + e] * kWidth + blockIdx.x * kRows)[r] =
                reinterpret_cast<const uint4*>(sums + (i / kRun) * kRows)[r];
        }
        __syncthreads();
    }
}
static_assert(kWidth % (16 * kWarps) == 0 && 32 * 16 * kWarps * sizeof(float) <= kStageBytes);

__global__ void __launch_bounds__(256) rows_to_f16_kernel(const float* __restrict__ x, int64_t n, uint16_t* __restrict__ out) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (int64_t) gridDim.x * 256)
        out[i] = __half_as_ushort(__float2half_rn(fminf(fmaxf(x[i], -65504.0f), 65504.0f)));
}

// More than the 48 KiB a kernel may take unasked: a setting of the kernel on each card.
template <class K>
void allow_shared(K* kernel, size_t bytes) {
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) check("tiled_experts_prompt shared memory");
}

}  // namespace
}  // namespace iqx

void rows_to_f16(const float* x, int64_t n, uint16_t* out, void* stream) {
    if (n <= 0) return;
    iqx::rows_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, n, out);
    iqx::check("rows_to_f16");
}

void tiled_experts_prompt(const TiledExperts& L, const uint8_t* experts, size_t stride, int n_expert, const int32_t* bounds,
                          const int32_t* tok, const int32_t* dst, int pairs, const uint16_t* x, uint16_t* h, float* out,
                          void* stream) {
    if (pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    // whole blocks of entries, and each expert's last one
    const unsigned items = (unsigned) ((pairs + (iqx::kEntries - 1) * (pairs < n_expert ? pairs : n_expert)) / iqx::kEntries);
    const auto* x4 = reinterpret_cast<const uint4*>(x);
    switch (L.gu_type) {
#define GRANITE_CASE(T)                                                                                                        \
    case T:                                                                                                                    \
        iqx::allow_shared(iqx::gu_prompt_kernel<T>, iqx::kGuShared<T>);                                                        \
        iqx::gu_prompt_kernel<T><<<dim3((unsigned) (L.n_ff / iqx::kGuRows), items), iqx::kThreads, iqx::kGuShared<T>, s>>>(    \
            L, experts, stride, n_expert, bounds, tok, x4, h);                                                                 \
        break;
        GRANITE_CASE(16) GRANITE_CASE(17) GRANITE_CASE(18) GRANITE_CASE(19) GRANITE_CASE(21) GRANITE_CASE(22) GRANITE_CASE(40)
#undef GRANITE_CASE
        default: granite::log::error("granite", "inkling2 tiled_experts_prompt: gate/up type %d", L.gu_type); std::exit(1);
    }
    iqx::check("tiled_experts_prompt gate/up");
    switch (L.d_type) {
#define GRANITE_CASE(T)                                                                                                         \
    case T:                                                                                                                     \
        iqx::allow_shared(iqx::down_prompt_kernel<T>, iqx::kStageBytes);                                                        \
        iqx::down_prompt_kernel<T><<<dim3((unsigned) (kWidth / (16 * iqx::kWarps)), items), iqx::kThreads, iqx::kStageBytes, s>>>( \
            L, experts, stride, n_expert, bounds, dst, reinterpret_cast<const uint4*>(h), out);                                 \
        break;
        GRANITE_CASE(20) GRANITE_CASE(40) GRANITE_CASE(42)
#undef GRANITE_CASE
        default: granite::log::error("granite", "inkling2 tiled_experts_prompt: down type %d", L.d_type); std::exit(1);
    }
    iqx::check("tiled_experts_prompt down");
}

}  // namespace granite::models::inkling2
