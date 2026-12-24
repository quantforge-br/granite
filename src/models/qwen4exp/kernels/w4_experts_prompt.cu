// src/models/qwen4exp/kernels/w4_experts_prompt.cu - a prompt chunk's int4 experts (w4_experts.hpp).
//
// A block takes up to 128 entries of one expert against 256 of its rows, a tile a warp: 128 gate rows and the same rows
// of up, or 256 down rows. Entries go to the tensor cores in tiles of 8, whose products are independent of each other,
// so a warp starts four of them before it scales the first one's sums. The activations come 256 columns at a time as
// asynchronous copies, the next ones on their way while these are multiplied. SwiGLU, h's codes and the sums' fp16 leave
// through shared memory in runs of 16 bytes.
#include "w4_experts.cuh"
#include "granite/kernels/half_bits.cuh"

#include <type_traits>

namespace granite::models::qwen4exp::kernels::w4 {
namespace {

constexpr int kNT = 16, kEntries = kNT * kEntryTile;
constexpr int kSide = 8;                           // gate tiles a block takes, and up tiles
constexpr int kWarps = 2 * kSide, kThreads = 32 * kWarps;
constexpr int kSideRows = kSide * kTileRows, kRows = kWarps * kTileRows;
constexpr int kRecSteps = 256 / 32, kRecUnits = 256 / kUnitCols;

// One block: the blocks of kEntries entries that each expert's take, experts in order, as expert << 16 | number; -1 after.
__global__ void __launch_bounds__(256) items_kernel(const int32_t* __restrict__ bounds, int n_expert, int capacity, int32_t* __restrict__ map) {
    __shared__ int32_t at[256];
    int base = 0;
    const int t = threadIdx.x;
    for (int e0 = 0; e0 < n_expert; e0 += 256) {
        const int e = e0 + t, n = e < n_expert ? (bounds[e + 1] - bounds[e] + kEntries - 1) / kEntries : 0;
        at[t] = n;
        __syncthreads();
        for (int o = 1; o < 256; o <<= 1) {
            const int before = t >= o ? at[t - o] : 0;
            __syncthreads();
            at[t] += before;
            __syncthreads();
        }
        for (int i = 0; i < n; ++i) map[base + at[t] - n + i] = e << 16 | i;
        base += at[255];
        __syncthreads();
    }
    for (int i = base + t; i < capacity; i += 256) map[i] = -1;
}

struct Item {
    int expert, first, n, tiles;
};
__device__ __forceinline__ Item item_of(const Chunk& c, int y) {
    const int v = c.map[y], e = v >> 16;
    if (v < 0) return {-1, 0, 0, 0};
    const int first = c.bounds[e] + (v & 0xffff) * kEntries, n = min(kEntries, c.bounds[e + 1] - first);
    return {e, first, n, (n + kEntryTile - 1) / kEntryTile};
}

// A Rec of every entry as the products take it: step, entry tile, lane.
struct Stage {
    uint2 x[kRecSteps][kNT][32];
    uint32_t d[kRecSteps][kNT][4];
    uint16_t came[kEntries][8];   // the scales as the Recs hold them
};
static_assert(sizeof(Stage) == 36864);

// A thread brings four of the sixteen words of one entry's codes, and one thread of four its scales.
struct Feed {
    int entry, part;
    const Rec* row;   // the entry's, null for a place without one
    __device__ __forceinline__ explicit Feed(const Rec* r) : entry(threadIdx.x % kEntries), part(threadIdx.x / kEntries), row(r) {}
    __device__ __forceinline__ uint4* word(Stage& s, int q) const {
        return reinterpret_cast<uint4*>(&s.x[q >> 1][entry >> 3][4 * (entry & 7) + 2 * (q & 1)]);
    }
    __device__ __forceinline__ void clear(Stage& s) const {   // what no copy will fill
        if (row) return;
        for (int q = part; q < 16; q += 4) *word(s, q) = make_uint4(0, 0, 0, 0);
        if (part == 0) *reinterpret_cast<uint4*>(s.came[entry]) = make_uint4(0, 0, 0, 0);
    }
    __device__ __forceinline__ static void copy(void* to, const void* from) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t) __cvta_generic_to_shared(to)), "l"(from) : "memory");
    }
    __device__ __forceinline__ void bring(Stage& s, int rec) const {
        if (row) {
#pragma unroll
            for (int q = 0; q < 16; q += 4) copy(word(s, part + q), row[rec].q + 16 * (part + q));
            if (part == 0) copy(s.came[entry], row[rec].d);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    // Every copy asked for has landed, and every warp is done with what it read before.
    __device__ __forceinline__ static void land() {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    // The scales of entries 2 t and 2 t + 1 side by side; a word a thread. The caller synchronizes.
    __device__ __forceinline__ static void arrange(Stage& s) {
        static_assert(kRecSteps * kNT * 4 == kThreads);
        const int k = threadIdx.x / (kNT * 4), i = threadIdx.x / 4 % kNT, t = threadIdx.x % 4, e = 8 * i + 2 * t;
        s.d[k][i][t] = s.came[e][k] | (uint32_t) s.came[e + 1][k] << 16;
    }
};

using Sums = float[kNT][4];

template <int I, int G>
__device__ __forceinline__ void add_tiles(const uint32_t (&a)[4], float2 dw, const Stage& s, int k, int lane, Sums& f) {
    uint2 x[G];
    uint32_t d[G];
    int c[G][4];
#pragma unroll
    for (int j = 0; j < G; ++j) x[j] = s.x[k][I + j][lane], d[j] = s.d[k][I + j][lane & 3];
#pragma unroll
    for (int j = 0; j < G; ++j) product(c[j], a, x[j]);
#pragma unroll
    for (int j = 0; j < G; ++j) add(f[I + j], c[j], d[j], dw);
}
// Entry tiles I .. tiles - 1: by four while there are four, then what is left.
template <int I>
__device__ __forceinline__ void add_from(const uint32_t (&a)[4], float2 dw, const Stage& s, int k, int lane, int tiles, Sums& f) {
    const int left = tiles - I;
    if (left >= 4) {
        add_tiles<I, 4>(a, dw, s, k, lane, f);
        if constexpr (I + 4 < kNT) add_from<I + 4>(a, dw, s, k, lane, tiles, f);
        return;
    }
    if (left >= 2) add_tiles<I, 2>(a, dw, s, k, lane, f);
    if (left == 3) add_tiles<I + 2, 1>(a, dw, s, k, lane, f);
    if (left == 1) add_tiles<I, 1>(a, dw, s, k, lane, f);
}

// A unit's two steps, steps k and k + 1 of the stage.
__device__ __forceinline__ void add_unit(const Unit& u, const Stage& s, int k, int lane, int tiles, Sums& f) {
    uint32_t a[4];
    float2 dw = u.step<0>(a);
    add_from<0>(a, dw, s, k, lane, tiles, f);
    dw = u.step<1>(a);
    add_from<0>(a, dw, s, k + 1, lane, tiles, f);
}

// What the gate and up warps leave of a block: the sums they trade, then h's codes and scales in the same place.
struct Trade {
    float v[kWarps][kNT / 2 * 4][32];
};
struct Codes {
    int8_t q[kEntries][kSideRows];
    uint16_t d[kEntries][kSideRows / 32];
};
struct GuMemory {
    union {
        Stage stage[2];
        struct {
            union {
                Trade trade;
                Codes codes;
            };
            float peak[kWarps][kNT / 2][8];   // the largest |h| of an entry in the warp's 16 rows
        };
    };
};

// Block (x, y): rows kSideRows x .. of h for item y. Warps 0 .. 7 take their gate rows, 8 .. 15 their up rows.
__global__ void __launch_bounds__(kThreads, 1) gate_up_chunk_kernel(const ExpertBlob L, const Chunk c) {
    const Item it = item_of(c, blockIdx.y);
    if (it.expert < 0) return;
    extern __shared__ __align__(16) uint8_t memory[];
    GuMemory& m = *reinterpret_cast<GuMemory*>(memory);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = lane & 3, side = warp % kSide;
    const bool is_up = warp >= kSide;
    const uint8_t* w = c.experts + (size_t) it.expert * L.bytes + (is_up ? L.up_off : 0) + (size_t) (blockIdx.x * kSide + side) * kGuTile;
    Unit next;
    next.load(w, lane);
    const int e = threadIdx.x % kEntries;
    const Feed feed(e < it.n ? static_cast<const Rec*>(c.xq) + (size_t) c.tok[it.first + e] * (kEmbd / 256) : nullptr);
    feed.clear(m.stage[0]);
    feed.clear(m.stage[1]);
    feed.bring(m.stage[0], 0);
    Sums f;
#pragma unroll
    for (int i = 0; i < kNT; ++i) f[i][0] = f[i][1] = f[i][2] = f[i][3] = 0.0f;
    constexpr int kRecs = kEmbd / 256, kUnits = kEmbd / kUnitCols;
    for (int r = 0; r < kRecs; ++r) {
        Stage& s = m.stage[r & 1];
        Feed::land();
        if (r + 1 < kRecs) feed.bring(m.stage[r + 1 & 1], r + 1);
        Feed::arrange(s);
        __syncthreads();
        for (int i = 0; i < kRecUnits; ++i) {
            const Unit u = next;
            const int after = r * kRecUnits + i + 1;
            if (after < kUnits) next.load(w + (size_t) after * kUnitBytes, lane);
            add_unit(u, s, 2 * i, lane, it.tiles, f);
        }
    }
    __syncthreads();
    // A gate warp keeps entry tiles 0 .. 7 and its up warp 8 .. 15; each takes the other's sums of those it keeps.
    constexpr int kKeep = kNT / 2, kValues = kKeep * 4;
    float v[kValues];
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
        const float low = f[i >> 2][i & 3], high = f[kKeep + (i >> 2)][i & 3];
        v[i] = is_up ? high : low;
        m.trade.v[warp][i][lane] = is_up ? low : high;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
        const float mine = __fmul_rn(v[i], kCodeScale), other = __fmul_rn(m.trade.v[warp ^ kSide][i][lane], kCodeScale);
        v[i] = silu_mul(is_up ? other : mine, is_up ? mine : other);
    }
    // a scale is 32 rows': this warp's and its neighbour's
#pragma unroll
    for (int i = 0; i < kKeep * 2; ++i) {
        float p = fmaxf(fabsf(v[(i >> 1) * 4 + (i & 1)]), fabsf(v[(i >> 1) * 4 + 2 + (i & 1)]));
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) p = fmaxf(p, __shfl_xor_sync(0xffffffffu, p, o));
        if (lane < 4) m.peak[warp][i >> 1][2 * t + (i & 1)] = p;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kKeep * 2; ++i) {
        const int entry = ((is_up ? kKeep : 0) + (i >> 1)) * kEntryTile + 2 * t + (i & 1), row = side * kTileRows + (lane >> 2);
        const Scale s(fmaxf(m.peak[warp][i >> 1][2 * t + (i & 1)], m.peak[warp ^ 1][i >> 1][2 * t + (i & 1)]));
        m.codes.q[entry][row] = (int8_t) s.code(v[(i >> 1) * 4 + (i & 1)]);
        m.codes.q[entry][row + 8] = (int8_t) s.code(v[(i >> 1) * 4 + 2 + (i & 1)]);
        if (lane < 4 && (warp & 1) == 0) m.codes.d[entry][side >> 1] = s.bits();
    }
    __syncthreads();
    const int recs = (int) L.n_ff / 256, row0 = blockIdx.x * kSideRows, at = row0 & 255;
    Rec* h = static_cast<Rec*>(c.h) + (size_t) it.first * recs + (row0 >> 8);
    for (int i = threadIdx.x; i < it.n * (kSideRows / 16); i += kThreads) {
        const int j = i / (kSideRows / 16), q = i % (kSideRows / 16);
        reinterpret_cast<uint4*>(h[j * recs].q + at)[q] = reinterpret_cast<const uint4*>(m.codes.q[j])[q];
    }
    for (int i = threadIdx.x; i < it.n * (kSideRows / 32); i += kThreads) {
        const int j = i / (kSideRows / 32), q = i % (kSideRows / 32);
        h[j * recs].d[at / 32 + q] = m.codes.d[j][q];
    }
}
static_assert(sizeof(Trade) + sizeof(float[kWarps][kNT / 2][8]) <= sizeof(Stage[2]));

template <int FF>
struct DownMemory {
    static constexpr int kPart = FF == 256 ? 8 : 4;   // entry tiles whose sums go out together
    Stage stage[FF / 256];
    uint16_t sums[kPart * kEntryTile][kRows];
};
constexpr int kDownTiles = kEmbd / kRows;   // row tiles of a down matrix, a warp a tile of 16 rows
constexpr int kDownRun = 4;                 // those a block goes through with the activations it has

// Block (x, y): row tiles kDownRun x .. of item y.
template <int FF>
__global__ void __launch_bounds__(kThreads, 1) down_chunk_kernel(const ExpertBlob L, const Chunk c) {
    const Item it = item_of(c, blockIdx.y);
    if (it.expert < 0) return;
    extern __shared__ __align__(16) uint8_t memory[];
    using M = DownMemory<FF>;
    M& m = *reinterpret_cast<M*>(memory);
    constexpr int kRecs = FF / 256, kUnits = FF / kUnitCols;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = lane & 3;
    const uint8_t* w = c.experts + (size_t) it.expert * L.bytes + L.down_off + (size_t) (blockIdx.x * kDownRun * kWarps + warp) * kUnits * kUnitBytes;
    Unit next;
    next.load(w, lane);
    const int e = threadIdx.x % kEntries;
    const Feed feed(e < it.n ? static_cast<const Rec*>(c.h) + (size_t) (it.first + e) * kRecs : nullptr);
#pragma unroll
    for (int r = 0; r < kRecs; ++r) feed.clear(m.stage[r]), feed.bring(m.stage[r], r);
    Feed::land();
#pragma unroll
    for (int r = 0; r < kRecs; ++r) Feed::arrange(m.stage[r]);
    __syncthreads();
    for (int run = 0; run < kDownRun; ++run) {
        Sums f;
#pragma unroll
        for (int i = 0; i < kNT; ++i) f[i][0] = f[i][1] = f[i][2] = f[i][3] = 0.0f;
        for (int i = 0; i < kUnits; ++i) {
            const Unit u = next;
            if (i + 1 < kUnits) next.load(w + (size_t) (i + 1) * kUnitBytes, lane);
            else if (run + 1 < kDownRun) next.load(w += (size_t) kWarps * kUnits * kUnitBytes, lane);
            add_unit(u, m.stage[i / kRecUnits], 2 * (i % kRecUnits), lane, it.tiles, f);
        }
        const size_t row0 = (size_t) (blockIdx.x * kDownRun + run) * kRows;
#pragma unroll
        for (int part = 0; part < kNT / M::kPart; ++part) {
            const int left = it.n - part * M::kPart * kEntryTile;
            if (left <= 0) break;
#pragma unroll
            for (int i = 0; i < M::kPart * 4; ++i)
                m.sums[(i >> 2) * kEntryTile + 2 * t + (i & 1)][warp * kTileRows + (lane >> 2) + 4 * (i & 2)] =
                    __half_as_ushort(__float2half_rn(q8_1_finite(__fmul_rn(f[part * M::kPart + (i >> 2)][i & 3], kCodeScale))));
            __syncthreads();
            constexpr int kWords = kRows / 8;   // 16-byte words of an entry's rows
            for (int i = threadIdx.x; i < min(left, M::kPart * kEntryTile) * kWords; i += kThreads) {
                const int j = i / kWords, q = i % kWords;
                reinterpret_cast<uint4*>(c.parts + (size_t) c.dst[it.first + part * M::kPart * kEntryTile + j] * kEmbd + row0)[q] =
                    reinterpret_cast<const uint4*>(m.sums[j])[q];
            }
            __syncthreads();
        }
    }
}

// Block (x, y): 1024 values of row y, four a lane; eight lanes share a scale.
__global__ void __launch_bounds__(256) quantize_kernel(const uint16_t* __restrict__ x, Rec* __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float4 v = granite::kernels::half_values(reinterpret_cast<const uint2*>(x)[(size_t) blockIdx.y * (kEmbd / 4) + i]);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = q8_1_finite(amax / 127.0f);   // the codes a window's q8_1 rows have
    Rec& to = out[(size_t) blockIdx.y * (kEmbd / 256) + i / 64];
    reinterpret_cast<char4*>(to.q)[i % 64] =
        make_char4(q8_1_quant(v.x, d, amax), q8_1_quant(v.y, d, amax), q8_1_quant(v.z, d, amax), q8_1_quant(v.w, d, amax));
    if (i % 8 == 0) to.d[i % 64 / 8] = __half_as_ushort(__float2half_rn(d));
}

// Block (x, y): 512 columns of row y, eight a thread; every part on its way before the sum.
__global__ void __launch_bounds__(64) combine_kernel(const uint16_t* __restrict__ parts, const float* __restrict__ weights,
                                                     const float* __restrict__ shared, const float* __restrict__ gate, uint16_t* __restrict__ out) {
    constexpr int kPicks = 8;
    const size_t row = blockIdx.y;
    const int col = (blockIdx.x * 64 + threadIdx.x) * 8;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(parts + row * kPicks * kEmbd + col);
    uint4 x[kPicks];
#pragma unroll
    for (int k = 0; k < kPicks; ++k) x[k] = weights4(p + (size_t) k * kEmbd * 2);
    const float4 s0 = reinterpret_cast<const float4*>(shared + row * kEmbd + col)[0], s1 = reinterpret_cast<const float4*>(shared + row * kEmbd + col)[1];
    const float4 w0 = reinterpret_cast<const float4*>(weights + row * kPicks)[0], w1 = reinterpret_cast<const float4*>(weights + row * kPicks)[1];
    const float w[kPicks] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    const float g = 1.0f / (1.0f + __expf(-gate[row]));
    const auto sum = [&](auto lane) {
        constexpr int J = decltype(lane)::value;   // columns 2 J and 2 J + 1
        const auto word = [&](int k) { return halves(J == 0 ? x[k].x : J == 1 ? x[k].y : J == 2 ? x[k].z : x[k].w); };
        const float2 first = word(0);
        float2 y = make_float2(__fmul_rn(first.x, w[0]), __fmul_rn(first.y, w[0]));
#pragma unroll
        for (int k = 1; k < kPicks; ++k) {
            const float2 v = word(k);
            y = make_float2(__fmaf_rn(v.x, w[k], y.x), __fmaf_rn(v.y, w[k], y.y));
        }
        const float4& h = J < 2 ? s0 : s1;
        const float2 sh = J & 1 ? make_float2(h.z, h.w) : make_float2(h.x, h.y);
        return make_float2(__fadd_rn(y.x, __fmul_rn(sh.x, g)), __fadd_rn(y.y, __fmul_rn(sh.y, g)));
    };
    const float2 a = sum(std::integral_constant<int, 0>{}), b = sum(std::integral_constant<int, 1>{});
    const float2 c = sum(std::integral_constant<int, 2>{}), d = sum(std::integral_constant<int, 3>{});
    const uint2 lo = granite::kernels::half_words(make_float4(a.x, a.y, b.x, b.y)), hi = granite::kernels::half_words(make_float4(c.x, c.y, d.x, d.y));
    *reinterpret_cast<uint4*>(out + row * kEmbd + col) = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

}  // namespace

bool warm() {
    const auto allow = [](auto* kernel, size_t bytes) {
        return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) == cudaSuccess;
    };
    const bool ok = allow(gate_up_chunk_kernel, sizeof(GuMemory)) && allow(down_chunk_kernel<256>, sizeof(DownMemory<256>)) &&
                    allow(down_chunk_kernel<512>, sizeof(DownMemory<512>));
    if (!ok) (void) cudaGetLastError();
    return ok;
}

size_t row_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) (cols / 256) * sizeof(Rec); }

void quantize(const uint16_t* x, void* xq, int64_t rows, void* stream) {
    if (rows <= 0) return;
    quantize_kernel<<<dim3(kEmbd / 1024, (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(x, static_cast<Rec*>(xq));
    check("a chunk's activations");
}

size_t map_entries(int64_t pairs, int n_expert) { return (size_t) (pairs / kEntries) + (size_t) n_expert; }

void chunk(const ExpertBlob& L, const Chunk& c, void* stream) {
    if (c.pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const int items = (int) map_entries(c.pairs, c.n_expert);
    items_kernel<<<1, 256, 0, s>>>(c.bounds, c.n_expert, items, c.map);
    check("a chunk's blocks");
    gate_up_chunk_kernel<<<dim3((unsigned) (L.n_ff / kSideRows), (unsigned) items), kThreads, sizeof(GuMemory), s>>>(L, c);
    check("a chunk's gate and up");
    const dim3 grid(kDownTiles / kDownRun, (unsigned) items);
    if (L.n_ff == 256) down_chunk_kernel<256><<<grid, kThreads, sizeof(DownMemory<256>), s>>>(L, c);
    else down_chunk_kernel<512><<<grid, kThreads, sizeof(DownMemory<512>), s>>>(L, c);
    check("a chunk's down");
}

void combine(const uint16_t* parts, const float* weights, const float* shared, const float* gate, uint16_t* out, int rows,
             void* stream) {
    if (rows <= 0) return;
    combine_kernel<<<dim3(kEmbd / 512, (unsigned) rows), 64, 0, (cudaStream_t) stream>>>(parts, weights, shared, gate, out);
    check("a chunk's sum");
}

}  // namespace granite::models::qwen4exp::kernels::w4
