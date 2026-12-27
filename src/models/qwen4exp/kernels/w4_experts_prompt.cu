// src/models/qwen4exp/kernels/w4_experts_prompt.cu - a prompt chunk's int4 experts (w4_experts.hpp).
//
// A block takes up to 128 entries of one expert against 256 of its rows, a tile a warp: 128 gate rows and the same rows
// of up, or 256 down rows. A warp folds each group's scale into its codes, int8 weights with one scale a row, and an
// activation row has one scale too, so a sum stays an integer over all its columns and is scaled once. Entries go to the
// tensor cores in tiles of 8, whose products are independent of each other. The activations come 256 columns at a time as
// asynchronous copies, the next ones on their way while these are multiplied. h leaves as fp16 through shared memory in
// runs of 16 bytes, the sums as int8 in runs of 16 values under one scale.
#include "w4_experts.cuh"
#include "granite/kernels/half_bits.cuh"
#include "granite/models/qwen4exp/kernels/i8_rows.cuh"

#include <type_traits>

namespace granite::models::qwen4exp::kernels::w4 {
namespace {

constexpr int kNT = 16, kEntries = kNT * kEntryTile;
constexpr int kSide = 8;                           // gate tiles a block takes, and up tiles
constexpr int kWarps = 2 * kSide, kThreads = 32 * kWarps;
constexpr int kSideRows = kSide * kTileRows, kRows = kWarps * kTileRows;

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

// The activations of a block, kPlane bytes 128 columns of every entry: an entry's 16-byte words turned by its number, so
// that the eight rows of a matrix ldmatrix reads lie in different banks.
constexpr int kPlane = kEntries * 128;
__device__ __forceinline__ int word_at(int entry, int word) { return (word >> 3) * kPlane + entry * 128 + (((word & 7) ^ (entry & 7)) << 4); }
__device__ __forceinline__ unsigned shared_at(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
// Where a lane reads the first 16 entries of a plane's four steps.
struct Place {
    unsigned at[4];
    __device__ __forceinline__ explicit Place(const uint8_t* plane) {
        const int lane = threadIdx.x & 31, entry = (lane & 7) + ((lane >> 4) << 3), half = (lane >> 3) & 1;
#pragma unroll
        for (int k = 0; k < 4; ++k) at[k] = shared_at(plane) + word_at(entry, 2 * k + half);
    }
};
__device__ __forceinline__ void load_matrix(uint32_t (&r)[4], unsigned at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
/// c += a b, c as in `product`.
__device__ __forceinline__ void add_product(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A row's weights as int8 under one scale. A group's codes q and scale d become floor(q m / 16 + 1/2), m = rint(d 254 / top)
// and top the row's largest |d|: a weight is that times 16 top / 254. The scales' divisions are the correctly rounded ones,
// whatever the file's flags: a product half way between two codes goes where i8_gemm's goes.
struct Row {
    float in, out;
    __device__ __forceinline__ explicit Row(uint16_t top) {
        const float d = __half2float(__ushort_as_half(top));
        in = top ? __fdiv_rn(254.0f, d) : 0.0f;
        out = d * (16.0f / 254.0f);
    }
};
// The eight codes of a word: the high nibbles, then the low ones. Each lands in the high byte of 16 bits that never go
// below zero, 128 up, so no borrow reaches the neighbour.
__device__ __forceinline__ void fold(uint32_t codes, float d, float in, uint32_t& high, uint32_t& low) {
    const uint32_t m = __float_as_uint(__fmaf_rn(d, in, kBias)) - (uint32_t) kBiasBits, m16 = m << 4;
    const uint32_t up = 0x80808080u - m16 * 0x00080008u, q = codes ^ 0x88888888u, odd = q >> 8;
    high = __byte_perm((q & 0x00f000f0u) * m + up, (odd & 0x00f000f0u) * m + up, 0x7351) ^ 0x80808080u;
    low = __byte_perm((q & 0x000f000fu) * m16 + up, (odd & 0x000f000fu) * m16 + up, 0x7351) ^ 0x80808080u;
}
template <int S>
__device__ __forceinline__ void folded(const Unit& u, const Row& r, const Row& r8, uint32_t (&a)[4]) {   // rows g and g + 8
    const float2 d = halves(S ? u.d.y : u.d.x);
    fold(S ? u.q.z : u.q.x, d.x, r.in, a[0], a[2]);
    fold(S ? u.q.w : u.q.y, d.y, r8.in, a[1], a[3]);
}

using Sums = int[kNT][4];
// Entry tiles I .. I + G - 1 of a step; I is even, a matrix has two tiles.
template <int I, int G>
__device__ __forceinline__ void add_tiles(const uint32_t (&a)[4], unsigned at, Sums& s) {
    constexpr int kPairs = (G + 1) / 2;
    uint32_t x[kPairs][4];
#pragma unroll
    for (int j = 0; j < kPairs; ++j) load_matrix(x[j], at + (I / 2 + j) * 2 * kEntryTile * 128);
#pragma unroll
    for (int j = 0; j < G; ++j) add_product(s[I + j], a, x[j >> 1][2 * (j & 1)], x[j >> 1][2 * (j & 1) + 1]);
}
// Entry tiles I .. tiles - 1: by four while there are four, then what is left.
template <int I = 0>
__device__ __forceinline__ void add_from(const uint32_t (&a)[4], unsigned at, int tiles, Sums& s) {
    const int left = tiles - I;
    if (left >= 4) {
        add_tiles<I, 4>(a, at, s);
        if constexpr (I + 4 < kNT) add_from<I + 4>(a, at, tiles, s);
        return;
    }
    if (left >= 2) add_tiles<I, 2>(a, at, s);
    if (left == 3) add_tiles<I + 2, 1>(a, at, s);
    if (left == 1) add_tiles<I, 1>(a, at, s);
}
// Unit i of 64 columns from the column its plane starts at.
__device__ __forceinline__ void add_unit(const Unit& u, const Row& r, const Row& r8, const Place& p, int i, unsigned planes, int tiles, Sums& s) {
    uint32_t a[4];
    const unsigned plane = planes + (i >> 1) * kPlane;
    folded<0>(u, r, r8, a);
    add_from(a, p.at[2 * (i & 1)] + plane, tiles, s);
    folded<1>(u, r, r8, a);
    add_from(a, p.at[2 * (i & 1) + 1] + plane, tiles, s);
}

constexpr int kRecs = kEmbd / 256, kRecUnits = 256 / kUnitCols;
// What the gate and up warps leave of a block: the sums they trade, then h, in the activations' place.
union GuMemory {
    uint8_t x[2][2 * kPlane];   // 256 columns each
    float trade[kWarps][kNT / 2 * 4][32];
    uint16_t h[kEntries][kSideRows];
};

// Block (x, y): rows kSideRows x .. of h for item y. Warps 0 .. 7 take their gate rows, 8 .. 15 their up rows.
__global__ void __launch_bounds__(kThreads, 1) gate_up_chunk_kernel(const ExpertBlob L, const Chunk c) {
    const Item it = item_of(c, blockIdx.y);
    if (it.expert < 0) return;
    extern __shared__ __align__(128) uint8_t memory[];
    GuMemory& m = *reinterpret_cast<GuMemory*>(memory);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, side = warp % kSide;
    const bool is_up = warp >= kSide;
    const int row0 = (blockIdx.x * kSide + side) * kTileRows;
    const uint8_t* w = c.experts + (size_t) it.expert * L.bytes + (is_up ? L.up_off : 0) + (size_t) (row0 / kTileRows) * kGuTile;
    const uint16_t* tops = c.tops + it.expert * (2 * L.n_ff + kEmbd) + (is_up ? L.n_ff : 0) + row0 + g;
    Unit next;
    next.load(w, lane);
    const Row r(tops[0]), r8(tops[8]);
    const Place place(m.x[0]);
    // a thread brings four of the sixteen words of one entry
    const int e = threadIdx.x % kEntries, part = threadIdx.x / kEntries;
    const int8_t* x = e < it.n ? c.xq + (size_t) c.tok[it.first + e] * kEmbd : nullptr;
    const auto bring = [&](int rec) {
        if (x)
#pragma unroll
            for (int q = part; q < 16; q += 4)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(shared_at(m.x[rec & 1]) + word_at(e, q)), "l"(x + rec * 256 + q * 16) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    bring(0);
    Sums s;
#pragma unroll
    for (int i = 0; i < kNT; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0;
#pragma unroll 1
    for (int rec = 0; rec < kRecs; ++rec) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (rec + 1 < kRecs) bring(rec + 1);
#pragma unroll
        for (int i = 0; i < kRecUnits; ++i) {
            const Unit u = next;
            const int after = rec * kRecUnits + i + 1;
            if (after < kRecs * kRecUnits) next.load(w + (size_t) after * kUnitBytes, lane);
            add_unit(u, r, r8, place, i, (rec & 1) * 2 * kPlane, it.tiles, s);
        }
    }
    __syncthreads();
    // A gate warp keeps entry tiles 0 .. 7 and its up warp 8 .. 15; each takes the other's sums of those it keeps.
    constexpr int kKeep = kNT / 2, kValues = kKeep * 4;
    float v[kValues];
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
        const float out = i & 2 ? r8.out : r.out;
        const float low = __fmul_rn((float) s[i >> 2][i & 3], out), high = __fmul_rn((float) s[kKeep + (i >> 2)][i & 3], out);
        v[i] = is_up ? high : low;
        m.trade[warp][i][lane] = is_up ? low : high;
    }
    __syncthreads();
    const auto entry_of = [&](int i) { return ((is_up ? kKeep : 0) + (i >> 2)) * kEntryTile + 2 * t + (i & 1); };
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
        const int at = entry_of(i);
        const float dx = at < it.n ? c.xs[c.tok[it.first + at]] : 0.0f;
        const float mine = __fmul_rn(v[i], dx), other = __fmul_rn(m.trade[warp ^ kSide][i][lane], dx);
        v[i] = silu_mul(is_up ? other : mine, is_up ? mine : other);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kValues; ++i)
        m.h[entry_of(i)][side * kTileRows + g + 4 * (i & 2)] = __half_as_ushort(__float2half_rn(q8_1_finite(v[i])));
    __syncthreads();
    constexpr int kWords = kSideRows / 8;   // 16-byte words of an entry's rows
    for (int i = threadIdx.x; i < it.n * kWords; i += kThreads)
        reinterpret_cast<uint4*>(c.h + (size_t) (it.first + i / kWords) * L.n_ff + blockIdx.x * kSideRows)[i % kWords] =
            reinterpret_cast<const uint4*>(m.h[i / kWords])[i % kWords];
}

template <int FF>
struct DownMemory {
    static constexpr int kPart = FF == 256 ? kNT : kNT / 2;   // entry tiles whose sums go out together
    uint8_t x[FF / 128 * kPlane];
    float scale[kEntries];
    union {
        uint16_t sums[kPart * kEntryTile][kRows];
        float peak[kThreads];
    };
};
constexpr int kDownTiles = kEmbd / kRows;   // row tiles of a down matrix, a warp a tile of 16 rows
constexpr int kDownRun = 4;                 // those a block goes through with the activations it has

// The block's entries of h as int8 rows, one scale an entry: four threads an entry.
template <int FF>
__device__ __forceinline__ void round_entries(const Chunk& c, const Item& it, DownMemory<FF>& m) {
    constexpr int kWords = FF / 32;   // a thread's words of eight values
    const int e = threadIdx.x % kEntries, part = threadIdx.x / kEntries;
    const uint4* row = reinterpret_cast<const uint4*>(c.h + (size_t) (it.first + e) * FF) + part * kWords;
    uint4 v[kWords];
    float top = 0.0f;
#pragma unroll
    for (int i = 0; i < kWords; ++i) {
        v[i] = e < it.n ? row[i] : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 p = halves(j == 0 ? v[i].x : j == 1 ? v[i].y : j == 2 ? v[i].z : v[i].w);
            top = fmaxf(top, fmaxf(fabsf(p.x), fabsf(p.y)));
        }
    }
    m.peak[threadIdx.x] = top;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) top = fmaxf(top, m.peak[e + i * kEntries]);
    if (part == 0) m.scale[e] = i8::row_scale(top);
    const float inv = i8::row_inv(top);
    const auto code = [&](float x) { return __float_as_uint(__fmaf_rn(x, inv, kBias)); };   // in the low byte
    // a step's 32 values are two words, the first columns 8 t .. 8 t + 3 of its lanes, the second their next four
#pragma unroll
    for (int k = 0; k < kWords / 4; ++k) {
        uint32_t o[2][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint4& s = v[4 * k + (j >> 1)];
            const float2 a = halves(j & 1 ? s.z : s.x), b = halves(j & 1 ? s.w : s.y);
            o[j & 1][j >> 1] = __byte_perm(__byte_perm(code(a.x), code(a.y), 0x0040), __byte_perm(code(b.x), code(b.y), 0x0040), 0x5410);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
            *reinterpret_cast<uint4*>(m.x + word_at(e, part * (kWords / 2) + 2 * k + h)) = make_uint4(o[h][0], o[h][1], o[h][2], o[h][3]);
    }
    __syncthreads();
}

// A run of a part, 16 fp16 values, as the codes and the largest magnitude of Parts.
__device__ __forceinline__ uint4 run_codes(const uint4* v, uint16_t& top) {
    float2 x[8];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint4 w = v[i];
        x[4 * i] = halves(w.x), x[4 * i + 1] = halves(w.y), x[4 * i + 2] = halves(w.z), x[4 * i + 3] = halves(w.w);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fmaxf(fabsf(x[i].x), fabsf(x[i].y)));
    top = __half_as_ushort(__float2half_rn(m));   // one of the values: exact
    const float in = m > 0.0f ? 127.0f / m : 0.0f;
    const auto two = [&](const float2& f) {
        return __byte_perm(__float_as_uint(__fmaf_rn(f.x, in, kBias)), __float_as_uint(__fmaf_rn(f.y, in, kBias)), 0x0040);
    };
    const auto four = [&](int i) { return __byte_perm(two(x[i]), two(x[i + 1]), 0x5410); };
    return make_uint4(four(0), four(2), four(4), four(6));
}

// Block (x, y): row tiles kDownRun x .. of item y.
template <int FF>
__global__ void __launch_bounds__(kThreads, 1) down_chunk_kernel(const ExpertBlob L, const Chunk c) {
    const Item it = item_of(c, blockIdx.y);
    if (it.expert < 0) return;
    extern __shared__ __align__(128) uint8_t memory[];
    using M = DownMemory<FF>;
    M& m = *reinterpret_cast<M*>(memory);
    constexpr int kUnits = FF / kUnitCols;
    constexpr bool kInMantissa = FF * 127 * 127 < 1 << 22;   // a sum added to 1.5 2^23 is a float's bits
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * kDownRun * kWarps + warp;
    const uint8_t* w = c.experts + (size_t) it.expert * L.bytes + L.down_off + (size_t) tile * kUnits * kUnitBytes;
    const uint16_t* tops = c.tops + it.expert * (2 * L.n_ff + kEmbd) + 2 * L.n_ff + tile * kTileRows + g;
    Unit next;
    next.load(w, lane);
    round_entries<FF>(c, it, m);
    const Place place(m.x);
    for (int run = 0; run < kDownRun; ++run) {
        const Row r(tops[run * kRows]), r8(tops[run * kRows + 8]);
        Sums s;
#pragma unroll
        for (int i = 0; i < kNT; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = kInMantissa ? kBiasBits : 0;
#pragma unroll
        for (int i = 0; i < kUnits; ++i) {
            const Unit u = next;
            if (i + 1 < kUnits) next.load(w + (size_t) (i + 1) * kUnitBytes, lane);
            else if (run + 1 < kDownRun) next.load(w += (size_t) kWarps * kUnits * kUnitBytes, lane);
            add_unit(u, r, r8, place, i, 0, it.tiles, s);
        }
        const size_t row0 = (size_t) (blockIdx.x * kDownRun + run) * kRows;
#pragma unroll
        for (int part = 0; part < kNT / M::kPart; ++part) {
            const int first = part * M::kPart, left = it.n - first * kEntryTile;
            if (left <= 0) break;
#pragma unroll
            for (int i = 0; i < M::kPart * 4; ++i) {
                if (first + (i >> 2) >= it.tiles) break;
                const int sum = s[first + (i >> 2)][i & 3], e = (i >> 2) * kEntryTile + 2 * t + (i & 1);
                const float f = kInMantissa ? __int_as_float(sum) - kBias : (float) sum;
                m.sums[e][warp * kTileRows + g + 4 * (i & 2)] = __half_as_ushort(
                    __float2half_rn(q8_1_finite(__fmul_rn(__fmul_rn(f, m.scale[first * kEntryTile + e]), i & 2 ? r8.out : r.out))));
            }
            __syncthreads();
            constexpr int kRuns = kRows / kPartRun;
            for (int i = threadIdx.x; i < min(left, M::kPart * kEntryTile) * kRuns; i += kThreads) {
                const int j = i / kRuns, q = i % kRuns;
                const size_t at = (size_t) c.dst[it.first + first * kEntryTile + j] * kEmbd + row0 + q * kPartRun;
                *reinterpret_cast<uint4*>(c.parts.codes + at) =
                    run_codes(reinterpret_cast<const uint4*>(m.sums[j] + q * kPartRun), c.parts.tops[at / kPartRun]);
            }
            __syncthreads();
        }
    }
}

// Block (x, y): the largest |scale| of rows 16 x .. of blob y, of a matrix of `units` units a tile.
__global__ void __launch_bounds__(kTileRows) tops_kernel(const uint8_t* __restrict__ experts, size_t stride, int units, int blob_rows, uint16_t* __restrict__ tops) {
    const int g = threadIdx.x & 7, lower = threadIdx.x >> 3;
    const uint8_t* tile = experts + blockIdx.y * stride + (size_t) blockIdx.x * units * kUnitBytes;
    uint32_t top = 0;   // an fp16's bits without the sign are in the order of its size
    for (int step = 0; step < 2 * units; ++step) {
        const uint16_t d = reinterpret_cast<const uint16_t*>(tile + (size_t) (step >> 1) * kUnitBytes + 512)[g * 4 + (step & 1) * 2 + lower];
        top = max(top, (uint32_t) d & 0x7fffu);
    }
    tops[(size_t) blockIdx.y * blob_rows + blockIdx.x * kTileRows + threadIdx.x] = (uint16_t) top;
}

// Row y as an i8_gemm plane's, and its codes in the order the experts' products read them: of a step's 32 columns, the
// first four of each lane's eight, then the others.
__global__ void __launch_bounds__(256) quantize_kernel(const uint16_t* __restrict__ x, int8_t* __restrict__ xq, int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[8];
    const int i = threadIdx.x;
    const size_t row = (size_t) blockIdx.x * kEmbd;
    const uint4 h = reinterpret_cast<const uint4*>(x + row)[i];
    const float2 v[4] = {halves(h.x), halves(h.y), halves(h.z), halves(h.w)};
    float top = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) top = fmaxf(top, fmaxf(fabsf(v[k].x), fabsf(v[k].y)));
    top = i8::block_amax<256>(top, red);
    const float inv = i8::row_inv(top);
    const char4 a{i8::code(v[0].x, inv), i8::code(v[0].y, inv), i8::code(v[1].x, inv), i8::code(v[1].y, inv)};
    const char4 b{i8::code(v[2].x, inv), i8::code(v[2].y, inv), i8::code(v[3].x, inv), i8::code(v[3].y, inv)};
    char4* plain = reinterpret_cast<char4*>(codes + row) + 2 * i;
    plain[0] = a;
    plain[1] = b;
    char4* step = reinterpret_cast<char4*>(xq + row + i / 4 * 32) + i % 4;
    step[0] = a;
    step[4] = b;
    if (i == 0) scales[blockIdx.x] = i8::row_scale(top);
}

// Block (x, y): 1,024 columns of row y, a run a thread; every part on its way before the sum.
__global__ void __launch_bounds__(64) combine_kernel(const Parts parts, const float* __restrict__ weights,
                                                     const uint16_t* __restrict__ shared,
                                                     const float* __restrict__ gate, uint16_t* __restrict__ out) {
    constexpr int kPicks = 8;
    const size_t row = blockIdx.y;
    const int run = blockIdx.x * 64 + threadIdx.x, col = run * kPartRun;
    uint4 x[kPicks];
    float w[kPicks];
#pragma unroll
    for (int k = 0; k < kPicks; ++k) {
        const size_t part = row * kPicks + k;
        x[k] = weights4(reinterpret_cast<const uint8_t*>(parts.codes + part * kEmbd + col));
        w[k] = __half2float(__ushort_as_half(parts.tops[part * (kEmbd / kPartRun) + run])) * weights[part] * (1.0f / 127.0f);
    }
    const uint4* sh = reinterpret_cast<const uint4*>(shared + row * kEmbd + col);
    const float g = 1.0f / (1.0f + __expf(-gate[row]));
    // columns 2 J and 2 J + 1, as the word they leave in
    const auto sum = [&](auto lane, const uint4& own) {
        constexpr int J = decltype(lane)::value, B = 16 * (J & 1);
        const auto word = [](const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; };
        const auto code = [&](int k, int at) { return (float) (int8_t) (word(x[k], J >> 1) >> (B + at)); };
        float2 y = make_float2(__fmul_rn(code(0, 0), w[0]), __fmul_rn(code(0, 8), w[0]));
#pragma unroll
        for (int k = 1; k < kPicks; ++k) y = make_float2(__fmaf_rn(code(k, 0), w[k], y.x), __fmaf_rn(code(k, 8), w[k], y.y));
        const float2 h = halves(word(own, J & 3));
        return granite::kernels::half_bits(__fmaf_rn(h.x, g, y.x)) | granite::kernels::half_bits(__fmaf_rn(h.y, g, y.y)) << 16;
    };
    uint4* to = reinterpret_cast<uint4*>(out + row * kEmbd + col);
    const uint4 s0 = sh[0], s1 = sh[1];
    to[0] = make_uint4(sum(std::integral_constant<int, 0>{}, s0), sum(std::integral_constant<int, 1>{}, s0),
                       sum(std::integral_constant<int, 2>{}, s0), sum(std::integral_constant<int, 3>{}, s0));
    to[1] = make_uint4(sum(std::integral_constant<int, 4>{}, s1), sum(std::integral_constant<int, 5>{}, s1),
                       sum(std::integral_constant<int, 6>{}, s1), sum(std::integral_constant<int, 7>{}, s1));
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

void quantize(const uint16_t* x, int8_t* xq, int8_t* codes, float* scales, int64_t rows, void* stream) {
    if (rows <= 0) return;
    quantize_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, xq, codes, scales);
    check("a chunk's activations");
}

size_t tops_count(const ExpertBlob& L, int n) { return (size_t) n * (size_t) (2 * L.n_ff + kEmbd); }

void row_tops(const ExpertBlob& L, const uint8_t* experts, int n, uint16_t* tops, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int rows = (int) (2 * L.n_ff + kEmbd);
    const auto matrix = [&](size_t at, int64_t count, int64_t cols, int64_t first) {
        tops_kernel<<<dim3((unsigned) (count / kTileRows), (unsigned) n), kTileRows, 0, s>>>(experts + at, L.bytes, (int) (cols / kUnitCols), rows, tops + first);
    };
    matrix(0, L.n_ff, kEmbd, 0);
    matrix(L.up_off, L.n_ff, kEmbd, L.n_ff);
    matrix(L.down_off, kEmbd, L.n_ff, 2 * L.n_ff);
    check("the experts' row scales");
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

void combine(const Parts& parts, const float* weights, const uint16_t* shared, const float* gate, uint16_t* out, int rows,
             void* stream) {
    if (rows <= 0) return;
    combine_kernel<<<dim3(kEmbd / (64 * kPartRun), (unsigned) rows), 64, 0, (cudaStream_t) stream>>>(
        parts, weights, shared, gate, out);
    check("a chunk's sum");
}

}  // namespace granite::models::qwen4exp::kernels::w4
