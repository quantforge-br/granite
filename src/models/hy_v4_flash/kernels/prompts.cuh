// src/models/hy_v4_flash/kernels/prompts.cuh - the products of a prompt's rows. Device code only.
//
// The arithmetic bounds them, not the weights' bytes, so a warp brings a piece of its rows of the matrix into registers once and
// multiplies it by up to kEntries rows, whose columns the block's warps share in shared memory. Those come a stage ahead: every
// barrier is a stage's, and between two of them a warp has a hundred products that do not wait for one another. Which entries exist is
// asked once a quarter of them where only the last pass over a prompt is not full: a test for each eight keeps their products apart, and
// with none the compiler brings the operands of so many at once that the sums leave the registers. An expert's groups are of any size:
// there it is asked for each eight, and nothing is computed of more than seven rows that are not.
//
// A value's sum is a window's (units.cuh) but for the order of its additions: here it goes along all of the columns. Which rows are
// beside it changes nothing.
#pragma once

#include "units.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kPromptWarps = 8, kPromptThreads = 32 * kPromptWarps;
constexpr int kEntries = 128, kEights = kEntries / 8;       // of a block; ENTRIES where a kernel has its own number

__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copy4(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copies_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

/// UNITS pieces of 32 bytes of each entry: 32 int8 columns with their scales, or 16 BF16 ones. An entry is a piece longer than that: the
/// lanes of a warp, which read the same piece of eight, then do from every bank.
template <int UNITS, bool SCALED, bool SUMS, int ENTRIES = kEntries>
struct alignas(16) Stage {
    static constexpr int kLong = 2 * UNITS + 2;
    uint4 x[ENTRIES][kLong];
    float2 s[SCALED ? UNITS : 1][SCALED ? ENTRIES / 2 : 1];        // of two entries
    float2 sum[SUMS ? UNITS : 1][SUMS ? ENTRIES / 2 : 1];
};

/// f(i) for i of MANY that some of the `ne` entries have a part in, asked for each of PARTS equal parts of ENTRIES.
constexpr int kFull = 4, kAny = kEights;
template <int PARTS, int MANY, int ENTRIES = kEntries, class F>
__device__ __forceinline__ void parts(int ne, const F& f) {
    constexpr int P = PARTS < MANY ? PARTS : MANY, kEach = MANY / P;
    static_assert(MANY % P == 0 && ENTRIES % P == 0);
#pragma unroll
    for (int p = 0; p < P; ++p) {
        if (p * (ENTRIES / P) >= ne) break;
#pragma unroll
        for (int i = 0; i < kEach; ++i) f(p * kEach + i);
    }
}

/// Brings the stages of `ne` entries: entry e is row `row(e)`, of `width` bytes, of the values. What a thread copies of a stage are the same
/// places of entries that lie apart, so where they are is worked out once.
template <int UNITS, int PARTS, int ENTRIES = kEntries>
struct Copies {
    static constexpr int kPieces = 2 * UNITS, kApart = kPromptThreads / kPieces, kMany = ENTRIES * kPieces / kPromptThreads;
    static constexpr int kScalesApart = kPromptThreads / UNITS, kScales = ENTRIES * UNITS / kPromptThreads;
    static_assert(kPromptThreads % kPieces == 0 && kApart % 4 == 0 && kScalesApart % 2 == 0 && ENTRIES * UNITS % kPromptThreads == 0);
    uint32_t value[kMany], scale[kScales];
    int ne;
    template <class Row>
    __device__ __forceinline__ Copies(size_t width, int ne, const Row& row) : ne(ne) {
        const int tid = threadIdx.x;
#pragma unroll
        for (int i = 0; i < kMany; ++i) {
            const int e = tid / kPieces + i * kApart;
            value[i] = (uint32_t) ((size_t) row(e < ne ? e : 0) * width) + 16 * (tid % kPieces);
        }
#pragma unroll
        for (int i = 0; i < kScales; ++i) {
            const int e = tid / UNITS + i * kScalesApart;
            scale[i] = (uint32_t) ((size_t) row(e < ne ? e : 0) * (width / kUnit)) + tid % UNITS;
        }
    }
    /// The entries' UNITS pieces from byte `from` on.
    template <bool SCALED, bool SUMS>
    __device__ __forceinline__ void bring(Stage<UNITS, SCALED, SUMS, ENTRIES>& to, const uint8_t* x, const float* s, const float* sum, uint32_t from) const {
        const int tid = threadIdx.x, e = tid / kPieces, at = tid % kPieces;
        uint4* const x0 = &to.x[e][at];
        parts<PARTS, kMany, ENTRIES>(ne, [&](int i) { copy16(x0 + i * (kApart * to.kLong), x + (value[i] + from)); });
        if constexpr (SCALED) {
            const int first = tid / UNITS, u = tid % UNITS;
            float* const s0 = reinterpret_cast<float*>(&to.s[u][first >> 1]) + (first & 1);
            parts<PARTS, kScales, ENTRIES>(ne, [&](int i) { copy4(s0 + i * kScalesApart, s + (scale[i] + from / kUnit)); });
            if constexpr (SUMS) {
                float* const sum0 = reinterpret_cast<float*>(&to.sum[u][first >> 1]) + (first & 1);
                parts<PARTS, kScales, ENTRIES>(ne, [&](int i) { copy4(sum0 + i * kScalesApart, sum + (scale[i] + from / kUnit)); });
            }
        }
        copies_commit();
    }
};

/// `p`, in an address that needs `words`, one of each load before: 0 is added, but the compiler cannot know that a grid has one layer. What
/// is read there is then asked for once those words are in the lane's registers. Without it the compiler moves the new loads up to them and
/// may count both under one of the six numbers that instructions wait for: the first use of the old words waits for the new ones too.
__device__ __forceinline__ const uint8_t* behind(uint32_t words, const uint8_t* p) { return p + (words & (blockDim.z >> 1)); }

// ---- tiles of GGUF's blocks -------------------------------------------------------------------------------------------------

constexpr int kTileUnits = kTileCols / kUnit;
/// How many columns of an expert's rounded rows have one scale: the block that makes a row's piece has that many of them.
constexpr int kWide = 128;
template <int TY> constexpr bool kOffsets = iq::Iq<TY>::kMins;
template <int TY, int ENTRIES = kEntries>
struct TileRoom {
    Stage<kTileUnits, true, kOffsets<TY>, ENTRIES> stage[2];
    uint32_t grid[iq::Grid<TY>::kWords > 0 ? iq::Grid<TY>::kWords : 1];
};

/// c = z + a b of 16 columns: c[0], c[1] row g by entries 2 t and 2 t + 1, c[2], c[3] row g + 8.
__device__ __forceinline__ void mma8_half(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b, int z = kBiasBits) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(b), "r"(z));
}

/// A tile's words in a lane's registers, one step of 32 columns after another: forward() takes the lane to the next, whose words are then
/// where step<0> and scale(0, r) read the first's. The steps are a loop's then, and its instructions stay near.
template <int TY>
struct Walk : iq::Iq<TY> {
    using W = iq::Iq<TY>;
    static constexpr int kSteps = kTileUnits, kLoaded = kSteps;   // the steps whose words a load() has
    static __device__ __forceinline__ void shift(uint32_t& lo, uint32_t& hi, int bits) { lo = __funnelshift_r(lo, hi, bits), hi >>= bits; }
    static __device__ __forceinline__ void shift(uint4& v, int bits) {
        v.x = __funnelshift_r(v.x, v.y, bits), v.y = __funnelshift_r(v.y, v.z, bits), v.z = __funnelshift_r(v.z, v.w, bits), v.w >>= bits;
    }
    __device__ __forceinline__ void load(const uint8_t* p, int lane, int) { W::load(p, lane); }
    __device__ __forceinline__ void begin(int lane) {
        W::open(lane);
        if constexpr (W::kFlush < kSteps) W::open_part(0);
        if constexpr (TY == iq::Q4_K) {   // the last four steps' scales as the first's are: six bits a byte
            const auto even = [](uint4& s) {
                const uint32_t z = s.z;
                s.z = (z & 0x0f0f0f0fu) | (s.x >> 2 & 0x30303030u), s.w = (z >> 4 & 0x0f0f0f0fu) | (s.y >> 2 & 0x30303030u);
            };
            even(W::s0), even(W::s1);
        }
    }
    /// To step S, the one after where the lane is and the j-th of a turn, whose steps are even in number.
    __device__ __forceinline__ void forward(int S, int j) {
        if constexpr (TY == iq::Q1_0_N) {
            shift(W::q, 16);
        } else if constexpr (TY == iq::IQ4_XS_N || TY == iq::Q4_K) {   // two words a step
            W::q0 = make_uint4(W::q0.z, W::q0.w, W::q1.x, W::q1.y), W::q1 = make_uint4(W::q1.z, W::q1.w, W::q2.x, W::q2.y);
            W::q2 = make_uint4(W::q2.z, W::q2.w, W::q3.x, W::q3.y), W::q3.x = W::q3.z, W::q3.y = W::q3.w;
        } else if constexpr (iq::kPaired<TY>) {   // two words every two steps
            if ((j & 1) == 0) {
                W::q0 = make_uint4(W::q0.z, W::q0.w, W::q1.x, W::q1.y), W::q1.x = W::q1.z, W::q1.y = W::q1.w;
                if constexpr (TY == iq::IQ2_S_N) W::hi >>= 8;
            }
        } else {
            W::q0 = make_uint4(W::q0.y, W::q0.z, W::q0.w, W::q1.x), W::q1.x = W::q1.y, W::q1.y = W::q1.z, W::q1.z = W::q1.w;
        }
        if constexpr (TY == iq::IQ3_XXS) shift(W::sg, 16);
        if constexpr (TY == iq::IQ2_XXS_N) W::ls[0] >>= 4, W::ls[1] >>= 4;
        if constexpr (TY == iq::IQ3_XXS) W::ls.lo >>= 2, W::ls.hi >>= 2, W::ls.lo8 >>= 2, W::ls.hi8 >>= 2;
        if constexpr (TY == iq::IQ2_XS_N || TY == iq::IQ2_S_N) shift(W::sc.x, W::sc.y, 8), shift(W::sc.z, W::sc.w, 8);
        if constexpr (TY == iq::IQ4_XS_N) {   // 48 bits a row, the last 16 of both in one word
            W::sc.x = __funnelshift_r(W::sc.x, W::sc.z & 0xffffu, 6), W::sc.y = __funnelshift_r(W::sc.y, W::sc.z >> 16, 6);
            W::sc.z = (W::sc.z & 0xffffu) >> 6 | W::sc.z >> 22 << 16;
        }
        if constexpr (TY == iq::Q4_K) shift(W::s0.x, W::s0.z, 8), shift(W::s0.y, W::s0.w, 8), shift(W::s1.x, W::s1.z, 8), shift(W::s1.y, W::s1.w, 8);
        if constexpr (W::kFlush < kSteps)
            if (S % W::kFlush == 0) W::open_part(S / W::kFlush);
    }
    __device__ __forceinline__ void values(const uint32_t* grid, uint32_t (&a)[4], int j) const {
        if (iq::kPaired<TY> && (j & 1)) W::template step<1>(grid, a);
        else W::template step<0>(grid, a);
    }
    /// A word of each of load()'s, for behind().
    __device__ __forceinline__ uint32_t words() const {
        if constexpr (TY == iq::Q1_0_N) return W::q.x | W::dw.x;
        else if constexpr (TY == iq::IQ4_XS_N) return W::q0.x | W::q1.x | W::q2.x | W::q3.x | W::sc.x;
        else if constexpr (TY == iq::Q4_K) return W::q0.x | W::q1.x | W::q2.x | W::q3.x | W::s0.x | W::s1.x;
        else if constexpr (TY == iq::IQ2_XXS_N) return W::q0.x | W::q1.x | W::dw;
        else if constexpr (TY == iq::IQ3_XXS) return W::q0.x | W::q1.x | W::sg.x | W::dw;
        else if constexpr (TY == iq::IQ2_XS_N) return W::q0.x | W::q1.x | W::sc.x | W::dw;
        else if constexpr (TY == iq::IQ2_S_N) return W::q0.x | W::q1.x | W::hi | W::sc.x | W::dw;
    }
};
/// Its values are the words themselves, 34 a lane: too many for the registers with the next tile's, so they come kLoaded steps at a time.
template <>
struct Walk<iq::Q8_0> {
    static constexpr int kHalves = 1, kSteps = kTileUnits, kLoaded = 2;
    static constexpr bool kMins = false;
    uint4 q0, q1;
    uint32_t s0, s1;                                     // the two steps' scales of rows g and g + 8
    float d[2];
    __device__ __forceinline__ void load(const uint8_t* p, int lane, int S) {
        q0 = iq::ld4(p + 512 * S + lane * 16), q1 = iq::ld4(p + 512 * (S + 1) + lane * 16);
        const uint8_t* const scale = p + 4096 + (lane >> 2) * 16 + S / kLoaded * 4;
        s0 = iq::ld1(scale), s1 = iq::ld1(scale + 128);
    }
    __device__ __forceinline__ void begin(int) { d[0] = iq::h2f(s0 & 0xffffu), d[1] = iq::h2f(s1 & 0xffffu); }
    __device__ __forceinline__ void forward(int, int) { q0 = q1, d[0] = iq::h2f(s0 >> 16), d[1] = iq::h2f(s1 >> 16); }
    __device__ __forceinline__ void values(const uint32_t*, uint32_t (&a)[4], int) const { a[0] = q0.x, a[2] = q0.y, a[1] = q0.z, a[3] = q0.w; }
    __device__ __forceinline__ uint32_t words() const { return q0.x | q1.x | s0 | s1; }
};

/// What a lane multiplies in a step: 32 columns of a tile. With a scale for every 16 of them the step is two products of 16, and a lane has
/// four columns of each, not eight of one: a[0] and a[1] are of the first, a[2] and a[3] of the second.
template <int TY>
struct Step {
    using W = Walk<TY>;
    static constexpr bool kTwo = W::kHalves == 2, kMins = W::kMins;
    uint32_t a[4];
    float k[2];                                          // of rows g and g + 8, what the products are times
    float first[2], zero[2];                             // the same of the first 16 columns, and what takes the bias off them
    float off[2];
    __device__ __forceinline__ void open(const W& w, const uint32_t* grid, int j) {
        w.values(grid, a, j);
        const bool second = threadIdx.x & 2;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float d = w.d[r];
            if constexpr (kTwo) {
                const uint32_t got = __shfl_xor_sync(0xffffffffu, second ? a[r] : a[r + 2], 2);
                if (second) a[r] = got;
                else a[r + 2] = got;
                // a type's d has 11 bits and its scale 5: both products are exact
                first[r] = __fmul_rn(d, (float) w.scale(0, r)), zero[r] = __fmul_rn(first[r], -kBias);
                d = __fmul_rn(d, (float) w.scale(1, r));
            } else if constexpr (W::kHalves == 1 && TY != iq::Q8_0) {
                d = __fmul_rn(d, (float) w.scale(0, r));
            }
            k[r] = d;
            if constexpr (kMins) off[r] = -__fmul_rn(w.dm[r], (float) w.min_scale(0, r));
        }
    }
    /// Where in a piece the lane's codes start.
    static __device__ __forceinline__ int column() {
        const int t = threadIdx.x & 3;
        return kTwo && t >= 2 ? 8 * t - 12 : 8 * t;
    }
    /// f[2 r + i] += the products of row g + 8 r by entries 2 t + i of eight: `b` their codes, `at` their scales, `sums` their codes' sums.
    __device__ __forceinline__ void add(float (&f)[4], const uint32_t* b, const float2* at, const float2* sums) const {
        const float2 both = *at;
        const float s[2] = {both.x, both.y};
        int c[4];
        if constexpr (kTwo) {
            int e[4];
            mma8_half(e, a[0], a[1], b[0]), mma8_half(c, a[2], a[3], b[4]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float one = __fmaf_rn(__int_as_float(e[i]), first[i >> 1], zero[i >> 1]);
                f[i] = __fmaf_rn(__fmaf_rn(whole(c[i]), k[i >> 1], one), s[i & 1], f[i]);
            }
        } else {
            // from zero and then converted: a sum that starts as a float's bits first needs them in four registers
            c[0] = c[1] = c[2] = c[3] = 0;
            mma8_more(c, a, *reinterpret_cast<const uint2*>(b));
#pragma unroll
            for (int i = 0; i < 4; ++i) f[i] = __fmaf_rn(__fmul_rn((float) c[i], s[i & 1]), k[i >> 1], f[i]);
        }
        if constexpr (kMins) {
            const float2 sum = *sums;
#pragma unroll
            for (int i = 0; i < 4; ++i) f[i] = __fmaf_rn(off[i >> 1], i & 1 ? sum.y : sum.x, f[i]);
        }
    }
};

/// The same where kWide columns of the entries have one scale: the turn's products add up as integers, each times its block's own small one, and
/// become a float once. Q1_0's have none of their own: they add up in the products themselves, every other one in a second sum, for a product
/// starts once the one that it adds to is done.
template <int TY>
struct WideStep {
    using W = Walk<TY>;
    static constexpr bool kTwo = W::kHalves == 2, kBare = TY == iq::Q1_0_N;
    static_assert(!W::kMins && TY != iq::Q8_0 && kWide == 4 * kUnit);
    static constexpr int kSums = kBare ? 2 : 1;          // at most 62 127 31 kWide in size, below 2^31
    uint32_t a[4];
    int of[2][2];                                        // rows g and g + 8, of the first 16 columns and of the second
    __device__ __forceinline__ void open(const W& w, const uint32_t* grid, int j) {
        w.values(grid, a, j);
        const bool second = threadIdx.x & 2;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (kTwo) {
                const uint32_t got = __shfl_xor_sync(0xffffffffu, second ? a[r] : a[r + 2], 2);
                if (second) a[r] = got;
                else a[r + 2] = got;
                of[r][1] = w.scale(1, r);
            }
            if constexpr (!kBare) of[r][0] = w.scale(0, r);
        }
    }
    __device__ __forceinline__ void add(int (&c)[4], const uint32_t* b) const {
        if constexpr (kBare) {
            mma8_more(c, a, *reinterpret_cast<const uint2*>(b));
        } else if constexpr (kTwo) {
            int e[4], d[4];
            mma8_half(e, a[0], a[1], b[0], 0), mma8_half(d, a[2], a[3], b[4], 0);
#pragma unroll
            for (int i = 0; i < 4; ++i) c[i] += e[i] * of[i >> 1][0] + d[i] * of[i >> 1][1];
        } else {
            int e[4] = {};
            mma8_more(e, a, *reinterpret_cast<const uint2*>(b));
#pragma unroll
            for (int i = 0; i < 4; ++i) c[i] += e[i] * of[i >> 1][0];
        }
    }
    /// f[2 r + i] += the sums times the blocks' scales d[r] and the entries' at `s`.
    static __device__ __forceinline__ void close(float (&f)[4], const int (&c)[4], const float (&d)[2], const float2* s) {
        const float2 both = *s;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i] = __fmaf_rn(__fmul_rn((float) c[i], i & 1 ? both.y : both.x), d[i >> 1], f[i]);
        }
    }
};

/// Where the 256 columns of a tile are: whole rows, or a card's half of each apart from the other's. kOneScale: for kWide columns.
struct Whole {
    static constexpr bool kOneScale = false;
    const Act8& x;
    int cols;
    __device__ __forceinline__ const Act8& of(int) const { return x; }
    __device__ __forceinline__ int width() const { return cols; }
    __device__ __forceinline__ int from(int tile) const { return tile * kTileCols; }
};
struct WideWhole : Whole {
    static constexpr bool kOneScale = true;
};
struct Halves {
    static constexpr bool kOneScale = true;
    const Act8 (&x)[kCards];
    int cols;                  // of a half
    __device__ __forceinline__ const Act8& of(int tile) const { return x[tile / (cols / kTileCols)]; }
    __device__ __forceinline__ int width() const { return cols; }
    __device__ __forceinline__ int from(int tile) const { return tile % (cols / kTileCols) * kTileCols; }
};

/// How many steps a turn of a tile's loop has. Their products overlap; all eight's instructions are more than the card keeps near.
template <int TY>
constexpr int kStepsAtOnce = TY == iq::Q8_0 || TY == iq::IQ4_XS_N || TY == iq::Q4_K ? 2 : 4;

/// f[m][n] = the sums of a warp's M rows of tiles, the first at w, each of `tiles` tiles, by entries 8 n .. 8 n + 7 of `ne`, N eights at the most.
/// Row e of the entries is row(e) of x.
template <int TY, int PARTS = kFull, int M, int N, class X, class Row>
__device__ __forceinline__ void tile_product(float (&f)[M][N][4], TileRoom<TY, 8 * N>& room, const uint8_t* w, int tiles, const X& x, int ne, const Row& row) {
    using W = Walk<TY>;
    constexpr size_t kBytes = kTileBytes<TY>;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const Copies<kTileUnits, PARTS, 8 * N> copies((size_t) x.width(), ne, row);
    const auto fetch = [&](int k) {
        const Act8& at = x.of(k);
        copies.bring(room.stage[k & 1], reinterpret_cast<const uint8_t*>(at.q), at.s, at.sum, (uint32_t) x.from(k));
    };
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int n = 0; n < N; ++n) f[m][n][0] = f[m][n][1] = f[m][n][2] = f[m][n][3] = 0.0f;
    W next;
    next.load(w, lane, 0);
    fetch(0);
#pragma unroll 1
    for (int k = 0; k < tiles; ++k) {
        copies_wait();
        __syncthreads();   // the stage is there, and nobody reads the one before it any more
        if (k + 1 < tiles) fetch(k + 1);
        const auto& at = room.stage[k & 1];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            W now;
            const auto take = [&](int S) {   // the words from step S on; those after them, of this tile or the next, are asked for
                now = next;
                const bool ends = S + W::kLoaded == kTileUnits, wraps = ends && m + 1 == M;
                const int tile = !ends ? m * tiles + k : wraps ? k + 1 : (m + 1) * tiles + k;
                if (!wraps || k + 1 < tiles) next.load(behind(now.words(), w) + (size_t) tile * kBytes, lane, ends ? 0 : S + W::kLoaded);
                now.begin(lane);
            };
            if constexpr (W::kLoaded == kTileUnits) take(0);
            const uint32_t* b = reinterpret_cast<const uint32_t*>(&at.x[g][0]) + Step<TY>::column() / 4;
            const float2 *s = &at.s[0][t], *sum = &at.sum[0][kOffsets<TY> ? t : 0];
            constexpr int D = kStepsAtOnce<TY>, kScales = 8 * N / 2, kSums = kOffsets<TY> ? kScales : 0;
            static_assert(W::kLoaded % D == 0);
#pragma unroll 1
            for (int S = 0; S < kTileUnits; S += D, b += D * (kUnit / 4), s += D * kScales, sum += D * kSums) {
                if constexpr (W::kLoaded < kTileUnits) {
                    static_assert(W::kLoaded == D);
                    take(S);
                }
                if constexpr (X::kOneScale) {
                    static_assert(D * kUnit == kWide);
                    WideStep<TY> step[D];
                    float d[2];
#pragma unroll
                    for (int j = 0; j < D; ++j) {
                        if (S + j > 0) now.forward(S + j, j);
                        if (j == 0) d[0] = now.d[0], d[1] = now.d[1];       // a block's scale holds for as many columns or more
                        step[j].open(now, room.grid, j);
                    }
                    parts<PARTS, N, 8 * N>(ne, [&](int n) {
                        constexpr int kSums = WideStep<TY>::kSums;
                        int sums[kSums][4] = {}, (&c)[4] = sums[0];
#pragma unroll
                        for (int j = 0; j < D; ++j) step[j].add(sums[j % kSums], b + j * (kUnit / 4) + n * (8 * 4 * at.kLong));
                        if constexpr (kSums == 2)
#pragma unroll
                            for (int i = 0; i < 4; ++i) c[i] += sums[1][i];
                        WideStep<TY>::close(f[m][n], c, d, s + 4 * n);
                    });
                    continue;
                }
                Step<TY> step[D];
#pragma unroll
                for (int j = 0; j < D; ++j) {
                    if (j > 0 || (W::kLoaded == kTileUnits && S > 0)) now.forward(S + j, j);
                    step[j].open(now, room.grid, j);
                }
                parts<PARTS, N, 8 * N>(ne, [&](int n) {
#pragma unroll
                    for (int j = 0; j < D; ++j) step[j].add(f[m][n], b + j * (kUnit / 4) + n * (8 * 4 * at.kLong), s + j * kScales + 4 * n, sum + j * kSums + 4 * n);
                });
            }
        }
    }
    __syncthreads();
}

// ---- BF16 units ---------------------------------------------------------------------------------------------------------------

template <int UNITS>
struct UnitRoom {
    Stage<UNITS, false, false> stage[2];
};
/// f[n] = the sums of a warp's 32 rows, `units` units from w on, by entries 8 n .. 8 n + 7: f[n][2 r + i] of row g + 8 r and entry 2 t + i.
template <int UNITS, class Row>
__device__ __forceinline__ void unit_product(float (&f)[kEights][8], UnitRoom<UNITS>& room, const uint8_t* w, int units, const uint16_t* x, int ne, const Row& row) {
    constexpr int kReady = 2;
    static_assert(UNITS % kReady == 0);
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, stages = units / UNITS;
    const Copies<UNITS, kFull> copies((size_t) units * 32, ne, row);
    const auto fetch = [&](int k) { copies.bring(room.stage[k & 1], reinterpret_cast<const uint8_t*>(x), nullptr, nullptr, (uint32_t) (k * UNITS * 32)); };
    w += 16 * lane;
#pragma unroll
    for (int n = 0; n < kEights; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) f[n][i] = 0.0f;
    uint4 a[kReady][2];
#pragma unroll
    for (int i = 0; i < kReady; ++i) a[i][0] = iq::ld4(w + kUnitBytes * i), a[i][1] = iq::ld4(w + kUnitBytes * i + 512);
    fetch(0);
#pragma unroll 1
    for (int k = 0; k < stages; ++k) {
        copies_wait();
        __syncthreads();
        if (k + 1 < stages) fetch(k + 1);
        const auto& at = room.stage[k & 1];
#pragma unroll 1
        for (int first = 0; first < UNITS; first += kReady)
#pragma unroll
            for (int i = 0; i < kReady; ++i) {
                const uint4 now[2] = {a[i][0], a[i][1]};
                const int u = first + i, ahead = k * UNITS + u + kReady;
                const uint8_t* const next = behind(now[0].x | now[1].x, w) + (size_t) ahead * kUnitBytes;
                if (ahead < units) a[i][0] = iq::ld4(next), a[i][1] = iq::ld4(next + 512);
                const uint2* const from = reinterpret_cast<const uint2*>(&at.x[g][2 * u]) + t;
                parts<kFull, kEights>(ne, [&](int n) {
                    const uint2 b = from[n * (8 * 2 * at.kLong)];
                    mma_bf16(*reinterpret_cast<float(*)[2][2]>(f[n]), now[0], b);
                    mma_bf16(*reinterpret_cast<float(*)[2][2]>(f[n] + 4), now[1], b);
                });
            }
    }
    __syncthreads();
}

/// The same of columns that the block has, of N eights: x(n, unit), the lane's eight bytes of unit `unit` of entry 8 n + g.
template <int N, class X>
__device__ __forceinline__ void block_units(float (&f)[N][8], const uint8_t* w, int units, int ne, const X& x) {
    constexpr int kReady = 2;
    w += 16 * (threadIdx.x & 31);
#pragma unroll
    for (int n = 0; n < N; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) f[n][i] = 0.0f;
    uint4 a[kReady][2];
#pragma unroll
    for (int i = 0; i < kReady; ++i) a[i][0] = iq::ld4(w + kUnitBytes * i), a[i][1] = iq::ld4(w + kUnitBytes * i + 512);
#pragma unroll 1
    for (int first = 0; first < units; first += kReady)
#pragma unroll
        for (int i = 0; i < kReady; ++i) {
            const uint4 now[2] = {a[i][0], a[i][1]};
            const int u = first + i, ahead = u + kReady;
            const uint8_t* const next = behind(now[0].x | now[1].x, w) + (size_t) ahead * kUnitBytes;
            if (ahead < units) a[i][0] = iq::ld4(next), a[i][1] = iq::ld4(next + 512);
            const auto one = [&](int n) {
                const uint2 b = x(n, u);
                mma_bf16(*reinterpret_cast<float(*)[2][2]>(f[n]), now[0], b);
                mma_bf16(*reinterpret_cast<float(*)[2][2]>(f[n] + 4), now[1], b);
            };
            if constexpr (N == kEights) {
                parts<kFull, N>(ne, one);
            } else {
#pragma unroll
                for (int n = 0; n < N; ++n) one(n);
            }
        }
}

/// Where the entries' values go: entry e's `ld` places after those of the one before it.
template <class T>
struct Apart {
    T* first;
    size_t ld;
    __device__ __forceinline__ T* operator()(int e) const { return first + e * ld; }
};
/// `own`, the place of one of the first eight entries, 8 n entries on: for places that lie apart no more than an offset.
template <class T>
__device__ __forceinline__ T* onward(const Apart<T>& at, T* own, int n, int) { return own + n * (8 * at.ld); }
template <class At, class T>
__device__ __forceinline__ T* onward(const At& at, T*, int, int e) { return at(e); }

/// Puts make(entry, row, value) for each of a lane's values, `row` places after at(entry), `row` among the warp's: M parts of 8 R rows each, whose
/// rows are eight apart. Of the last eight, what no entry has is made of the last one's and not put.
template <int R, int M, int N, class At, class Make>
__device__ __forceinline__ void each_value(const float (&f)[M][N][2 * R], int ne, const At& at, const Make& make) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    auto* const own0 = at(min(2 * t, ne - 1));
    auto* const own1 = at(min(2 * t + 1, ne - 1));
#pragma unroll
    for (int n = 0; n < N; ++n) {
        if (8 * n >= ne) break;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 8 * n + 2 * t + i, is = min(e, ne - 1);
            auto* const to = onward(at, i ? own1 : own0, n, is) + g;
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const auto v = make(is, 8 * (R * m + r) + g, f[m][n][2 * r + i]);
                    if (e < ne) to[8 * (R * m + r)] = v;
                }
        }
    }
}
template <int R, int N, class At, class Make>
__device__ __forceinline__ void each_value(const float (&f)[N][2 * R], int ne, const At& at, const Make& make) {
    each_value<R>(reinterpret_cast<const float (&)[1][N][2 * R]>(f), ne, at, make);
}

/// put(n, i, to) for each entry 8 n + 2 t + i that there is, i < 2, with its place. Exchanges between lanes come before it: here they no longer all go along.
template <int N, class T, class Put>
__device__ __forceinline__ void each_entry(int ne, const Apart<T>& at, const Put& put) {
    const int t = threadIdx.x & 3;
    T* const own[2] = {at(2 * t), at(2 * t + 1)};
#pragma unroll
    for (int n = 0; n < N; ++n)
#pragma unroll
        for (int i = 0; i < 2; ++i)
            if (8 * n + 2 * t + i < ne) put(n, i, onward(at, own[i], n, 0));
}

/// top[e] = the greatest size among a warp's values of entry e. An entry has eight lanes: three times each gives half of the entries it still
/// has to another, for the other half of that one's, so that all of them together do what each would do alone.
template <int R, int N>
__device__ __forceinline__ void warp_tops(const float (&f)[N][2 * R], float* top) {
    static_assert(N % 4 == 0);
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const auto most = [&](int j) {   // of the lane's own values of its j-th entry
        float v = fabsf(f[j / 2][j % 2]);
#pragma unroll
        for (int r = 1; r < R; ++r) v = fmaxf(v, fabsf(f[j / 2][2 * r + j % 2]));
        return v;
    };
    const auto keep = [&](float low, float high, int o) { return fmaxf(lane & o ? high : low, __shfl_xor_sync(0xffffffffu, lane & o ? low : high, o)); };
    float a[N], b[N / 2];            // each step an array: as one that shrinks it would be memory
#pragma unroll
    for (int j = 0; j < N; ++j) a[j] = keep(most(j), most(j + N), 16);
#pragma unroll
    for (int j = 0; j < N / 2; ++j) b[j] = keep(a[j], a[j + N / 2], 8);
#pragma unroll
    for (int j = 0; j < N / 4; ++j) {
        const int at = g * (N / 4) + j;
        top[at / 2 * 8 + 2 * t + at % 2] = keep(b[j], b[j + N / 4], 4);
    }
}
/// What round_rows() has in shared memory: every warp's greatest values, then what the values of every scale are times.
template <int ENTRIES>
struct Tops {
    float top[kPromptWarps][ENTRIES], inv[kPromptWarps / 2][ENTRIES];
};
/// A lane's values of a warp's 8 R rows as int8, WARPS warps' under one scale: entry e's into row `row` + e of `out`, the block's first at column
/// `col`. Every unit of the row gets the scale. One thread makes it for all. Nobody may have S before, and nobody has it after the next barrier.
template <int WARPS, int R, int N, int ENTRIES>
__device__ __forceinline__ void round_rows(const float (&f)[N][2 * R], int ne, const Act8& out, int cols, size_t row, int col, Tops<ENTRIES>& S) {
    constexpr int kWarpCols = 8 * R, kUnits = WARPS * kWarpCols / kUnit, kSets = kPromptWarps / WARPS;
    static_assert(WARPS >= 2 && kPromptWarps % WARPS == 0 && WARPS * kWarpCols % kUnit == 0 && ENTRIES == 8 * N);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    warp_tops<R>(f, S.top[warp]);
    __syncthreads();
#pragma unroll 1
    for (int i = tid; i < kSets * ENTRIES; i += kPromptThreads) {
        const int set = i / ENTRIES, e = i % ENTRIES;
        if (e >= ne) continue;
        float most = S.top[set * WARPS][e];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) most = fmaxf(most, S.top[set * WARPS + w][e]);
        const Scale s(most);
        S.inv[set][e] = s.inv;
        float* const scales = out.s + (row + e) * (cols / kUnit) + col / kUnit + set * kUnits;
#pragma unroll
        for (int u = 0; u < kUnits; ++u) scales[u] = s.s;
    }
    __syncthreads();
    const float* const inv = S.inv[warp / WARPS];
    each_value<R>(f, ne, Apart<int8_t>{out.q + row * cols + col + warp * kWarpCols, (size_t) cols}, [&](int e, int, float v) { return (int8_t) Scale::code(v, inv[e]); });
}

/// A lane's values of a warp's 32 rows, of the eight entries n, as int8 under one scale: entry e's into row to(e) of `out`, from column `col`
/// on; below 0: nowhere.
template <class To>
__device__ __forceinline__ void round_unit(const float (&f)[8], int n, const Act8& out, int cols, int col, const To& to) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = 8 * n + 2 * t + i;
        float most = fmaxf(fmaxf(fabsf(f[i]), fabsf(f[2 + i])), fmaxf(fabsf(f[4 + i]), fabsf(f[6 + i])));
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
        const Scale s(most);
        int code[4], all = 0;
#pragma unroll
        for (int r = 0; r < 4; ++r) all += code[r] = s.code(f[2 * r + i]);
        if (out.sum != nullptr)
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) all += __shfl_xor_sync(0xffffffffu, all, o);
        const long row = to(e);
        if (row < 0) continue;
#pragma unroll
        for (int r = 0; r < 4; ++r) out.q[row * cols + col + 8 * r + g] = (int8_t) code[r];
        if (g != 0) continue;
        out.s[row * (cols / kUnit) + col / kUnit] = s.s;
        if (out.sum != nullptr) out.sum[row * (cols / kUnit) + col / kUnit] = __fmul_rn(s.s, (float) all);
    }
}

/// Which rows of a prompt a block has: the blocks of a part of a matrix go one after the other over them.
struct Pass {
    int first, n;
    __device__ __forceinline__ Pass(int pass, int T) : first(pass * kEntries), n(min(T - pass * kEntries, kEntries)) {}
    __device__ __forceinline__ int operator()(int e) const { return first + e; }
};
inline int passes(int T) { return (T + kEntries - 1) / kEntries; }

/// The blocks that `parts` parts of a matrix are for T rows. A block fills a processor, so they run in rounds: those of the last round are cut
/// into pieces of fewer rows, as many as find a processor.
constexpr int kProcessors = 82;
struct Rounds {
    int T, passes, whole, pieces, blocks;                    // whole: blocks with all of a pass
    Rounds(int T, int parts) : T(T), passes((T + kEntries - 1) / kEntries) {
        const int all = passes * parts, last = all % kProcessors;
        pieces = last == 0 ? 1 : 4 * last <= kProcessors ? 4 : 2 * last <= kProcessors ? 2 : 1;
        whole = all - last, blocks = whole + last * pieces;
    }
};
/// Which part and rows a block has: the blocks of a part go one after the other over the rows. n is 0 where a piece is past the last.
struct Share : Pass {
    int part;
    __device__ __forceinline__ Share(const Rounds& r, int block) : Pass(0, 0) {
        const int in = block - r.whole, at = in < 0 ? block : r.whole + in / r.pieces, many = in < 0 ? kEntries : kEntries / r.pieces;
        part = at / r.passes;
        first = at % r.passes * kEntries + (in < 0 ? 0 : in % r.pieces * many), n = max(min(r.T - first, many), 0);
    }
};

/// A kernel's shared memory, which it asks for at its launch: more than a kernel may declare.
template <class Kernel>
void allow_shared(Kernel* kernel, size_t bytes, const char* what) {
    require(bytes <= 99 * 1024, what);
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) check_launch(what);
}

}  // namespace
}  // namespace granite::models::hy_v4_flash
