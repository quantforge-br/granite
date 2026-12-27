// src/models/nemotron_h/kernels/prompts.cu - a prompt's products (granite/models/nemotron_h/kernels.hpp). The arithmetic bounds
// them, not the weights' bytes: a block has 128 rows of a matrix and 64 entries, or 256 and 128, whose activations its warps share,
// and a warp unpacks each unit of its 32 rows once for all of them.
//
// The sums are the window's, so that a state does not depend on where a prompt was cut: where the window's kernel splits the
// columns between warps, a chain of additions ends here too, and the chains are added in the same order.
#include "units.cuh"

#include "granite/kernels/half_bits.cuh"

#include <algorithm>

namespace granite::models::nemotron_h {
namespace {

namespace bk = granite::kernels;

constexpr int kStage = 4;          // steps whose activations a block has at a time: 128 bytes of an entry
constexpr int kEmbdUnits = kEmbd / kUnit, kHiddenUnits = kFfShare / kUnit;

/// A block: `warps` of 32 rows each, and up to `pass` entries.
template <int WARPS, int PASS>
struct Tiles {
    static constexpr int warps = WARPS, threads = 32 * WARPS, pass = PASS, eights = PASS / 8;
};
using Few = Tiles<4, kChunkPass>;

__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copy4(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}

/// The activations of kStage steps. Those of step j of entry e are at place j ^ (e & 3): a warp's lanes then read from every bank.
template <bool SCALED, int PASS>
struct alignas(128) Stage {
    uint4 x[PASS][2 * kStage];
    float4 s[SCALED ? kStage : 1][SCALED ? PASS / 2 : 1];   // two entries' scales, then their sums; integers only
};
template <bool SCALED, int PASS>
struct Room {
    Stage<SCALED, PASS> stage[2];
    int4 bias;   // the integer products' start: read once, a lane keeps it in the four registers that every product takes
};

/// The formats: what a lane keeps of 32 rows of a unit, and its products with eight entries. A step is a product's 32 bytes of columns,
/// a unit `span` of them; `reach`: the steps whose weights are on their way.
template <Units U, bool BU, class BLOCK = Few>
struct Integers {
    using Block = BLOCK;
    static constexpr int bytes = Unit<U>::bytes, span = 1, reach = 2;
    static constexpr bool scaled = true, offset = Unit<U>::offset;
    using X = Act8;
    static __device__ __forceinline__ const uint8_t* row(const X& x, size_t r, int units) { return x.q + r * units * kUnit; }
    Unit<U> w;
    __device__ __forceinline__ void load(const uint8_t* tile, int unit, int lane) { w.load(tile + (size_t) unit * bytes, lane); }
    struct Ready {
        uint32_t o[8];
        float d[4], m[4];   // of rows g, g + 8, g + 16, g + 24
    };
    __device__ __forceinline__ Ready ready(int) const {
        Ready r;
        w.operands(r.o);
        const float2 a = halves(w.d.x), b = halves(w.d.y);
        const float d[4] = {a.x, a.y, b.x, b.y};
#pragma unroll
        for (int i = 0; i < 4; ++i) r.d[i] = __fmul_rn(d[i], Unit<U>::scale);   // exact, as the activations' scale takes it in Sums
        if constexpr (offset) {
            const float2 e = halves(w.m.x), f = halves(w.m.y);
            r.m[0] = e.x, r.m[1] = e.y, r.m[2] = f.x, r.m[3] = f.y;
        }
        return r;
    }
    static __device__ __forceinline__ void add(Sums& f, const Ready& r, uint2 b, const float4* at, const int4& bias) {
        float s[2], sum[2] = {};
        if constexpr (offset) {
            const float4 v = *at;
            s[0] = v.x, s[1] = v.y, sum[0] = v.z, sum[1] = v.w;
        } else {
            const float2 v = *reinterpret_cast<const float2*>(at);
            s[0] = v.x, s[1] = v.y;
        }
        const float z[2] = {__fmul_rn(s[0], -kBias), __fmul_rn(s[1], -kBias)};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int c[4];
            mma8<Unit<U>::is_unsigned, BU>(c, r.o + 4 * h, b, bias);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int u = 2 * h + (k >> 1), i = k & 1;
                float& v = f.v[u][i];
                v = __fmaf_rn(__fmaf_rn(__int_as_float(c[k]), s[i], z[i]), r.d[u], v);
                if constexpr (offset) v = __fmaf_rn(sum[i], r.m[u], v);
            }
        }
    }
};
template <int COLS>
struct Halves {   // FP16
    using Block = Tiles<8, 128>;
    static constexpr int bytes = 2 * Small::bytes, span = Small::steps, reach = 2 * span;
    static constexpr bool scaled = false;
    using X = const uint16_t*;
    static __device__ __forceinline__ const uint8_t* row(X x, size_t r, int steps) { return reinterpret_cast<const uint8_t*>(x + r * steps * 16); }
    Small w[2];   // of rows 0 .. 15 and 16 .. 31
    __device__ __forceinline__ void load(const uint8_t* tile, int unit, int lane) {
#pragma unroll
        for (int h = 0; h < 2; ++h) w[h].load(tile + (size_t) (h * (COLS / Small::cols) + unit) * Small::bytes, lane);
    }
    struct Ready {
        uint32_t o[8];
    };
    __device__ __forceinline__ Ready ready(int step) const {
        Ready r;
        w[0].operands(r.o, step), w[1].operands(r.o + 4, step);
        return r;
    }
    static __device__ __forceinline__ void add(Sums& f, const Ready& r, uint2 b, const float4*, const int4&) { f.add(r.o, b); }
};

template <int V>
struct Place {
    static constexpr int value = V;
};
static_assert(kStage == 4);

/// For each of ITEMS tiles, one after the other, f[n] = the sums of a warp's 32 rows, whose UNITS steps start at weights(item) (null:
/// the warp has none), by entries 8 n .. 8 n + 7 of `ne`; then done(item). `row(e)`: the row of x that entry e is. A chain of additions
/// has CHAIN steps. N >= ne / 8 is how many eights are computed: nothing in the loop asks which of them exist, so the compiler
/// overlaps their products.
template <class F, int UNITS, int CHAIN, int ITEMS, int N, class Weights, class Row, class Done>
__device__ __forceinline__ void product(Sums (&f)[F::Block::eights], Room<F::scaled, F::Block::pass>& room, const Weights& weights, const typename F::X& x, int ne, const Row& row, const Done& done) {
    constexpr int kThreads = F::Block::threads, kEights = F::Block::eights;
    constexpr int kCopies = (16 * kStage * N + kThreads - 1) / kThreads, kScales = (8 * kStage * N + kThreads - 1) / kThreads;
    constexpr bool kChains = CHAIN < UNITS;
    constexpr int kReady = F::reach, kSpan = F::span;
    static_assert(UNITS % CHAIN == 0 && kThreads % (8 * kStage) == 0 && kStage % kSpan == 0 && kReady % kSpan == 0 && UNITS % kSpan == 0 &&
                  (ITEMS == 1 || UNITS >= 2 * kReady));
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
    // a thread copies the same place of a stage for entries kThreads / (2 kStage) apart, and one scale of kThreads / kStage apart
    const int xe = tid / (2 * kStage), xj = tid % (2 * kStage), se = tid / kStage, sj = tid % kStage;
    const uint8_t* const rows = F::row(x, 0, UNITS);
    uint32_t from[kCopies], scale[kScales];   // offsets
#pragma unroll
    for (int i = 0; i < kCopies; ++i) {
        const int e = xe + i * (kThreads / (2 * kStage));
        from[i] = (uint32_t) (F::row(x, row(e < ne ? e : 0), UNITS) - rows) + 16 * xj;
    }
    if constexpr (F::scaled) {
#pragma unroll
        for (int i = 0; i < kScales; ++i) {
            const int e = se + i * (kThreads / kStage);
            scale[i] = (uint32_t) row(e < ne ? e : 0) * UNITS + sj;
        }
    }
    constexpr int kStages = (UNITS + kStage - 1) / kStage;
    const auto fetch = [&](int s) {   // the steps of stage s, on their way
        auto& to = room.stage[s & 1];
        const int k = s % kStages * kStage;
        if (UNITS % kStage == 0 || k + xj / 2 < UNITS) {
#pragma unroll
            for (int i = 0; i < kCopies; ++i)
                if (xe + i * (kThreads / (2 * kStage)) < 8 * N) copy16(&to.x[xe + i * (kThreads / (2 * kStage))][xj ^ (xe & 3) << 1], rows + (from[i] + 32 * k));
        }
        if constexpr (F::scaled) {
            if (UNITS % kStage == 0 || k + sj < UNITS) {
                float* const s = reinterpret_cast<float*>(&to.s[sj][se >> 1]) + (se & 1);
#pragma unroll
                for (int i = 0; i < kScales; ++i) {
                    if (se + i * (kThreads / kStage) >= 8 * N) continue;
                    copy4(s + i * (kThreads / kStage) * 2, x.s + (scale[i] + k));
                    if constexpr (F::offset) copy4(s + i * (kThreads / kStage) * 2 + 2, x.sum + (scale[i] + k));
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const uint8_t* w = weights(0);
    F ahead[kReady / kSpan];
    if (w)
#pragma unroll
        for (int i = 0; i < kReady / kSpan; ++i) ahead[i].load(w, i, lane);
    fetch(0);
    int4 bias = {};
    if constexpr (F::scaled) {
        if (tid == 0) room.bias = make_int4(kBiasBits, kBiasBits, kBiasBits, kBiasBits);
        __syncthreads();
        bias = room.bias;
    }
#pragma unroll
    for (int n = 0; n < kEights; ++n) f[n] = Sums{};
    Sums total[kChains ? N : 1];
#pragma unroll 1
    for (int item = 0; item < ITEMS; ++item) {
        const uint8_t* const next = item + 1 < ITEMS ? weights(item + 1) : nullptr;
#pragma unroll 1
        for (int k0 = 0; k0 < UNITS; k0 += kStage) {
            const int s = item * kStages + k0 / kStage;
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();   // the steps are there, and nobody reads those before them any more
            if (s + 1 < ITEMS * kStages) fetch(s + 1);
            if (!w) continue;
            const auto& at = room.stage[s & 1];
            const auto steps = [&](auto place) {   // the stage's; a chain ends with step `place` of it, or none does
                constexpr int kEnd = decltype(place)::value;
#pragma unroll
                for (int j = 0; j < kStage; ++j) {
                    const int k = k0 + j;
                    if (UNITS % kStage != 0 && j == UNITS % kStage && k0 + kStage > UNITS) break;
                    constexpr bool kMoves = kReady > kStage;   // a stage does not go through all of `ahead`: its first is the next one
                    F& now = ahead[kMoves ? 0 : j % kReady / kSpan];
                    const typename F::Ready ready = now.ready(j % kSpan);
                    if (j % kSpan == kSpan - 1) {   // the last of its unit's
                        if constexpr (kMoves) {
                            static_assert(ITEMS == 1 && kReady / kSpan == 2);
                            ahead[0] = ahead[1];
                        }
                        F& later = kMoves ? ahead[1] : now;
                        if (k + kReady < UNITS) later.load(w, (k + kReady) / kSpan, lane);
                        else if (next) later.load(next, j % kReady / kSpan, lane);
                    }
                    const uint2* const b = reinterpret_cast<const uint2*>(&at.x[g][(j ^ (g & 3)) << 1]) + t;
                    const float4* const scales = &at.s[j][t];
#pragma unroll
                    for (int n = 0; n < N; ++n) F::add(f[n], ready, b[n * 8 * 4 * kStage], scales + 4 * n, bias);
                    if (j != kEnd) continue;
#pragma unroll
                    for (int n = 0; n < N; ++n)
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float &sum = total[kChains ? n : 0].v[i >> 1][i & 1], &v = f[n].v[i >> 1][i & 1];
                            sum = __fadd_rn(sum, v), v = 0.0f;
                        }
                }
            };
            if constexpr (!kChains) {
                steps(Place<kStage>{});
            } else {
                const int end = CHAIN - 1 - k0 % CHAIN;
                if (end >= kStage) steps(Place<kStage>{});
                else if (CHAIN % kStage == 0 || end == 3) steps(Place<3>{});
                else if (end == 0) steps(Place<0>{});
                else if (end == 1) steps(Place<1>{});
                else steps(Place<2>{});
            }
        }
        if constexpr (kChains)
#pragma unroll
            for (int n = 0; n < N; ++n) f[n] = total[n];
        if (w) done(item);
        w = next;
        if (item + 1 < ITEMS)
#pragma unroll
            for (int n = 0; n < N; ++n) f[n] = Sums{};
    }
}
/// The product with as few eights as `ne` needs, of the counts that have a loop of their own.
template <class F, int UNITS, int CHAIN, int ITEMS, class Weights, class Row, class Done>
__device__ __forceinline__ void product_of(Sums (&f)[F::Block::eights], Room<F::scaled, F::Block::pass>& room, const Weights& w, const typename F::X& x, int ne, const Row& row, const Done& done) {
    constexpr int P = F::Block::pass;
    if (ne <= P / 4) product<F, UNITS, CHAIN, ITEMS, P / 32>(f, room, w, x, ne, row, done);
    else if (ne <= P / 2) product<F, UNITS, CHAIN, ITEMS, P / 16>(f, room, w, x, ne, row, done);
    else if (ne <= P / 4 * 3) product<F, UNITS, CHAIN, ITEMS, P / 32 * 3>(f, room, w, x, ne, row, done);
    else product<F, UNITS, CHAIN, ITEMS, P / 8>(f, room, w, x, ne, row, done);
}

/// put(entry, row of the tile, value) for each of a lane's values.
template <int EIGHTS, class Put>
__device__ __forceinline__ void each(const Sums (&f)[EIGHTS], int ne, const Put& put) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int n = 0; n < EIGHTS; ++n)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 8 * n + 2 * t + i;
            if (e >= ne) continue;
#pragma unroll
            for (int r = 0; r < 4; ++r) put(e, 8 * r + g, f[n].v[r][i]);
        }
}

// ---- the dense products: where a value goes ----
struct ToRows {
    float* y;
    int64_t ld;
    __device__ __forceinline__ void operator()(size_t t, int r, float v) const { y[t * ld + r] = v; }
};
struct ToOwn {
    uint16_t* own;
    __device__ __forceinline__ void operator()(size_t t, int r, float v) const { own[t * kEmbd + r] = (uint16_t) bk::half_bits(v); }
};
struct ToHeads {
    float* q;
    Cells cells;   // from the run's first position on
    __device__ __forceinline__ void operator()(size_t t, int r, float v) const {
        if (r < kQShare) q[t * kQShare + r] = v;
        else (r < kQShare + kHeadDim ? cells.k : cells.v)[t * kHeadDim + (r - kQShare) % kHeadDim] = (uint16_t) bk::half_bits(v);
    }
};

/// The blocks of tiles that run side by side over the same rows, so that both sides of the product stay in L2.
template <class F>
constexpr int kStrip = F::scaled ? 8 : 2;

template <class F, int UNITS, int CHAIN, class To>
__global__ void __launch_bounds__(F::Block::threads) dense_kernel(const uint8_t* __restrict__ w, const typename F::X x, int tiles, int T, const To to) {
    constexpr int kWarps = F::Block::warps, kPassRows = F::Block::pass;
    __shared__ Room<F::scaled, F::Block::pass> room;
    // blocks go over the rows' passes within a strip of tiles
    const int warp = threadIdx.x >> 5, blocks = (tiles + kWarps - 1) / kWarps, passes = (T + kPassRows - 1) / kPassRows;
    const int strip = blockIdx.x / (kStrip<F> * passes), in = blockIdx.x - strip * kStrip<F> * passes, wide = min(kStrip<F>, blocks - strip * kStrip<F>);
    const int first = in / wide * kPassRows, tile = (strip * kStrip<F> + in % wide) * kWarps + warp, ne = min(T - first, kPassRows);
    Sums f[F::Block::eights];
    product_of<F, UNITS, CHAIN, 1>(f, room, [&](int) { return tile < tiles ? w + (size_t) tile * (UNITS / F::span) * F::bytes : nullptr; }, x, ne, [&](int e) { return first + e; },
                            [&](int) { each(f, ne, [&](int e, int r, float v) { to(first + e, tile * kUnit + r, F::scaled ? v : __fmul_rn(v, kSmallScale)); }); });
}

template <class F, int UNITS, int CHAIN, class To>
void dense(const uint8_t* w, const typename F::X& x, int rows, int T, const To& to, void* stream, const char* what) {
    if (T < 1 || T > kChunk) throw std::runtime_error(std::string("nemotron_h ") + what + ": rows");
    using B = typename F::Block;
    const int tiles = rows / kUnit;
    dense_kernel<F, UNITS, CHAIN><<<(tiles + B::warps - 1) / B::warps * ((T + B::pass - 1) / B::pass), B::threads, 0, (cudaStream_t) stream>>>(w, x, tiles, T, to);
    check_launch(what);
}

// ---- the experts: a block has one item, a tile a warp, of a group's matrix ----

struct Group {
    int expert, at, n, item;
};
/// The block's group, of up to PASS entries, and which of its `items` it has; n is 0 past the last. Blocks go over the groups of an
/// expert within an item, so that they read its weights at the same time, and some of the reads end in the L2.
template <int PASS>
__device__ __forceinline__ Group group_of(const ExpertPlan& plan, int items) {
    const int any = blockIdx.x / items;
    if (any >= *plan.groups) return {0, 0, 0, 0};
    const int kin = plan.kin[any], first = kin & 0xffff, in = blockIdx.x - first * items, at = plan.start[first], n = plan.start[first + (kin >> 16)] - at;
    // the expert's entries again, in as few groups as PASS allows: like sizes, in the quarters that product_of has a loop for
    const int many = (n + PASS - 1) / PASS, step = ((n + many - 1) / many + PASS / 4 - 1) / (PASS / 4) * (PASS / 4), group = in % many, item = in / many;
    if (item >= items) return {0, 0, 0, 0};
    return {plan.expert[first], at + group * step, min(step, n - group * step), item};
}

using UpBlock = Tiles<8, kChunkPass>;        // a chain a quarter of the columns: twice the sums of `down`
using DownBlock = Tiles<4, kChunkPass * 3 / 2>;
constexpr int kUpItems = (kHiddenUnits + UpBlock::warps - 1) / UpBlock::warps, kDownTiles = 3, kDownItems = kEmbdUnits / DownBlock::warps / kDownTiles;   // a warp of `down` has kDownTiles tiles

__global__ void __launch_bounds__(UpBlock::threads) up_prompt_kernel(const ExpertWeights W, const ExpertPlan plan, const Act8 x, const Act8 h) {
    constexpr int kWarps = UpBlock::warps, kEights = UpBlock::eights;
    __shared__ Room<true, UpBlock::pass> room;
    __shared__ int32_t rows[UpBlock::pass];
    const int tid = threadIdx.x, lane = tid & 31;
    const Group G = group_of<UpBlock::pass>(plan, kUpItems);
    const int tile = G.item * kWarps + (tid >> 5);
    if (G.n == 0) return;
    if (tid < G.n) rows[tid] = plan.row[G.at + tid];
    __syncthreads();
    const auto row = [&](int e) { return rows[e]; };
    Sums f[kEights];
    const auto of = [&](const uint8_t* w, int e, int bytes) { return [=](int) { return tile < kHiddenUnits ? w + ((size_t) e * kHiddenUnits + tile) * kEmbdUnits * bytes : nullptr; }; };
    const auto leave = [](int) {};
    if (G.expert < kExperts) product_of<Integers<Units::Q5_0, false, UpBlock>, kEmbdUnits, kEmbdUnits / 4, 1>(f, room, of(W.up, G.expert, Unit<Units::Q5_0>::bytes), x, G.n, row, leave);
    else product_of<Integers<Units::Q8_0, false, UpBlock>, kEmbdUnits, kEmbdUnits / 4, 1>(f, room, of(W.shared_up, G.expert - kExperts, Unit<Units::Q8_0>::bytes), x, G.n, row, leave);
    if (tile >= kHiddenUnits) return;
    // an entry's 32 values are in the eight lanes of a column: their squares under one scale
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int n = 0; n < kEights; ++n) {
        if (8 * n >= G.n) break;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 8 * n + 2 * t + i;
            float v[4], amax = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float y = f[n].v[r][i];
                v[r] = y > 0.0f ? __fmul_rn(y, y) : 0.0f;
                amax = fmaxf(amax, v[r]);
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const Scale s(amax, 255.0f);
            uint32_t q[4], sum = 0;
#pragma unroll
            for (int r = 0; r < 4; ++r) q[r] = s.u8(v[r]), sum += q[r];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (e >= G.n) continue;
            const size_t entry = (size_t) (G.at + e);
#pragma unroll
            for (int r = 0; r < 4; ++r) h.q[entry * kFfShare + tile * kUnit + 8 * r + g] = (uint8_t) q[r];
            if (g == 0) h.s[entry * kHiddenUnits + tile] = s.s, h.sum[entry * kHiddenUnits + tile] = __fmul_rn((float) sum, s.s);
        }
    }
}

template <Units DOWN>
__global__ void __launch_bounds__(DownBlock::threads) down_prompt_kernel(const ExpertWeights W, const ExpertPlan plan, const Act8 h, uint16_t* __restrict__ out) {
    constexpr int kWarps = DownBlock::warps, kEights = DownBlock::eights;
    __shared__ Room<true, DownBlock::pass> room;
    __shared__ struct {
        uint32_t at[DownBlock::pass];   // the part of `out` that an entry writes
        float weight[DownBlock::pass];
    } to;
    static_assert(kEmbdUnits % (kWarps * kDownTiles) == 0);
    const int tid = threadIdx.x;
    const Group G = group_of<DownBlock::pass>(plan, kDownItems);
    const int first = G.item * kDownTiles * kWarps + (tid >> 5);
    if (G.n == 0) return;
    if (tid < G.n) to.at[tid] = plan.row[G.at + tid] * kSlots + plan.slot[G.at + tid], to.weight[tid] = plan.weight[G.at + tid];
    const auto row = [&](int e) { return G.at + e; };
    Sums f[kEights];
    const auto done = [&](int item) {
        each(f, G.n, [&](int e, int r, float v) {
            out[(size_t) to.at[e] * kEmbd + (first + item * kWarps) * kUnit + r] = (uint16_t) bk::half_bits(__fmul_rn(v, to.weight[e]));
        });
    };
    if (G.expert < kExperts) {
        const uint8_t* const w = W.down + ((size_t) G.expert * kEmbdUnits + first) * kHiddenUnits * Unit<DOWN>::bytes;
        product_of<Integers<DOWN, true, DownBlock>, kHiddenUnits, kHiddenUnits, kDownTiles>(f, room, [&](int i) { return w + i * kWarps * kHiddenUnits * Unit<DOWN>::bytes; }, h, G.n, row, done);
    } else {   // a tile of the shared one has both halves' columns
        const uint8_t* const w = W.shared_down + ((size_t) first * 2 + (G.expert - kExperts)) * kHiddenUnits * Unit<Units::Q8_0>::bytes;
        product_of<Integers<Units::Q8_0, true, DownBlock>, kHiddenUnits, kHiddenUnits, kDownTiles>(f, room, [&](int i) { return w + 2 * i * kWarps * kHiddenUnits * Unit<Units::Q8_0>::bytes; }, h, G.n, row, done);
    }
}

}  // namespace

void experts_up_prompt(const ExpertWeights& w, const ExpertPlan& plan, int T, const Act8& x, const Act8& hidden, void* stream) {
    up_prompt_kernel<<<plan_groups(T, kChunkPass) * kUpItems, UpBlock::threads, 0, (cudaStream_t) stream>>>(w, plan, x, hidden);
    check_launch("up of a prompt");
}
void experts_down_prompt(const ExpertWeights& w, const ExpertPlan& plan, int T, const Act8& hidden, uint16_t* out, void* stream) {
    const int blocks = plan_groups(T, kChunkPass) * kDownItems;
    if (w.down_type == Units::Q5_1) down_prompt_kernel<Units::Q5_1><<<blocks, DownBlock::threads, 0, (cudaStream_t) stream>>>(w, plan, hidden, out);
    else down_prompt_kernel<Units::Q5_0><<<blocks, DownBlock::threads, 0, (cudaStream_t) stream>>>(w, plan, hidden, out);
    check_launch("down of a prompt");
}

void attn_in_prompt(const uint8_t* w, const Act8& x, int T, float* q, const Cells& cells, int64_t pos, void* stream) {
    const Cells from{cells.k + pos * kHeadDim, cells.v + pos * kHeadDim};
    dense<Integers<Units::Q8_0, false>, kEmbdUnits, kEmbdUnits / 4>(w, x, kAttnRows, T, ToHeads{q, from}, stream, "attn_in of a prompt");
}
void attn_out_prompt(const uint8_t* w, const Act8& x, int T, uint16_t* own, void* stream) {
    dense<Integers<Units::Q8_0, false>, kQShare / kUnit, kQShare / kUnit / 4>(w, x, kEmbd, T, ToOwn{own}, stream, "attn_out of a prompt");
}
void draft_rows_prompt(const uint8_t* w, int rows, int cols, const Act8& x, int T, float* y, int64_t ld, void* stream) {
    if (cols == 5 * kEmbd) dense<Integers<Units::Q8_0, false>, 5 * kEmbdUnits, 5 * kEmbdUnits / 4>(w, x, rows, T, ToRows{y, ld}, stream, "draft_rows of a prompt");
    else if (cols == 6 * kEmbd) dense<Integers<Units::Q8_0, false>, 6 * kEmbdUnits, 6 * kEmbdUnits / 4>(w, x, rows, T, ToRows{y, ld}, stream, "draft_rows of a prompt");
    else if (cols == kEmbd) dense<Integers<Units::Q8_0, false>, kEmbdUnits, kEmbdUnits / 4>(w, x, rows, T, ToRows{y, ld}, stream, "draft_rows of a prompt");
    else throw std::runtime_error("nemotron_h draft_rows: columns");
}
void ssm_in_prompt(const uint8_t* w, const uint16_t* x, int T, float* rows, void* stream) {
    dense<Halves<kEmbd>, kEmbd / 16, kEmbd / 16>(w, x, kSsmInRows, T, ToRows{rows, kSsmInRows}, stream, "ssm_in of a prompt");
}
void ssm_out_prompt(const uint8_t* w, const uint16_t* x, int T, uint16_t* own, void* stream) {
    dense<Halves<kInnerShare>, kInnerShare / 16, kInnerShare / 16>(w, x, kEmbd, T, ToOwn{own}, stream, "ssm_out of a prompt");
}

}  // namespace granite::models::nemotron_h
