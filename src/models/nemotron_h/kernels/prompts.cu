// src/models/nemotron_h/kernels/prompts.cu - a prompt's products (granite/models/nemotron_h/kernels.hpp). The arithmetic bounds
// them, not the weights' bytes: a block has 128 rows of a matrix and 64 entries, whose activations its four warps share, and a
// warp unpacks each unit of its 32 rows once for all of them.
//
// The sums are the window's: where its kernel splits the columns between warps, a chain of additions ends here too, and
// the chains are added in the same order.
#include "units.cuh"

#include "granite/kernels/half_bits.cuh"

#include <algorithm>

namespace granite::models::nemotron_h {
namespace {

namespace bk = granite::kernels;

constexpr int kWarps = 4, kThreads = 32 * kWarps, kEights = kChunkPass / 8;
constexpr int kStage = 4;          // units whose activations a block has at a time: 128 bytes of an entry
constexpr int kStrip = 8;          // tiles that run side by side over the same rows, so that both sides of a product stay in L2
constexpr int kEmbdUnits = kEmbd / kUnit, kHiddenUnits = kFfShare / kUnit;

__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copy4(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}

/// The activations of kStage units. Those of unit j of entry e are at place j ^ (e & 3): a warp's lanes then read from every bank.
struct Stage {
    uint4 x[kChunkPass][2 * kStage];
    float4 s[kStage][kChunkPass / 2];   // two entries' scales, then their sums; integers only
};

/// The formats: what a lane keeps of a unit, and its products with eight entries.
template <Units U, bool BU>
struct Integers {
    static constexpr int bytes = Unit<U>::bytes;
    static constexpr bool scaled = true, offset = Unit<U>::offset;
    using X = Act8;
    static __device__ __forceinline__ const uint8_t* row(const X& x, size_t r, int units) { return x.q + r * units * kUnit; }
    Unit<U> w;
    __device__ __forceinline__ void load(const uint8_t* p, int lane) { w.load(p, lane); }
    struct Ready {
        uint32_t o[8];
        uint2 d, m;
    };
    __device__ __forceinline__ Ready ready() const {
        Ready r;
        w.operands(r.o);
        r.d = w.d, r.m = w.m;
        return r;
    }
    static __device__ __forceinline__ void add(Sums& f, const Ready& r, uint2 b, const float4* s) {
        if constexpr (offset) {
            const float4 v = *s;
            f.add<U, BU>(r.o, r.d, r.m, b, make_float2(v.x, v.y), make_float2(v.z, v.w));
        } else {
            f.add<U, BU>(r.o, r.d, r.m, b, *reinterpret_cast<const float2*>(s), make_float2(0.0f, 0.0f));
        }
    }
};
struct Bf16 {
    static constexpr int bytes = kBfUnit;
    static constexpr bool scaled = false;
    using X = const uint16_t*;
    static __device__ __forceinline__ const uint8_t* row(X x, size_t r, int units) { return reinterpret_cast<const uint8_t*>(x + r * units * 16); }
    struct Ready {
        uint4 a[2];
    } w;
    __device__ __forceinline__ void load(const uint8_t* p, int lane) { w.a[0] = weights4(p + 16 * lane), w.a[1] = weights4(p + 512 + 16 * lane); }
    __device__ __forceinline__ Ready ready() const { return w; }
    static __device__ __forceinline__ void add(Sums& f, const Ready& r, uint2 b, const float4*) { f.add(r.a, b); }
};

/// f[n] = the sums of a warp's 32 rows, whose UNITS units start at `w` (null: the warp has none), by entries 8 n .. 8 n + 7 of `ne`.
/// `row(e)`: the row of x that entry e is.
template <class F, int UNITS, int CHAIN, class Row>
__device__ __forceinline__ void product(Sums (&f)[kEights], Stage (&stage)[2], const uint8_t* w, const typename F::X& x, int ne, const Row& row) {
    constexpr int kChains = UNITS / CHAIN;
    static_assert(UNITS % CHAIN == 0);
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const auto fetch = [&](int k) {   // units k .. k + kStage - 1, on their way
        Stage& to = stage[k / kStage & 1];
#pragma unroll 1
        for (int i = tid; i < 2 * kStage * ne; i += kThreads) {
            const int e = i / (2 * kStage), j = i % (2 * kStage);
            if (2 * k + j < 2 * UNITS) copy16(&to.x[e][j ^ (e & 3) << 1], F::row(x, row(e), UNITS) + 32 * k + 16 * j);
        }
        if constexpr (F::scaled) {   // the braces matter: without them nvcc drops the statement after the pragma's loop too
#pragma unroll 1
            for (int i = tid; i < kStage * ne; i += kThreads) {
                const int e = i / kStage, j = i % kStage;
                if (k + j >= UNITS) continue;
                float* const s = reinterpret_cast<float*>(&to.s[j][e >> 1]) + (e & 1);
                const size_t at = (size_t) row(e) * UNITS + k + j;
                copy4(s, x.s + at);
                if constexpr (F::offset) copy4(s + 2, x.sum + at);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    F ahead[2];
    if (w) ahead[0].load(w, lane), ahead[1].load(w + F::bytes, lane);
    fetch(0);
    Sums total[kChains > 1 ? kEights : 1];
#pragma unroll
    for (int n = 0; n < kEights; ++n) f[n] = Sums{};
#pragma unroll 1
    for (int k0 = 0; k0 < UNITS; k0 += kStage) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // the units are there, and nobody reads those before them any more
        if (k0 + kStage < UNITS) fetch(k0 + kStage);
        if (!w) continue;
        const Stage& at = stage[k0 / kStage & 1];
#pragma unroll
        for (int j = 0; j < kStage; ++j) {
            const int k = k0 + j;
            if (k >= UNITS) break;
            F& now = ahead[j & 1];
            const typename F::Ready ready = now.ready();
            if (k + 2 < UNITS) now.load(w + (size_t) (k + 2) * F::bytes, lane);
#pragma unroll
            for (int n = 0; n < kEights; ++n) {
                if (8 * n >= ne) break;
                const uint2 b = reinterpret_cast<const uint2*>(&at.x[8 * n + g][(j ^ (g & 3)) << 1])[t];
                F::add(f[n], ready, b, &at.s[j][4 * n + t]);
            }
            if constexpr (kChains > 1) {
                if ((k + 1) % CHAIN == 0)
#pragma unroll
                    for (int n = 0; n < kEights; ++n)
#pragma unroll
                        for (int r = 0; r < 4; ++r)
#pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                float &sum = total[n].v[r][i], &v = f[n].v[r][i];
                                sum = k + 1 == CHAIN ? v : __fadd_rn(sum, v);
                                v = k + 1 == UNITS ? sum : 0.0f;
                            }
            }
        }
    }
}

/// put(entry, row of the tile, value) for each of a lane's values.
template <class Put>
__device__ __forceinline__ void each(const Sums (&f)[kEights], int ne, const Put& put) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int n = 0; n < kEights; ++n)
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

template <class F, int UNITS, int CHAIN, class To>
__global__ void __launch_bounds__(kThreads) dense_kernel(const uint8_t* __restrict__ w, const typename F::X x, int tiles, int T, const To to) {
    __shared__ __align__(16) Stage stage[2];
    // blocks go over the rows' passes within a strip of tiles
    const int warp = threadIdx.x >> 5, blocks = (tiles + kWarps - 1) / kWarps, passes = (T + kChunkPass - 1) / kChunkPass;
    const int strip = blockIdx.x / (kStrip * passes), in = blockIdx.x - strip * kStrip * passes, wide = min(kStrip, blocks - strip * kStrip);
    const int first = in / wide * kChunkPass, tile = (strip * kStrip + in % wide) * kWarps + warp, ne = min(T - first, kChunkPass);
    Sums f[kEights];
    product<F, UNITS, CHAIN>(f, stage, tile < tiles ? w + (size_t) tile * UNITS * F::bytes : nullptr, x, ne, [&](int e) { return first + e; });
    if (tile < tiles) each(f, ne, [&](int e, int r, float v) { to(first + e, tile * kUnit + r, v); });
}

template <class F, int UNITS, int CHAIN, class To>
void dense(const uint8_t* w, const typename F::X& x, int rows, int T, const To& to, void* stream, const char* what) {
    if (T < 1 || T > kChunk) throw std::runtime_error(std::string("nemotron_h ") + what + ": rows");
    const int tiles = rows / kUnit;
    dense_kernel<F, UNITS, CHAIN><<<(tiles + kWarps - 1) / kWarps * ((T + kChunkPass - 1) / kChunkPass), kThreads, 0, (cudaStream_t) stream>>>(w, x, tiles, T, to);
    check_launch(what);
}

// ---- the experts: a block has one item, four tiles of 32 rows of a group's matrix ----

struct Group {
    int expert, at, n;
};
/// The block's group, of `items` blocks each; n is 0 past the last.
__device__ __forceinline__ Group group_of(const ExpertPlan& plan, int items) {
    const int group = blockIdx.x / items;
    if (group >= *plan.groups) return {0, 0, 0};
    const int at = plan.start[group];
    return {plan.expert[group], at, plan.start[group + 1] - at};
}

constexpr int kUpItems = (kHiddenUnits + kWarps - 1) / kWarps, kDownItems = kEmbdUnits / kWarps;

__global__ void __launch_bounds__(kThreads) up_prompt_kernel(const ExpertWeights W, const ExpertPlan plan, const Act8 x, const Act8 h) {
    __shared__ __align__(16) Stage stage[2];
    __shared__ int32_t rows[kChunkPass];
    const int tid = threadIdx.x, lane = tid & 31, tile = blockIdx.x % kUpItems * kWarps + (tid >> 5);
    const Group G = group_of(plan, kUpItems);
    if (G.n == 0) return;
    if (tid < G.n) rows[tid] = plan.row[G.at + tid];
    __syncthreads();
    const auto row = [&](int e) { return rows[e]; };
    Sums f[kEights];
    const auto of = [&](const uint8_t* w, int e, int bytes) { return tile < kHiddenUnits ? w + ((size_t) e * kHiddenUnits + tile) * kEmbdUnits * bytes : nullptr; };
    if (G.expert < kExperts) product<Integers<Units::Q5_0, false>, kEmbdUnits, kEmbdUnits / 4>(f, stage, of(W.up, G.expert, Unit<Units::Q5_0>::bytes), x, G.n, row);
    else product<Integers<Units::Q8_0, false>, kEmbdUnits, kEmbdUnits / 4>(f, stage, of(W.shared_up, G.expert - kExperts, Unit<Units::Q8_0>::bytes), x, G.n, row);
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
__global__ void __launch_bounds__(kThreads) down_prompt_kernel(const ExpertWeights W, const ExpertPlan plan, const Act8 h, uint16_t* __restrict__ out) {
    __shared__ __align__(16) Stage stage[2];
    const int tile = blockIdx.x % kDownItems * kWarps + (threadIdx.x >> 5);
    const Group G = group_of(plan, kDownItems);
    if (G.n == 0) return;
    const auto row = [&](int e) { return G.at + e; };
    Sums f[kEights];
    if (G.expert < kExperts)
        product<Integers<DOWN, true>, kHiddenUnits, kHiddenUnits>(f, stage, W.down + ((size_t) G.expert * kEmbdUnits + tile) * kHiddenUnits * Unit<DOWN>::bytes, h, G.n, row);
    else
        product<Integers<Units::Q8_0, true>, kHiddenUnits, kHiddenUnits>(
            f, stage, W.shared_down + ((size_t) tile * 2 + (G.expert - kExperts)) * kHiddenUnits * Unit<Units::Q8_0>::bytes, h, G.n, row);
    each(f, G.n, [&](int e, int r, float v) {
        const int at = G.at + e;
        out[((size_t) plan.row[at] * kSlots + plan.slot[at]) * kEmbd + tile * kUnit + r] = (uint16_t) bk::half_bits(__fmul_rn(v, plan.weight[at]));
    });
}

}  // namespace

void experts_up_prompt(const ExpertWeights& w, const ExpertPlan& plan, int T, const Act8& x, const Act8& hidden, void* stream) {
    up_prompt_kernel<<<plan_groups(T, kChunkPass) * kUpItems, kThreads, 0, (cudaStream_t) stream>>>(w, plan, x, hidden);
    check_launch("up of a prompt");
}
void experts_down_prompt(const ExpertWeights& w, const ExpertPlan& plan, int T, const Act8& hidden, uint16_t* out, void* stream) {
    const int blocks = plan_groups(T, kChunkPass) * kDownItems;
    if (w.down_type == Units::Q5_1) down_prompt_kernel<Units::Q5_1><<<blocks, kThreads, 0, (cudaStream_t) stream>>>(w, plan, hidden, out);
    else down_prompt_kernel<Units::Q5_0><<<blocks, kThreads, 0, (cudaStream_t) stream>>>(w, plan, hidden, out);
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
    dense<Bf16, kEmbd / 16, kEmbd / 32>(w, x, kSsmInRows, T, ToRows{rows, kSsmInRows}, stream, "ssm_in of a prompt");
}
void ssm_out_prompt(const uint8_t* w, const uint16_t* x, int T, uint16_t* own, void* stream) {
    dense<Bf16, kInnerShare / 16, kInnerShare / 32>(w, x, kEmbd, T, ToOwn{own}, stream, "ssm_out of a prompt");
}

}  // namespace granite::models::nemotron_h
