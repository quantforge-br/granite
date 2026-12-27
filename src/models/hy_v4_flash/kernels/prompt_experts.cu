// src/models/hy_v4_flash/kernels/prompt_experts.cu - the experts of a prompt's rows (granite/models/hy_v4_flash/kernels.hpp).
//
// An expert has all of a run's rows that chose it, so that its weights are read once for them. The blocks of one part of an expert's
// matrix go side by side over its groups. An entry's part goes to memory by its row and pick, and a row adds its own in the order of
// the experts' numbers: where a row's entries were computed, and beside which others, changes nothing.
#include "prompts.cuh"
#include "words.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kHalfLatent = kExpertWidth / kCards;
constexpr int kStageUnits = 8;
static_assert(kGroupRows == kEntries);

__device__ __forceinline__ uint16_t half_of(float x) { return (uint16_t) bk::half_bits(x); }

template <int TY>
struct Memory {
    TileRoom<TY> room;
    float top[kPromptWarps][kEntries];
    int32_t entry[kEntries];
    float share[kEntries];
};

// ---- what the experts read, and the shared expert ----

constexpr int kSharedParts = kFfShare / (kPromptWarps * kTileRows);
constexpr int kUnits = (kExperts + kHalfLatent) / 32, kUnitParts = kUnits / kPromptWarps;
static_assert(kUnits % kPromptWarps == 0);

__global__ void __launch_bounds__(kPromptThreads) open_kernel(const ExpertWeights w, int card, const uint16_t* __restrict__ b, const Act8 x, int T, const PromptExperts k) {
    extern __shared__ __align__(16) char shared[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const Pass rows(blockIdx.x, T);
    if ((int) blockIdx.y < kSharedParts) {
        auto& S = *reinterpret_cast<Memory<iq::Q8_0>*>(shared);
        const int tile = blockIdx.y * kPromptWarps + warp;     // the gate's and the other projection's go in turns
        constexpr int kTiles = kEmbd / kTileCols;
        float f[2][kEights][4];
        tile_product<iq::Q8_0>(f, S.room, w.shared_in.w + (size_t) tile * 2 * kTiles * kTileBytes<iq::Q8_0>, kTiles, Whole{x, kEmbd}, rows.n, rows);
#pragma unroll
        for (int n = 0; n < kEights; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) f[0][n][i] = __fmul_rn(silu(f[0][n][i]), f[1][n][i]);
        round_pairs(f[0], rows.n, k.shared, kFfShare, tile / 2 * 32, S.top, [&](int e) { return (size_t) rows(e); });
        return;
    }
    const int unit = (blockIdx.y - kSharedParts) * kPromptWarps + warp, down = unit - kExperts / 32;
    float f[kEights][8];
    unit_product(f, *reinterpret_cast<UnitRoom<kStageUnits>*>(shared), (down < 0 ? w.router + (size_t) unit * (kEmbd / 16) * kUnitBytes : w.down + (size_t) down * (kEmbd / 16) * kUnitBytes),
                 kEmbd / 16, b, rows.n, rows);
    if (down < 0) {
        each_value<4>(f, rows.n, [&](int e, int r, float v) { k.scores[(size_t) rows(e) * kExperts + 32 * unit + r] = v; });
        return;
    }
    const Act8& to = k.input[card];
#pragma unroll
    for (int n = 0; n < kEights; ++n)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 8 * n + 2 * t + i;
            if (8 * n >= rows.n) break;
            float most = fmaxf(fmaxf(fabsf(f[n][i]), fabsf(f[n][2 + i])), fmaxf(fabsf(f[n][4 + i]), fabsf(f[n][6 + i])));
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, o));
            if (e >= rows.n) continue;
            const Scale s(most);
#pragma unroll
            for (int r = 0; r < 4; ++r) to.q[(size_t) rows(e) * kHalfLatent + 32 * down + 8 * r + g] = (int8_t) s.code(f[n][2 * r + i]);
            if (g == 0) to.s[(size_t) rows(e) * (kHalfLatent / kUnit) + down] = s.s;
        }
}

// ---- the choice ----

/// Order of floats as unsigned integers.
__device__ __forceinline__ uint32_t order_key(float x) {
    const uint32_t b = __float_as_uint(x);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}
constexpr int kEach = kExperts / 32;

// A warp a row: its kUsed best, their weights, and one more entry for each of them.
__global__ void __launch_bounds__(256) choose_kernel(const float* __restrict__ scores, const float* __restrict__ bias, int T, const PromptPlan plan) {
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); t < T; t += gridDim.x * (blockDim.x / 32)) {
        float p[kEach];
        uint32_t key[kEach];
#pragma unroll
        for (int i = 0; i < kEach; ++i) {   // a lane has consecutive experts: the lowest lane of a tie has the lowest number
            const int e = lane * kEach + i;
            p[i] = sigmoid(scores[(size_t) t * kExperts + e]);
            key[i] = order_key(__fadd_rn(p[i], __ldg(bias + e)));
        }
        uint32_t picked = 0;
#pragma unroll 1
        for (int n = 0; n < kUsed; ++n) {
            uint32_t best = 0;
            int at = 0;
#pragma unroll
            for (int i = kEach - 1; i >= 0; --i)
                if (key[i] >= best) best = key[i], at = i;
            uint32_t top;
            asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(top) : "r"(best));
            if (__ffs(__ballot_sync(0xffffffffu, best == top)) - 1 == lane) {
                picked |= 1u << at;
#pragma unroll
                for (int i = 0; i < kEach; ++i)
                    if (i == at) key[i] = 0;
            }
        }
        // the picks' sum in the order of their numbers: each lane's, then the lanes'
        float all = 0.0f;
#pragma unroll
        for (int i = 0; i < kEach; ++i)
            if (picked >> i & 1) all = __fadd_rn(all, p[i]);
        const float scale = __fdiv_rn(kExpertScale, fmaxf(warp_sum(all), 6.103515625e-5f));
        int to = __popc(picked);
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, to, o);
            if (lane >= o) to += v;
        }
        to -= __popc(picked);
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            if (!(picked >> i & 1)) continue;
            const int e = lane * kEach + i;
            plan.pick[(size_t) t * kUsed + to] = (uint16_t) e, plan.share[(size_t) t * kUsed + to] = __fmul_rn(p[i], scale);
            atomicAdd(plan.count + e, 1);
            ++to;
        }
    }
}
// Where every expert's entries start, and the groups: a thread an expert.
__global__ void __launch_bounds__(kExperts, 1) groups_kernel(const PromptPlan plan) {
    __shared__ int2 warps[kExperts / 32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = plan.count[tid], groups = (n + kGroupRows - 1) / kGroupRows;
    int2 at = make_int2(n, groups);
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, at.x, o), y = __shfl_up_sync(0xffffffffu, at.y, o);
        if (lane >= o) at.x += x, at.y += y;
    }
    if (lane == 31) warps[warp] = at;
    __syncthreads();
#pragma unroll 1
    for (int w = 0; w < warp; ++w) at.x += warps[w].x, at.y += warps[w].y;
    if (tid == kExperts - 1) *plan.groups = at.y;
    at.x -= n, at.y -= groups;
    plan.start[tid] = at.x;
#pragma unroll 1
    for (int g = 0; g < groups; ++g) plan.group[at.y + g] = {tid, at.x + g * kGroupRows, min(n - g * kGroupRows, kGroupRows), at.y | groups << 16};
}
// Every pick to a place among its expert's entries: which one changes no result.
__global__ void __launch_bounds__(256) places_kernel(int T, const PromptPlan plan) {
#pragma unroll 1
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * kUsed; i += gridDim.x * blockDim.x) {
        const int e = plan.pick[i];
        plan.entry[plan.start[e] + atomicAdd(plan.count + kExperts + e, 1)] = i;
    }
}

// ---- the experts ----

/// The block's group and which of its `items` parts it has; false past the last group. Blocks go over an expert's groups within a part.
__device__ __forceinline__ bool group_of(const PromptPlan& plan, int items, PromptPlan::Group& group, int& item) {
    const int any = blockIdx.x / items;
    if (any >= *plan.groups) return false;
    const int kin = plan.group[any].kin, first = kin & 0xffff, many = kin >> 16, in = blockIdx.x - first * items;
    group = plan.group[first + in % many], item = in / many;
    return true;
}
constexpr int kInItems = kFfShare / (kPromptWarps * kTileRows), kInTiles = kExpertWidth / kTileCols;
constexpr int kOutRows = 2 * kPromptWarps * kTileRows, kOutItems = kExpertWidth / kOutRows, kOutTiles = kFfShare / kTileCols;

template <int TY>
__global__ void __launch_bounds__(kPromptThreads) in_kernel(const uint8_t* __restrict__ w, const PromptExperts k) {
    extern __shared__ __align__(16) char shared[];
    auto& S = *reinterpret_cast<Memory<TY>*>(shared);
    PromptPlan::Group G;
    int item;
    if (!group_of(k.plan, kInItems, G, item)) return;
    if (threadIdx.x < G.n) S.entry[threadIdx.x] = k.plan.entry[G.first + threadIdx.x] / kUsed;
    stage_grid<TY>(S.room.grid);
    __syncthreads();
    const int tile = item * kPromptWarps + (threadIdx.x >> 5);
    float f[2][kEights][4];
    tile_product<TY>(f, S.room, w + ((size_t) G.expert * (kFfShare / kTileRows) + tile) * 2 * kInTiles * kTileBytes<TY>, kInTiles, Halves{k.input, kHalfLatent}, G.n,
                     [&](int e) { return S.entry[e]; });
#pragma unroll
    for (int n = 0; n < kEights; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) f[0][n][i] = __fmul_rn(fminf(silu(f[0][n][i]), kExpertClamp), fmaxf(fminf(f[1][n][i], kExpertClamp), -kExpertClamp));
    round_pairs(f[0], G.n, k.hidden, kFfShare, tile / 2 * 32, S.top, [&](int e) { return (size_t) (G.first + e); });
}

template <int TY>
__global__ void __launch_bounds__(kPromptThreads) out_kernel(const uint8_t* __restrict__ w, const PromptExperts k) {
    extern __shared__ __align__(16) char shared[];
    auto& S = *reinterpret_cast<Memory<TY>*>(shared);
    PromptPlan::Group G;
    int item;
    if (!group_of(k.plan, kOutItems, G, item)) return;
    if (threadIdx.x < G.n) {
        const int entry = k.plan.entry[G.first + threadIdx.x];
        S.entry[threadIdx.x] = entry, S.share[threadIdx.x] = k.plan.share[entry];
    }
    stage_grid<TY>(S.room.grid);
    __syncthreads();
    const int tile = (item * kPromptWarps + (threadIdx.x >> 5)) * 2;
    float f[2][kEights][4];
    tile_product<TY>(f, S.room, w + ((size_t) G.expert * (kExpertWidth / kTileRows) + tile) * kOutTiles * kTileBytes<TY>, kOutTiles, Whole{k.hidden, kFfShare}, G.n,
                     [&](int e) { return G.first + e; });
#pragma unroll
    for (int m = 0; m < 2; ++m)
        each_value<2>(f[m], G.n, [&](int e, int r, float v) { k.parts[(size_t) S.entry[e] * kExpertWidth + (tile + m) * kTileRows + r] = half_of(__fmul_rn(v, S.share[e])); });
}

// A row's parts as one: a warp 32 columns of it.
__global__ void __launch_bounds__(256) sum_kernel(int card, int T, const PromptExperts k) {
    constexpr int kRowUnits = kExpertWidth / 32;
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int i = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); i < T * kRowUnits; i += gridDim.x * (blockDim.x / 32)) {
        const int t = i / kRowUnits, col = i % kRowUnits * 32 + lane;
        const uint16_t* const from = k.parts + (size_t) t * kUsed * kExpertWidth + col;
        float v = bk::half_value(from[0]);
#pragma unroll
        for (int p = 1; p < kUsed; ++p) v = __fadd_rn(v, bk::half_value(from[(size_t) p * kExpertWidth]));
        const size_t to = (size_t) t * kHalfLatent + col % kHalfLatent;
        if (col / kHalfLatent == card) k.sum[to] = v;
        else k.give[to] = half_of(v);
    }
}

// ---- the way back ----

__global__ void __launch_bounds__(256) wide_kernel(int T, const PromptExperts k, bool alone) {
#pragma unroll 1
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * kHalfLatent; i += gridDim.x * blockDim.x)
        k.wide[i] = (uint16_t) bf_bits(alone ? k.sum[i] : __fadd_rn(k.sum[i], bk::half_value(k.got[i])));
}
__global__ void __launch_bounds__(kPromptThreads) shared_kernel(const uint8_t* __restrict__ w, const PromptExperts k, int T) {
    extern __shared__ __align__(16) char shared[];
    const int tile = (blockIdx.y * kPromptWarps + (threadIdx.x >> 5)) * 2;
    const Pass rows(blockIdx.x, T);
    float f[2][kEights][4];
    tile_product<iq::Q8_0>(f, *reinterpret_cast<TileRoom<iq::Q8_0>*>(shared), w + (size_t) tile * kOutTiles * kTileBytes<iq::Q8_0>, kOutTiles, Whole{k.shared, kFfShare}, rows.n, rows);
#pragma unroll
    for (int m = 0; m < 2; ++m) each_value<2>(f[m], rows.n, [&](int e, int r, float v) { k.back[(size_t) rows(e) * kEmbd + (tile + m) * kTileRows + r] = v; });
}

bool prompt_rows(int T) { return T >= 1 && T <= kChunk; }
constexpr int kRowBlocks = 82 * 4;

}  // namespace

void prompt_experts_open(const ExpertWeights& w, int card, const uint16_t* b, const Act8& x, int T, const PromptExperts& k, void* stream) {
    require(prompt_rows(T) && w.shared_in.type == iq::Q8_0, "prompt_experts_open: rows");
    constexpr size_t kBytes = std::max(sizeof(Memory<iq::Q8_0>), sizeof(UnitRoom<kStageUnits>));
    allow_shared(open_kernel, kBytes, "prompt_experts_open");
    open_kernel<<<dim3(passes(T), kSharedParts + kUnitParts), kPromptThreads, kBytes, (cudaStream_t) stream>>>(w, card, b, x, T, k);
    check_launch("prompt_experts_open");
}
void prompt_experts_choose(const float* bias, int T, const PromptExperts& k, void* stream) {
    require(prompt_rows(T), "prompt_experts_choose: rows");
    const cudaStream_t st = (cudaStream_t) stream;
    if (cudaMemsetAsync(k.plan.count, 0, 2 * kExperts * sizeof(int32_t), st) != cudaSuccess) check_launch("prompt_experts_choose");
    choose_kernel<<<std::min((T + 7) / 8, kRowBlocks), 256, 0, st>>>(k.scores, bias, T, k.plan);
    groups_kernel<<<1, kExperts, 0, st>>>(k.plan);
    places_kernel<<<std::min((T * kUsed + 255) / 256, kRowBlocks), 256, 0, st>>>(T, k.plan);
    check_launch("prompt_experts_choose");
}
void prompt_experts(const Tiles& in, const Tiles& out, int card, int T, const PromptExperts& k, void* stream) {
    require(prompt_rows(T), "prompt_experts: rows");
    const cudaStream_t st = (cudaStream_t) stream;
    const int groups = std::min(prompt_groups(T), T * kUsed);
    switch (in.type) {
#define GRANITE_HY_CASE(TY)                                                                                               \
    case iq::TY:                                                                                                          \
        allow_shared(in_kernel<iq::TY>, sizeof(Memory<iq::TY>), "prompt_experts");                                        \
        in_kernel<iq::TY><<<groups * kInItems, kPromptThreads, sizeof(Memory<iq::TY>), st>>>(in.w, k);                    \
        break;
        GRANITE_HY_EXPERT_TYPES(GRANITE_HY_CASE)
#undef GRANITE_HY_CASE
        default: throw std::runtime_error("hy_v4_flash prompt_experts: no kernel for the first projections' type");
    }
    switch (out.type) {
#define GRANITE_HY_CASE(TY)                                                                                               \
    case iq::TY:                                                                                                          \
        allow_shared(out_kernel<iq::TY>, sizeof(Memory<iq::TY>), "prompt_experts");                                       \
        out_kernel<iq::TY><<<groups * kOutItems, kPromptThreads, sizeof(Memory<iq::TY>), st>>>(out.w, k);                 \
        break;
        GRANITE_HY_EXPERT_TYPES(GRANITE_HY_CASE)
#undef GRANITE_HY_CASE
        default: throw std::runtime_error("hy_v4_flash prompt_experts: no kernel for the last projection's type");
    }
    sum_kernel<<<std::min((T * (kExpertWidth / 32) + 7) / 8, kRowBlocks), 256, 0, st>>>(card, T, k);
    check_launch("prompt_experts");
}
void prompt_experts_close(const ExpertWeights& w, int T, const PromptExperts& k, uint16_t* own, void* stream) {
    require(prompt_rows(T) && w.shared_out.type == iq::Q8_0, "prompt_experts_close: rows");
    const cudaStream_t st = (cudaStream_t) stream;
    allow_shared(shared_kernel, sizeof(TileRoom<iq::Q8_0>), "prompt_experts_close");
    wide_kernel<<<std::min((T * kHalfLatent + 255) / 256, kRowBlocks), 256, 0, st>>>(T, k, k.got == nullptr);
    shared_kernel<<<dim3(passes(T), kEmbd / kOutRows), kPromptThreads, sizeof(TileRoom<iq::Q8_0>), st>>>(w.shared_out.w, k, T);
    check_launch("prompt_experts_close");
    prompt_back(w.up, kHalfLatent, k.wide, T, k.back, own, stream);
}

}  // namespace granite::models::hy_v4_flash
