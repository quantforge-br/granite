// src/models/nemotron_h/kernels/experts.cu - a decode window's experts (granite/models/nemotron_h/kernels.hpp). How fast the
// weights stream bounds both kernels, so a warp goes along the units of its rows alone, straight from memory into
// registers, with several units on their way, and reads each byte once for up to eight entries.
#include "units.cuh"

#include "granite/kernels/half_bits.cuh"

namespace granite::models::nemotron_h {
namespace {

constexpr int kHiddenUnits = kFfShare / kUnit;     // 29: a card's rows of an expert's `up`, and the columns of its `down`
constexpr int kEmbdUnits = kEmbd / kUnit;          // 84
constexpr int kParts = 4;                          // warps the columns of a tile of `up` are split between
constexpr int kDownWarps = 4;                      // tiles of `down` a block has at a time
constexpr int kUpBlocks = 82 * 6, kDownBlocks = 82 * 6;

// A thread an expert: its entries take the places after those of the shared one and of the experts before it, its groups too.
__global__ void __launch_bounds__(kExperts) plan_kernel(const int32_t* __restrict__ ids, const float* __restrict__ weights, int T, int pass,
                                                        const ExpertPlan plan) {
    __shared__ uint8_t id[kChunk * kUsed];
    __shared__ int next[kExperts], sums[kExperts / 32][2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n = T * kUsed;
    next[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += kExperts) {
        const int e = ids[i];
        id[i] = (uint8_t) e;
        atomicAdd(next + e, 1);
    }
    __syncthreads();
    const int count = next[tid], groups = (count + pass - 1) / pass;
    // an expert's groups in a prompt are of like sizes, in quarters of a pass: the counts that a product has a loop for
    const int step = pass == kChunkPass && groups ? ((count + groups - 1) / groups + pass / 4 - 1) / (pass / 4) * (pass / 4) : pass;
    int entry = count, group = groups;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int e = __shfl_up_sync(0xffffffffu, entry, o), g = __shfl_up_sync(0xffffffffu, group, o);
        if (lane >= o) entry += e, group += g;
    }
    if (lane == 31) sums[warp][0] = entry, sums[warp][1] = group;
    __syncthreads();
    const int shared = (T + pass - 1) / pass;   // the groups of each half of the shared expert, which come first
    entry += 2 * T - count, group += 2 * shared - groups;
    for (int w = 0; w < warp; ++w) entry += sums[w][0], group += sums[w][1];
    for (int g = 0; g < groups; ++g) plan.expert[group + g] = tid, plan.start[group + g] = entry + g * step, plan.kin[group + g] = group | groups << 16;
    if (tid == kExperts - 1) plan.start[group + groups] = entry + count, *plan.groups = group + groups;
    next[tid] = entry;
    __syncthreads();
    for (int i = tid; i < n; i += kExperts) {
        const float weight = weights[i];
        const int at = atomicAdd(next + id[i], 1);
        plan.row[at] = i / kUsed, plan.slot[at] = i % kUsed, plan.weight[at] = weight;
    }
    for (int i = tid; i < 2 * T; i += kExperts) {
        const int half = i / T, r = i % T;
        if (r % pass == 0) {
            const int g = half * shared + r / pass;
            plan.expert[g] = kExperts + half, plan.start[g] = i, plan.kin[g] = half * shared | shared << 16;
        }
        plan.row[i] = r, plan.slot[i] = kUsed + half, plan.weight[i] = 1.0f;
    }
}

/// The part of a window's plan a block works from.
struct PlanCopy {
    static constexpr int kMost = plan_groups(kRows, kPass);
    int32_t groups, expert[kMost], start[kMost + 1];
};
__device__ __forceinline__ void copy_plan(PlanCopy& s, const ExpertPlan& plan) {
    const int groups = *plan.groups;
#pragma unroll 1
    for (int i = threadIdx.x; i <= groups; i += blockDim.x) {
        s.start[i] = plan.start[i];
        if (i < groups) s.expert[i] = plan.expert[i];
    }
    if (threadIdx.x == 0) s.groups = groups;
}

// An item is a tile of 32 rows of a group's `up`: four warps, a quarter of the columns each.
__global__ void __launch_bounds__(32 * kParts) up_kernel(const ExpertWeights W, const ExpertPlan plan, const Act8 x, const Act8 h) {
    __shared__ PlanCopy P;
    __shared__ float part[kParts][4][2][32];
    __shared__ int32_t rows[kPass];
    constexpr int kUnits = kEmbdUnits / kParts;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    copy_plan(P, plan);
    __syncthreads();
#pragma unroll 1
    for (int item = blockIdx.x; item < P.groups * kHiddenUnits; item += gridDim.x) {
        const int group = item / kHiddenUnits, tile = item % kHiddenUnits, e = P.expert[group], at = P.start[group], n = P.start[group + 1] - at;
        if (threadIdx.x < n) rows[threadIdx.x] = plan.row[at + threadIdx.x];
        __syncthreads();
        const auto row = [&](int i) { return rows[i]; };
        Sums f;
        if (e < kExperts) {
            const uint8_t* w = W.up + ((size_t) e * kHiddenUnits + tile) * kEmbdUnits * Unit<Units::Q5_0>::bytes;
            run<Units::Q5_0, false, kUnits>(f, w, x, kEmbd, warp * kUnits, n, lane, row);
        } else {
            const uint8_t* w = W.shared_up + ((size_t) (e - kExperts) * kHiddenUnits + tile) * kEmbdUnits * Unit<Units::Q8_0>::bytes;
            run<Units::Q8_0, false, kUnits>(f, w, x, kEmbd, warp * kUnits, n, lane, row);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) part[warp][r][0][lane] = f.v[r][0], part[warp][r][1][lane] = f.v[r][1];
        __syncthreads();
        // a warp takes two entries, a lane a row of the tile: the parts' sum, its square, 32 of them under one scale
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = 2 * warp + i;
            if (c >= n) break;
            const int from = 4 * (lane & 7) + warp, r = lane >> 3;
            float v = part[0][r][i][from];
#pragma unroll
            for (int p = 1; p < kParts; ++p) v = __fadd_rn(v, part[p][r][i][from]);
            v = v > 0.0f ? __fmul_rn(v, v) : 0.0f;
            float amax = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const Scale s(amax, 255.0f);
            uint32_t q = s.u8(v);
            const size_t entry = (size_t) (at + c);
            h.q[entry * kFfShare + tile * kUnit + lane] = (uint8_t) q;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            if (lane == 0) h.s[entry * kHiddenUnits + tile] = s.s, h.sum[entry * kHiddenUnits + tile] = __fmul_rn((float) q, s.s);
        }
        __syncthreads();
    }
}

// An item is four tiles of 32 rows of a group's `down`, a warp each.
template <Units DOWN>
__global__ void __launch_bounds__(32 * kDownWarps) down_kernel(const ExpertWeights W, const ExpertPlan plan, const Act8 h,
                                                               uint16_t* __restrict__ out) {
    __shared__ PlanCopy P;
    constexpr int kTiles = kEmbdUnits / kDownWarps;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    copy_plan(P, plan);
    __syncthreads();
#pragma unroll 1
    for (int item = blockIdx.x; item < P.groups * kTiles; item += gridDim.x) {
        const int group = item / kTiles, tile = item % kTiles * kDownWarps + warp, e = P.expert[group], at = P.start[group], n = P.start[group + 1] - at;
        const auto row = [&](int i) { return at + i; };
        Sums f;
        if (e < kExperts) {
            const uint8_t* w = W.down + ((size_t) e * kEmbdUnits + tile) * kHiddenUnits * Unit<DOWN>::bytes;
            run<DOWN, true, kHiddenUnits>(f, w, h, kFfShare, 0, n, lane, row);
        } else {   // a tile of the shared one has both halves' columns
            const uint8_t* w = W.shared_down + ((size_t) tile * 2 + (e - kExperts)) * kHiddenUnits * Unit<Units::Q8_0>::bytes;
            run<Units::Q8_0, true, kHiddenUnits>(f, w, h, kFfShare, 0, n, lane, row);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = 2 * t + i;
            if (c >= n) break;
            const float weight = plan.weight[at + c];
            uint16_t* const o = out + ((size_t) plan.row[at + c] * kSlots + plan.slot[at + c]) * kEmbd + tile * kUnit + g;
#pragma unroll
            for (int r = 0; r < 4; ++r) o[8 * r] = (uint16_t) granite::kernels::half_bits(__fmul_rn(f.v[r][i], weight));
        }
    }
}

}  // namespace

void expert_plan(const int32_t* ids, const float* weights, int T, const ExpertPlan& plan, void* stream) {
    static_assert(kExperts % 32 == 0 && kExperts <= 256);
    if (T < 1 || T > kChunk) throw std::runtime_error("nemotron_h expert_plan: rows");
    plan_kernel<<<1, kExperts, 0, (cudaStream_t) stream>>>(ids, weights, T, T > kRows ? kChunkPass : kPass, plan);
    check_launch("plan");
}

void experts_up(const ExpertWeights& w, const ExpertPlan& plan, int T, const Act8& x, const Act8& hidden, void* stream) {
    if (T > kRows) return experts_up_prompt(w, plan, T, x, hidden, stream);
    up_kernel<<<kUpBlocks, 32 * kParts, 0, (cudaStream_t) stream>>>(w, plan, x, hidden);
    check_launch("up");
}

void experts_down(const ExpertWeights& w, const ExpertPlan& plan, int T, const Act8& hidden, uint16_t* out, void* stream) {
    if (T > kRows) return experts_down_prompt(w, plan, T, hidden, out, stream);
    if (w.down_type == Units::Q5_1) down_kernel<Units::Q5_1><<<kDownBlocks, 32 * kDownWarps, 0, (cudaStream_t) stream>>>(w, plan, hidden, out);
    else down_kernel<Units::Q5_0><<<kDownBlocks, 32 * kDownWarps, 0, (cudaStream_t) stream>>>(w, plan, hidden, out);
    check_launch("down");
}

}  // namespace granite::models::nemotron_h
