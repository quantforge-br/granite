// src/models/nemotron_h/kernels/ssm.cu - the Mamba-2 recurrence of a card's heads (granite/models/nemotron_h/kernels.hpp), of a
// window's rows and of a prompt's by the same code, row after row in fp32: a row's bits depend on the rows before it alone.
//
// A block has half a head, 32 channels of 128 states. Four of its warps make the rows' inputs, a batch ahead: the convolutions,
// the step u = d x, the decay. The other four hold the state in registers, a warp eight channels and a lane four states of
// each, so that a row's B and C are one load each and a sum over the states crosses the warp once for the eight channels.
// The last block of a group to finish norms a window's rows in the group.
#include "units.cuh"

#include <cuda_bf16.h>

namespace granite::models::nemotron_h {
namespace {

constexpr int kBlockChannels = 32, kWarpChannels = 8, kBatch = 8;
constexpr int kSsmBlocks = kInnerShare / kBlockChannels, kGroupBlocks = kGroupWidth / kBlockChannels;
constexpr int kAtX = kInnerShare, kAtBc = 2 * kInnerShare, kAtDt = kInnerShare + kConvShare;   // of a row

__device__ __forceinline__ float silu(float x) { return __fdividef(x, 1.0f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

/// A row's inputs of a block.
struct Row {
    float4 b[32], c[32];
    float u[kBlockChannels];
    float2 out[kBlockChannels];   // D x and the gate
    float4 decay;                 // x
};

/// out = y normed in a group of row t, by a warp.
__device__ __forceinline__ void norm_row(const SsmRun& a, int t, int group) {
    const int lane = threadIdx.x & 31;
    const size_t from = (size_t) t * kInnerShare + group * kGroupWidth + 4 * lane;
    float4 v[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const float4*>(a.y + from + 128 * i);
        ss = __fmaf_rn(v[i].x, v[i].x, __fmaf_rn(v[i].y, v[i].y, __fmaf_rn(v[i].z, v[i].z, __fmaf_rn(v[i].w, v[i].w, ss))));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
    const float inv = rsqrtf(__fmaf_rn(ss, 1.0f / kGroupWidth, kNormEps));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 g = *reinterpret_cast<const float4*>(a.w.norm + group * kGroupWidth + 4 * lane + 128 * i);
        const __nv_bfloat162 p = __floats2bfloat162_rn(v[i].x * inv * g.x, v[i].y * inv * g.y), q = __floats2bfloat162_rn(v[i].z * inv * g.z, v[i].w * inv * g.w);
        *reinterpret_cast<uint2*>(a.out + from + 128 * i) = make_uint2(*reinterpret_cast<const uint32_t*>(&p), *reinterpret_cast<const uint32_t*>(&q));
    }
}

__global__ void __launch_bounds__(256) ssm_kernel(const SsmRun a) {
    __shared__ __align__(16) Row rec[2][kBatch];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h = blockIdx.x / (kSsmHeadDim / kBlockChannels), first = blockIdx.x * kBlockChannels, group = h / kGroupHeads;
    const Place at = *a.at;
    const int before = at.pos - at.state, total = before + a.T, batches = (total + kBatch - 1) / kBatch;
    // row r of the run is position at.state + r
    const auto row = [&](int r) {
        const int p = at.state + r;
        if (a.rows != nullptr && p >= at.pos) return a.rows + (size_t) (p - at.pos) * kSsmInRows;
        return a.ring + (size_t) ((p + kRing) % kRing) * kSsmInRows;
    };
    if (warp < 4) {
        float s[kWarpChannels][4];
        float4* const mine = reinterpret_cast<float4*>(a.state + (size_t) (first + kWarpChannels * warp) * kStates) + lane;
#pragma unroll
        for (int c = 0; c < kWarpChannels; ++c) {
            const float4 v = mine[32 * c];
            s[c][0] = v.x, s[c][1] = v.y, s[c][2] = v.z, s[c][3] = v.w;
        }
        const auto store = [&] {
#pragma unroll
            for (int c = 0; c < kWarpChannels; ++c) mine[32 * c] = make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
        };
        __syncthreads();
#pragma unroll 1
        for (int r = 0; r < total; ++r) {
            if (r == before && before > 0 && !a.keep) store();
            const Row& in = rec[r / kBatch & 1][r % kBatch];
            const float4 b4 = in.b[lane], c4 = in.c[lane], u0 = reinterpret_cast<const float4*>(in.u)[2 * warp], u1 = reinterpret_cast<const float4*>(in.u)[2 * warp + 1];
            const float b[4] = {b4.x, b4.y, b4.z, b4.w}, u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w}, decay = in.decay.x;
#pragma unroll
            for (int c = 0; c < kWarpChannels; ++c)
#pragma unroll
                for (int i = 0; i < 4; ++i) s[c][i] = __fmaf_rn(s[c][i], decay, __fmul_rn(u[c], b[i]));
            if (r >= before) {
                float y[kWarpChannels];
#pragma unroll
                for (int c = 0; c < kWarpChannels; ++c)
                    y[c] = __fmaf_rn(s[c][3], c4.w, __fmaf_rn(s[c][2], c4.z, __fmaf_rn(s[c][1], c4.y, __fmul_rn(s[c][0], c4.x))));
                // a lane keeps half of the channels at each step and hands the other half over: channel lane / 4 is left
#pragma unroll
                for (int n = kWarpChannels / 2, o = 16; n; n >>= 1, o >>= 1) {
                    const bool high = (lane & o) != 0;
#pragma unroll
                    for (int i = 0; i < n; ++i) {
                        const float give = high ? y[i] : y[n + i], hold = high ? y[n + i] : y[i];
                        y[i] = __fadd_rn(hold, __shfl_xor_sync(0xffffffffu, give, o));
                    }
                }
                float v = y[0];
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
                if ((lane & 3) == 0) {
                    const int c = kWarpChannels * warp + (lane >> 2);
                    const float2 o = in.out[c];
                    a.y[(size_t) (r - before) * kInnerShare + first + c] = __fmul_rn(__fadd_rn(v, o.x), o.y);
                }
            }
            if (r % kBatch == kBatch - 1 && r + 1 < total) __syncthreads();
        }
        __threadfence();   // the rows of y are there for the group's last block
        if (total > 0) __syncthreads();
        if (a.keep || a.T == 0) store();
    } else {
        // the channels a thread convolves: of B, of C, and one of x; their three inputs before a batch
        const int q = tid - 128;
        const int col[3] = {kAtBc + group * kStates + q, kAtBc + kBcShare + group * kStates + q, kAtX + first + (q < 32 ? q : 0)};
        float taps[3][kTaps], bias[3], x[3][kTaps - 1 + kBatch];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float4 w = reinterpret_cast<const float4*>(a.w.conv)[col[k] - kAtX];
            taps[k][0] = w.x, taps[k][1] = w.y, taps[k][2] = w.z, taps[k][3] = w.w;
            bias[k] = a.w.conv_bias[col[k] - kAtX];
#pragma unroll
            for (int j = 0; j < kTaps - 1; ++j) x[k][j] = row(j - (kTaps - 1))[col[k]];
        }
        const float ah = a.w.a[h], dh = a.w.d[h], db = a.w.dt_bias[h];
#pragma unroll 1
        for (int n = 0; n < batches; ++n) {
            Row* const to = rec[n & 1];
            float z[kBatch], dt[kBatch];
#pragma unroll
            for (int i = 0; i < kBatch; ++i) {
                const int r = n * kBatch + i;
                const bool on = r < total;
                const float* const from = row(on ? r : 0);
#pragma unroll
                for (int k = 0; k < 3; ++k) x[k][kTaps - 1 + i] = on ? from[col[k]] : 0.0f;
                z[i] = q < 32 && on ? from[first + q] : 0.0f;
                dt[i] = q < 33 && on ? from[kAtDt + h] : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < kBatch; ++i) {
                float v[3];
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    float t = bias[k];
#pragma unroll
                    for (int j = 0; j < kTaps; ++j) t = __fmaf_rn(taps[k][j], x[k][i + j], t);
                    v[k] = silu(t);
                }
                reinterpret_cast<float*>(to[i].b)[q] = v[0];
                reinterpret_cast<float*>(to[i].c)[q] = v[1];
                if (q < 33) {
                    const float d = softplus(__fadd_rn(dt[i], db));
                    if (q < 32) {
                        to[i].u[q] = __fmul_rn(d, v[2]);
                        to[i].out[q] = make_float2(__fmul_rn(dh, v[2]), silu(z[i]));
                    } else {
                        to[i].decay.x = expf(__fmul_rn(d, ah));
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < 3; ++k)
#pragma unroll
                for (int j = 0; j < kTaps - 1; ++j) x[k][j] = x[k][kBatch + j];
            __syncthreads();
        }
        __syncthreads();
    }
    if (a.T == 0 || a.T > kRows) return;   // a prompt's norm is norm_kernel's
    // the group's last block has all of its rows
    __shared__ int last;
    if (tid == 0) {
        last = atomicAdd(a.arrived + group, 1u) == (unsigned) kGroupBlocks - 1;
        if (last) a.arrived[group] = 0;
        __threadfence();
    }
    __syncthreads();
    if (!last) return;
#pragma unroll 1
    for (int t = warp; t < a.T; t += 8) norm_row(a, t, group);
}

// A prompt's rows are too many for a block a group: a block has a row, a warp a group.
__global__ void norm_kernel(const SsmRun a) { norm_row(a, blockIdx.x, threadIdx.x >> 5); }

__global__ void ring_kernel(const float* __restrict__ rows, int T, const Place* __restrict__ at, float* __restrict__ ring) {
    const int n = min(T, kTaps - 1), pos = at->pos;
#pragma unroll 1
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * kSsmInRows; i += gridDim.x * blockDim.x) {
        const int t = T - n + i / kSsmInRows, c = i % kSsmInRows;
        ring[(size_t) ((pos + t) % kRing) * kSsmInRows + c] = rows[(size_t) t * kSsmInRows + c];
    }
}

__global__ void history_kernel(float* __restrict__ rings, const Place* __restrict__ at, float* __restrict__ history, int layers, bool back) {
    constexpr int kKept = kTaps - 1;
    const int pos = at->pos;
#pragma unroll 1
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < layers * kKept * kSsmInRows; i += gridDim.x * blockDim.x) {
        const int row = i / kSsmInRows, layer = row / kKept, p = pos - kKept + row % kKept;
        float* const in = rings + ((size_t) layer * kRing + (p + kRing) % kRing) * kSsmInRows + i % kSsmInRows;
        if (back) *in = history[i];
        else history[i] = *in;
    }
}

}  // namespace

void ssm_run(const SsmRun& r, void* stream) {
    static_assert(sizeof(Row) % 16 == 0 && kSsmBlocks == 64 && kGroupBlocks == 16);
    ssm_kernel<<<kSsmBlocks, 256, 0, (cudaStream_t) stream>>>(r);
    check_launch("ssm");
    if (r.T <= kRows) return;
    norm_kernel<<<r.T, 32 * kGroupsShare, 0, (cudaStream_t) stream>>>(r);
    check_launch("ssm norm");
}

void ssm_ring(const float* rows, int T, const Place* at, float* ring, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(rows, T, at, ring);
    check_launch("ssm ring");
}

void ssm_history(float* rings, const Place* at, float* history, int layers, bool back, void* stream) {
    history_kernel<<<82, 256, 0, (cudaStream_t) stream>>>(rings, at, history, layers, back);
    check_launch("ssm history");
}

}  // namespace granite::models::nemotron_h
