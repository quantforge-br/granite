// src/models/mistral5/kernels/ops.cu - the wide residual, the glue between the products and the gated DeltaProduct
// (granite/models/mistral5/kernels.hpp). A block per row (or per row and head), its sums in a fixed order, so a row's bits
// do not depend on the rows beside it.
#include "granite/models/mistral5/kernels.hpp"

#include "granite/kernels/pdl.hpp"
#include "gdp_row.cuh"
#include "i8_group.cuh"
#include "ll_share.cuh"
#include <cuda_pipeline.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>

#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

namespace bk = granite::kernels;

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

// The block's sum of v (every thread gets it), in a fixed order.
__device__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

// The table may sit in host memory (a read there is one round trip over the bus), so a thread issues all its row's loads
// before its first store, kUnroll values at a time.
__global__ void __launch_bounds__(kThreads) embed_streams_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                                  int width, int copies, float* __restrict__ out) {
    constexpr int kUnroll = 12;
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    float* o = out + (size_t) r * copies * width;
    for (int base = 0; base < width; base += kThreads * kUnroll) {
        uint16_t b[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            b[u] = i < width ? row[i] : (uint16_t) 0;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            if (i < width) {
                const float v = __uint_as_float((uint32_t) b[u] << 16);
                for (int s = 0; s < copies; ++s) o[(size_t) s * width + i] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads) replicate_kernel(const float* __restrict__ x, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    float* o = out + (size_t) r * kStreams * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = x[(size_t) r * width + i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) o[(size_t) s * width + i] = v;
    }
}

// A lane's four values of a group of 128, `at` the first's place: as they are, rounded to BF16, as int8.
__device__ __forceinline__ void put_group(const float (&v)[4], int64_t at, float* y, uint16_t* yb, const I8Rows& yi) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (y) y[at + k] = v[k];
        if (yb) yb[at + k] = __bfloat16_as_ushort(__float2bfloat16_rn(v[k]));
    }
    if (yi.q) i8_group(v, threadIdx.x & 31, yi.q + at / 128 * 32, yi.s + at / 128);
}

// A warp a group of 128 values.
__global__ void relu2_kernel(const float* __restrict__ x, float* __restrict__ y, uint16_t* __restrict__ yb, const I8Rows yi, int64_t n,
                             float cap) {
    bk::pdl_wait();
    for (int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += (int64_t) gridDim.x * blockDim.x * 4) {
        float v[4];
        load4(v, x + i);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float r = fmaxf(cap * tanhf(v[k] / cap), 0.0f);
            v[k] = r * r;
        }
        put_group(v, i, y, yb, yi);
    }
}

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int64_t n) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = a[i] + b[i];
}

__global__ void bf16_lo_kernel(const float* __restrict__ x, uint16_t* __restrict__ hl, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float hi = __uint_as_float((uint32_t) hl[i] << 16);
        hl[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i] - hi));
    }
}

constexpr int kMaxSlots = 16;   // latent_sum's slots a row at most

// A lane's four values from i on of row r's weighted sum. The slots' loads are unrolled, so they are in flight together;
// the sum keeps its slot order.
__device__ __forceinline__ void slot_sum(const float* __restrict__ e, const float* __restrict__ w, int r, int k, int width, int i,
                                         float (&v)[4]) {
    float wj[kMaxSlots], ev[kMaxSlots][4];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) {
        wj[j] = 0.f;
        if (j < k) wj[j] = w[(size_t) r * k + j], load4(ev[j], e + ((size_t) r * k + j) * width + i);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        v[c] = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v[c] = fmaf(wj[j], ev[j][c], v[c]);
    }
}
__global__ void __launch_bounds__(kThreads) latent_sum_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                               int k, int width, float* __restrict__ out) {
    bk::pdl_wait();
    const int i = 4 * threadIdx.x;
    float v[4];
    slot_sum(e, w, blockIdx.x, k, width, i, v);
    *reinterpret_cast<float4*>(out + (size_t) blockIdx.x * width + i) = make_float4(v[0], v[1], v[2], v[3]);
}
// A block a row, a warp a group of 128 values; WINDOW: x are the experts' rows, else their sums.
template <bool WINDOW>
__global__ void __launch_bounds__(kThreads) latent_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, int k, int width,
                                                                const LlShare share, const float* __restrict__ norm, float eps,
                                                                uint16_t* __restrict__ out) {
    __shared__ float part[kThreads / 32];
    const int r = blockIdx.x, i = 4 * threadIdx.x;
    const size_t at = (size_t) r * width + i;
    float v[4], ss = 0.f;
    if constexpr (WINDOW) {
        slot_sum(x, w, r, k, width, i, v);
        add_share(v, share, at);
    } else load4(v, x + at);
#pragma unroll
    for (int c = 0; c < 4; ++c) ss = fmaf(v[c], v[c], ss);
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    for (int g = 0; g < width / 128; ++g) t += part[g];
    const float inv = rsqrtf(t / (float) width + eps);
#pragma unroll
    for (int c = 0; c < 4; ++c) out[at + c] = __bfloat16_as_ushort(__float2bfloat16_rn(v[c] * inv * norm[i + c]));
}

__global__ void __launch_bounds__(kThreads) mtp_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                                                               const float* __restrict__ we, const float* __restrict__ wh,
                                                               float eps, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    const float* er = e + (size_t) r * width;
    const float* hr = h + (size_t) r * width;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        se += er[i] * er[i];
        sh += hr[i] * hr[i];
    }
    const float ie = 1.0f / sqrtf(block_sum(se) / (float) width + eps);
    const float ih = 1.0f / sqrtf(block_sum(sh) / (float) width + eps);
    float* o = out + (size_t) r * 2 * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        o[i] = er[i] * ie * we[i];
        o[width + i] = hr[i] * ih * wh[i];
    }
}

// ---- the DeltaProduct

__global__ void gdp_conv_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                const float* __restrict__ state, int rows, int cols, int taps, float* __restrict__ out,
                                float* __restrict__ in_copy) {
    bk::pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols) return;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int t = r - (taps - 1) + j;   // the input j taps back
        const float x = t >= 0 ? proj[(size_t) t * ld + c] : state[(size_t) (taps - 1 + t) * cols + c];
        acc += w[(size_t) c * taps + j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) r * cols + c] = x;
    }
    out[(size_t) r * cols + c] = gdp_silu(acc);
}

// Thread per (channel, layer): the layer's last taps - 1 inputs after `rows` more rows (before the call: the state's).
__global__ void gdp_conv_commit_kernel(const float* __restrict__ in, int64_t ld, int64_t in_stride, float* __restrict__ state,
                                       int64_t state_stride, int rows, int cols, int taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const float* src = in + (size_t) blockIdx.y * in_stride;
    float* st = state + (size_t) blockIdx.y * state_stride;
    float keep[8];
    const int n = taps - 1;
    for (int i = 0; i < n; ++i) {   // the inputs at rows - n + i (before the call: the state's)
        const int t = rows - n + i;
        keep[i] = t >= 0 ? src[(size_t) t * ld + c] : st[(size_t) (n + t) * cols + c];
    }
    for (int i = 0; i < n; ++i) st[(size_t) i * cols + c] = keep[i];
}

// A row's DeltaProduct inputs made ready for the scan, in place: each head's q and each step's k L2-normed (a warp a
// vector, 4 values a lane, the reduction order the scan's own norms had), the decay input to the decay and the step
// inputs to their betas.
constexpr int kPrepThreads = 256;
__global__ void __launch_bounds__(kPrepThreads) gdp_prep_kernel(float* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab,
                                                                const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                int heads, int n) {
    bk::pdl_wait();
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qc = heads * kGdpK, kc = heads * n * kGdpK, cols = qc + kc + heads * n * kGdpV;
    float* cr = conv + (size_t) r * cols;
    for (int vec = warp; vec < heads * (1 + n); vec += kPrepThreads / 32) {   // q of each head, then k of each (head, step)
        float* x = cr + (size_t) vec * kGdpK;
        float v[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            ss += v[i] * v[i];
        }
        const float inv = gdp_unit(warp_sum(ss));
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane + 32 * i] = v[i] * inv;
    }
    float* abr = ab + (size_t) r * ld_ab;
    for (int i = threadIdx.x; i < heads * (1 + n); i += kPrepThreads) {
        const float x = abr[i];
        abr[i] = i < heads ? gdp_decay(x, a_log[i], dt_bias[i]) : gdp_beta(x);
    }
}

// gdp_conv and gdp_prep of a window's rows in one launch: a block a 128-column vector of a row (its channels' convolution;
// a q or k vector then L2-normed by warp 0 in gdp_prep's lane order, so the bits are the two calls'), the row's last
// block its decay and betas.
// Row r of a window (proj, state, out, in_copy and ab its own; the raw decay inputs and betas at ab_in, prepared into
// ab): the block's vector `vec`.
constexpr int kMaxTaps = 9;   // gdp_conv's taps at most

// The block's channel's taps (vector `vec`, thread t its column): weights, read before pdl_wait.
__device__ __forceinline__ void conv_taps(const float* __restrict__ w, int cols, int taps, int vec, float (&wt)[kMaxTaps]) {
    const int c = vec * kGdpK + threadIdx.x;
#pragma unroll
    for (int j = 0; j < kMaxTaps; ++j) wt[j] = j < taps && c < cols ? w[(size_t) c * taps + j] : 0.f;
}

__device__ __forceinline__ void conv_prep_row(const float* __restrict__ proj, int64_t ld, const float (&wt)[kMaxTaps],
                                              const float* __restrict__ state, int cols, int taps, float* __restrict__ out,
                                              float* __restrict__ in_copy, const float* ab_in, float* ab, int64_t ld_ab,
                                              const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads,
                                              int n, int r, int vec, float* v) {
    const int t = threadIdx.x;
    const int nvec = cols / kGdpK;
    if (vec == nvec) {   // the decay and the betas
        const float* abi = ab_in + (size_t) r * ld_ab;
        float* abr = ab + (size_t) r * ld_ab;
        for (int i = t; i < heads * (1 + n); i += kGdpK) {
            const float x = abi[i];
            abr[i] = i < heads ? gdp_decay(x, a_log[i], dt_bias[i]) : gdp_beta(x);
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int tt = r - (taps - 1) + j;
        const float x = tt >= 0 ? proj[(size_t) tt * ld + c] : state[(size_t) (taps - 1 + tt) * cols + c];
        acc += wt[j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) r * cols + c] = x;
    }
    float y = gdp_silu(acc);
    if (vec < heads * (1 + n)) {   // q of each head, then k of each (head, step): L2-normed
        v[t] = y;
        __syncthreads();
        if (t < 32) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
            ss = warp_sum(ss);
            if (t == 0) v[0] = gdp_unit(ss);   // after every lane has read v
        }
        __syncthreads();
        y = y * v[0];
    }
    out[(size_t) r * cols + c] = y;
}

__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_kernel(const float* __restrict__ proj, int64_t ld,
                                                              const float* __restrict__ w, const float* __restrict__ state,
                                                              int cols, int taps, float* __restrict__ out,
                                                              float* __restrict__ in_copy, float* __restrict__ ab,
                                                              int64_t ld_ab, const float* __restrict__ a_log,
                                                              const float* __restrict__ dt_bias, int heads, int n) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    conv_prep_row(proj, ld, wt, state, cols, taps, out, in_copy, ab, ab, ld_ab, a_log, dt_bias, heads, n, blockIdx.y, blockIdx.x, v);
}

// gdp_conv_prep for a prompt chunk: a block a 128-column vector of kConvRows consecutive rows, the convolution's taps
// sliding in registers (a window's row loads taps - 1 inputs the row before loaded too), the same sums and norms as
// conv_prep_row's (the bits of gdp_conv_prep_kernel).
constexpr int kConvRows = 8;
constexpr int kConvRowsFrom = 256;   // rows from which gdp_conv_prep runs kConvRows rows a block
template <int TAPS>
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_rows_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                                                   const float* __restrict__ state, int cols, float* __restrict__ out,
                                                                   float* __restrict__ in_copy, float* __restrict__ ab, int64_t ld_ab,
                                                                   const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                   int heads, int n, int rows) {
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    __shared__ float inv_s;
    const int t = threadIdx.x, vec = blockIdx.x, nvec = cols / kGdpK;
    const int r0 = blockIdx.y * kConvRows, r1 = min(r0 + kConvRows, rows);
    if (vec == nvec) {   // the decays and the betas
        for (int r = r0; r < r1; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = t; i < heads * (1 + n); i += kGdpK) {
                const float x = abr[i];
                abr[i] = i < heads ? gdp_decay(x, a_log[i], dt_bias[i]) : gdp_beta(x);
            }
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float wt[TAPS], xs[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; ++j) wt[j] = w[(size_t) c * TAPS + j];
#pragma unroll
    for (int j = 0; j < TAPS - 1; ++j) {
        const int tt = r0 - (TAPS - 1) + j;
        xs[j] = tt >= 0 ? proj[(size_t) tt * ld + c] : state[(size_t) (TAPS - 1 + tt) * cols + c];
    }
    const bool norm = vec < heads * (1 + n);   // q of each head, then k of each (head, step): L2-normed
    for (int r = r0; r < r1; ++r) {
        xs[TAPS - 1] = proj[(size_t) r * ld + c];
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) acc += wt[j] * xs[j];
        if (in_copy) in_copy[(size_t) r * cols + c] = xs[TAPS - 1];
#pragma unroll
        for (int j = 0; j < TAPS - 1; ++j) xs[j] = xs[j + 1];
        float y = gdp_silu(acc);
        if (norm) {
            v[t] = y;
            __syncthreads();
            if (t < 32) {
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
                ss = warp_sum(ss);
                if (t == 0) inv_s = gdp_unit(ss);
            }
            __syncthreads();
            y = y * inv_s;
        }
        out[(size_t) r * cols + c] = y;
    }
}

// A batch window's rows, each segment's on its own session's state and records (layer offsets `off`): a block resolves
// its row's segment, then runs the row as its own window's.
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_segs_kernel(const float* __restrict__ proj, int64_t ld,
                                                                   const float* __restrict__ w, int cols, int taps,
                                                                   const float* __restrict__ ab_in, int64_t ld_ab,
                                                                   const float* __restrict__ a_log,
                                                                   const float* __restrict__ dt_bias, int heads, int n,
                                                                   const GdpSeg* __restrict__ segs, int nseg, GdpOff off) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    const int rg = blockIdx.y;
    int k = 0;
    while (k + 1 < nseg && rg >= segs[k + 1].row0) ++k;
    const GdpSeg sg = segs[k];
    conv_prep_row(proj + (size_t) sg.row0 * ld, ld, wt, sg.conv_state + off.conv_state, cols, taps, sg.rec_conv + off.rec,
                  sg.rec_in + off.rec, ab_in + (size_t) sg.row0 * ld_ab, sg.rec_ab + off.ab, ld_ab, a_log, dt_bias, heads, n,
                  rg - sg.row0, blockIdx.x, v);
}

// The scan: a block takes eight value rows of one head's state, and the rows of the chunk in order. Its threads share a head, so
// the records are read once for all of them: the next rows' are on their way while the block scans the ones it has staged.
template <int N>
__device__ __forceinline__ void scan_rows(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                                          const float* __restrict__ state, float* __restrict__ state_out, int rows, int heads,
                                          float* __restrict__ out) {
    constexpr int kStage = 8;   // rows staged at once
    constexpr int kLoads = kStage * (1 + N) * kGdpK / 4 / kScanThreads, kRest = kScanRows * N + N + 1;   // v, betas and decay
    constexpr int kSmall = (kStage * kRest + kScanThreads - 1) / kScanThreads;
    __shared__ __align__(16) char s_mem[kStage * sizeof(GdpRec<N>)];
    GdpRec<N>* const s_rec = reinterpret_cast<GdpRec<N>*>(s_mem);
    const int tid = threadIdx.x, part = tid % 8, v = tid / 8;
    const int h = blockIdx.x * kScanRows / kGdpV, v0 = blockIdx.x * kScanRows % kGdpV;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK, cols = qc + kc + heads * N * kGdpV;
    const size_t at = ((size_t) h * kGdpV + v0 + v) * kGdpK;
    alignas(16) float s[kScanPart];
#pragma unroll
    for (int i = 0; i < kScanPart; i += 4) *reinterpret_cast<float4*>(s + i) = *reinterpret_cast<const float4*>(state + at + gdp_at(part, i));
    // the next rows' records, on their way while the block scans the ones before
    float4 vectors[kLoads];
    float rest[kSmall];
    const auto fetch = [&](int r0) {
#pragma unroll
        for (int k = 0; k < kLoads; ++k) {
            const int e = tid + kScanThreads * k, r = r0 + e / ((1 + N) * kGdpK / 4), x = e % ((1 + N) * kGdpK / 4) * 4;
            if (r < rows) vectors[k] = *reinterpret_cast<const float4*>(conv + (size_t) r * cols + (x < kGdpK ? h * kGdpK + x : qc + h * N * kGdpK + x - kGdpK));
        }
#pragma unroll
        for (int k = 0; k < kSmall; ++k) {
            const int e = tid + kScanThreads * k, r = r0 + e / kRest, x = e % kRest, j = x / kScanRows;
            if (r >= rows || e >= kStage * kRest) continue;
            const float* const cr = conv + (size_t) r * cols + qc + kc;
            const float* const abr = ab + (size_t) r * ld_ab;
            rest[k] = j < N ? cr[((size_t) h * N + j) * kGdpV + v0 + x % kScanRows] : abr[x < kRest - 1 ? heads + h * N + x - kScanRows * N : h];
        }
    };
    fetch(0);
    for (int r0 = 0; r0 < rows; r0 += kStage) {
        if (r0) __syncthreads();
#pragma unroll
        for (int k = 0; k < kLoads; ++k) {
            const int e = tid + kScanThreads * k, x = e % ((1 + N) * kGdpK / 4) * 4;
            *reinterpret_cast<float4*>(s_rec[e / ((1 + N) * kGdpK / 4)].qk[x / kGdpK] + x % kGdpK) = vectors[k];
        }
#pragma unroll
        for (int k = 0; k < kSmall; ++k) {
            const int e = tid + kScanThreads * k, x = e % kRest, j = x / kScanRows;
            if (e >= kStage * kRest) continue;
            GdpRec<N>& rec = s_rec[e / kRest];
            if (j < N) reinterpret_cast<float*>(rec.v)[4 * (x % kScanRows) + j] = rest[k];
            else if (x < kRest - 1) reinterpret_cast<float*>(&rec.beta)[x - kScanRows * N] = rest[k];
            else rec.decay.x = rest[k];
        }
        fetch(r0 + kStage);
        __syncthreads();
        static_assert(kStage == kScanRows);
        gdp_pairs(s_rec[v], part);
        __syncthreads();
        const int end = min(rows, r0 + kStage);
        for (int r = r0; r < end; ++r) {
            const float o = gdp_step<N>(s_rec[r - r0], part, v, s);
            if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v0 + v] = o;
        }
    }
#pragma unroll
    for (int i = 0; i < kScanPart; i += 4) *reinterpret_cast<float4*>(state_out + at + gdp_at(part, i)) = *reinterpret_cast<const float4*>(s + i);
}

template <int N>
__global__ void __launch_bounds__(kScanThreads) gdp_scan_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                                   int64_t ld_ab, const float* __restrict__ state,
                                                                   float* __restrict__ state_out, int rows, int heads,
                                                                   float* __restrict__ out) {
    bk::pdl_wait();
    scan_rows<N>(conv, ab, ld_ab, state, state_out, rows, heads, out);
}

// A batch window's segments (blockIdx.y), each its rows on its own session's records and state as its own window's.
template <int N>
__global__ void __launch_bounds__(kScanThreads) gdp_scan_segs_kernel(int64_t ld_ab, int heads, float* __restrict__ out,
                                                                        const GdpSeg* __restrict__ segs, GdpOff off) {
    bk::pdl_wait();
    const GdpSeg sg = segs[blockIdx.y];
    scan_rows<N>(sg.rec_conv + off.rec, sg.rec_ab + off.ab, ld_ab, sg.state + off.state, sg.state_win + off.state, sg.rows,
                 heads, out + (size_t) sg.row0 * heads * kGdpV);
}


// A block a row, a warp two heads, sixteen lanes each.
__global__ void gdp_gate_norm_kernel(const float* __restrict__ x, const float* __restrict__ gate, int64_t ld,
                                     const float* __restrict__ w, float eps, int heads, float* __restrict__ y,
                                     uint16_t* __restrict__ yb, const I8Rows yi) {
    const int i = threadIdx.x * 4;
    float xs[4], gs[4], ws[4], t[4], ss = 0.f;
    load4(ws, w + i);   // the norm's weights, read before the wait
    bk::pdl_wait();
    const int64_t at = (int64_t) blockIdx.x * heads * kGdpV + i;
    load4(xs, x + at);
    load4(gs, gate + blockIdx.x * ld + i);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        t[k] = xs[k] * (gs[k] / (1.0f + expf(-gs[k])));
        ss += t[k] * t[k];
    }
#pragma unroll
    for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = 1.0f / sqrtf(ss / (float) kGdpV + eps);
#pragma unroll
    for (int k = 0; k < 4; ++k) t[k] = t[k] * inv * ws[k];
    put_group(t, at, y, yb, yi);
}

unsigned elems_grid(int64_t n) { return (unsigned) std::min<int64_t>((n + 255) / 256, 65535); }

}  // namespace

void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, kStreams, streams);
    check("embed_streams");
}

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, 1, out);
    check("embed_rows");
}

void replicate_streams(const float* x, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    replicate_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, width, streams);
    check("replicate_streams");
}

__global__ void share_half_kernel(const float4* __restrict__ y, uint2* __restrict__ half, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n4; i += (int64_t) gridDim.x * 256) half[i] = bk::half_words(y[i]);
}
__global__ void share_add_kernel(float4* __restrict__ y, const uint2* __restrict__ other, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n4; i += (int64_t) gridDim.x * 256) {
        const float4 a = bk::half_values(bk::half_words(y[i])), b = bk::half_values(__ldcg(other + i));
        y[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}
void share_half(const float* y, uint16_t* half, int64_t n, void* stream) {
    share_half_kernel<<<656, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(y), reinterpret_cast<uint2*>(half), n / 4);
    check("share_half");
}
void share_add(float* y, const uint16_t* other, int64_t n, void* stream) {
    share_add_kernel<<<656, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<float4*>(y), reinterpret_cast<const uint2*>(other), n / 4);
    check("share_add");
}
void relu2(const float* x, float* y, uint16_t* yb, const I8Rows& yi, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    if (n % 128) throw std::runtime_error("mistral5 relu2: groups of 128 values");
    bk::launch_pdl(relu2_kernel, dim3(elems_grid((n + 3) / 4)), dim3(256), 0, (cudaStream_t) stream, x, y, yb, yi, n, cap);
    check("relu2");
}

void latent_sum(const float* e, const float* w, int rows, int k, int width, float* out, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_sum: more than 16 slots a row");
    if (width % 128 || width > 4 * kThreads) throw std::runtime_error("mistral5 latent_sum: the rows' width");
    bk::launch_pdl(latent_sum_kernel, dim3(rows), dim3(width / 4), 0, (cudaStream_t) stream, e, w, k, width, out);
    check("latent_sum");
}

void latent_norm(const float* x, const float* norm, float eps, int rows, int width, uint16_t* out, void* stream) {
    if (rows <= 0) return;
    if (width % 128 || width > 4 * kThreads) throw std::runtime_error("mistral5 latent_norm: the rows' width");
    bk::launch_pdl(latent_norm_kernel<false>, dim3(rows), dim3(width / 4), 0, (cudaStream_t) stream, x, nullptr, 0, width, LlShare{},
                   norm, eps, out);
    check("latent_norm");
}

void latent_norm_window(const float* e, const float* w, int rows, int k, int width, const LlShare& share, const float* norm,
                        float eps, uint16_t* out, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots || rows > kRows || width % 128 || width > 4 * kThreads)
        throw std::runtime_error("mistral5 latent_norm_window: the rows, their slots or their width");
    bk::launch_pdl(latent_norm_kernel<true>, dim3(rows), dim3(width / 4), 0, (cudaStream_t) stream, e, w, k, width, share, norm, eps,
                   out);
    check("latent_norm_window");
}

void bf16_lo(const float* x, uint16_t* hi_lo, int64_t n, void* stream) {
    if (n <= 0) return;
    bf16_lo_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, hi_lo, n);
    check("bf16_lo");
}

void add(const float* a, const float* b, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(add_kernel, dim3(elems_grid(n)), dim3(256), 0, (cudaStream_t) stream, a, b, y, n);
    check("add");
}

void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream) {
    if (rows <= 0) return;
    mtp_concat_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, h, we, wh, eps, width, out);
    check("mtp_concat");
}

void gdp_conv(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s, float* out,
              float* in_copy, void* stream) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_kernel, dim3((unsigned) ((cols + 255) / 256), (unsigned) rows), dim3(256), 0,
        (cudaStream_t) stream, proj, ld, w, state, rows, cols, s.conv, out, in_copy);
    check("gdp_conv");
}

void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream) {
    if (rows <= 0 || layers <= 0) return;
    const int cols = s.conv_cols();
    gdp_conv_commit_kernel<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) layers), 256, 0, (cudaStream_t) stream>>>(
        in, ld, in_stride, state, (int64_t) (s.conv - 1) * cols, rows, cols, s.conv);
    check("gdp_conv_commit");
}

void gdp_conv_prep(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                   float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                   void* stream) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    if (rows >= kConvRowsFrom) {   // a prompt chunk's rows: a block a vector of kConvRows rows, the same bits
        const dim3 grid((unsigned) (cols / kGdpK + 1), (unsigned) ((rows + kConvRows - 1) / kConvRows));
        const auto go = [&](auto kernel) {
            bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, (cudaStream_t) stream, proj, ld, w, state, cols, out, in_copy, ab, ld_ab, a_log,
                           dt_bias, s.heads, s.n, rows);
        };
        switch (s.conv) {
        case 2: go(gdp_conv_prep_rows_kernel<2>); break;
        case 3: go(gdp_conv_prep_rows_kernel<3>); break;
        case 4: go(gdp_conv_prep_rows_kernel<4>); break;
        case 5: go(gdp_conv_prep_rows_kernel<5>); break;
        case 6: go(gdp_conv_prep_rows_kernel<6>); break;
        case 7: go(gdp_conv_prep_rows_kernel<7>); break;
        case 8: go(gdp_conv_prep_rows_kernel<8>); break;
        default: go(gdp_conv_prep_rows_kernel<9>); break;
        }
    } else {
        bk::launch_pdl(gdp_conv_prep_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                       (cudaStream_t) stream, proj, ld, w, state, cols, s.conv, out, in_copy, ab, ld_ab, a_log, dt_bias,
                       s.heads, s.n);
    }
    check("gdp_conv_prep");
}

void gdp_conv_prep_segs(const float* proj, int64_t ld, const float* w, int rows, const GdpShape& s, const float* ab_in,
                        int64_t ld_ab, const float* a_log, const float* dt_bias, const GdpSeg* segs, int nseg, const GdpOff& off,
                        void* stream) {
    if (rows <= 0 || nseg <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_prep_segs_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                   (cudaStream_t) stream, proj, ld, w, cols, s.conv, ab_in, ld_ab, a_log, dt_bias, s.heads, s.n, segs, nseg, off);
    check("gdp_conv_prep_segs");
}

void gdp_scan_segs(int64_t ld_ab, const GdpShape& s, float* out, const GdpSeg* segs, int nseg, const GdpOff& off, void* stream) {
    if (nseg <= 0) return;
    const dim3 grid((unsigned) (s.heads * kGdpV / kScanRows), (unsigned) nseg);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_scan_segs_kernel<1>, grid, dim3(kScanThreads), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 2: bk::launch_pdl(gdp_scan_segs_kernel<2>, grid, dim3(kScanThreads), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 3: bk::launch_pdl(gdp_scan_segs_kernel<3>, grid, dim3(kScanThreads), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 4: bk::launch_pdl(gdp_scan_segs_kernel<4>, grid, dim3(kScanThreads), 0, st, ld_ab, s.heads, out, segs, off); break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan_segs");
}

void gdp_prep(float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s,
              void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_prep_kernel, dim3(rows), dim3(kPrepThreads), 0, (cudaStream_t) stream, conv, ab, ld_ab, a_log,
        dt_bias, s.heads, s.n);
    check("gdp_prep");
}

void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
              const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) (s.heads * kGdpV / kScanRows));
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1:
        bk::launch_pdl(gdp_scan_kernel<1>, grid, dim3(kScanThreads), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 2:
        bk::launch_pdl(gdp_scan_kernel<2>, grid, dim3(kScanThreads), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 3:
        bk::launch_pdl(gdp_scan_kernel<3>, grid, dim3(kScanThreads), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 4:
        bk::launch_pdl(gdp_scan_kernel<4>, grid, dim3(kScanThreads), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan");
}


void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, uint16_t* yb, const I8Rows& yi, void* stream) {
    if (rows <= 0) return;
    if (s.heads % 2 || s.heads > 64) throw std::runtime_error("mistral5 gdp_gate_norm: heads");
    bk::launch_pdl(gdp_gate_norm_kernel, dim3((unsigned) rows), dim3(16 * s.heads), 0, (cudaStream_t) stream, x, gate, ld, w, eps,
                   s.heads, y, yb, yi);
    check("gdp_gate_norm");
}

}  // namespace granite::models::mistral5
