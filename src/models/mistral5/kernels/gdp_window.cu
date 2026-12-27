// src/models/mistral5/kernels/gdp_window.cu - the DeltaProduct of a window's rows in one launch (gdp_window in
// include/granite/models/mistral5/kernels.hpp).
//
// A block is V of a head's value rows: it makes the head's q and k and its own rows' v of every row (convolution, SiLU,
// norm), the decays and the betas, then the warps of its value rows scan the rows in order. The states it reads and those it
// writes are apart, so no block waits for another to be done with them.
#include "gdp_row.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

constexpr int kWindowThreads = 256;

template <int N, int TAPS, int V>
__global__ void __launch_bounds__(kWindowThreads) gdp_window_kernel(const GdpWindow a) {
    constexpr int kSlots = 3, kQk = (1 + N) * kGdpK, kBack = TAPS - 1;   // a thread's channels, q's and the k's
    static_assert(kQk == 2 * kWindowThreads && V * N <= kWindowThreads, "q and the k two channels a thread, the block's v one more");
    static_assert(8 * V <= kWindowThreads, "eight threads a value row");
    extern __shared__ __align__(16) char smem[];
    using Rec = GdpRec<N, V>;
    Rec* const rec = reinterpret_cast<Rec*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, y = blockIdx.y;
    const int gw = blockIdx.x * V, h = gw / kGdpV, v0 = gw % kGdpV, H = a.heads;
    const int qc = H * kGdpK, kc = qc * N, cols = qc + kc + H * N * kGdpV;
    GdpLayer L = a.layer[0];
    if (gridDim.y > 1)   // by constant places, which stay in the parameters' own memory
#pragma unroll
        for (int l = 1; l < kGdpLayers; ++l)
            if (l == y) L = a.layer[l];
    const int part = tid % 8, v = tid / 8;
    const bool scans = v < V;
    const size_t at = (((size_t) y * H + h) * kGdpV + v0 + v) * kGdpK;
    alignas(16) float s[kScanPart];
#pragma unroll
    for (int i = 0; i < kScanPart; i += 4)
        *reinterpret_cast<float4*>(s + i) = scans ? *reinterpret_cast<const float4*>(a.state + at + gdp_at(part, i)) : make_float4(0.f, 0.f, 0.f, 0.f);
    // the channels: their inputs from the history on, their taps
    const float* const in = a.in + (size_t) y * a.in_stride;
    const float* const hist = a.hist + (size_t) y * kBack * cols;
    int col[kSlots];
    float x[kSlots][kBack + kRows], taps[kSlots][TAPS];
#pragma unroll
    for (int k = 0; k < kSlots; ++k) {
        const int e = tid + kWindowThreads * k, vec = e / kGdpK, step = (e - kQk) / V;
        if (k == kSlots - 1) col[k] = tid < V * N ? qc + kc + (h * N + step) * kGdpV + v0 + e % V : -1;
        else col[k] = (vec ? qc + (h * N + vec - 1) * kGdpK : h * kGdpK) + e % kGdpK;
        const bool on = col[k] >= 0;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) taps[k][j] = on ? L.conv[(size_t) col[k] * TAPS + j] : 0.f;
#pragma unroll
        for (int t = 0; t < kBack; ++t) x[k][t] = on ? hist[(size_t) t * cols + col[k]] : 0.f;
#pragma unroll
        for (int r = 0; r < kRows; ++r) x[k][kBack + r] = on && r < a.rows ? in[(size_t) r * a.ld + col[k]] : 0.f;
    }
    if (tid < a.rows * (1 + N)) {
        const int r = tid / (1 + N), j = tid % (1 + N);
        const float g = a.ab[(size_t) y * a.ab_stride + (size_t) r * a.ld_ab + (j ? H + h * N + j - 1 : h)];
        if (j) reinterpret_cast<float*>(&rec[r].beta)[j - 1] = gdp_beta(g);
        else rec[r].decay.x = gdp_decay(g, L.a_log[h], L.dt_bias[h]);
    }
#pragma unroll
    for (int k = 0; k < kSlots; ++k) {
        if (col[k] < 0) continue;
        const int e = tid + kWindowThreads * k;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {   // the taps' inputs slide to the first places of x
            if (r >= a.rows) break;
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < TAPS; ++j) acc += taps[k][j] * (j < kBack ? x[k][j] : x[k][kBack + r]);
#pragma unroll
            for (int j = 0; j < kBack; ++j) x[k][j] = j + 1 < kBack ? x[k][j + 1] : x[k][kBack + r];
            float* const to = k == kSlots - 1 ? reinterpret_cast<float*>(rec[r].v) + 4 * (e % V) + (e - kQk) / V
                                              : rec[r].qk[e / kGdpK] + e % kGdpK;
            *to = gdp_silu(acc);
        }
        if (k == kSlots - 1 || v0 == 0)   // q's and the k's histories are the head's first block's to write
#pragma unroll
            for (int t = 0; t < kBack; ++t) a.hist_out[((size_t) y * kBack + t) * cols + col[k]] = x[k][t];
    }
    __syncthreads();
    for (int p = w; p < a.rows * (1 + N); p += kWindowThreads / 32) {   // q and the k to norm 1
        float* const u = rec[p / (1 + N)].qk[p % (1 + N)] + lane;
        float x[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = u[32 * i], ss += x[i] * x[i];
        const float inv = gdp_unit(warp_sum(ss));
#pragma unroll
        for (int i = 0; i < 4; ++i) u[32 * i] = x[i] * inv;
    }
    __syncthreads();
    static_assert(kWindowThreads / 8 >= kRows);
    gdp_pairs(rec[v < a.rows ? v : 0], part, v < a.rows);   // by every lane: the sums cross the warp
    __syncthreads();
    if (!scans) return;
    for (int r = 0; r < a.rows; ++r) {
        const float o = gdp_step<N>(rec[r], part, v, s);
        if (part == 0 && a.out) a.out[((size_t) r * H + h) * kGdpV + v0 + v] = o;
    }
#pragma unroll
    for (int i = 0; i < kScanPart; i += 4) *reinterpret_cast<float4*>(a.state_out + at + gdp_at(part, i)) = *reinterpret_cast<const float4*>(s + i);
}

}  // namespace

void gdp_window(const GdpWindow& a, int layers, const GdpShape& s, void* stream) {
    if (a.rows <= 0 || layers <= 0) return;
    if (s.n != 3 || s.conv != 4) throw std::runtime_error("mistral5 gdp_window: 3 Householder steps and 4 taps");
    if (a.rows > kRows || layers > kGdpLayers || a.heads != s.heads || (a.out && layers > 1))
        throw std::runtime_error("mistral5 gdp_window: a window's rows, the model's layers, one layer's outputs");
    const auto launch = [&]<int V>() {
        gdp_window_kernel<3, 4, V><<<dim3(s.heads * kGdpV / V, layers), kWindowThreads, a.rows * sizeof(GdpRec<3, V>), (cudaStream_t) stream>>>(a);
    };
    if (layers == 1) launch.operator()<16>();
    else launch.operator()<32>();   // every layer's blocks: fewer of them
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 gdp_window: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::mistral5
