// src/models/qwen4exp/kernels/f16_gemm.cu - the prompt path's FP16 products (f16_gemm.hpp): BM x BN output tiles, K in
// stages of 64 through two shared-memory buffers, one MMA a k step. The blocks walk the grid in groups of neighbouring
// tiles, so the rows and the weights of a group come from memory once and from the L2 after that.
#include "granite/models/qwen4exp/kernels/f16_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp::kernels {
namespace {

constexpr int BK = 64;            // values of K a stage
constexpr int ROW = BK * 2;       // bytes of a shared row
constexpr int kTopExponent = 14;  // of a row's largest value in FP16: one more could round past FP16's largest

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void ldsm4(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// the place of 16-byte piece p of a shared row: the pieces an ldmatrix reads from eight neighbouring rows sit in eight
// bank groups
__device__ __forceinline__ int piece(int row, int p) { return row * ROW + 16 * (p ^ (row & 7)); }

struct Args {
    const uint16_t* x;
    const float* xs;      // or null
    const uint16_t* w;
    const float* ws;
    F16Out o[2];
    int T, K, n;          // n: the columns of both outputs
    int rows, cols;       // tiles
    int gr, gc;           // tiles a group
};

template <int BM_, int BN_, int WM_, int WN_, int GR_, int GC_>
struct Cfg {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, GR = GR_, GC = GC_;
    static constexpr int NT = 32 * WM * WN, MT = BM / WM / 16, NC = BN / WN / 8;
    static constexpr int STAGE = (BM + BN) * ROW, SMEM = 2 * STAGE;
    static_assert(NC % 2 == 0 && BM * 8 % NT == 0 && BN * 8 % NT == 0 && SMEM <= 99 * 1024);
};
using Wide = Cfg<256, 128, 4, 2, 4, 10>;    // many columns over many rows
using Mid = Cfg<128, 64, 2, 2, 4, 8>;
using Narrow = Cfg<128, 32, 4, 1, 8, 1>;    // at most 32 columns

template <class C>
__global__ void __launch_bounds__(C::NT) gemm_kernel(const __grid_constant__ Args a) {
    extern __shared__ __align__(128) uint8_t raw[];
    // the block's tile: bands of gr row tiles, each cut in groups of gc column tiles
    int id = blockIdx.x;
    const int band = a.gr * a.cols, gy = id / band;
    id -= gy * band;
    const int high = min(a.gr, a.rows - gy * a.gr), group = high * a.gc, gx = id / group;
    id -= gx * group;
    const int across = min(a.gc, a.cols - gx * a.gc);
    const int m0 = (gy * a.gr + id / across) * C::BM, n0 = (gx * a.gc + id % across) * C::BN;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / C::WN, wn = warp % C::WN;
    // rows and columns past the end are left as they are in shared memory: nothing stores what they give
    const auto stage = [&](int b, int ks) {
        const unsigned da = su(raw + b * C::STAGE), db = da + C::BM * ROW;
#pragma unroll
        for (int i = 0; i < C::BM * 8 / C::NT; ++i) {
            const int c = i * C::NT + tid, row = c >> 3, p = c & 7;
            if (m0 + row < a.T) cp16(da + piece(row, p), a.x + (size_t) (m0 + row) * a.K + ks * BK + 8 * p);
        }
#pragma unroll
        for (int i = 0; i < C::BN * 8 / C::NT; ++i) {
            const int c = i * C::NT + tid, row = c >> 3, p = c & 7;
            if (n0 + row < a.n) cp16(db + piece(row, p), a.w + (size_t) (n0 + row) * a.K + ks * BK + 8 * p);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[C::MT][C::NC][4] = {};
    const int stages = a.K / BK, ar = wm * C::MT * 16 + (lane & 15), br = wn * C::NC * 8 + (lane & 7) + 8 * (lane >> 4);
    stage(0, 0);
    for (int ks = 0; ks < stages; ++ks) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (ks + 1 < stages) stage((ks + 1) & 1, ks + 1);
        const unsigned pa = su(raw + (ks & 1) * C::STAGE), pb = pa + C::BM * ROW;
#pragma unroll
        for (int k = 0; k < BK / 16; ++k) {
            unsigned b[C::NC / 2][4];
#pragma unroll
            for (int j = 0; j < C::NC / 2; ++j) ldsm4(b[j], pb + piece(br + 16 * j, 2 * k + ((lane >> 3) & 1)));
#pragma unroll
            for (int i = 0; i < C::MT; ++i) {
                unsigned f[4];
                ldsm4(f, pa + piece(ar + 16 * i, 2 * k + (lane >> 4)));
#pragma unroll
                for (int j = 0; j < C::NC; ++j) mma_f16(acc[i][j], f, b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
            }
        }
    }
    // an MMA's c0, c1: row g, columns 2q and 2q + 1; c2, c3: row g + 8
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int j = 0; j < C::NC; ++j) {
        const int n = n0 + (wn * C::NC + j) * 8 + 2 * q;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (n + e >= a.n) continue;
            const bool second = n + e >= a.o[0].n;
            const F16Out o = a.o[second];
            const int c = n + e - (second ? (int) a.o[0].n : 0);
            const float s = a.ws[n + e];
#pragma unroll
            for (int i = 0; i < 2 * C::MT; ++i) {
                const int m = m0 + wm * C::MT * 16 + 8 * i + g;
                if (m < a.T) o.y[(size_t) m * o.ldy + c] = acc[i >> 1][j][2 * (i & 1) + e] * s * (a.xs ? a.xs[m] : 1.0f);
            }
        }
    }
}

__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 load4(const uint16_t* p) {   // BF16
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16),
                       __uint_as_float(v.y & 0xffff0000u));
}
// one row a block: the row's largest value to 2^kTopExponent, every value rounded to FP16
template <class X>
__global__ void __launch_bounds__(256) narrow_kernel(const X* __restrict__ x, int K, uint16_t* __restrict__ y,
                                                     float* __restrict__ scale) {
    __shared__ float top[8];
    const int tid = threadIdx.x;
    const size_t row = (size_t) blockIdx.x * K;
    float m = 0.0f;
    for (int k = 4 * tid; k < K; k += 1024) {
        const float4 v = load4(x + row + k);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    if ((tid & 31) == 0) top[tid >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, top[i]);
    // the scale stays a normal number: a row under 2^(kTopExponent - 126) keeps fewer bits
    const int e = m > 0.0f && isfinite(m) ? max(ilogbf(m) - kTopExponent, -126) : 0;
    if (tid == 0) scale[blockIdx.x] = ldexpf(1.0f, e);
    // the power in two factors: a row of very small values needs more than FP32's largest
    const float up = ldexpf(1.0f, -(e / 2)), up2 = ldexpf(1.0f, -(e - e / 2));
    for (int k = 4 * tid; k < K; k += 1024) {
        const float4 v = load4(x + row + k);
        const __half2 h[2] = {__floats2half2_rn(v.x * up * up2, v.y * up * up2),
                              __floats2half2_rn(v.z * up * up2, v.w * up * up2)};
        *reinterpret_cast<uint2*>(y + row + k) = *reinterpret_cast<const uint2*>(h);
    }
}

void ck(const char* what) {
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("qwen4exp f16_gemm: ") + what + ": " + cudaGetErrorString(e));
}
bool aligned(const void* p) { return p != nullptr && ((uintptr_t) p & 15) == 0; }
// a count the kernels hold in an int, with room for a tile past it
bool count(int64_t n) { return n >= 1 && n <= INT32_MAX / 2; }

template <class C>
void launch(Args a, void* stream) {
    static std::atomic<uint64_t> raised{0};   // the cards whose shared-memory limit is set
    int dev = 0;
    cudaGetDevice(&dev);
    if (const uint64_t bit = 1ull << (dev & 63); !(raised.load(std::memory_order_acquire) & bit)) {
        cudaFuncSetAttribute(gemm_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        ck("shared memory");
        raised.fetch_or(bit, std::memory_order_release);
    }
    a.rows = (a.T + C::BM - 1) / C::BM;
    a.cols = (a.n + C::BN - 1) / C::BN;
    a.gr = std::min(C::GR, a.rows);
    a.gc = std::min(C::GC, a.cols);
    gemm_kernel<C><<<(unsigned) (a.rows * a.cols), C::NT, C::SMEM, static_cast<cudaStream_t>(stream)>>>(a);
    ck("launch");
}

}  // namespace

size_t f16_matrix_bytes(int64_t n, int64_t K) {
    return (size_t) n * (size_t) K * 2 + (((size_t) n * 4 + 15) & ~(size_t) 15);
}

F16Matrix f16_matrix(const uint16_t* w0, int64_t n0, const uint16_t* w1, int64_t n1, int64_t K, void* at, void* stream) {
    if (!w0 || !count(n0) || n1 < 0 || (n1 > 0 && (!w1 || !count(n1))) || !count(K) || K % 4 != 0 ||
        (((uintptr_t) w0 | (uintptr_t) w1) & 7) != 0 || !aligned(at))
        throw std::invalid_argument("qwen4exp f16_matrix: bad arguments");
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    uint16_t* w = static_cast<uint16_t*>(at);
    float* scale = reinterpret_cast<float*>(w + n0 * K + n1 * K);
    narrow_kernel<uint16_t><<<(unsigned) n0, 256, 0, s>>>(w0, (int) K, w, scale);
    if (n1 > 0) narrow_kernel<uint16_t><<<(unsigned) n1, 256, 0, s>>>(w1, (int) K, w + n0 * K, scale + n0);
    ck("matrix");
    return {w, scale, n0 + n1};
}

void f16_rows(const float* x, int64_t K, int64_t T, uint16_t* y, float* scale, void* stream) {
    if (!aligned(x) || !aligned(y) || !scale || !count(T) || !count(K) || K % 4 != 0)
        throw std::invalid_argument("qwen4exp f16_rows: bad arguments");
    narrow_kernel<float><<<(unsigned) T, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, (int) K, y, scale);
    ck("rows");
}

void f16_gemm(const uint16_t* x, const float* x_scale, const F16Matrix& m, int64_t K, const F16Out& a, const F16Out& b,
              int64_t T, void* stream) {
    if (!aligned(x) || !aligned(m.w) || !m.scale || !a.y || a.n < 1 || b.n < 0 || a.n + b.n != m.n || a.ldy < a.n ||
        (b.n > 0 && (!b.y || b.ldy < b.n)) || !count(m.n) || !count(T) || !count(K) || K % BK != 0)
        throw std::invalid_argument("qwen4exp f16_gemm: bad arguments");
    Args p{};
    p.x = x;
    p.xs = x_scale;
    p.w = m.w;
    p.ws = m.scale;
    p.o[0] = a;
    p.o[1] = b;
    p.T = (int) T;
    p.K = (int) K;
    p.n = (int) m.n;
    if (m.n <= Narrow::BN) return launch<Narrow>(p, stream);
    if (m.n >= 4 * Wide::BN && T > Mid::BM) return launch<Wide>(p, stream);
    launch<Mid>(p, stream);
}

}  // namespace granite::models::qwen4exp::kernels
