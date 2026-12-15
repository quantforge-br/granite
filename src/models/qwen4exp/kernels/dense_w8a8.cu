// src/models/qwen4exp/kernels/dense_w8a8.cu - the output head on int8 activations (dense_w8a8.hpp): int8 rows (W8A8)
// or int4 groups of 32 (W4A8).
//
// The window's head input is quantized once, from the float rows, to one int8 scale per token. W8A8: the dot of a head
// row with a token is one int32 sum over the whole K and the row's fp32 scale and the token's scale meet once, in the
// epilogue. A few tokens take one warp a head row (dp4a, the row read once for every token); a wider window takes
// s8 tensor-core tiles. Both sum the same integers exactly, so every path gives the same bits. W4A8: one lane a head
// row, eight tokens a launch; each group's dot is exact and the groups add in the row's order, so a token's logits
// are the same bits at any width.
#include "granite/models/qwen4exp/kernels/dense_w8a8.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace granite::models::qwen4exp::kernels {
namespace {

using granite::kernels::launch_pdl;
using granite::kernels::pdl_wait;

constexpr int kMaxTok = 1024;   // columns a call takes in one scratch
constexpr int kMaxIn = 8192;
constexpr int kGemvMaxT = 8;    // the widest window the warp-a-row form takes

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }
size_t plane_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * sizeof(float); }
const float* plane_scales(const void* plane, int64_t rows, int64_t cols) {
    return reinterpret_cast<const float*>(static_cast<const uint8_t*>(plane) + scale_off(rows, cols));
}

__device__ __forceinline__ float i8_value(int acc, float sa, float sw) { return __fmul_rn(__fmul_rn((float) acc, sa), sw); }

// one block a token: the token's scale is its largest magnitude / 127; the codes round once from the float row
__global__ void __launch_bounds__(256) w8a8_quantize_kernel(const float* x, int8_t* xo, float* xs, int n_in, int ncols) {
    const int tok = (int) blockIdx.x;
    pdl_wait();
    if (tok >= ncols) return;
    const float* xr = x + (size_t) tok * n_in;
    __shared__ float red[8];
    float amax = 0.0f;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, red[i]);
    const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (threadIdx.x == 0) xs[tok] = s;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const int q0 = max(-127, min(127, __float2int_rn(v.x * inv))), q1 = max(-127, min(127, __float2int_rn(v.y * inv))),
                  q2 = max(-127, min(127, __float2int_rn(v.z * inv))), q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
        *reinterpret_cast<uint32_t*>(xo + (size_t) tok * n_in + i) = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                                                                      ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
    }
}

struct HeadArgs {
    const int8_t* w;          // the head's codes [n_out][K]
    const float* w_scale;     // its row scales [n_out]
    const int32_t* ids;       // the rows scored (null: rows 0..n_rows)
    int n_rows;
    const int8_t* act;        // the window's codes [ntok][K]
    const float* a_scale;     // its token scales [ntok]
    int ntok;
    int K;
    float* y;                 // y[t * ld + row]
    int64_t ld;
};

__device__ __forceinline__ int64_t head_row(const HeadArgs& p, int row) {
    return p.ids != nullptr ? (int64_t) max(__ldg(p.ids + row), 0) : (int64_t) row;
}

// The few-token form: one warp a head row, the row read once for every token, the exact int32 dot product and the
// epilogue's arithmetic
constexpr int GV_WARPS = 8;
template <int T>
__global__ void __launch_bounds__(GV_WARPS * 32) head_gemv_kernel(const __grid_constant__ HeadArgs p) {
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int row = (int) blockIdx.x * GV_WARPS + (int) (threadIdx.x >> 5);
    if (row >= p.n_rows) return;
    const int64_t wrow = head_row(p, row);
    const int8_t* wr = p.w + wrow * p.K;
    int sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0;
    for (int off = lane * 16; off < p.K; off += 512) {
        const int4 wv = __ldg(reinterpret_cast<const int4*>(wr + off));
#pragma unroll
        for (int t = 0; t < T; ++t)
            if (t < p.ntok) {
                const int4 av = __ldg(reinterpret_cast<const int4*>(p.act + (int64_t) t * p.K + off));
                sum[t] = __dp4a(wv.x, av.x, sum[t]);
                sum[t] = __dp4a(wv.y, av.y, sum[t]);
                sum[t] = __dp4a(wv.z, av.z, sum[t]);
                sum[t] = __dp4a(wv.w, av.w, sum[t]);
            }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], o);
    if (lane < T && lane < p.ntok) {
        int s = sum[0];
#pragma unroll
        for (int t = 1; t < T; ++t)
            if (lane == t) s = sum[t];
        p.y[(int64_t) lane * p.ld + row] = i8_value(s, p.a_scale[lane], p.w_scale[wrow]);
    }
}

// The wide form: a block a tile of 64 head rows x 64 tokens, K in stages of 64 bytes (16-byte cp.async into padded
// rows, ldmatrix, s8 m16n8k32), four warps of 32 rows x 32 tokens
constexpr int MM_BR = 64, MM_BT = 64, MM_BK = 64, MM_STR = MM_BK + 16, MM_ST = 4;

__device__ __forceinline__ void cp_async16(void* dst, const void* src, int bytes) {
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(128) head_mma_kernel(const __grid_constant__ HeadArgs p) {
    __shared__ __align__(128) uint8_t sm[MM_ST][MM_BR + MM_BT][MM_STR];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int t0 = (int) blockIdx.x * MM_BT, r0 = (int) blockIdx.y * MM_BR;
    // the 16-byte pieces this thread loads each stage: four of the stage's 128 rows (head rows, then tokens) x 4 pieces
    const int8_t* src[4];
    int bytes[4], at[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 128, rr = c >> 2, part = c & 3;
        if (rr < MM_BR) {
            const int row = r0 + rr;
            const bool ok = row < p.n_rows;
            src[i] = p.w + (ok ? head_row(p, row) : 0) * p.K + part * 16;
            bytes[i] = ok ? 16 : 0;
        } else {
            const int tk = t0 + rr - MM_BR;
            const bool ok = tk < p.ntok;
            src[i] = p.act + (int64_t) (ok ? tk : 0) * p.K + part * 16;
            bytes[i] = ok ? 16 : 0;
        }
        at[i] = rr * MM_STR + part * 16;
    }
    pdl_wait();
    const int nk = p.K / MM_BK;
    const auto load = [&](int stage, int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) cp_async16(&sm[stage][0][0] + at[i], src[i] + (int64_t) kt * MM_BK, bytes[i]);
    };
#pragma unroll
    for (int s = 0; s < MM_ST - 1; ++s) {
        if (s < nk) load(s, s);
        cp_async_commit();
    }
    const int wm = warp & 1, wn = warp >> 1;
    int acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[m][n][j] = 0;
    // ldmatrix rows: A's four 8x16-byte matrices are (rows 0-7, k 0-15), (8-15, 0-15), (0-7, 16-31), (8-15, 16-31);
    // B's are (tokens 0-7, k 0-15), (0-7, 16-31), (8-15, 0-15), (8-15, 16-31)
    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8, a_k = (lane >> 4) * 16;
    const int b_row = (lane & 7) + (lane >> 4) * 8, b_k = ((lane >> 3) & 1) * 16;
    for (int kt = 0; kt < nk; ++kt) {
        cp_async_wait<MM_ST - 2>();
        __syncthreads();
        const int nxt = kt + MM_ST - 1;
        if (nxt < nk) load(nxt % MM_ST, nxt);
        cp_async_commit();
        const uint8_t* st = &sm[kt % MM_ST][0][0];
#pragma unroll
        for (int kk = 0; kk < MM_BK; kk += 32) {
            uint32_t a[2][4], b[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) ldsm_x4(a[m], st + (wm * 32 + m * 16 + a_row) * MM_STR + kk + a_k);
#pragma unroll
            for (int n = 0; n < 2; ++n) ldsm_x4(b[n], st + (MM_BR + wn * 32 + n * 16 + b_row) * MM_STR + kk + b_k);
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int n = 0; n < 4; ++n) mma_s8(acc[m][n], a[m], b[n >> 1][(n & 1) * 2], b[n >> 1][(n & 1) * 2 + 1]);
        }
    }
    cp_async_wait<0>();
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = r0 + wm * 32 + m * 16 + g + h * 8;
            if (row >= p.n_rows) continue;
            const float sw = p.w_scale[head_row(p, row)];
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int tk = t0 + wn * 32 + n * 8 + 2 * q + j;
                    if (tk < p.ntok) p.y[(int64_t) tk * p.ld + row] = i8_value(acc[m][n][2 * h + j], p.a_scale[tk], sw);
                }
        }
}

// The W4A8 form: a lane a head row, a warp 32 rows whose groups lie side by side (a warp's load of a group is 512
// contiguous bytes); the window's codes in shared memory, every lane reading the same bytes. A group's dot is the exact
// int32 sum of its 32 products; the row's groups add in order, each its scale times its dot (FMA), and the token's
// scale multiplies once at the end.
constexpr int I4_WARPS = 8, I4_MAX_T = 8, I4_MAX_IN = 4096;

struct Head4Args {
    const uint4* codes;       // [n_rows / 32][K / 32][32][16 bytes]
    const __half* scales;     // [n_rows / 32][K / 32][32]
    int n_rows;
    const int8_t* act;        // the window's codes [ntok][K]
    const float* a_scale;     // its token scales [ntok]
    int ntok;
    int K;
    float* y;                 // y[t * ld + row]
    int64_t ld;
};

template <int T>
__global__ void __launch_bounds__(I4_WARPS * 32) head_i4_kernel(const __grid_constant__ Head4Args p) {
    extern __shared__ __align__(16) int8_t s_act[];   // [T][K], the tokens past ntok zero
    pdl_wait();
    for (int i = (int) threadIdx.x * 16; i < T * p.K; i += I4_WARPS * 32 * 16)
        *reinterpret_cast<int4*>(s_act + i) =
            i / p.K < p.ntok ? *reinterpret_cast<const int4*>(p.act + i) : make_int4(0, 0, 0, 0);
    __syncthreads();
    const int lane = threadIdx.x & 31, grp = (int) blockIdx.x * I4_WARPS + (int) (threadIdx.x >> 5);
    if (grp * 32 >= p.n_rows) return;
    const int nb = p.K / 32;
    const uint4* cw = p.codes + (size_t) grp * nb * 32 + lane;
    const __half* sw = p.scales + (size_t) grp * nb * 32 + lane;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll 4
    for (int b = 0; b < nb; ++b) {
        const uint4 w = __ldg(cw + (size_t) b * 32);
        const float d = __half2float(__ldg(sw + (size_t) b * 32));
        // byte k of the group: value k in the low nibble, value k + 16 in the high; code q stands for q - 8
        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
        int lo[4], hi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            lo[j] = (int) __vsub4(ws[j] & 0x0F0F0F0Fu, 0x08080808u);
            hi[j] = (int) __vsub4((ws[j] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int4 a0 = *reinterpret_cast<const int4*>(s_act + t * p.K + b * 32);
            const int4 a1 = *reinterpret_cast<const int4*>(s_act + t * p.K + b * 32 + 16);
            int s = __dp4a(lo[0], a0.x, 0);
            s = __dp4a(lo[1], a0.y, s);
            s = __dp4a(lo[2], a0.z, s);
            s = __dp4a(lo[3], a0.w, s);
            s = __dp4a(hi[0], a1.x, s);
            s = __dp4a(hi[1], a1.y, s);
            s = __dp4a(hi[2], a1.z, s);
            s = __dp4a(hi[3], a1.w, s);
            acc[t] = __fmaf_rn(d, (float) s, acc[t]);
        }
    }
    const int row = grp * 32 + lane;
#pragma unroll
    for (int t = 0; t < T; ++t)
        if (t < p.ntok) p.y[(int64_t) t * p.ld + row] = __fmul_rn(acc[t], p.a_scale[t]);
}

// one plane a (device, activation buffer): a plane follows its buffer's stream order
struct Plane {
    uint8_t* p = nullptr;
    int n_in = 0, ncols = 0;
};
Plane& scratch_of(const void* key) {
    static std::mutex mu;
    static std::map<std::pair<int, const void*>, Plane> all;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    Plane& pl = all[{dev, key}];
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;   // the first call may come inside a graph capture
    cudaThreadExchangeStreamCaptureMode(&mode);
    const bool fail = (!pl.p && cudaMalloc(&pl.p, plane_bytes(kMaxTok, kMaxIn)) != cudaSuccess);
    cudaThreadExchangeStreamCaptureMode(&mode);
    if (fail) throw std::runtime_error(std::string("w8a8: scratch allocation failed: ") + cudaGetErrorString(cudaGetLastError()));
    return pl;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void run_head(const void* plane, int n_in, int n_out, const int32_t* ids, int first, int n_rows, const void* key, int ncols, float* y,
              int64_t ld, void* stream, const char* what) {
    if (!stream || !plane || !y || reinterpret_cast<uintptr_t>(plane) % 16 != 0 || n_rows < 1 || n_out < 1 ||
        first < 0 || (ids == nullptr && first > n_out - n_rows) || ld < n_rows)
        throw std::invalid_argument(std::string(what) + ": a stream, a 16-byte aligned plane and its rows");
    Plane& pl = scratch_of(key);
    if (pl.n_in != n_in || pl.ncols != ncols)
        throw std::invalid_argument(std::string(what) + ": no int8 plane quantized for this activation buffer");
    const HeadArgs p{static_cast<const int8_t*>(plane) + (size_t) first * n_in, plane_scales(plane, n_out, n_in) + first, ids, n_rows,
                     reinterpret_cast<const int8_t*>(pl.p), plane_scales(pl.p, ncols, n_in), ncols, n_in, y, ld};
    const auto s = (cudaStream_t) stream;
    if (ncols <= kGemvMaxT) {
        const dim3 grid((unsigned) ((n_rows + GV_WARPS - 1) / GV_WARPS));
        switch (ncols) {
        case 1: launch_pdl(head_gemv_kernel<1>, grid, dim3(GV_WARPS * 32), 0, s, p); break;
        case 2: launch_pdl(head_gemv_kernel<2>, grid, dim3(GV_WARPS * 32), 0, s, p); break;
        case 3: case 4: launch_pdl(head_gemv_kernel<4>, grid, dim3(GV_WARPS * 32), 0, s, p); break;
        default: launch_pdl(head_gemv_kernel<8>, grid, dim3(GV_WARPS * 32), 0, s, p); break;
        }
    } else {
        // token tiles fastest: the blocks of one head tile run together and read its rows once from memory
        const dim3 grid((unsigned) ((ncols + MM_BT - 1) / MM_BT), (unsigned) ((n_rows + MM_BR - 1) / MM_BR));
        launch_pdl(head_mma_kernel, grid, dim3(128), 0, s, p);
    }
    check(what);
}

void run_head4(const void* plane, int n_in, int n_out, int n_rows, const void* key, int ncols, float* y, int64_t ld,
               void* stream) {
    if (!stream || !plane || !y || reinterpret_cast<uintptr_t>(plane) % 16 != 0 || n_in < 32 || n_in % 32 != 0 ||
        n_in > I4_MAX_IN || n_out < 32 || n_out % 32 != 0 || n_rows < 32 || n_rows % 32 != 0 || n_rows > n_out ||
        ld < n_rows)
        throw std::invalid_argument("w4a8_head_part: a stream, a 16-byte aligned plane, rows in blocks of 32, K up to 4096");
    Plane& pl = scratch_of(key);
    if (pl.n_in != n_in || pl.ncols != ncols)
        throw std::invalid_argument("w4a8_head_part: no int8 plane quantized for this activation buffer");
    const auto* base = static_cast<const uint8_t*>(plane);
    const auto* act = reinterpret_cast<const int8_t*>(pl.p);
    const float* a_scale = plane_scales(pl.p, ncols, n_in);
    const auto s = (cudaStream_t) stream;
    const dim3 grid((unsigned) ((n_rows / 32 + I4_WARPS - 1) / I4_WARPS));
    for (int t0 = 0; t0 < ncols; t0 += I4_MAX_T) {
        const int nt = std::min(I4_MAX_T, ncols - t0);
        const Head4Args p{reinterpret_cast<const uint4*>(base), reinterpret_cast<const __half*>(base + (size_t) n_out * n_in / 2),
                          n_rows, act + (size_t) t0 * n_in, a_scale + t0, nt, n_in, y + (int64_t) t0 * ld, ld};
        const int tw = nt == 1 ? 1 : nt == 2 ? 2 : nt <= 4 ? 4 : 8;
        const size_t smem = (size_t) tw * n_in;
        switch (tw) {
        case 1: launch_pdl(head_i4_kernel<1>, grid, dim3(I4_WARPS * 32), smem, s, p); break;
        case 2: launch_pdl(head_i4_kernel<2>, grid, dim3(I4_WARPS * 32), smem, s, p); break;
        case 4: launch_pdl(head_i4_kernel<4>, grid, dim3(I4_WARPS * 32), smem, s, p); break;
        default: launch_pdl(head_i4_kernel<8>, grid, dim3(I4_WARPS * 32), smem, s, p); break;
        }
    }
    check("w4a8_head_part");
}

}  // namespace

void w8a8_quantize(const float* x, const void* key, int n_in, int ncols, void* stream) {
    if (!stream || !x || reinterpret_cast<uintptr_t>(x) % 16 != 0 || n_in < 64 || n_in % 64 != 0 || n_in > kMaxIn ||
        ncols < 1 || ncols > kMaxTok)
        throw std::invalid_argument("w8a8_quantize: aligned rows of a multiple of 64 up to 8192, 1..1024 columns");
    Plane& pl = scratch_of(key);
    pl.n_in = n_in;
    pl.ncols = ncols;
    launch_pdl(w8a8_quantize_kernel, dim3((unsigned) ncols), dim3(256), (size_t) 0, (cudaStream_t) stream, x,
               (int8_t*) pl.p, const_cast<float*>(plane_scales(pl.p, ncols, n_in)), n_in, ncols);
    check("w8a8_quantize");
}

std::size_t w8a8_plane_bytes(long long n_out, int n_in) { return plane_bytes(n_out, n_in); }

void w8a8_head(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y, void* stream) {
    run_head(plane, n_in, n_out, nullptr, 0, n_out, x_q8_1, ncols, y, n_out, stream, "w8a8_head");
}

void w8a8_head_part(const void* plane, int n_in, int n_out, int first, int n_rows, const void* x_q8_1, int ncols, float* y,
                    int64_t ld, void* stream) {
    run_head(plane, n_in, n_out, nullptr, first, n_rows, x_q8_1, ncols, y, ld, stream, "w8a8_head_part");
}

void w8a8_head_rows(const void* plane, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_q8_1, int ncols,
                    float* y, int64_t ld, void* stream) {
    if (!ids) throw std::invalid_argument("w8a8_head_rows: a row map");
    run_head(plane, n_in, n_out, ids, 0, n_rows, x_q8_1, ncols, y, ld, stream, "w8a8_head_rows");
}

namespace {

// One warp per group. Rank by the highest target logit over the preceding window, ties to the first id.
__device__ __forceinline__ void map_group(int i, const float* logits, int vocab, int nt, DraftRange r, int32_t* ids) {
    static_assert(DraftRange::group == 32);
    const int tail = r.rows - r.suffix;
    const int groups = (tail - r.prefix + 31) / 32;
    if (i < r.prefix) ids[i] = i;
    if (i < r.suffix) ids[r.prefix + groups + i] = tail + i;
    const int g = i >> 5;
    if (g >= groups) return;
    const int b = r.prefix + i;
    float best = -CUDART_INF_F;
    if (b < tail)
        for (int t = 0; t < nt; ++t) best = fmaxf(best, logits[(size_t) t * vocab + r.first + b]);
    float win = best;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) win = fmaxf(win, __shfl_xor_sync(0xffffffffu, win, d));
    const unsigned tied = __ballot_sync(0xffffffffu, b < tail && best == win);
    if ((i & 31) == 0) ids[r.prefix + g] = b + __ffs(tied) - 1;
}

__global__ void draft_row_map_kernel(const float* logits, int vocab, int nt, DraftRange r, int32_t* ids) {
    map_group((int) (blockIdx.x * blockDim.x + threadIdx.x), logits, vocab, nt, r, ids);
}

__device__ __forceinline__ void map_token(float& token, const int32_t* ids, int boundary, int offset) {
    const int k = __float_as_int(token);
    if (k >= 0) token = __int_as_float(ids[k] + (k >= boundary ? offset : 0));
}

__global__ void draft_map_tokens_kernel(float* lp, int top, const int32_t* ids, int boundary, int offset) {
    if (threadIdx.x < top)
        map_token(lp[blockIdx.x * granite::kernels::kLogprobStride + 2 + 2 * threadIdx.x], ids, boundary, offset);
}

}  // namespace

void draft_row_map(const float* logits, int vocab, int nt, DraftRange r, int32_t* ids, void* stream) {
    if (!stream || !ids || nt < 0 || (nt && !logits) || vocab < 1 || r.rows < 1 || r.first < 0 || r.first > vocab - r.rows ||
        r.prefix < 0 || r.suffix < 0 || r.prefix > r.rows - r.suffix)
        throw std::invalid_argument("draft_row_map: invalid vocabulary range or scores");
    const int work = std::max({r.prefix, r.suffix, r.rows - r.prefix - r.suffix});
    draft_row_map_kernel<<<(work + 255) / 256, 256, 0, (cudaStream_t) stream>>>(logits, vocab, nt, r, ids);
    check("draft_row_map");
}

void draft_map_tokens(float* lp, int n, int top, const int32_t* ids, int boundary, int offset, void* stream) {
    if (!stream || !lp || !ids || n < 1 || top < 1 || top > granite::kernels::kLogprobMaxTop || boundary < 1 || offset < 0)
        throw std::invalid_argument("draft_map_tokens: invalid row map or candidates");
    draft_map_tokens_kernel<<<n, 32, 0, (cudaStream_t) stream>>>(lp, top, ids, boundary, offset);
    check("draft_map_tokens");
}

std::size_t w4a8_plane_bytes(long long n_out, int n_in) { return (size_t) n_out * n_in / 2 + (size_t) n_out * (n_in / 32) * 2; }

void w4a8_head_part(const void* plane, int n_in, int n_out, int n_rows, const void* x_q8_1, int ncols, float* y, int64_t ld,
                    void* stream) {
    run_head4(plane, n_in, n_out, n_rows, x_q8_1, ncols, y, ld, stream);
}

}  // namespace granite::models::qwen4exp::kernels
