// src/models/qwen4exp/kernels/dense_i8row.cu - the dense trunk's projections on int8 rows (dense_i8row.hpp).
#include "granite/models/qwen4exp/kernels/dense_i8row.hpp"
#include "granite/kernels/dp4a.hpp"
#include "granite/kernels/pdl.hpp"
#include "granite/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp::kernels {
namespace {

using granite::kernels::kQ80Segments;
using granite::kernels::launch_pdl;
using granite::kernels::pdl_launch_dependents;
using granite::kernels::pdl_wait;
using granite::kernels::q8_1_ds;
using granite::kernels::q8_1_finite;
using granite::kernels::q8_1_quant;
using granite::kernels::Q80Segments;

constexpr int WARP = 32;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    }
    return x;
}

__device__ __forceinline__ void qm_cp_cg(void* dst, const void* src) {   // 16 bytes, past L1
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src) : "memory");
}
__device__ __forceinline__ void mv_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void mv_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
// d = A (16 x 32 s8, row) * B (32 x 8 s8, col), C = 0: the exact int32 dots
__device__ __forceinline__ void mv_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

// The device's SM count, per device.
int device_sms() {
    static int known[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    if (known[dev] == 0 && cudaDeviceGetAttribute(&known[dev], cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        known[dev] = -1;
    }
    return known[dev] > 0 ? known[dev] : 0;
}

void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("int8-row MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("int8-row MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("int8-row MMVQ launch: ") + cudaGetErrorString(error));
    }
}

constexpr int MAX_I8ROW_NCOLS = 320;

void validate_i8row_shape(int n_in, int ncols) {
    if (n_in <= 0 || n_in % 256 != 0) throw std::invalid_argument("int8-row MMVQ requires n_in a positive multiple of 256");
    if (ncols < 1 || ncols > MAX_I8ROW_NCOLS) {
        throw std::invalid_argument("int8-row MMVQ requires 1 <= ncols <= " + std::to_string(MAX_I8ROW_NCOLS) +
                                    " (ncols " + std::to_string(ncols) + ", n_in " + std::to_string(n_in) + ")");
    }
}

struct I8Rows {
    const int8_t* codes;
    const float* row_scales;
};

// Up to three row ranges of one matrix, each with its own input and output, the blocks of range i after those of the
// ranges before it; each block runs as block (its index - the range's first) of the range's own launch.
struct I8SegArgs {
    int end[3];              // a range's last block + 1, cumulative
    int row0[3], n_out[3];   // its first row in the matrix and its rows
    const Q81Block* x[3];
    float* y[3];
};
struct I8SegPick {
    int bx, row0, n_out;
    const Q81Block* x;
    float* y;
};
__device__ __forceinline__ I8SegPick i8_seg_pick(const I8SegArgs& a, int b) {
    const int i = b < a.end[0] ? 0 : b < a.end[1] ? 1 : 2;
    return {b - (i == 0 ? 0 : i == 1 ? a.end[0] : a.end[1]), i == 0 ? a.row0[0] : i == 1 ? a.row0[1] : a.row0[2],
            i == 0 ? a.n_out[0] : i == 1 ? a.n_out[1] : a.n_out[2], i == 0 ? a.x[0] : i == 1 ? a.x[1] : a.x[2],
            i == 0 ? a.y[0] : i == 1 ? a.y[1] : a.y[2]};
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// four 8 x 16-byte matrices of shared memory, lane L naming row L % 8 of matrix L / 8: an m16n8k32 int8 A fragment
__device__ __forceinline__ void i8_ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}
#endif

// steps in flight: a narrow block computes little a step, so it keeps more of K coming; a wide one two
template<int CT, int CG> constexpr int kIcStages = CT * CG <= 2 ? 8 : 2;
constexpr int kIcStride = 144;   // a column's or a row's 4 blocks a step (144 / 128 bytes) in a 144-byte line: 36 words,
                                 // so the 8 lines of a fragment start 4 banks apart
// a block: RW row tiles of 16 rows times CG column groups of 8 CT columns, a warp each MT row tiles of a column group
template<int CT, int CG, int RW> constexpr int kIcStageBytes = (8 * CT * CG + 16 * RW) * kIcStride;
// past the stages: the current step's column scales as floats, [4][8 CT CG]
template<int CT, int CG, int RW> constexpr int kIcSmemBytes = kIcStages<CT, CG> * kIcStageBytes<CT, CG, RW> + 4 * 8 * CT * CG * 4;

template<int CT, int CG, int RW, int MT>
__global__ void __launch_bounds__(32 * CG * RW / MT) native_i8row_chain_kernel(I8Rows w, I8SegArgs a, int n_in, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NS = kIcStages<CT, CG>, ROWS = 16 * RW, COLS = 8 * CT * CG, SB = kIcStageBytes<CT, CG, RW>, NT = 32 * CG * RW / MT;
    extern __shared__ __align__(128) uint8_t ic_smem[];
    const I8SegPick p = i8_seg_pick(a, int(blockIdx.y));
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb = n_in / 32, steps = nb / 4;
    const int c0 = int(blockIdx.x) * COLS, nc = min(COLS, ncols - c0);
    const int row0 = p.bx * ROWS;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(p.x + (size_t) c0 * nb);
    // a step: each column's 4 blocks (9 pieces of 16 bytes) and each row's 4 blocks of codes (8 pieces); piece i of a
    // step is thread i % NT's; the rows' sources sit in shared memory and the columns' piece offsets in registers, so a
    // step's requests do no index arithmetic
    __shared__ const int8_t* s_wrow[ROWS];
    for (int i = tid; i < ROWS; i += NT) s_wrow[i] = w.codes + (size_t) (p.row0 + min(row0 + i, p.n_out - 1)) * n_in;
    __syncthreads();
    constexpr int AP = (9 * COLS + NT - 1) / NT, WPC = (8 * ROWS + NT - 1) / NT;
    int aoff[AP], adst[AP];   // a column piece's source offset (-1: none) and slot offset
#pragma unroll
    for (int k = 0; k < AP; ++k) {
        const int i = tid + k * NT, c = i / 9, part = i - 9 * c;
        aoff[k] = c < nc ? c * nb * 36 + part * 16 : -1;
        adst[k] = c * kIcStride + part * 16;
    }
    const auto request = [&](int st, int slot, bool acts) {
        uint8_t* sm = ic_smem + slot * SB;
        if (acts) {
#pragma unroll
            for (int k = 0; k < AP; ++k)
                if (aoff[k] >= 0) qm_cp_cg(sm + adst[k], xb + aoff[k] + 144 * st);
        } else {
#pragma unroll
            for (int k = 0; k < WPC; ++k) {
                const int i = tid + k * NT;
                if (8 * ROWS % NT == 0 || i < 8 * ROWS)
                    qm_cp_cg(sm + COLS * kIcStride + (i >> 3) * kIcStride + (i & 7) * 16, s_wrow[i >> 3] + 128 * st + (i & 7) * 16);
            }
        }
    };
    // the weights do not depend on the launch before: their first steps go out before the grid dependency wait
    for (int j = 0; j < NS && j < steps; ++j) request(j, j, false);
    pdl_launch_dependents();
    pdl_wait();
    for (int j = 0; j < NS; ++j) {
        if (j < steps) request(j, j, true);
        mv_commit();
    }
    const int rt = wp % (RW / MT), ch = wp / (RW / MT);   // row tiles MT rt .. MT rt + MT - 1
    float acc[4][MT][CT][4] = {};   // [chain]
    float* const dxf = reinterpret_cast<float*>(ic_smem + NS * SB);   // [kb][column]
    for (int st = 0; st < steps; ++st) {
        const uint8_t* sm = ic_smem + (st % NS) * SB;
        mv_wait<NS - 1>();
        __syncthreads();
        const uint8_t* xs = sm;
        const uint8_t* wsm = sm + COLS * kIcStride;
        for (int i = tid; i < 4 * COLS; i += NT) {
            const int c = i >> 2, kb = i & 3;
            dxf[kb * COLS + c] = __low2float(*reinterpret_cast<const half2*>(xs + c * kIcStride + kb * 36));
        }
        __syncthreads();
        // the codes by ldmatrix (matrices: rows 0-7 and 8-15 of the tile, bytes 0-15 then 16-31 of the block)
        const uint8_t* wl = wsm + (16 * MT * rt + (lane & 7) + ((lane >> 3) & 1) * 8) * kIcStride + (lane >> 4) * 16;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t af[MT][4];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) i8_ldsm_x4(af[mi], wl + mi * 16 * kIcStride + kb * 32);
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int cb = 8 * CT * ch + 8 * ct;
                const uint8_t* xg = xs + (cb + g) * kIcStride + kb * 36 + 4 + 4 * t;   // a Q81Block: half2 ds, then 32 values
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xg), b1 = *reinterpret_cast<const uint32_t*>(xg + 16);
                const float2 dx = *reinterpret_cast<const float2*>(dxf + kb * COLS + cb + 2 * t);
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    int d[4];
                    mv_mma(d, af[mi], b0, b1);
                    acc[kb][mi][ct][0] = fmaf(dx.x, float(d[0]), acc[kb][mi][ct][0]);
                    acc[kb][mi][ct][1] = fmaf(dx.y, float(d[1]), acc[kb][mi][ct][1]);
                    acc[kb][mi][ct][2] = fmaf(dx.x, float(d[2]), acc[kb][mi][ct][2]);
                    acc[kb][mi][ct][3] = fmaf(dx.y, float(d[3]), acc[kb][mi][ct][3]);
                }
            }
        }
        __syncthreads();
        if (st + NS < steps) {
            request(st + NS, st % NS, false);
            request(st + NS, st % NS, true);
        }
        mv_commit();
    }
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = row0 + 16 * (MT * rt + mi) + g + 8 * (q >> 1), col = 8 * CT * ch + 8 * ct + 2 * t + (q & 1);
                if (row < p.n_out && col < nc) {
                    const float v = __fadd_rn(__fadd_rn(acc[0][mi][ct][q], acc[1][mi][ct][q]),
                                              __fadd_rn(acc[2][mi][ct][q], acc[3][mi][ct][q]));
                    p.y[(size_t) (c0 + col) * p.n_out + row] = __fmul_rn(v, w.row_scales[p.row0 + row]);
                }
            }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

// Up to 3 columns over the ranges: a warp a row (4 a block), lane group i (4 lanes, 8 bytes of a block each) the block
// kb0 + i of each 8, so groups i and i + 4 hold chain i % 4's two blocks of the step, added in order by group i.
template<int NC>
__global__ void __launch_bounds__(128) native_i8row_chain_gemv_kernel(I8Rows w, I8SegArgs a, int n_in) {
    const I8SegPick p = i8_seg_pick(a, int(blockIdx.x));
    const int lane = threadIdx.x & 31, gi = lane >> 2, q = lane & 3;
    const int row = p.bx * 4 + int(threadIdx.x >> 5);
    const int nb = n_in / 32;
    const bool valid = row < p.n_out;
    const int r = p.row0 + (valid ? row : p.n_out - 1);
    const int2* wc = reinterpret_cast<const int2*>(w.codes + (size_t) r * n_in) + q;
    const float wrow = __ldg(w.row_scales + r);   // applied to the sum
    pdl_launch_dependents();
    pdl_wait();
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll 2
    for (int kb0 = 0; kb0 < nb; kb0 += 8) {
        const int kbx = kb0 + gi;
        const int2 wq = __ldg(wc + 4 * kbx);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block* xb = p.x + (size_t) c * nb + kbx;
            const int* u = reinterpret_cast<const int*>(xb->qs) + 2 * q;
            int v = DP4A(wq.x, u[0], DP4A(wq.y, u[1], 0));
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            const float dx = __low2float(xb->ds);
            const int v_hi = __shfl_down_sync(0xffffffffu, v, 16);
            const float dx_hi = __shfl_down_sync(0xffffffffu, dx, 16);
            acc[c] = fmaf(dx_hi, float(v_hi), fmaf(dx, float(v), acc[c]));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {   // lanes 4 i hold chain i: (c0 + c1) + (c2 + c3)
        const float a1 = __shfl_down_sync(0xffffffffu, acc[c], 4);
        const float s01 = __fadd_rn(acc[c], a1);   // at lane 0: c0 + c1, at lane 8: c2 + c3
        const float s23 = __shfl_down_sync(0xffffffffu, s01, 8);
        if (valid && lane == 0) p.y[(size_t) c * p.n_out + row] = __fmul_rn(__fadd_rn(s01, s23), wrow);
    }
}

// Up to 3 columns and up to 3 matrices of one input in one launch, n_in a multiple of 512 and the rows 16-byte aligned:
// a warp a row streaming it 16 bytes a lane - lane pair i the block i of each 16, so lanes 8 j + 2 c hold chain c's four
// blocks of the step (added in order by lane c). The steps' loads of a batch go out before any arithmetic, the first
// batch before the grid dependency wait (the weights do not depend on it).
struct I8Mats {
    const int8_t* w[3];
    const float* s[3];
    float* y[3];
    int n_out[3];
    int end[3];   // a matrix's last block + 1, cumulative
};

// A warp per accumulation chain. Each lane reads eight adjacent bytes of a weight row and a column in the same
// permutation, so the products in each 32-byte integer dot are unchanged. The four warps meet only for the final
// ordered sum. All matrices have whole tiles of 16 rows.
template<int K>
__device__ __forceinline__ void i8row_tile(const I8Mats& m, const Q81Block* x, int nc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NB = K / 32;
    const int bx = (int) blockIdx.x, k = bx < m.end[0] ? 0 : bx < m.end[1] ? 1 : 2;
    const int row = 16 * (bx - (k == 0 ? 0 : k == 1 ? m.end[0] : m.end[1]));
    const int n_out = k == 0 ? m.n_out[0] : k == 1 ? m.n_out[1] : m.n_out[2];
    const int8_t* w = k == 0 ? m.w[0] : k == 1 ? m.w[1] : m.w[2];
    const float* scales = k == 0 ? m.s[0] : k == 1 ? m.s[1] : m.s[2];
    float* y = k == 0 ? m.y[0] : k == 1 ? m.y[1] : m.y[2];
    const int lane = threadIdx.x & 31, chain = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int8_t* wr = w + (size_t) (row + g) * K + 32 * chain + 8 * t;
    const Q81Block* col = x + min(g, nc - 1) * NB + chain;
    float acc[4] = {};
#pragma unroll
    for (int i = 0; i < NB / 4; ++i) {
        const Q81Block* xb = col + 4 * i;
        const uint32_t* xx = reinterpret_cast<const uint32_t*>(xb->qs + 8 * t);
        const uint2 a0 = __ldg(reinterpret_cast<const uint2*>(wr + 128 * i));
        const uint2 a1 = __ldg(reinterpret_cast<const uint2*>(wr + 128 * i + 8 * K));
        const uint32_t a[4] = {a0.x, a1.x, a0.y, a1.y};
        int dot[4];
        mv_mma(dot, a, xx[0], xx[1]);
        const float scale = __low2float(xb->ds);
        const float d0 = __shfl_sync(0xffffffffu, scale, 8 * t);
        const float d1 = __shfl_sync(0xffffffffu, scale, 8 * t + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = __fmaf_rn((float) dot[j], (j & 1) ? d1 : d0, acc[j]);
    }
    __shared__ float4 partial[4][32];
    partial[chain][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    const int c = threadIdx.x >> 4, r = threadIdx.x & 15;
    if (c < nc) {
        const int index = (r & 7) * 4 + c / 2, j = 2 * (r >> 3) + c % 2;
        const auto part = [&](int i) { return reinterpret_cast<const float*>(&partial[i][index])[j]; };
        const float v = __fadd_rn(__fadd_rn(part(0), part(1)), __fadd_rn(part(2), part(3)));
        y[(size_t) c * n_out + row + r] = __fmul_rn(v, scales[row + r]);
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template<int K>
__global__ void __launch_bounds__(128) i8row_tile_kernel(I8Mats m, const Q81Block* x, int nc) {
    pdl_wait();
    i8row_tile<K>(m, x, nc);
}

bool i8row_tile_supported(const I8RowMat* mats, int n, int n_in, int ncols) {
    if (ncols < 2 || ncols > 8 || (n_in != 2048 && n_in != 256)) return false;
    for (int i = 0; i < n; ++i)
        if (mats[i].n_out % 16 != 0 || ((uintptr_t) mats[i].w & 15) != 0) return false;
    return true;
}

__device__ __forceinline__ uint4 i8_stream16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// SW: the input is silu(gate) * up, quantized by each block into its shared memory after the grid dependency wait
// with native_swiglu_quantize_q8_1_kernel's arithmetic (a warp a block), so its q8_1 has that kernel's bits
template<int NC, bool SW = false>
// x, gate and up are the launch before's outputs: no __restrict__, so none of their loads moves above pdl_wait
__global__ void __launch_bounds__(128) native_i8row_gemv_kernel(I8Mats m, const Q81Block* x, int n_in, const float* gate,
                                                                const float* up) {
    extern __shared__ Q81Block i8row_xs[];
    // constant indices only, so the arguments stay in the parameter bank
    const int bx = int(blockIdx.x), k = bx < m.end[0] ? 0 : bx < m.end[1] ? 1 : 2;
    const int lane = threadIdx.x & 31, row = (bx - (k == 0 ? 0 : k == 1 ? m.end[0] : m.end[1])) * 4 + int(threadIdx.x >> 5);
    const int n_out = k == 0 ? m.n_out[0] : k == 1 ? m.n_out[1] : m.n_out[2], nb = n_in / 32, steps = n_in / 512;
    const int8_t* const wk = k == 0 ? m.w[0] : k == 1 ? m.w[1] : m.w[2];
    const bool valid = row < n_out;
    const int r = valid ? row : n_out - 1;
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(wk + (size_t) r * n_in) + 16 * lane;
    const int b = lane >> 1, h = lane & 1, src = 2 * (lane & 3);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    constexpr int B = 8;
    for (int s0 = 0; s0 < steps; s0 += B) {
        uint4 wq[B];
#pragma unroll
        for (int i = 0; i < B; ++i)
            if (s0 + i < steps) wq[i] = i8_stream16(wr + (size_t) (s0 + i) * 512);
        if (s0 == 0) {
            pdl_launch_dependents();
            pdl_wait();
            if constexpr (SW) {
                // four of a warp's blocks at a time, their gate and up loads all in flight before the first reduction
                constexpr int U = 4;
                for (int j0 = int(threadIdx.x >> 5); j0 < NC * nb; j0 += 4 * U) {
                    float gv[U], uv[U];
#pragma unroll
                    for (int t = 0; t < U; ++t) {
                        const int j = j0 + 4 * t;
                        if (j < NC * nb) {
                            gv[t] = gate[j * 32 + lane];
                            uv[t] = up[j * 32 + lane];
                        }
                    }
#pragma unroll
                    for (int t = 0; t < U; ++t) {
                        const int j = j0 + 4 * t;
                        if (j < NC * nb) {
                            const float gi = gv[t];
                            const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), uv[t]);
                            const float amax = warp_max(fabsf(xi));
                            const float sum = warp_sum(xi);
                            const float d = q8_1_finite(amax / 127.0f);
                            i8row_xs[j].qs[lane] = q8_1_quant(xi, d, amax);
                            if (lane == 0) i8row_xs[j].ds = q8_1_ds(d, sum);
                        }
                    }
                }
                __syncthreads();
                x = i8row_xs;
            }
        }
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if (s0 + i >= steps) break;
            const int kb = (s0 + i) * 16 + b;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Block* xb = x + (size_t) c * nb + kb;
                const int* u = reinterpret_cast<const int*>(xb->qs) + 4 * h;
                int v = DP4A(int(wq[i].x), u[0], DP4A(int(wq[i].y), u[1], DP4A(int(wq[i].z), u[2], DP4A(int(wq[i].w), u[3], 0))));
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                const float dx = __low2float(xb->ds);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int vj = __shfl_sync(0xffffffffu, v, src + 8 * j);
                    const float dj = __shfl_sync(0xffffffffu, dx, src + 8 * j);
                    acc[c] = fmaf(dj, float(vj), acc[c]);
                }
            }
        }
    }
    const float* const sk = k == 0 ? m.s[0] : k == 1 ? m.s[1] : m.s[2];
    float* const yk = k == 0 ? m.y[0] : k == 1 ? m.y[1] : m.y[2];
    const float sc = valid ? __ldg(sk + row) : 0.0f;
#pragma unroll
    for (int c = 0; c < NC; ++c) {   // lane i holds chain i: (c0 + c1) + (c2 + c3)
        const float s01 = __fadd_rn(acc[c], __shfl_down_sync(0xffffffffu, acc[c], 1));
        const float s23 = __shfl_down_sync(0xffffffffu, s01, 2);
        if (valid && lane == 0) yk[(size_t) c * n_out + row] = __fmul_rn(__fadd_rn(s01, s23), sc);
    }
}

template<int CT, int CG, int RW, int MT>
void launch_i8_chain_as(I8Rows w, const I8SegArgs& a, int tiles, int n_in, int ncols, cudaStream_t s) {
    static std::atomic<bool> raised[64];   // the shared-memory opt-in is per device
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) throw std::runtime_error("int8-row MMVQ: no device");
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(native_i8row_chain_kernel<CT, CG, RW, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kIcSmemBytes<CT, CG, RW>) != cudaSuccess)
            throw std::runtime_error("int8-row MMVQ: shared-memory opt-in failed");
        raised[dev].store(true, std::memory_order_release);
    }
    constexpr int COLS = 8 * CT * CG;
    launch_pdl(native_i8row_chain_kernel<CT, CG, RW, MT>, dim3(unsigned((ncols + COLS - 1) / COLS), unsigned(tiles)),
               dim3(32 * CG * RW / MT), kIcSmemBytes<CT, CG, RW>, s, w, a, n_in, ncols);
}

// The ranges' (up to 3) rows for ncols columns, in the order above: 4 rows a block up to 3 columns, 32 x 8 up to 8,
// 32 x 16 up to 16, else the widest of 128 x 64, 64 x 64 and 64 x 32 whose blocks fill the card, or 32 x 64 (a small
// matrix). The wider blocks read the columns' activations once for more rows; every shape gives a value the same chain.
void launch_i8_chain(I8Rows w, const int* row0, const int* n_out, const Q81Block* const* x, float* const* y, int n_seg,
                     int n_in, int ncols, cudaStream_t s) {
    // shape: 0 = 128 x 64, 1 = 64 x 64, 2 = 64 x 32, 3 = 32 x 64 (rows x columns)
    int shape = 3;
    if (ncols > 16) {
        constexpr int sr[3] = {128, 64, 64}, sc[3] = {64, 64, 32};
        for (int c = 0; c < 3 && shape == 3; ++c) {
            long blocks = 0;
            for (int i = 0; i < n_seg; ++i) blocks += (n_out[i] + sr[c] - 1) / sr[c];
            if (blocks * ((ncols + sc[c] - 1) / sc[c]) >= device_sms()) shape = c;
        }
    }
    if (ncols > 3 && ((uintptr_t) w.codes & 15) != 0)
        throw std::invalid_argument("native MMVQ: int8 rows must be 16-byte aligned past 3 columns");
    const int rows = ncols <= 3 ? 4 : ncols <= 16 ? 32 : shape == 0 ? 128 : shape == 3 ? 32 : 64;
    I8SegArgs a{};
    int end = 0;
    for (int i = 0; i < 3; ++i) {
        const int k = i < n_seg ? i : n_seg - 1;
        if (i < n_seg) end += (n_out[k] + rows - 1) / rows;
        a.end[i] = end;
        a.row0[i] = row0[k];
        a.n_out[i] = n_out[k];
        a.x[i] = x[k];
        a.y[i] = y[k];
        if (((uintptr_t) x[k] & 15) != 0) throw std::invalid_argument("native MMVQ: Q8_1 columns must be 16-byte aligned");
    }
    if (ncols <= 3) {
        switch (ncols) {
        case 1: launch_pdl(native_i8row_chain_gemv_kernel<1>, dim3(unsigned(end)), dim3(128), 0, s, w, a, n_in); break;
        case 2: launch_pdl(native_i8row_chain_gemv_kernel<2>, dim3(unsigned(end)), dim3(128), 0, s, w, a, n_in); break;
        default: launch_pdl(native_i8row_chain_gemv_kernel<3>, dim3(unsigned(end)), dim3(128), 0, s, w, a, n_in); break;
        }
    } else if (ncols <= 8) {
        launch_i8_chain_as<1, 1, 2, 1>(w, a, end, n_in, ncols, s);
    } else if (ncols <= 16) launch_i8_chain_as<2, 1, 2, 1>(w, a, end, n_in, ncols, s);
    else if (shape == 0) launch_i8_chain_as<2, 4, 8, 2>(w, a, end, n_in, ncols, s);
    else if (shape == 1) launch_i8_chain_as<2, 4, 4, 2>(w, a, end, n_in, ncols, s);
    else if (shape == 2) launch_i8_chain_as<2, 2, 4, 2>(w, a, end, n_in, ncols, s);
    else launch_i8_chain_as<2, 4, 2, 1>(w, a, end, n_in, ncols, s);
}

}  // namespace

void i8row_mmvq_multi(const I8RowMat* mats, int n, const void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n < 1 || n > 3) throw std::invalid_argument("i8row_mmvq_multi takes 1 to 3 matrices");
    validate_i8row_shape(n_in, ncols);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const bool tile = i8row_tile_supported(mats, n, n_in, ncols);
    if (!tile && (ncols > 3 || n_in % 512 != 0)) {   // the tensor-core tiles (or the 8-block steps): the same chain, a launch each
        for (int i = 0; i < n; ++i) i8row_mmvq(mats[i].w, x_q8_1, mats[i].y, n_in, mats[i].n_out, ncols, stream);
        return;
    }
    I8Mats m{};
    int end = 0;
    for (int i = 0; i < 3; ++i) {
        const int k = i < n ? i : n - 1;
        validate_pointer(mats[k].w);
        validate_pointer(mats[k].y);
        if (mats[k].n_out <= 0) throw std::invalid_argument("int8-row MMVQ requires n_out > 0");
        if (((uintptr_t) mats[k].w & 15) != 0) throw std::invalid_argument("native MMVQ: int8 rows must be 16-byte aligned");
        if (i < n) end += tile ? mats[k].n_out / 16 : (mats[k].n_out + 3) / 4;
        m.w[i] = static_cast<const int8_t*>(mats[k].w);
        m.s[i] = reinterpret_cast<const float*>(m.w[i] + std::size_t(mats[k].n_out) * n_in);
        m.y[i] = mats[k].y;
        m.n_out[i] = mats[k].n_out;
        m.end[i] = end;
    }
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (tile) {
        if (n_in == 2048) launch_pdl(i8row_tile_kernel<2048>, dim3(unsigned(end)), dim3(128), 0, s, m, x, ncols);
        else launch_pdl(i8row_tile_kernel<256>, dim3(unsigned(end)), dim3(128), 0, s, m, x, ncols);
        launch_check();
        return;
    }
    const float* none = nullptr;
    switch (ncols) {
    case 1: launch_pdl(native_i8row_gemv_kernel<1>, dim3(unsigned(end)), dim3(128), 0, s, m, x, n_in, none, none); break;
    case 2: launch_pdl(native_i8row_gemv_kernel<2>, dim3(unsigned(end)), dim3(128), 0, s, m, x, n_in, none, none); break;
    default: launch_pdl(native_i8row_gemv_kernel<3>, dim3(unsigned(end)), dim3(128), 0, s, m, x, n_in, none, none); break;
    }
    launch_check();
}

bool i8row_swiglu_down_supported(int n_in, int ncols, const void* weights) {
    return ncols >= 1 && ncols <= 3 && n_in % 512 == 0 && n_in > 0 && n_in <= 8192 && ((uintptr_t) weights & 15) == 0;
}

void i8row_swiglu_down(const float* gate, const float* up, const void* weights, float* y, int n_in, int n_out,
                              int ncols, void* stream) {
    if (!i8row_swiglu_down_supported(n_in, ncols, weights) || n_out <= 0)
        throw std::invalid_argument("i8row_swiglu_down: 1 to 3 columns of a multiple of 512 up to 8192, aligned rows");
    validate_pointer(weights);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(y);
    validate_stream(stream);
    I8Mats m{};
    const int end = (n_out + 3) / 4;
    for (int i = 0; i < 3; ++i) {
        m.w[i] = static_cast<const int8_t*>(weights);
        m.s[i] = reinterpret_cast<const float*>(m.w[i] + std::size_t(n_out) * n_in);
        m.y[i] = y;
        m.n_out[i] = n_out;
        m.end[i] = end;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    const size_t smem = std::size_t(ncols) * (n_in / 32) * sizeof(Q81Block);
    const Q81Block* none = nullptr;
    switch (ncols) {
    case 1: launch_pdl(native_i8row_gemv_kernel<1, true>, dim3(unsigned(end)), dim3(128), smem, s, m, none, n_in, gate, up); break;
    case 2: launch_pdl(native_i8row_gemv_kernel<2, true>, dim3(unsigned(end)), dim3(128), smem, s, m, none, n_in, gate, up); break;
    default: launch_pdl(native_i8row_gemv_kernel<3, true>, dim3(unsigned(end)), dim3(128), smem, s, m, none, n_in, gate, up); break;
    }
    launch_check();
}

void i8row_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_i8row_shape(n_in, ncols);
    if (n_out <= 0) throw std::invalid_argument("int8-row MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const I8RowMat m{weights, y, n_out};
    if (i8row_tile_supported(&m, 1, n_in, ncols) ||
        (ncols <= 3 && n_in % 512 == 0 && ((uintptr_t) weights & 15) == 0)) {
        i8row_mmvq_multi(&m, 1, x_q8_1, n_in, ncols, stream);
        return;
    }
    const auto* codes = static_cast<const int8_t*>(weights);
    const I8Rows w{codes, reinterpret_cast<const float*>(codes + std::size_t(n_out) * n_in)};
    const int row0 = 0;
    const Q81Block* xs = static_cast<const Q81Block*>(x_q8_1);
    launch_i8_chain(w, &row0, &n_out, &xs, &y, 1, n_in, ncols, static_cast<cudaStream_t>(stream));
    launch_check();
}

void i8row_mmvq_segments(const void* weights, int total_rows, const Q80Segments& seg, int n_in, int ncols,
                                void* stream) {
    if (seg.n < 1 || seg.n > 3) throw std::invalid_argument("i8row_mmvq_segments takes 1 to 3 segments");
    validate_i8row_shape(n_in, ncols);
    validate_pointer(weights);
    validate_stream(stream);
    const auto* codes = static_cast<const int8_t*>(weights);
    const I8Rows w{codes, reinterpret_cast<const float*>(codes + std::size_t(total_rows) * n_in)};
    const Q81Block* xs[3];
    for (int i = 0; i < seg.n; ++i) {
        validate_pointer(seg.x[i]);
        validate_pointer(seg.y[i]);
        if (seg.n_out[i] <= 0 || seg.row0[i] < 0 || seg.row0[i] + seg.n_out[i] > total_rows)
            throw std::invalid_argument("i8row_mmvq_segments: a segment outside the matrix");
        if ((seg.ld[i] != 0 && seg.ld[i] != seg.n_out[i]) || seg.y2[i] != nullptr)
            throw std::invalid_argument("i8row_mmvq_segments: outputs of stride n_out, no second copy");
        xs[i] = static_cast<const Q81Block*>(seg.x[i]);
    }
    launch_i8_chain(w, seg.row0, seg.n_out, xs, seg.y, seg.n, n_in, ncols, static_cast<cudaStream_t>(stream));
    launch_check();
}

}  // namespace granite::models::qwen4exp::kernels
