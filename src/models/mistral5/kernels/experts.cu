// src/models/mistral5/kernels/experts.cu - the routed experts' IQ3_XXS rows on the FP16 tensor cores
// (granite/models/mistral5/kernels.hpp).
//
// A weight is d (2 s + 1) m / 4: its 256-value block's FP16 d, its 32 values' 4-bit s and a codebook magnitude m with a
// sign. The signed magnitudes are exact FP16 operands, so a row's 32 values are two k16 products against FP16
// activations from zero, scaled by d (2 s + 1) / 4 into the row's fp32 sum. A warp takes one 256-value block of sixteen
// rows; the blocks of a row are added in their order. An entry's values depend on its own activations alone, so a
// window's row and a prompt chunk's rows get the same bits.
#include "granite/models/mistral5/kernels.hpp"

#include "granite/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "granite/ggml/ggml_common.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

namespace bk = granite::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kBlockBytes = 98;   // block_iq3_xxs: d, 64 codebook indices, 8 words of signs and scale
constexpr int kTiles = 2;         // column tiles of 8 entries a pass over a group's weights, at most: more would
                                  // share a decode further and leave fewer blocks on a multiprocessor
constexpr int kRowsBlock = 16;
constexpr float kHalfMax = 65504.0f;
static_assert(sizeof(block_iq3_xxs) == kBlockBytes, "the IQ3_XXS block this reads");

// table[q]: the four magnitudes of codebook entry q as FP16.
__global__ void expert_table_kernel(uint2* __restrict__ table) {
    const uint32_t m = iq3xxs_grid[threadIdx.x];
    uint32_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __half_as_ushort(__float2half((float) ((m >> (8 * j)) & 255u)));
    table[threadIdx.x] = make_uint2(h[0] | h[1] << 16, h[2] | h[3] << 16);
}

__global__ void half_rows_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __half_as_ushort(__float2half(fminf(fmaxf(x[i], -kHalfMax), kHalfMax)));
}

// d = a b on mma.m16n8k16 with FP16 operands, in fp32.
__device__ __forceinline__ void mma_f16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// 16 bytes of global memory into shared memory, past the thread's registers; copies_wait() before they are read.
__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copies_wait() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}

// A signed FP16 quad: the four sign bits of codebook word w (0..7) of a 32-value group, from its 7 sign bits and their
// parity.
__device__ __forceinline__ uint2 signed_quad(uint2 q, uint32_t aux, int w) {
    const uint32_t v = (aux >> (7 * (w >> 1))) & 127u;
    const uint32_t n = ((v ^ ((__popc(v) & 1u) << 7)) >> (4 * (w & 1))) & 15u;
    // bits 0 and 1 to bits 15 and 31, then bits 2 and 3: each product's terms fall on separate bits
    return make_uint2(q.x ^ ((n * 0x40008000u) & 0x80008000u), q.y ^ ((n * 0x10002000u) & 0x80008000u));
}
// Block `blk` (2-byte aligned) of a row, its 32-value group `sb`: values 4 t .. 4 t + 3 (lo) and 16 + 4 t ..
// 16 + 4 t + 3 (hi) as signed magnitudes, and the group's 2 s + 1.
__device__ __forceinline__ void quads(const uint8_t* blk, int sb, int t, const uint2* __restrict__ s_table, uint2& lo, uint2& hi,
                                      float& odd) {
    const uint16_t* a = reinterpret_cast<const uint16_t*>(blk + 66 + 4 * sb);
    const uint32_t aux = (uint32_t) a[0] | ((uint32_t) a[1] << 16);
    lo = signed_quad(s_table[blk[2 + 8 * sb + t]], aux, t);
    hi = signed_quad(s_table[blk[6 + 8 * sb + t]], aux, 4 + t);
    odd = (float) (2 * (aux >> 28) + 1);
}

// Grid (blocks of 16 rows, groups): rows [16 blockIdx.x, + 16) of each of the block's groups' matrices at `w_off` in
// their blobs (NB 256-value blocks a row), copied whole into shared memory (its lanes' reads of the blob side by side;
// asynchronous copies when the rows start on a 16-byte boundary, which leave the processor's issue slots to the decode),
// against the group's entries' activations, up to 8 kTiles entries a pass.
// UP: an entry's activations are row ent[e] of x and its values go through the squared ReLU into y as FP16,
// [entries][rows]; else they are row e of x and its values go to row ent[e] of y, fp32 [.][rows].
template <int NB, bool UP>
__global__ void __launch_bounds__(32 * NB) expert_rows_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent, const uint16_t* __restrict__ x,
                                                              const uint2* __restrict__ table, size_t w_off, int rows,
                                                              float cap, void* __restrict__ y) {
    bk::pdl_wait();
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    constexpr int K = 256 * NB, kRowBytes = kBlockBytes * NB, kImage = kRowsBlock * kRowBytes;
    constexpr int CT = kTiles;
    __shared__ float s_part[CT * 8 * kRowsBlock * NB];
    __shared__ uint2 s_table[256];
    __shared__ __align__(16) uint8_t s_rows[kImage];
    const int tid = threadIdx.x, p = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * kRowsBlock;
    for (int i = tid; i < 256; i += 32 * NB) s_table[i] = table[i];
    const uint8_t* wa = s_rows + g * kRowBytes + kBlockBytes * p;
    const uint8_t* wb = wa + 8 * kRowBytes;
    for (int gi = blockIdx.y; gi < ng; gi += gridDim.y) {
        const uint8_t* w = reinterpret_cast<const uint8_t*>(grp_ptr[gi]) + w_off + (size_t) row0 * kRowBytes;
        if (((size_t) w & 15) == 0) {
            for (int i = tid; i < kImage / 16; i += 32 * NB) copy16(s_rows + 16 * i, w + 16 * i);
            copies_wait();
        } else if (((size_t) w & 3) == 0) {
            for (int i = tid; i < kImage / 4; i += 32 * NB)
                reinterpret_cast<uint32_t*>(s_rows)[i] = __ldg(reinterpret_cast<const uint32_t*>(w) + i);
        } else {
            for (int i = tid; i < kImage / 2; i += 32 * NB)
                reinterpret_cast<uint16_t*>(s_rows)[i] = __ldg(reinterpret_cast<const uint16_t*>(w) + i);
        }
        __syncthreads();
        const float da = 0.25f * __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(wa)));
        const float db = 0.25f * __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(wb)));
        const int e0 = grp_start[gi], e1 = grp_start[gi + 1];
        for (int e = e0; e < e1; e += 8 * CT) {
            const int ne = min(8 * CT, e1 - e);
            // the thread's entry of each tile (B fragment column g), at its values 4 t .. 4 t + 3 of a group's halves
            const uint16_t* xg[CT];
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int c = 8 * ct + g;
                xg[ct] = c < ne ? x + (size_t) (UP ? ent[e + c] : e + c) * K + 256 * p + 4 * t : nullptr;
            }
            float acc[CT][4] = {};
            const float zero[4] = {};
#pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                uint2 la, ha, lb, hb;
                float oa, ob;
                quads(wa, sb, t, s_table, la, ha, oa);
                quads(wb, sb, t, s_table, lb, hb, ob);
                const uint32_t a0[4] = {la.x, lb.x, la.y, lb.y}, a1[4] = {ha.x, hb.x, ha.y, hb.y};
                const float sa = __fmul_rn(da, oa), sb_ = __fmul_rn(db, ob);
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    if (8 * ct >= ne) break;   // block-uniform: the tiles past the pass's entries
                    uint2 b0 = make_uint2(0u, 0u), b1 = b0;
                    if (xg[ct]) {
                        b0 = __ldg(reinterpret_cast<const uint2*>(xg[ct] + 32 * sb));
                        b1 = __ldg(reinterpret_cast<const uint2*>(xg[ct] + 32 * sb + 16));
                    }
                    float d[4];
                    mma_f16_k16(d, a0, b0.x, b0.y, zero);
                    mma_f16_k16(d, a1, b1.x, b1.y, d);
                    acc[ct][0] = __fmaf_rn(d[0], sa, acc[ct][0]);
                    acc[ct][1] = __fmaf_rn(d[1], sa, acc[ct][1]);
                    acc[ct][2] = __fmaf_rn(d[2], sb_, acc[ct][2]);
                    acc[ct][3] = __fmaf_rn(d[3], sb_, acc[ct][3]);
                }
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (8 * ct >= ne) break;   // block-uniform
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int c = 8 * ct + 2 * t + (q & 1), row = 8 * (q >> 1) + g;
                    s_part[(c * kRowsBlock + row) * NB + p] = acc[ct][q];
                }
            }
            __syncthreads();
            for (int i = tid; i < ne * kRowsBlock; i += 32 * NB) {
                const int c = i / kRowsBlock, row = i % kRowsBlock;
                const float* part = s_part + i * NB;
                float v = part[0];
#pragma unroll
                for (int b = 1; b < NB; ++b) v = __fadd_rn(v, part[b]);
                if constexpr (UP) {
                    const float r = fmaxf(cap * tanhf(v / cap), 0.0f);
                    static_cast<uint16_t*>(y)[(size_t) (e + c) * rows + row0 + row] =
                        __half_as_ushort(__float2half(fminf(__fmul_rn(r, r), kHalfMax)));
                } else {
                    static_cast<float*>(y)[(size_t) ent[e + c] * rows + row0 + row] = v;
                }
            }
            __syncthreads();
        }
    }
}

}  // namespace

void expert_table(void* table, void* stream) {
    expert_table_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(static_cast<uint2*>(table));
    check("expert_table");
}

void half_rows(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(half_rows_kernel, dim3((unsigned) std::min<int64_t>((n + 255) / 256, 4096)), dim3(256), 0,
                   (cudaStream_t) stream, x, y, n);
    check("half_rows");
}

void expert_rows(const ExpertRun& r, const uint16_t* x, uint16_t* hidden, float* out, void* stream) {
    if (r.groups <= 0) return;
    if (r.n_embd != 768 || (r.n_ff != 2048 && r.n_ff != 4096))
        throw std::invalid_argument("mistral5 expert_rows: the experts' shapes");
    const auto st = (cudaStream_t) stream;
    const auto* table = static_cast<const uint2*>(r.table);
    const size_t down_off = (size_t) r.n_ff * 3 * kBlockBytes;
    bk::launch_pdl(expert_rows_kernel<3, true>, dim3(r.n_ff / kRowsBlock, r.groups), dim3(96), 0, st, r.ptr, r.start,
                   r.n_groups, r.tok, x, table, (size_t) 0, r.n_ff, r.cap, (void*) hidden);
    const dim3 grid(r.n_embd / kRowsBlock, r.groups);
    if (r.n_ff == 2048)
        bk::launch_pdl(expert_rows_kernel<8, false>, grid, dim3(256), 0, st, r.ptr, r.start, r.n_groups, r.dst,
                       (const uint16_t*) hidden, table, down_off, r.n_embd, r.cap, (void*) out);
    else
        bk::launch_pdl(expert_rows_kernel<16, false>, grid, dim3(512), 0, st, r.ptr, r.start, r.n_groups, r.dst,
                       (const uint16_t*) hidden, table, down_off, r.n_embd, r.cap, (void*) out);
    check("expert_rows");
}

}  // namespace granite::models::mistral5
