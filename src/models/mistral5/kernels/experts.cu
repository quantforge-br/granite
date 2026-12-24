// src/models/mistral5/kernels/experts.cu - the routed experts' IQ rows on the FP16 tensor cores
// (granite/models/mistral5/kernels.hpp).
//
// A weight is u d (2 s + 1) m: its 256-value block's FP16 d, a 4-bit s of its 32 or 16 values, the format's unit u and a
// codebook magnitude m with a sign. The signed magnitudes are exact FP16 operands, so a row's 32 values are two k16
// products against FP16 activations from zero, scaled by u d (2 s + 1) into the row's fp32 sum. A warp takes one
// 256-value block of sixteen rows; the blocks of a row are added in their order. An entry's values depend on its own
// activations alone, so a window's row and a prompt chunk's rows get the same bits.
//
// A block's bytes are read in the order of expert_order, where a thread's two codebook indices of a group lie side by
// side, and so do their signs and their indices' high bits.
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

enum Iq { kIq2xxs = 16, kIq3xxs = 18, kIq3s = 21, kIq2s = 22 };   // ggml's types
constexpr int kTiles = 2;         // column tiles of 8 entries a pass over a group's weights, at most: more would
                                  // share a decode further and leave fewer blocks on a multiprocessor
constexpr int kRowsBlock = 16;
constexpr float kHalfMax = 65504.0f;

// A format's block, its unit and its operand table (`table` words of eight bytes at `at`). The IQ3 formats' holds an index's
// four FP16 magnitudes. The IQ2 formats' holds the 256 quads of four 2-bit codes, then each index's eight codes in two bytes.
template <int F>
struct Format;
template <> struct Format<kIq3xxs> { static constexpr int bytes = sizeof(block_iq3_xxs), at = 0, table = 256; static constexpr float unit = 0.25f; };
template <> struct Format<kIq3s> { static constexpr int bytes = sizeof(block_iq3_s), at = 256, table = 512; static constexpr float unit = 1.0f; };
template <> struct Format<kIq2xxs> { static constexpr int bytes = sizeof(block_iq2_xxs), at = 768, table = 256 + 64; static constexpr float unit = 0.125f; };
template <> struct Format<kIq2s> { static constexpr int bytes = sizeof(block_iq2_s), at = 1088, table = 256 + 256; static constexpr float unit = 0.125f; };
static_assert(Format<kIq2xxs>::bytes == expert_block_bytes(kIq2xxs) && Format<kIq3xxs>::bytes == expert_block_bytes(kIq3xxs) &&
                  Format<kIq3s>::bytes == expert_block_bytes(kIq3s) && Format<kIq2s>::bytes == expert_block_bytes(kIq2s),
              "the blocks this reads");
static_assert((Format<kIq2s>::at + Format<kIq2s>::table) * 8 == kExpertTableBytes, "the tables one after another");

__device__ __forceinline__ uint2 half_quad(int m0, int m1, int m2, int m3) {
    const auto h = [](int m) { return (uint32_t) __half_as_ushort(__float2half((float) m)); };
    return make_uint2(h(m0) | h(m1) << 16, h(m2) | h(m3) << 16);
}
__device__ __forceinline__ uint2 half_quad(uint32_t m) {
    return half_quad(m & 255u, (m >> 8) & 255u, (m >> 16) & 255u, m >> 24);
}
// The 2-bit codes of an IQ2 index's magnitudes: 8, 25 and 43.
__device__ __forceinline__ uint16_t codes(uint64_t grid) {
    uint32_t c = 0;
    for (int j = 0; j < 8; ++j) {
        const uint32_t m = (uint32_t) (grid >> (8 * j)) & 255u;
        c |= (m == 8u ? 0u : m == 25u ? 1u : 2u) << (2 * j);
    }
    return (uint16_t) c;
}
// Every format's table, a thread an index.
__global__ void expert_table_kernel(uint2* __restrict__ table) {
    const int q = threadIdx.x;
    if (q < 256) table[Format<kIq3xxs>::at + q] = half_quad(iq3xxs_grid[q]);
    if (q < 512) table[Format<kIq3s>::at + q] = half_quad(iq3s_grid[q]);
    uint2 *t2xxs = table + Format<kIq2xxs>::at, *t2s = table + Format<kIq2s>::at;
    if (q < 256) {
        const auto m = [&](int j) { const int c = (q >> (2 * j)) & 3; return c == 0 ? 8 : c == 1 ? 25 : 43; };
        t2xxs[q] = t2s[q] = half_quad(m(0), m(1), m(2), m(3));
        reinterpret_cast<uint16_t*>(t2xxs + 256)[q] = codes(iq2xxs_grid[q]);
    }
    reinterpret_cast<uint16_t*>(t2s + 256)[q] = codes(iq2s_grid[q]);
}

// A block from the file's order to the one expert_rows reads, in place. Group s is a block's values 32 s to 32 s + 31,
// thread t takes its values 4 t to 4 t + 3 (h = 0) and 16 + 4 t to 19 + 4 t (h = 1).
//   IQ3_XXS, IQ3_S: byte 2 + 8 s + 2 t + h is index t + 4 h of the group.
//   IQ3_S: byte 66 + 4 s + t the signs of both (h = 1 in the high nibble); bit 2 s + h of the 16-bit word t at 98 their
//     indices' high bits; the scales as they are.
//   IQ2_XXS, IQ2_S: the group's 8-value index l + 2 h (l = t / 2) at byte 2 + 8 s + 2 l + h (IQ2_S: 2 + 4 s + 2 l + h).
//   IQ2_S: byte 34 + 4 s + t the signs of both; bits 4 s + 2 h of the 32-bit word l at 66 the index's high bits.
template <int F>
__device__ __forceinline__ void block_order(const uint8_t* b, uint8_t* o) {
    constexpr int words = F == kIq2s ? 4 : 8;   // bytes of a group's indices (and of what lies between them)
#pragma unroll
    for (int i = 0; i < Format<F>::bytes; ++i) o[i] = b[i];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if constexpr (F == kIq3xxs || F == kIq3s) {
#pragma unroll
            for (int t = 0; t < 4; ++t) o[2 + 8 * s + 2 * t] = b[2 + 8 * s + t], o[3 + 8 * s + 2 * t] = b[6 + 8 * s + t];
        } else {
#pragma unroll
            for (int l = 0; l < 2; ++l) o[2 + words * s + 2 * l] = b[2 + words * s + l], o[3 + words * s + 2 * l] = b[4 + words * s + l];
        }
    }
    if constexpr (F == kIq3s || F == kIq2s) {
        constexpr int signs = F == kIq3s ? 66 : 34, high = F == kIq3s ? 98 : 66;             // here
        constexpr int file_signs = F == kIq3s ? 74 : 34, file_high = 66;                      // in the file
        uint32_t bits[4] = {};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint32_t v = b[file_high + s];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int nibble = 4 * (t & 1), at = file_signs + 4 * s + (t >> 1);
                o[signs + 4 * s + t] = (uint8_t) (((b[at] >> nibble) & 15u) | ((b[at + 2] >> nibble) & 15u) << 4);
                if constexpr (F == kIq3s) bits[t] |= (((v >> t) & 1u) | ((v >> (4 + t)) & 1u) << 1) << (2 * s);
                else if (t < 2) bits[t] |= (((v >> (2 * t)) & 3u) | ((v >> (4 + 2 * t)) & 3u) << 2) << (4 * s);
            }
        }
        constexpr int bytes = F == kIq3s ? 2 : 4, count = F == kIq3s ? 4 : 2;
#pragma unroll
        for (int t = 0; t < count; ++t)
#pragma unroll
            for (int k = 0; k < bytes; ++k) o[high + bytes * t + k] = (uint8_t) (bits[t] >> (8 * k));
    }
}
// Blocks [0, blocks) of `n` matrices, `stride` bytes apart, a block a thread.
template <int F>
__global__ void expert_order_kernel(uint8_t* first, int64_t stride, int n, int64_t blocks) {
    constexpr int B = Format<F>::bytes;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n * blocks; i += (int64_t) gridDim.x * blockDim.x) {
        auto* at = reinterpret_cast<uint16_t*>(first + i / blocks * stride + i % blocks * B);
        uint16_t w[B / 2];
        uint8_t b[B], o[B];
#pragma unroll
        for (int k = 0; k < B / 2; ++k) w[k] = at[k], b[2 * k] = (uint8_t) w[k], b[2 * k + 1] = (uint8_t) (w[k] >> 8);
        block_order<F>(b, o);
#pragma unroll
        for (int k = 0; k < B / 2; ++k) at[k] = (uint16_t) (o[2 * k] | o[2 * k + 1] << 8);
    }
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

__device__ __forceinline__ uint32_t word2(const uint8_t* p) {   // a 2-byte aligned word
    const auto* a = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) a[0] | ((uint32_t) a[1] << 16);
}
// FP16 magnitudes under four sign bits: bits 0 and 1 to bits 15 and 31, then bits 2 and 3 (each product's terms fall on
// separate bits).
__device__ __forceinline__ uint2 with_signs(uint2 q, uint32_t n) {
    return make_uint2(q.x ^ ((n * 0x40008000u) & 0x80008000u), q.y ^ ((n * 0x10002000u) & 0x80008000u));
}
// Eight sign bits from the seven a file keeps: the eighth makes their number even.
__device__ __forceinline__ uint32_t even(uint32_t v) { return v ^ ((__popc(v) & 1u) << 7); }

// What a thread reads once of a block for its eight groups: the high bits of its indices and the groups' scales.
struct Side {
    uint32_t high, scale[2];
};
template <int F>
__device__ __forceinline__ Side block_side(const uint8_t* blk, int t) {
    Side v = {};
    if constexpr (F == kIq3s) v.high = reinterpret_cast<const uint16_t*>(blk + 98)[t], v.scale[0] = word2(blk + 106);
    if constexpr (F == kIq2s) v.high = word2(blk + 66 + 4 * (t >> 1)), v.scale[0] = word2(blk + 74), v.scale[1] = word2(blk + 78);
    return v;
}
// Block `blk` (2-byte aligned) of a row, its 32-value group `sb`: values 4 t .. 4 t + 3 (lo) and 16 + 4 t ..
// 16 + 4 t + 3 (hi) as signed magnitudes, and their 2 s + 1.
template <int F>
__device__ __forceinline__ void quads(const uint8_t* blk, const Side& side, int sb, int t, const uint2* __restrict__ table,
                                      uint2& lo, uint2& hi, float& odd_lo, float& odd_hi) {
    if constexpr (F == kIq3xxs) {
        const uint32_t q = reinterpret_cast<const uint16_t*>(blk + 2 + 8 * sb)[t], aux = word2(blk + 66 + 4 * sb);
        const auto signs = [&](int w) { return (even((aux >> (7 * (w >> 1))) & 127u) >> (4 * (w & 1))) & 15u; };
        lo = with_signs(table[q & 255u], signs(t));
        hi = with_signs(table[q >> 8], signs(4 + t));
        odd_lo = odd_hi = (float) (2 * (aux >> 28) + 1);
    } else if constexpr (F == kIq3s) {
        const uint32_t q = reinterpret_cast<const uint16_t*>(blk + 2 + 8 * sb)[t], n = blk[66 + 4 * sb + t], h = side.high >> (2 * sb);
        lo = with_signs(table[(q & 255u) | (h & 1u) << 8], n & 15u);
        hi = with_signs(table[(q >> 8) | (h & 2u) << 7], n >> 4);
        odd_lo = odd_hi = (float) (2 * ((side.scale[0] >> (4 * sb)) & 15u) + 1);
    } else {
        const int l = t >> 1, w = t & 1;
        const auto quad = [&](uint32_t index) { return table[reinterpret_cast<const uint8_t*>(table + 256)[2 * index + w]]; };
        if constexpr (F == kIq2s) {
            const uint32_t q = reinterpret_cast<const uint16_t*>(blk + 2 + 4 * sb)[l], n = blk[34 + 4 * sb + t], h = side.high >> (4 * sb);
            const uint32_t s = side.scale[sb >> 2] >> (8 * (sb & 3));
            lo = with_signs(quad((q & 255u) | (h & 3u) << 8), n & 15u);
            hi = with_signs(quad((q >> 8) | (h & 12u) << 6), n >> 4);
            odd_lo = (float) (2 * (s & 15u) + 1), odd_hi = (float) (2 * ((s >> 4) & 15u) + 1);
        } else {
            const uint32_t q = reinterpret_cast<const uint16_t*>(blk + 2 + 8 * sb)[l], aux = word2(blk + 6 + 8 * sb);
            lo = with_signs(quad(q & 255u), (even((aux >> (7 * l)) & 127u) >> (4 * w)) & 15u);
            hi = with_signs(quad(q >> 8), (even((aux >> (14 + 7 * l)) & 127u) >> (4 * w)) & 15u);
            odd_lo = odd_hi = (float) (2 * (aux >> 28) + 1);
        }
    }
}

// Grid (blocks of 16 rows, groups): rows [16 blockIdx.x, + 16) of each of the block's groups' matrices at `w_off` in
// their blobs (NB 256-value blocks a row), copied whole into shared memory (its lanes' reads of the blob side by side;
// asynchronous copies when the rows start on a 16-byte boundary, which leave the processor's issue slots to the decode),
// against the group's entries' activations, up to 8 kTiles entries a pass.
// UP: an entry's activations are row ent[e] of x and its values go through the squared ReLU into y as FP16,
// [entries][rows]; else they are row e of x and its values go to row ent[e] of y, fp32 [.][rows].
template <int F, int NB, bool UP>
__global__ void __launch_bounds__(32 * NB) expert_rows_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent, const uint16_t* __restrict__ x,
                                                              const uint2* __restrict__ table, size_t w_off, int rows,
                                                              float cap, void* __restrict__ y) {
    bk::pdl_wait();
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    constexpr int kBlockBytes = Format<F>::bytes, kTable = Format<F>::table;
    constexpr int K = 256 * NB, kRowBytes = kBlockBytes * NB, kImage = kRowsBlock * kRowBytes;
    constexpr int CT = kTiles;
    __shared__ float s_part[CT * 8 * kRowsBlock * NB];
    __shared__ uint2 s_table[kTable];
    __shared__ __align__(16) uint8_t s_rows[kImage];
    const int tid = threadIdx.x, p = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * kRowsBlock;
    for (int i = tid; i < kTable; i += 32 * NB) s_table[i] = table[Format<F>::at + i];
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
        const float da = Format<F>::unit * __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(wa)));
        const float db = Format<F>::unit * __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(wb)));
        const Side ia = block_side<F>(wa, t), ib = block_side<F>(wb, t);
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
                float oa, ob, pa, pb;   // the scales of the group's two halves: one but for IQ2_S
                quads<F>(wa, ia, sb, t, s_table, la, ha, oa, pa);
                quads<F>(wb, ib, sb, t, s_table, lb, hb, ob, pb);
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
                    if constexpr (F == kIq2s) {
                        const float ta = __fmul_rn(da, pa), tb = __fmul_rn(db, pb);
                        float f[4];
                        mma_f16_k16(f, a1, b1.x, b1.y, zero);
                        acc[ct][0] = __fmaf_rn(d[0], sa, acc[ct][0]);
                        acc[ct][1] = __fmaf_rn(d[1], sa, acc[ct][1]);
                        acc[ct][2] = __fmaf_rn(d[2], sb_, acc[ct][2]);
                        acc[ct][3] = __fmaf_rn(d[3], sb_, acc[ct][3]);
                        acc[ct][0] = __fmaf_rn(f[0], ta, acc[ct][0]);
                        acc[ct][1] = __fmaf_rn(f[1], ta, acc[ct][1]);
                        acc[ct][2] = __fmaf_rn(f[2], tb, acc[ct][2]);
                        acc[ct][3] = __fmaf_rn(f[3], tb, acc[ct][3]);
                        continue;
                    }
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

// The kernels of a format: an expert's up rows, its down rows of 2,048 or 4,096 values.
template <int F>
void launch_up(const ExpertRun& r, const uint16_t* x, const uint2* table, void* hidden, cudaStream_t st) {
    bk::launch_pdl(expert_rows_kernel<F, 3, true>, dim3(r.n_ff / kRowsBlock, r.groups), dim3(96), 0, st, r.ptr, r.start,
                   r.n_groups, r.tok, x, table, (size_t) 0, r.n_ff, r.cap, hidden);
}
template <int F, int NB>
void launch_down_rows(const ExpertRun& r, const uint16_t* hidden, const uint2* table, size_t off, void* out, cudaStream_t st) {
    bk::launch_pdl(expert_rows_kernel<F, NB, false>, dim3(r.n_embd / kRowsBlock, r.groups), dim3(32 * NB), 0, st, r.ptr,
                   r.start, r.n_groups, r.dst, hidden, table, off, r.n_embd, r.cap, out);
}
template <int F>
void launch_down(const ExpertRun& r, const uint16_t* hidden, const uint2* table, size_t off, void* out, cudaStream_t st) {
    if (r.n_ff == 2048) launch_down_rows<F, 8>(r, hidden, table, off, out, st);
    else launch_down_rows<F, 16>(r, hidden, table, off, out, st);
}

}  // namespace

void expert_table(void* table, void* stream) {
    expert_table_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(static_cast<uint2*>(table));
    check("expert_table");
}

void expert_order(void* first, int64_t stride, int n, int64_t blocks, int type, void* stream) {
    const auto launch = [&](auto kernel) {
        const int64_t groups = (n * blocks + 255) / 256;
        kernel<<<dim3((unsigned) std::min<int64_t>(groups, 1 << 16)), 256, 0, (cudaStream_t) stream>>>(static_cast<uint8_t*>(first), stride, n, blocks);
    };
    switch (type) {
        case kIq2xxs: launch(expert_order_kernel<kIq2xxs>); break;
        case kIq3xxs: launch(expert_order_kernel<kIq3xxs>); break;
        case kIq3s: launch(expert_order_kernel<kIq3s>); break;
        case kIq2s: launch(expert_order_kernel<kIq2s>); break;
        default: throw std::invalid_argument("mistral5 expert_order: the experts' format");
    }
    check("expert_order");
}

void half_rows(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(half_rows_kernel, dim3((unsigned) std::min<int64_t>((n + 255) / 256, 4096)), dim3(256), 0,
                   (cudaStream_t) stream, x, y, n);
    check("half_rows");
}

void expert_rows(const ExpertRun& r, const uint16_t* x, uint16_t* hidden, float* out, void* stream) {
    if (r.groups <= 0) return;
    if (r.n_embd != 768 || (r.n_ff != 2048 && r.n_ff != 4096) || !expert_format(r.up_type, true) || !expert_format(r.down_type, false))
        throw std::invalid_argument("mistral5 expert_rows: the experts' shapes or formats");
    const auto st = (cudaStream_t) stream;
    const auto* table = static_cast<const uint2*>(r.table);
    const size_t down_off = (size_t) r.n_ff * 3 * expert_block_bytes(r.up_type);
    if (r.up_type == kIq3s) launch_up<kIq3s>(r, x, table, hidden, st);
    else if (r.up_type == kIq3xxs) launch_up<kIq3xxs>(r, x, table, hidden, st);
    else launch_up<kIq2xxs>(r, x, table, hidden, st);
    if (r.down_type == kIq3xxs) launch_down<kIq3xxs>(r, hidden, table, down_off, out, st);
    else if (r.down_type == kIq2s) launch_down<kIq2s>(r, hidden, table, down_off, out, st);
    else launch_down<kIq3s>(r, hidden, table, down_off, out, st);
    check("expert_rows");
}

}  // namespace granite::models::mistral5
