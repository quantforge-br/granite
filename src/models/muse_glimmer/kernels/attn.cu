// src/models/muse_glimmer/kernels/attn.cu - the attention between its two products
// (granite/models/muse_glimmer/kernels.hpp): the heads' norms and rotation with the cache writes, and the causal
// attention over a window ring or over a 4-bit cache of every position.
//
// attn_prepare runs a block a (row, head) with a thread a value: the row's query heads, then one block for its key
// and value. A global layer's key and value are stored as the model was trained to read them: per 32 values, with
// low and high the group's least and largest,
//     scale = fp16(max((high - low > 0 ? high - low : |high|) / 15, 2^-24)), offset = fp16(low / scale),
//     code = clamp(rint(x / scale - offset), 0, 15),  value read back = (code + offset) * scale.
//
// The attention runs on the tensor cores, a warp a row: the row's 16 query heads against the card's one key and value
// head, the positions dealt to blocks whose partial sums a second kernel merges (attend_kernel).
#include "granite/models/muse_glimmer/kernels.hpp"

#include "granite/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace granite::models::muse_glimmer {
namespace {

namespace bk = granite::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float h2f(unsigned bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }
__device__ __forceinline__ unsigned f2h(float v) { return __half_as_ushort(__float2half_rn(v)); }

// The warp's 32 values (one a lane) as a group of a cache cell: its codes into codes[16] and its word into *word.
__device__ __forceinline__ void kv_group(float v, uint8_t* codes, uint32_t* word) {
    const int lane = threadIdx.x & 31;
    float lo = v, hi = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    const float span = hi - lo > 0.0f ? hi - lo : fabsf(hi);
    const unsigned sb = f2h(fmaxf(span / 15.0f, 0x1p-24f));
    const float sc = h2f(sb);
    const unsigned ob = f2h(lo / sc);
    const int code = (int) fminf(fmaxf(rintf(v / sc - h2f(ob)), 0.0f), 15.0f);
    const int next = __shfl_xor_sync(0xffffffffu, code, 1);
    if (!(lane & 1)) codes[lane >> 1] = (uint8_t) (code | next << 4);
    if (lane == 0) *word = sb | ob << 16;
}

// Block (t, s): s < n_head a query head of row t; s == n_head the row's key and value.
__global__ void __launch_bounds__(kHeadDim) attn_prepare_kernel(const float* __restrict__ proj, int64_t ld, int n_head,
                                                                 int64_t pos0, float eps, float qk_scale,
                                                                 const float* __restrict__ inv_freq, float* __restrict__ q,
                                                                 uint16_t* __restrict__ rk, uint16_t* __restrict__ rv,
                                                                 int64_t cap, uint8_t* __restrict__ cells, int64_t stride,
                                                                 const int32_t* __restrict__ tree) {
    __shared__ float x[kHeadDim];
    __shared__ float part[kHeadDim / 32];
    const int64_t t = blockIdx.x, at = pos0 + t, pos = tree ? pos0 + tree[t * kTreeSlots] : at;
    const int s = blockIdx.y, d = threadIdx.x;
    const bool key = s == n_head;
    const float* row = proj + (size_t) t * ld;
    const float v = row[(key ? 2 * n_head : s) * kHeadDim + d];
    const float ws = warp_sum(v * v);
    if ((d & 31) == 0) part[d >> 5] = ws;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    float xv = v * (1.0f / sqrtf(ss / (float) kHeadDim + eps));
    if (!key) xv *= qk_scale;
    if (inv_freq) {
        x[d] = xv;
        __syncthreads();
        const int i = d & 63;
        float sn, cs;
        sincosf((float) pos * inv_freq[i], &sn, &cs);
        cs = bk::f32_from_bf16(bk::bf16_from_f32(cs));
        sn = bk::f32_from_bf16(bk::bf16_from_f32(sn));
        const float a = x[i], b = x[i + 64];
        xv = d < 64 ? a * cs - b * sn : b * cs + a * sn;
    }
    if (!key) {
        q[((size_t) t * n_head + s) * kHeadDim + d] = xv;
        return;
    }
    const float vv = row[(2 * n_head + 1) * kHeadDim + d];
    if (rk) {
        const size_t cell = (size_t) (at % cap) * kHeadDim + d;
        rk[cell] = (uint16_t) f2h(xv);
        rv[cell] = (uint16_t) f2h(vv);
        return;
    }
    uint8_t* c = cells + (size_t) at * stride;
    const int g = d >> 5;
    kv_group(xv, c + 16 * g, reinterpret_cast<uint32_t*>(c + kKvCodes) + g);
    kv_group(vv, c + kKvCodes + kKvWords + 16 * g, reinterpret_cast<uint32_t*>(c + 2 * kKvCodes + kKvWords) + g);
}

// ---- the attention on the tensor cores ---------------------------------------------------------------------------------
constexpr int kTile = 64;                    // positions a block holds in shared memory at a time
constexpr int kSplits = 64;                  // the blocks a window's rows deal their tiles to
constexpr int kChunkBlocks = 164;            // the blocks a chunk's launch aims at
constexpr int kPart = kHeadDim + 4;          // a block's partial of a head: the 128 sums, the largest score, the sum; 16-byte words
constexpr int kKeyLd = kHeadDim / 2 + 4;     // words between a tile's keys: a product's lanes read 32 banks
constexpr int kValLd = kTile + 8;            // halves between a tile's value columns, for the same reason
constexpr float kNeg = -1e30f;
constexpr float kScoreLog2 = 0.08838834764831845f * 1.4426950408889634f;   // 128^-1/2 log2(e)

// c += a b on the tensor cores: a 16 x 16 FP16 (lane 4 g + c holds rows g and g + 8, columns 2 c, 2 c + 1 and those
// 8 on: a[0] row g, a[1] row g + 8, a[2] and a[3] the same rows' later columns), b 16 x 8 (the lane's column g, its rows
// 2 c, 2 c + 1 in b0 and those 8 on in b1), c 16 x 8 fp32 (rows g in c[0], c[1] and g + 8 in c[2], c[3], columns
// 2 c, 2 c + 1). The lower column or row is a word's low half.
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t half2_bits(float lo, float hi) { return f2h(lo) | f2h(hi) << 16; }

// 8 values of a cell's key or value (codes at `part`, its groups' words after them) from value 8 j, as FP16.
__device__ __forceinline__ uint4 cell8(const uint8_t* part, int j) {
    const uint32_t cb = reinterpret_cast<const uint32_t*>(part)[j];
    const uint32_t word = reinterpret_cast<const uint32_t*>(part + kKvCodes)[j >> 2];
    const float sc = h2f(word & 0xffffu), of = h2f(word >> 16);
    uint32_t w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
        w[e] = half2_bits(((float) ((cb >> (8 * e)) & 15u) + of) * sc, ((float) ((cb >> (8 * e + 4)) & 15u) + of) * sc);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Block (rows 8 x, split y), a warp a row: the row's query heads are a product's 16 rows. The block walks the tiles of
// kTile positions whose index is y past a multiple of `splits`, from the first its rows read: the tile's keys go to
// shared memory as FP16 rows and its values as FP16 columns (a cell's decoded once for the block's rows), then per 16
// positions each warp takes the scores Q K^T, an online softmax a head (the probabilities rounded to FP16, their sum
// the rounded ones') and P V into the head's 128 sums, all accumulated in fp32. A position outside a row's range has
// probability zero, and one outside every row's is staged as zeros. With `part` the block writes each head's
// {sums, largest score, sum} for the merge; without (one split) the sums over the sum to `out`.
//
// Only `slots` of the splits are launched, block y the split (rot + y) % splits: a window's positions reach a run of
// tiles, and a split none of them falls in would stage nothing and hand the merge zeros.
//
// A tree window's rows (`tree`, kTreeSlots words a row) sit at their depths and read the window's own positions from
// their ancestors' cells. A block whose tile reaches those positions also stages the window's rows' own keys and
// values, a node each, and a row takes each position from pos0 to its own from the node its path has there instead of
// from the tile. A row's sums are then those of a window whose rows are its path.
template <bool CELLS, bool TREE>
__global__ void __launch_bounds__(256, CELLS ? 2 : 0) attend_kernel(const float* __restrict__ q, const uint16_t* __restrict__ rk,
                                                      const uint16_t* __restrict__ rv, int64_t cap,
                                                      const uint8_t* __restrict__ cells, int64_t stride, int n_head,
                                                      int64_t pos0, int64_t T, int64_t window, int splits, int slots,
                                                      int rot, float* __restrict__ part, float* __restrict__ out,
                                                      const int32_t* __restrict__ tree) {
    __shared__ __align__(16) uint32_t ks[kTile][kKeyLd];
    __shared__ __align__(16) uint16_t vt[kHeadDim][kValLd];
    // a tree's nodes: a row's key as a tile's, its value as the row it is stored as (8 halves more: a lane's four
    // positions read four nodes' rows, and 32 banks)
    __shared__ __align__(16) uint32_t nk[TREE ? kRows : 1][kKeyLd];
    __shared__ __align__(16) uint16_t nv[TREE ? kRows : 1][kHeadDim + 8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int64_t t0 = (int64_t) blockIdx.x * 8, t = t0 + warp, tl = min(t0 + 7, T - 1);
    const bool live = t < T;
    // the rows' depths past pos0: a window's rows are a path, a tree's say theirs
    int64_t dt = t, dlo = t0, dhi = tl;
    if constexpr (TREE) {
        dt = tree[(live ? t : t0) * kTreeSlots];
        dlo = dhi = tree[t0 * kTreeSlots];
        for (int64_t u = t0 + 1; u <= tl; ++u) {
            const int64_t du = tree[u * kTreeSlots];
            dlo = min(dlo, du);
            dhi = max(dhi, du);
        }
    }
    const int64_t hi = pos0 + dt + 1, lo = window > 0 ? max((int64_t) 0, hi - window) : 0;
    const int64_t bhi = pos0 + dhi + 1, blo = window > 0 ? max((int64_t) 0, pos0 + dlo + 1 - window) : 0;

    uint32_t qa[kHeadDim / 16][4];
    {
        const float* qr = q + (size_t) (live ? t : t0) * n_head * kHeadDim;
        const bool h0 = live && g < n_head, h1 = live && g + 8 < n_head;
#pragma unroll
        for (int s = 0; s < kHeadDim / 16; ++s) {
            const float2 z = make_float2(0.0f, 0.0f);
            const float2 a = h0 ? *reinterpret_cast<const float2*>(qr + g * kHeadDim + 16 * s + 2 * c) : z;
            const float2 b = h1 ? *reinterpret_cast<const float2*>(qr + (g + 8) * kHeadDim + 16 * s + 2 * c) : z;
            const float2 d = h0 ? *reinterpret_cast<const float2*>(qr + g * kHeadDim + 16 * s + 8 + 2 * c) : z;
            const float2 e = h1 ? *reinterpret_cast<const float2*>(qr + (g + 8) * kHeadDim + 16 * s + 8 + 2 * c) : z;
            qa[s][0] = half2_bits(a.x * kScoreLog2, a.y * kScoreLog2);
            qa[s][1] = half2_bits(b.x * kScoreLog2, b.y * kScoreLog2);
            qa[s][2] = half2_bits(d.x * kScoreLog2, d.y * kScoreLog2);
            qa[s][3] = half2_bits(e.x * kScoreLog2, e.y * kScoreLog2);
        }
    }
    float m0 = kNeg, m1 = kNeg, l0 = 0.0f, l1 = 0.0f;
    float acc[kHeadDim / 8][4];
#pragma unroll
    for (int n = 0; n < kHeadDim / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

    const int64_t first = blo / kTile, split = (rot + (int64_t) blockIdx.y) % splits;
    for (int64_t tile = first + (split - first % splits + splits) % splits; tile * kTile < bhi; tile += splits) {
        const int64_t base = tile * kTile;
        const int64_t ring0 = CELLS ? 0 : base % cap;
        // The tile is staged as it is stored. A tree's rows take the 16s from the one that holds pos0 on with their
        // paths' nodes over the window's own positions.
        const int own = TREE && base + kTile > pos0 ? (int) (max(pos0 - base, (int64_t) 0) >> 4) : kTile / 16;
        // keys: 16 lanes a position, 8 values each
        for (int i = tid; i < kTile * 16; i += 256) {
            const int key = i >> 4, j = i & 15;
            const int64_t p = base + key;
            uint4 w = make_uint4(0u, 0u, 0u, 0u);
            if (p >= blo && p < bhi) {
                if constexpr (CELLS) {
                    w = cell8(cells + (size_t) p * stride, j);
                } else {
                    const int64_t r = ring0 + key < cap ? ring0 + key : ring0 + key - cap;
                    w = reinterpret_cast<const uint4*>(rk + (size_t) r * kHeadDim)[j];
                }
            }
            *reinterpret_cast<uint4*>(&ks[key][4 * j]) = w;
        }
        // values: a lane a position, its 8 values into their columns
        for (int i = tid; i < kTile * 16; i += 256) {
            const int j = i >> 6, key = i & 63;
            const int64_t p = base + key;
            uint4 w = make_uint4(0u, 0u, 0u, 0u);
            if (p >= blo && p < bhi) {
                if constexpr (CELLS) {
                    w = cell8(cells + (size_t) p * stride + kKvCodes + kKvWords, j);
                } else {
                    const int64_t r = ring0 + key < cap ? ring0 + key : ring0 + key - cap;
                    w = reinterpret_cast<const uint4*>(rv + (size_t) r * kHeadDim)[j];
                }
            }
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                vt[8 * j + 2 * e][key] = (uint16_t) (ws[e] & 0xffffu);
                vt[8 * j + 2 * e + 1][key] = (uint16_t) (ws[e] >> 16);
            }
        }
        if constexpr (TREE) {
            // the window's nodes, 16 lanes a node: row u's key and value are at pos0 + u
            if (own < kTile / 16)
                for (int i = tid; i < (int) T * 16; i += 256) {
                    const int u = i >> 4, j = i & 15;
                    const int64_t at = pos0 + u;
                    uint4 wk, wv;
                    if constexpr (CELLS) {
                        wk = cell8(cells + (size_t) at * stride, j);
                        wv = cell8(cells + (size_t) at * stride + kKvCodes + kKvWords, j);
                    } else {
                        const int64_t r = at % cap;
                        wk = reinterpret_cast<const uint4*>(rk + (size_t) r * kHeadDim)[j];
                        wv = reinterpret_cast<const uint4*>(rv + (size_t) r * kHeadDim)[j];
                    }
                    *reinterpret_cast<uint4*>(&nk[u][4 * j]) = wk;
                    *reinterpret_cast<uint4*>(&nv[u][8 * j]) = wv;
                }
        }
        __syncthreads();
        if (live) {
            for (int sub = 0; sub < kTile / 16; ++sub) {
                const int64_t sb = base + 16 * sub;
                if (sb >= hi || sb + 16 <= lo) continue;
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint32_t* k0 = ks[16 * sub + g];
                const uint32_t* k1 = ks[16 * sub + 8 + g];
                // a tree's row from pos0 to its own position: the node its path has there
                const bool path = TREE && sub >= own;
                const int32_t* tab = nullptr;
                if constexpr (TREE) {
                    tab = tree + t * kTreeSlots;
                    if (path) {
                        const int64_t p0 = sb + g, p1 = sb + 8 + g;
                        if (p0 >= pos0 && p0 < hi) k0 = nk[tab[1 + (p0 - pos0)]];
                        if (p1 >= pos0 && p1 < hi) k1 = nk[tab[1 + (p1 - pos0)]];
                    }
                }
#pragma unroll
                for (int s = 0; s < kHeadDim / 16; ++s) {
                    mma_f16(s0, qa[s], k0[8 * s + c], k0[8 * s + 4 + c]);
                    mma_f16(s1, qa[s], k1[8 * s + c], k1[8 * s + 4 + c]);
                }
                // the lane's positions 2 c, 2 c + 1, 8 + 2 c, 9 + 2 c of the 16: head g's scores, then head g + 8's
                float x[8] = {s0[0], s0[1], s1[0], s1[1], s0[2], s0[3], s1[2], s1[3]};
                if (sb < lo || sb + 16 > hi) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int64_t p = sb + 2 * c + (e & 1) + (e & 2) * 4;
                        if (p < lo || p >= hi) x[e] = x[e + 4] = -INFINITY;
                    }
                }
                float a0 = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])), a1 = fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]));
                a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 1));
                a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 1));
                a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 2));
                a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 2));
                const float n0 = fmaxf(m0, a0), n1 = fmaxf(m1, a1);
                const float f0 = exp2f(m0 - n0), f1 = exp2f(m1 - n1);
                m0 = n0;
                m1 = n1;
                const __half2 p00 = __floats2half2_rn(exp2f(x[0] - n0), exp2f(x[1] - n0));
                const __half2 p01 = __floats2half2_rn(exp2f(x[2] - n0), exp2f(x[3] - n0));
                const __half2 p10 = __floats2half2_rn(exp2f(x[4] - n1), exp2f(x[5] - n1));
                const __half2 p11 = __floats2half2_rn(exp2f(x[6] - n1), exp2f(x[7] - n1));
                const float2 r00 = __half22float2(p00), r01 = __half22float2(p01);
                const float2 r10 = __half22float2(p10), r11 = __half22float2(p11);
                l0 = l0 * f0 + ((r00.x + r00.y) + (r01.x + r01.y));
                l1 = l1 * f1 + ((r10.x + r10.y) + (r11.x + r11.y));
                if (__any_sync(0xffffffffu, f0 != 1.0f || f1 != 1.0f)) {
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        acc[n][0] *= f0;
                        acc[n][1] *= f0;
                        acc[n][2] *= f1;
                        acc[n][3] *= f1;
                    }
                }
                const uint32_t pa[4] = {*reinterpret_cast<const uint32_t*>(&p00), *reinterpret_cast<const uint32_t*>(&p10),
                                        *reinterpret_cast<const uint32_t*>(&p01), *reinterpret_cast<const uint32_t*>(&p11)};
                if (path) {
                    // the lane's four positions (2 c, 2 c + 1 and those 8 on), each from the tile's column or from a
                    // node's row: value 8 n + g is `step` halves on from value g
                    const uint16_t* vp[4];
                    int step[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int q = 16 * sub + 2 * c + (e & 1) + (e & 2) * 4;
                        const int64_t p = base + q;
                        const bool node = p >= pos0 && p < hi;
                        vp[e] = node ? &nv[tab[1 + (node ? p - pos0 : 0)]][g] : &vt[g][q];
                        step[e] = node ? 8 : 8 * kValLd;
                    }
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n)
                        mma_f16(acc[n], pa, (uint32_t) vp[0][n * step[0]] | (uint32_t) vp[1][n * step[1]] << 16,
                                (uint32_t) vp[2][n * step[2]] | (uint32_t) vp[3][n * step[3]] << 16);
                } else {
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        const uint32_t* vr = reinterpret_cast<const uint32_t*>(vt[8 * n + g]);
                        mma_f16(acc[n], pa, vr[8 * sub + c], vr[8 * sub + 4 + c]);
                    }
                }
            }
        }
        __syncthreads();
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (!live) return;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int h = g + 8 * hr;
        const bool mine = h < n_head;
        const float m = hr ? m1 : m0, l = hr ? l1 : l0;
        if (part) {
            float* o = part + (((size_t) t * n_head + (mine ? h : 0)) * slots + blockIdx.y) * kPart;
            if (mine && c == 0) {
                o[kHeadDim] = m;
                o[kHeadDim + 1] = l;
            }
            // a lane and the next hold four sums in a row: the even lane stores them as one word
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                const float x = acc[n][2 * hr], y = acc[n][2 * hr + 1];
                const float px = __shfl_xor_sync(0xffffffffu, x, 1), py = __shfl_xor_sync(0xffffffffu, y, 1);
                if (mine && (c & 1) == 0) *reinterpret_cast<float4*>(o + 8 * n + 2 * c) = make_float4(x, y, px, py);
            }
        } else if (mine) {
            float* o = out + ((size_t) t * n_head + h) * kHeadDim;
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                o[8 * n + 2 * c] = acc[n][2 * hr] / l;
                o[8 * n + 2 * c + 1] = acc[n][2 * hr + 1] / l;
            }
        }
    }
}

// Block (head, row), a thread a value: the row's splits as one softmax, in the splits' order. A split that held none
// of the row's positions adds exact zeros, and so does one that was not launched: the `slots` that were are taken
// from `start` on and around, which is their splits' order. Eight slots' values are read before the first is added:
// the sums are a chain, the reads are not.
__global__ void __launch_bounds__(kHeadDim) attend_merge_kernel(const float* __restrict__ part, int n_head, int slots,
                                                                 int start, float* __restrict__ out) {
    const size_t at = (size_t) blockIdx.y * n_head + blockIdx.x;
    const float* p = part + at * slots * kPart;
    float m = kNeg;
    for (int i = 0; i < slots; i += 8) {
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = i + e < slots ? p[(size_t) (i + e) * kPart + kHeadDim] : kNeg;
#pragma unroll
        for (int e = 0; e < 8; ++e) m = fmaxf(m, v[e]);
    }
    float l = 0.0f, a = 0.0f;
    for (int i = 0; i < slots; i += 8) {
        float pm[8], pl[8], pa[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (i + e >= slots) continue;
            const int b = start + i + e < slots ? start + i + e : start + i + e - slots;
            const float* pb = p + (size_t) b * kPart;
            pm[e] = pb[kHeadDim];
            pl[e] = pb[kHeadDim + 1];
            pa[e] = pb[threadIdx.x];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (i + e >= slots) continue;
            const float w = exp2f(pm[e] - m);
            l = fmaf(pl[e], w, l);
            a = fmaf(pa[e], w, a);
        }
    }
    out[at * kHeadDim + threadIdx.x] = a / l;
}

__global__ void __launch_bounds__(256) cells_copy_kernel(const uint4* __restrict__ src, int64_t src_ld, uint4* __restrict__ dst,
                                                         int64_t dst_ld, int words, int64_t n) {
    const int64_t total = n * words, step = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += step) {
        const int64_t p = i / words;
        const int64_t w = i - p * words;
        dst[p * dst_ld + w] = src[p * src_ld + w];
    }
}

// Thread i a 16-byte word: of a ring plane's cell (kHeadDim FP16), then of a position's cells.
__global__ void __launch_bounds__(256) tree_keep_kernel(uint4* __restrict__ ring, int planes, int64_t cap, uint4* __restrict__ cells,
                                                        int64_t words, int64_t pos0, TreePath path) {
    constexpr int kCellWords = kHeadDim / 8;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, in_ring = (int64_t) planes * kCellWords;
    if (i < in_ring) {
        uint4* plane = ring + (i / kCellWords) * cap * kCellWords;
        const int64_t w = i % kCellWords;
        for (int k = 1; k < path.len; ++k)
            if (path.row[k] != k) plane[((pos0 + k) % cap) * kCellWords + w] = plane[((pos0 + path.row[k]) % cap) * kCellWords + w];
    } else if (i - in_ring < words) {
        const int64_t w = i - in_ring;
        for (int k = 1; k < path.len; ++k)
            if (path.row[k] != k) cells[(pos0 + k) * words + w] = cells[(pos0 + path.row[k]) * words + w];
    }
}

void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("muse_glimmer ") + what + ": invalid arguments");
}


// The splits of a call's tiles: a window's from nothing but the kernel, so a row's bits are the same at any width.
int attn_splits(int64_t T) {
    if (T <= kRows) return kSplits;
    const int64_t tiles = (T + 7) / 8, fit = (int64_t) (attn_scratch_floats() / ((size_t) T * 16 * kPart));
    return (int) std::clamp<int64_t>((kChunkBlocks + tiles - 1) / tiles, 1, std::max<int64_t>(1, std::min<int64_t>(kSplits, fit)));
}

template <bool CELLS>
void attend(const float* q, const WindowCache* ring, const CellCache* cells, int n_head, int64_t pos0, int64_t T,
            int64_t window, float* scratch, float* out, cudaStream_t s, const char* what, const int32_t* tree) {
    const int splits = attn_splits(T);
    float* part = splits > 1 ? scratch : nullptr;
    need(!part || (reinterpret_cast<uintptr_t>(part) & 15) == 0, what);
    // a window's rows reach the tiles from the first row's first position to the last row's own: where those are fewer
    // than the splits, each is a split's only tile and the other splits are left out
    int slots = splits, rot = 0;
    if (T <= kRows) {
        const int64_t first = (window > 0 ? std::max<int64_t>(0, pos0 + 1 - window) : 0) / kTile, last = (pos0 + T - 1) / kTile;
        if (last - first + 1 < splits) {
            slots = (int) (last - first + 1);
            rot = (int) (first % splits);
        }
    }
    const dim3 grid((unsigned) ((T + 7) / 8), (unsigned) slots);
    const auto launch = [&](auto kernel) {
        kernel<<<grid, 256, 0, s>>>(q, ring ? ring->k : nullptr, ring ? ring->v : nullptr, ring ? ring->cap : 1,
                                    cells ? cells->cells : nullptr, cells ? cells->stride : 0, n_head, pos0, T, window, splits, slots,
                                    rot, part, out, tree);
    };
    if (tree) launch(attend_kernel<CELLS, true>);
    else launch(attend_kernel<CELLS, false>);
    check(what);
    if (!part) return;
    // the launched splits in their order: the ones past the turn of the splits' count first
    const int start = rot + slots > splits ? splits - rot : 0;
    attend_merge_kernel<<<dim3((unsigned) n_head, (unsigned) T), kHeadDim, 0, s>>>(part, n_head, slots, start, out);
    check(what);
}

}  // namespace

size_t attn_scratch_floats() { return (size_t) kRows * 16 * kSplits * kPart; }

void attn_prepare(const float* proj, int64_t ld, int64_t T, int n_head, int64_t pos0, float eps, float qk_scale,
                  const float* inv_freq, float* q, const WindowCache* ring, const CellCache* cells, void* stream,
                  const int32_t* tree) {
    if (T <= 0) return;
    need(n_head > 0 && ld >= (int64_t) (2 * n_head + 2) * kHeadDim && pos0 >= 0 && (ring != nullptr) != (cells != nullptr) &&
             (!ring || (ring->cap > 0 && ring->k && ring->v)) && (!cells || (cells->cells && cells->stride >= kKvCell)) &&
             (!tree || T <= kRows),
         "attn_prepare");
    const dim3 grid((unsigned) T, (unsigned) (n_head + 1));
    attn_prepare_kernel<<<grid, kHeadDim, 0, (cudaStream_t) stream>>>(
        proj, ld, n_head, pos0, eps, qk_scale, inv_freq, q, ring ? ring->k : nullptr, ring ? ring->v : nullptr,
        ring ? ring->cap : 1, cells ? cells->cells : nullptr, cells ? cells->stride : 0, tree);
    check("attn_prepare");
}

void window_attn(const float* q, const WindowCache& c, int n_head, int64_t pos0, int64_t T, int64_t window, float* scratch,
                 float* out, void* stream, const int32_t* tree) {
    if (T <= 0) return;
    need(n_head > 0 && n_head <= 16 && pos0 >= 0 && window > 0 && c.cap >= window + T - 1 && c.k && c.v && scratch &&
             (!tree || T <= kRows),
         "window_attn");
    attend<false>(q, &c, nullptr, n_head, pos0, T, window, scratch, out, (cudaStream_t) stream, "window_attn", tree);
}

void cell_attn(const float* q, const CellCache& c, int n_head, int64_t pos0, int64_t T, float* scratch, float* out,
               void* stream, const int32_t* tree) {
    if (T <= 0) return;
    need(n_head > 0 && n_head <= 16 && pos0 >= 0 && c.cells && c.stride >= kKvCell && scratch && (!tree || T <= kRows),
         "cell_attn");
    attend<true>(q, nullptr, &c, n_head, pos0, T, 0, scratch, out, (cudaStream_t) stream, "cell_attn", tree);
}

void tree_keep(uint16_t* ring, int planes, int64_t cap, uint8_t* cells, int64_t stride, int64_t pos0, const TreePath& path,
               void* stream) {
    if (path.len < 2) return;
    need(ring && planes > 0 && cap > 0 && cells && stride > 0 && stride % 16 == 0 && (uintptr_t) ring % 16 == 0 &&
             (uintptr_t) cells % 16 == 0 && pos0 >= 0 && path.len <= kRows,
         "tree_keep");
    const int64_t words = (int64_t) planes * (kHeadDim / 8) + stride / 16;
    tree_keep_kernel<<<(unsigned) ((words + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<uint4*>(ring), planes, cap, reinterpret_cast<uint4*>(cells), stride / 16, pos0, path);
    check("tree_keep");
}

void cells_copy(const uint8_t* src, int64_t src_stride, uint8_t* dst, int64_t dst_stride, int64_t width, int64_t n,
                void* stream) {
    if (n <= 0 || width <= 0) return;
    need(src && dst && width % 16 == 0 && src_stride % 16 == 0 && dst_stride % 16 == 0 && src_stride >= width &&
             dst_stride >= width && (uintptr_t) src % 16 == 0 && (uintptr_t) dst % 16 == 0,
         "cells_copy");
    const int64_t words = width / 16;
    const unsigned blocks = (unsigned) std::min<int64_t>(4096, (n * words + 255) / 256);
    cells_copy_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const uint4*>(src), src_stride / 16,
                                                                 reinterpret_cast<uint4*>(dst), dst_stride / 16, (int) words, n);
    check("cells_copy");
}

}  // namespace granite::models::muse_glimmer
