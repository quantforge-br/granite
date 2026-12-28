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
#include "granite/models/muse_glimmer/basinkv.hpp"
#include "granite/models/muse_glimmer/kernels.hpp"

#include "granite/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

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

// The same for a cell of bytes: the warp's group rounded by its largest magnitude over 127, codes[32] and the scale.
__device__ __forceinline__ void kv_group8(float v, int8_t* codes, float* scale) {
    const int lane = threadIdx.x & 31;
    float top = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    const float sc = fmaxf(top / 127.0f, 0x1p-24f);
    codes[lane] = (int8_t) fminf(fmaxf(rintf(v / sc), -127.0f), 127.0f);
    if (lane == 0) *scale = sc;
}

// Block (t, s): s < n_head a query head of row t; s == n_head the row's key and value.
template <int BITS>
__global__ void __launch_bounds__(kHeadDim) attn_prepare_kernel(const float* __restrict__ proj, int64_t ld, int n_head,
                                                                 int64_t pos0, float eps, float qk_scale,
                                                                 const float* __restrict__ inv_freq, float* __restrict__ q,
                                                                 uint16_t* __restrict__ rk, uint16_t* __restrict__ rv,
                                                                 int64_t cap, uint8_t* __restrict__ cells, int64_t stride,
                                                                 const int32_t* __restrict__ tree, const int32_t* __restrict__ now) {
    __shared__ float x[kHeadDim];
    __shared__ float part[kHeadDim / 32];
    if (now) pos0 = *now;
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
    const int g = d >> 5;
    uint8_t* c = cells + (size_t) at * stride;
    if constexpr (BITS == 8) {
        for (int part = 0; part < 2; ++part, c += kPartOf<8>)
            kv_group8(part ? vv : xv, reinterpret_cast<int8_t*>(c) + 32 * g, reinterpret_cast<float*>(c + kHeadDim) + g);
    } else {
        kv_group(xv, c + 16 * g, reinterpret_cast<uint32_t*>(c + kKvCodes) + g);
        kv_group(vv, c + kKvCodes + kKvWords + 16 * g, reinterpret_cast<uint32_t*>(c + 2 * kKvCodes + kKvWords) + g);
    }
}

// ---- the attention on the tensor cores ---------------------------------------------------------------------------------
constexpr int kTile = 64;                    // positions a block holds in shared memory at a time
constexpr int kSplits = 64;                  // the blocks a window's rows deal their tiles to
constexpr int kChunkBlocks = 164;            // the blocks a chunk's launch aims at
constexpr int kProcessors = 82;              // the blocks that run at a time and share nothing
constexpr int64_t kFar = 8192;               // positions from which on a chunk's tiles outweigh the merge of its splits
constexpr int kPartials = 5 * 1024;          // the rows times splits that the scratch has room for
constexpr int kPart = kHeadDim + 4;          // a block's partial of a head: the 128 sums, the largest score, the sum; 16-byte words
constexpr int kRowLd = kHeadDim / 2 + 4;     // words between a tile's rows of keys or values: a read's lanes take 32 banks
constexpr float kNeg = -1e30f;
constexpr float kScoreLog2 = 0.08838834764831845f * 1.4426950408889634f;   // 128^-1/2 log2(e)

// The splits a window's launch runs. Its rows reach the tiles from the first row's first position to the last row's own:
// where those are fewer than the splits, each is a split's only tile and the other splits are left out. Launched split y
// is then split (rot + y) % splits, and the merge takes the launched ones from `start` on and around, their splits' order.
struct Turn {
    int slots, rot, start;
};
__host__ __device__ __forceinline__ Turn turn_of(int64_t pos0, int T, int window, int splits) {
    const int64_t from = pos0 + 1 - window;
    const int first = (int) ((window > 0 && from > 0 ? from : 0) / kTile), last = (int) ((pos0 + T - 1) / kTile);
    if (last - first + 1 >= splits) return {splits, 0, 0};
    const int slots = last - first + 1, rot = first % splits;
    return {slots, rot, rot + slots > splits ? splits - rot : 0};
}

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

// Two products' operands from shared memory in one read: four 8 x 8 FP16 matrices, lane 8 m + r giving the address of
// matrix m's row r (16 bytes). Lane 4 g + c takes of each matrix row g's columns 2 c, 2 c + 1 (ROWS4): the two words
// of a b whose columns are the rows read. Transposed (COLS4) it takes column g's rows 2 c, 2 c + 1: the words of a b
// whose rows are the rows read. The one read costs a processor half of what the four words read apart do.
// `bytes` is a literal: the read's address is the lane's one register and that offset.
#define GRANITE_ROWS4(w, addr, bytes)                                                                          \
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+" #bytes "];\n"                   \
                 : "=r"((w)[0]), "=r"((w)[1]), "=r"((w)[2]), "=r"((w)[3]) : "r"(addr))
#define GRANITE_COLS4(w, addr, bytes)                                                                          \
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4+" #bytes "];\n"             \
                 : "=r"((w)[0]), "=r"((w)[1]), "=r"((w)[2]), "=r"((w)[3]) : "r"(addr))

// 8 values of a cell's key or value as FP16, from their codes and their group's word.
__device__ __forceinline__ uint4 cell8(uint32_t cb, uint32_t word) {
    const float sc = h2f(word & 0xffffu), of = h2f(word >> 16);
    uint32_t w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
        w[e] = half2_bits(((float) ((cb >> (8 * e)) & 15u) + of) * sc, ((float) ((cb >> (8 * e + 4)) & 15u) + of) * sc);
    return make_uint4(w[0], w[1], w[2], w[3]);
}
// The same of a cell's part (codes at `part`, its groups' words after them) from value 8 j.
__device__ __forceinline__ uint4 cell8(const uint8_t* part, int j) {
    return cell8(reinterpret_cast<const uint32_t*>(part)[j], reinterpret_cast<const uint32_t*>(part + kKvCodes)[j >> 2]);
}

// The same of a cell of bytes, from 8 codes and their group's scale.
__device__ __forceinline__ uint4 cell8(uint2 codes, float scale) {
    uint32_t w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t c = e < 2 ? codes.x : codes.y;
        const int at = 16 * (e & 1);
        w[e] = half2_bits((float) (int8_t) (c >> at) * scale, (float) (int8_t) (c >> (at + 8)) * scale);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}
// 8 values of a cell's part from value 8 j, whatever its bits.
template <int BITS>
__device__ __forceinline__ uint4 cell_values(const uint8_t* part, int j) {
    if constexpr (BITS == 8) return cell8(reinterpret_cast<const uint2*>(part)[j], reinterpret_cast<const float*>(part + kHeadDim)[j >> 2]);
    else return cell8(part, j);
}

// Block (rows 8 x, split y), a warp a row: the row's query heads are a product's 16 rows. The block walks the tiles of
// kTile positions whose index is y past a multiple of `splits`, from the first its rows read: the tile's keys and
// values go to shared memory as FP16 rows (a cell's decoded once for the block's rows; a thread asks the card's memory
// for its four of the keys together, then for its four of the values), then per 16 positions each warp takes the
// scores Q K^T, an online softmax a head (the probabilities rounded to FP16, their sum the rounded ones') and P V into
// the head's 128 sums, all accumulated in fp32. A position outside a row's range has probability zero, and one outside
// every row's is staged as zeros. With `part` the block writes each head's {sums, largest score, sum} for the merge;
// without (one split) the sums over the sum to `out`.
//
// What a block reads from shared memory bounds it before its products do: two products' operands are one read
// (rows4, cols4), of rows that are the tile's or a tree's nodes'.
//
// Positions are 32-bit here: the registers hold the sums.
//
// Only `slots` of the splits are launched, block y the split (rot + y) % splits: a window's positions reach a run of
// tiles, and a split none of them falls in would stage nothing and hand the merge zeros.
//
// A tree window's rows (`tree`, kTreeSlots words a row) sit at their depths and read the window's own positions from
// their ancestors' cells. A block whose tile reaches those positions also stages the window's rows' own keys and
// values, a node each, and a row takes each position from pos0 to its own from the node its path has there instead of
// from the tile. A row's sums are then those of a window whose rows are its path.
//
// BITS: 0 a ring of FP16, else what a cell keeps of a value. Cells of bytes have no room beside the tile's rows and are
// not asked for a tile ahead: each lands in the later half of its own FP16 row and is decoded in place.
//
// SEGMENT (basinkv.hpp): the block walks the tiles below `seg.last` from `seg.first` on, `cells` holds those from
// `seg.first` on, and the lanes' sums go on from the segment before and out to the next.
struct Segment {
    float* sums = nullptr;   // [T][heads][splits][kSumPart]
    int first = 0, last = 0;
    bool done = false;       // the last segment: the block writes what it does without segments
};
constexpr int kSumPart = kHeadDim + 8;   // a lane's largest score apart from its sum, which four lanes hold parts of
template <int BITS, bool TREE, bool SEGMENT = false>
__global__ void __launch_bounds__(256, 2) attend_kernel(const float* __restrict__ q, const uint16_t* __restrict__ rk,
                                                      const uint16_t* __restrict__ rv, int cap,
                                                      const uint8_t* __restrict__ cells, int stride, int n_head,
                                                      int pos0, int T, int window, int splits, int slots,
                                                      int rot, float* __restrict__ part, float* __restrict__ out,
                                                      const int32_t* __restrict__ tree, const int32_t* __restrict__ now,
                                                      const Segment seg) {
    constexpr bool CELLS = BITS != 0, PACKED = BITS == 4;
    static_assert(!SEGMENT || CELLS, "a ring is on the card whole");
    __shared__ __align__(16) uint32_t ks[kTile][kRowLd];
    __shared__ __align__(16) uint32_t vs[kTile][kRowLd];
    // a tree's nodes: a row's key and value as a tile's
    __shared__ __align__(16) uint32_t nk[TREE ? kRows : 1][kRowLd];
    __shared__ __align__(16) uint32_t nv[TREE ? kRows : 1][kRowLd];
    // a tile's cells as they are stored, kRawWords words of 16 bytes a position: keys then values, or one of them (a
    // tree's block has the nodes to hold and asks for the values once the keys are decoded)
    constexpr int kPartWords = (kKvCodes + kKvWords) / 16, kRawWords = TREE ? kPartWords : 2 * kPartWords;
    __shared__ uint4 raw[PACKED ? kTile * kRawWords : 1];
    if (now) {
        pos0 = *now;
        const Turn turn = turn_of(pos0, T, window, splits);
        slots = turn.slots;
        rot = turn.rot;
        if ((int) blockIdx.y >= slots) return;
    }
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int t0 = (int) blockIdx.x * 8, t = t0 + warp, tl = min(t0 + 7, T - 1);
    const bool live = t < T;
    // the rows' depths past pos0: a window's rows are a path, a tree's say theirs
    int dt = t, dlo = t0, dhi = tl;
    if constexpr (TREE) {
        dt = tree[(live ? t : t0) * kTreeSlots];
        dlo = dhi = tree[t0 * kTreeSlots];
        for (int u = t0 + 1; u <= tl; ++u) {
            const int du = tree[u * kTreeSlots];
            dlo = min(dlo, du);
            dhi = max(dhi, du);
        }
    }
    const int hi = pos0 + dt + 1, lo = window > 0 ? max(0, hi - window) : 0;
    const int bhi = pos0 + dhi + 1, blo = window > 0 ? max(0, pos0 + dlo + 1 - window) : 0;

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

    // where the lane keeps its sums between segments: head g's or g + 8's
    const auto lane_sums = [&](int h) { return seg.sums + (((size_t) t * n_head + h) * slots + blockIdx.y) * kSumPart; };
    if constexpr (SEGMENT)
        if (seg.first > 0 && live)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                if (g + 8 * hr >= n_head) continue;
                const float* o = lane_sums(g + 8 * hr);
#pragma unroll
                for (int n = 0; n < kHeadDim / 8; ++n) {
                    acc[n][2 * hr] = o[8 * n + 2 * c];
                    acc[n][2 * hr + 1] = o[8 * n + 2 * c + 1];
                }
                (hr ? m1 : m0) = o[kHeadDim];
                (hr ? l1 : l0) = o[kHeadDim + 4 + c];
            }

    // position p's cell
    const auto cell_of = [&](int p) {
        if constexpr (SEGMENT) return cells + (size_t) (p - seg.first * kTile) * kCellOf<BITS>;
        else return cells + (size_t) p * stride;
    };
    const int first = SEGMENT ? seg.first : blo / kTile, split = (rot + (int) blockIdx.y) % splits;
    const int tile0 = first + (split - first % splits + splits) % splits;
    // Asks the card's memory for part `from` (0 keys, 1 values) on of the cells of the tile at `at`, into raw. The
    // block's rows read none of a position outside their range, and it may be one the cache does not hold.
    const auto ask = [&](int at, int from) {
        if constexpr (PACKED) {
            const uint8_t* tile = SEGMENT ? cell_of(at) : nullptr;   // once: the segment's walk is short of registers
            for (int i = tid; i < kTile * kRawWords; i += 256) {
                const int p = at + i / kRawWords;
                if (p < blo || p >= bhi) continue;
                const uint8_t* cell = SEGMENT ? tile + (i / kRawWords) * kKvCell : cell_of(p);
                const uint4* src = reinterpret_cast<const uint4*>(cell) + from * kPartWords + i % kRawWords;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"((uint32_t) __cvta_generic_to_shared(raw + i)), "l"(src) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    };
    // Cells of bytes: a tile's keys and values as they are stored, each in its row's bytes from kHeadDim on. In place, a
    // row's values are read before the block writes any.
    constexpr int kByteWords = kPartOf<8> / 16;
    static_assert(kHeadDim + kPartOf<8> == kRowLd * 4);
    const auto ask_bytes = [&](int at) {
        for (int i = tid; i < kTile * 2 * kByteWords; i += 256) {
            const int u = i / (2 * kByteWords), w = i % (2 * kByteWords), kv = w / kByteWords, p = at + u;
            if (p < blo || p >= bhi) continue;
            const uint4* src = reinterpret_cast<const uint4*>(cell_of(p)) + w;
            uint32_t* dst = &(kv ? vs : ks)[u][kHeadDim / 4 + 4 * (w % kByteWords)];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
        }
    };
    const auto widen = [&](int base, int kv) {
        const int key = tid >> 4, j = tid & 15;
        uint32_t (*const rows)[kRowLd] = kv ? vs : ks;
        uint2 codes[4];
        float scale[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint8_t* part = reinterpret_cast<const uint8_t*>(rows[key + 16 * u]) + kHeadDim;
            codes[u] = reinterpret_cast<const uint2*>(part)[j];
            scale[u] = reinterpret_cast<const float*>(part + kHeadDim)[j >> 2];
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int p = base + key + 16 * u;
            *reinterpret_cast<uint4*>(&rows[key + 16 * u][4 * j]) = p < blo || p >= bhi ? make_uint4(0u, 0u, 0u, 0u) : cell8(codes[u], scale[u]);
        }
    };
    const auto landed = [&] {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    };
    // The thread's four of a tile's keys (kv 0) or values: 16 lanes a position, 8 values each, positions 16 apart. A
    // cell's are decoded from raw part `in`; a ring's are asked for where they are read.
    const auto stage = [&](int base, int kv, int in) {
        const int key = tid >> 4, j = tid & 15;
        uint32_t (*const rows)[kRowLd] = kv ? vs : ks;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int at = key + 16 * u;
            const int p = base + at;
            uint4* dst = reinterpret_cast<uint4*>(&rows[at][4 * j]);
            if (p < blo || p >= bhi) {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            } else if constexpr (PACKED) {
                const uint32_t* cell = reinterpret_cast<const uint32_t*>(raw + at * kRawWords + in * kPartWords);
                *dst = cell8(cell[j], cell[kKvCodes / 4 + (j >> 2)]);
            } else if constexpr (!CELLS) {
                const int r = base % cap + at;
                const uint4* src = reinterpret_cast<const uint4*>((kv ? rv : rk) + (size_t) (r < cap ? r : r - cap) * kHeadDim) + j;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
            }
        }
    };
    // A segment's tiles past the block's rows are none of its own: a row's range ends before them. The walk ends at a tile,
    // a segment's at a position: each is the form that spills the fewest registers there.
    constexpr int unit = SEGMENT ? kTile : 1;
    const int end = SEGMENT ? min(seg.last * kTile, bhi) : (bhi + kTile - 1) / kTile;
    if (tile0 * unit < end) ask(tile0 * kTile, 0);
    for (int tile = tile0; tile * unit < end; tile += splits) {
        const int base = tile * kTile;
        // The tile is staged as it is stored. A tree's rows take the 16s from the one that holds pos0 on with their
        // paths' nodes over the window's own positions.
        const int own = TREE && base + kTile > pos0 ? max(pos0 - base, 0) >> 4 : kTile / 16;
        if constexpr (BITS == 8) {
            ask_bytes(base);
            asm volatile("cp.async.commit_group;" ::: "memory");
            landed();
            widen(base, 0);
            widen(base, 1);
        } else if constexpr (CELLS) {
            landed();   // the tile's cells, asked for while the tile before was multiplied
            stage(base, 0, 0);
            if constexpr (TREE) {
                __syncthreads();
                ask(base, 1);
                landed();
            }
            stage(base, 1, TREE ? 0 : 1);
        } else {
            stage(base, 0, 0);
            stage(base, 1, 0);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        if constexpr (TREE) {
            // the window's nodes, 16 lanes a node: row u's key and value are at pos0 + u
            if (own < kTile / 16)
                for (int i = tid; i < (int) T * 16; i += 256) {
                    const int u = i >> 4, j = i & 15;
                    const int at = pos0 + u;
                    uint4 wk, wv;
                    if constexpr (CELLS) {
                        const uint8_t* cell = cell_of(at);
                        wk = cell_values<BITS>(cell, j);
                        wv = cell_values<BITS>(cell + kPartOf<BITS>, j);
                    } else {
                        const int r = at % cap;
                        wk = reinterpret_cast<const uint4*>(rk + (size_t) r * kHeadDim)[j];
                        wv = reinterpret_cast<const uint4*>(rv + (size_t) r * kHeadDim)[j];
                    }
                    *reinterpret_cast<uint4*>(&nk[u][4 * j]) = wk;
                    *reinterpret_cast<uint4*>(&nv[u][4 * j]) = wv;
                }
        }
        landed();
        if ((tile + splits) * unit < end) ask((tile + splits) * kTile, 0);   // lands while this tile is multiplied
        if (live) {
            for (int sub = 0; sub < kTile / 16; ++sub) {
                const int sb = base + 16 * sub;
                if (sb >= hi || sb + 16 <= lo) continue;
                float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                // The lane's rows of the 16 positions' keys and values: for the scores row r of the first 8 positions
                // (lanes 0 to 15) and of the last (16 on), a lane's 8 values and the next 8 lanes' 8 after them; for the
                // sums row r of the first 8 positions and of the last by turns of 8 lanes, the later 16 lanes 8 values
                // on. A tree's row from pos0 to its own position reads the node its path has there.
                const int r = lane & 7, m = lane >> 3;
                const int at_k = 16 * sub + r + 8 * (m >> 1), at_v = 16 * sub + r + 8 * (m & 1);
                const uint32_t* row_k = ks[at_k];
                const uint32_t* row_v = vs[at_v];
                if constexpr (TREE) {
                    if (sub >= own) {
                        const int32_t* tab = tree + t * kTreeSlots;
                        const int pk = base + at_k, pv = base + at_v;
                        if (pk >= pos0 && pk < hi) row_k = nk[tab[1 + (pk - pos0)]];
                        if (pv >= pos0 && pv < hi) row_v = nv[tab[1 + (pv - pos0)]];
                    }
                }
                const uint32_t ka = (uint32_t) __cvta_generic_to_shared(row_k + 4 * (m & 1));
                const uint32_t va = (uint32_t) __cvta_generic_to_shared(row_v + 4 * (m >> 1));
                // step s: the 16 values from 16 s of both halves of the 16 positions
#define GRANITE_SCORES(s)                                                                                      \
    {                                                                                                          \
        uint32_t kb[4];                                                                                        \
        GRANITE_ROWS4(kb, ka, 32 * s);                                                                         \
        mma_f16(s0, qa[s], kb[0], kb[1]);                                                                      \
        mma_f16(s1, qa[s], kb[2], kb[3]);                                                                      \
    }
                GRANITE_SCORES(0) GRANITE_SCORES(1) GRANITE_SCORES(2) GRANITE_SCORES(3)
                GRANITE_SCORES(4) GRANITE_SCORES(5) GRANITE_SCORES(6) GRANITE_SCORES(7)
#undef GRANITE_SCORES
                // the lane's positions 2 c, 2 c + 1, 8 + 2 c, 9 + 2 c of the 16: head g's scores, then head g + 8's
                float x[8] = {s0[0], s0[1], s1[0], s1[1], s0[2], s0[3], s1[2], s1[3]};
                if (sb < lo || sb + 16 > hi) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int p = sb + 2 * c + (e & 1) + (e & 2) * 4;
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
                // pair i: the sums of the 16 values from 16 i
#define GRANITE_SUMS(i)                                                                                        \
    {                                                                                                          \
        uint32_t vb[4];                                                                                        \
        GRANITE_COLS4(vb, va, 32 * i);                                                                         \
        mma_f16(acc[2 * i], pa, vb[0], vb[1]);                                                                 \
        mma_f16(acc[2 * i + 1], pa, vb[2], vb[3]);                                                             \
    }
                GRANITE_SUMS(0) GRANITE_SUMS(1) GRANITE_SUMS(2) GRANITE_SUMS(3)
                GRANITE_SUMS(4) GRANITE_SUMS(5) GRANITE_SUMS(6) GRANITE_SUMS(7)
#undef GRANITE_SUMS
            }
        }
        if constexpr (!PACKED) __syncthreads();   // a cell of 4 bits' block meets where its next tile has landed
    }
    if constexpr (SEGMENT)
        if (!seg.done) {
            if (live)
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    if (g + 8 * hr >= n_head) continue;
                    float* o = lane_sums(g + 8 * hr);
#pragma unroll
                    for (int n = 0; n < kHeadDim / 8; ++n) {
                        o[8 * n + 2 * c] = acc[n][2 * hr];
                        o[8 * n + 2 * c + 1] = acc[n][2 * hr + 1];
                    }
                    if (c == 0) o[kHeadDim] = hr ? m1 : m0;
                    o[kHeadDim + 4 + c] = hr ? l1 : l0;
                }
            return;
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

// 2^x by the one instruction, zero where the result has no normal fp32
__device__ __forceinline__ float exp2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// A warp's 16 query rows of 128 values as a product's operands: row(i) is where row i is, null for none.
template <class Row>
__device__ __forceinline__ void query_rows(uint32_t (&qa)[kHeadDim / 16][4], const Row& row) {
    const int lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const float *a = row(g), *b = row(g + 8);
#pragma unroll
    for (int s = 0; s < kHeadDim / 16; ++s)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float* r = e & 1 ? b : a;
            const float2 x = r ? *reinterpret_cast<const float2*>(r + 16 * s + 4 * (e & 2) + 2 * c) : make_float2(0.0f, 0.0f);
            qa[s][e] = half2_bits(x.x * kScoreLog2, x.y * kScoreLog2);
        }
}

// The 16 rows' online softmax over positions taken 16 at a time, as attend_kernel's rows take them: m the largest
// score so far, l the lane's part of the sum of the probabilities against it, acc the sums of the values; [0], [1] and
// acc's first half row g, the others row g + 8.
struct Fold {
    float m[2], l[2], acc[kHeadDim / 8][4];
    __device__ __forceinline__ void clear() {
        m[0] = m[1] = kNeg;
        l[0] = l[1] = 0.0f;
#pragma unroll
        for (int n = 0; n < kHeadDim / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    }
    // Where the lane reads the 16 positions' keys and values, rows of kRowLd words from `keys` and `values` on.
    static __device__ __forceinline__ uint32_t key_at(const uint32_t* keys) {
        const int r = threadIdx.x & 7, k = threadIdx.x >> 3 & 3;
        return (uint32_t) __cvta_generic_to_shared(keys + (r + 8 * (k >> 1)) * kRowLd + 4 * (k & 1));
    }
    static __device__ __forceinline__ uint32_t value_at(const uint32_t* values) {
        const int r = threadIdx.x & 7, k = threadIdx.x >> 3 & 3;
        return (uint32_t) __cvta_generic_to_shared(values + (r + 8 * (k & 1)) * kRowLd + 4 * (k >> 1));
    }
    // Takes the 16 positions in. With `edge` some row does not see all of them: out(hr, i) says that row g + 8 hr does
    // not see the i-th.
    template <class Out>
    __device__ __forceinline__ void take(const uint32_t (&qa)[kHeadDim / 16][4], uint32_t ka, uint32_t va, bool edge, const Out& out) {
        const int c = threadIdx.x & 3;
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#define GRANITE_SCORES(s)                                                                                      \
    {                                                                                                          \
        uint32_t kb[4];                                                                                        \
        GRANITE_ROWS4(kb, ka, 32 * s);                                                                         \
        mma_f16(s0, qa[s], kb[0], kb[1]);                                                                      \
        mma_f16(s1, qa[s], kb[2], kb[3]);                                                                      \
    }
        GRANITE_SCORES(0) GRANITE_SCORES(1) GRANITE_SCORES(2) GRANITE_SCORES(3)
        GRANITE_SCORES(4) GRANITE_SCORES(5) GRANITE_SCORES(6) GRANITE_SCORES(7)
#undef GRANITE_SCORES
        float x[2][4] = {{s0[0], s0[1], s1[0], s1[1]}, {s0[2], s0[3], s1[2], s1[3]}};
        if (edge)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if (out(e >> 2, 2 * c + (e & 1) + 4 * (e & 2))) x[e >> 2][e & 3] = -INFINITY;
        float top[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            top[h] = fmaxf(fmaxf(x[h][0], x[h][1]), fmaxf(x[h][2], x[h][3]));
            top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffffu, top[h], 1));
            top[h] = fmaxf(m[h], fmaxf(top[h], __shfl_xor_sync(0xffffffffu, top[h], 2)));
        }
        if (__any_sync(0xffffffffu, top[0] != m[0] || top[1] != m[1])) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float f = exp2_ftz(m[h] - top[h]);
                l[h] *= f;
#pragma unroll
                for (int n = 0; n < kHeadDim / 8; ++n) {
                    acc[n][2 * h] *= f;
                    acc[n][2 * h + 1] *= f;
                }
                m[h] = top[h];
            }
        }
        uint32_t pa[4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const __half2 a = __floats2half2_rn(exp2_ftz(x[h][0] - m[h]), exp2_ftz(x[h][1] - m[h]));
            const __half2 b = __floats2half2_rn(exp2_ftz(x[h][2] - m[h]), exp2_ftz(x[h][3] - m[h]));
            const float2 ra = __half22float2(a), rb = __half22float2(b);
            l[h] += (ra.x + ra.y) + (rb.x + rb.y);
            pa[h] = *reinterpret_cast<const uint32_t*>(&a);
            pa[2 + h] = *reinterpret_cast<const uint32_t*>(&b);
        }
#define GRANITE_SUMS(i)                                                                                        \
    {                                                                                                          \
        uint32_t vb[4];                                                                                        \
        GRANITE_COLS4(vb, va, 32 * i);                                                                         \
        mma_f16(acc[2 * i], pa, vb[0], vb[1]);                                                                 \
        mma_f16(acc[2 * i + 1], pa, vb[2], vb[3]);                                                             \
    }
        GRANITE_SUMS(0) GRANITE_SUMS(1) GRANITE_SUMS(2) GRANITE_SUMS(3)
        GRANITE_SUMS(4) GRANITE_SUMS(5) GRANITE_SUMS(6) GRANITE_SUMS(7)
#undef GRANITE_SUMS
    }
    // The rows' {sums, largest score, sum} for the merge, row i's at to(i), null for none.
    template <class To>
    __device__ __forceinline__ void leave(const To& to) {
        const int lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float* o = to(g + 8 * h);
            float sum = l[h] + __shfl_xor_sync(0xffffffffu, l[h], 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            if (o && c == 0) {
                o[kHeadDim] = m[h];
                o[kHeadDim + 1] = sum;
            }
            // a lane and the next hold four sums in a row: the even lane stores them as one word
#pragma unroll
            for (int n = 0; n < kHeadDim / 8; ++n) {
                const float x = acc[n][2 * h], y = acc[n][2 * h + 1];
                const float px = __shfl_xor_sync(0xffffffffu, x, 1), py = __shfl_xor_sync(0xffffffffu, y, 1);
                if (o && (c & 1) == 0) *reinterpret_cast<float4*>(o + 8 * n + 2 * c) = make_float4(x, y, px, py);
            }
        }
    }
};

__device__ __forceinline__ void bring(uint32_t* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void commit_group() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void wait_group() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// The block drafter's attention (block_attn). Block (split, KV head): every row's heads of the KV head, 16 a warp in the
// order (row, head), over the split's tiles of kBlockTile positions, a tile on its way while the one before is multiplied.
constexpr int kBlockTile = 32, kBlockWarps = 4;
constexpr int kBlockSplits = 8;   // by the drafter's eight KV heads: a block a processor
__global__ void __launch_bounds__(32 * kBlockWarps, 2) attend_block_kernel(const float* __restrict__ q, const uint16_t* __restrict__ rk,
                                                                          const uint16_t* __restrict__ rv, int cap, int n_head, int n_kv,
                                                                          int from, int pos0, int T, int window,
                                                                          float* __restrict__ part) {
    __shared__ __align__(16) uint32_t mem[2 * 2 * kBlockTile * kRowLd];
    const int tid = threadIdx.x, warp = tid >> 5, kvh = (int) blockIdx.y, heads = n_head / n_kv;
    const int splits = (int) gridDim.x, split = (int) blockIdx.x, hi = pos0 + T;
    const auto lo_of = [&](int m) { return max(from, pos0 + m / heads - window + 1); };   // the first position query row m sees
    uint32_t qa[kHeadDim / 16][4];
    query_rows(qa, [&](int i) {
        const int m = 16 * warp + i;
        return m < T * heads ? q + ((size_t) (m / heads) * n_head + kvh * heads + m % heads) * kHeadDim : nullptr;
    });
    Fold f;
    f.clear();
    const auto ask = [&](int tile, int half) {
        const int base = tile * kBlockTile;
#pragma unroll
        for (int i = 0; i < kBlockTile * 32 / (32 * kBlockWarps); ++i) {
            const int at = warp + kBlockWarps * i, p = base + at, r = base % cap + at, kv = (tid >> 4) & 1, j = tid & 15;
            uint32_t* dst = mem + ((2 * kv + half) * kBlockTile + at) * kRowLd + 4 * j;
            if (p < lo_of(0) || p >= hi) *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            else bring(dst, reinterpret_cast<const uint4*>((kv ? rv : rk) + ((size_t) (r < cap ? r : r - cap) * n_kv + kvh) * kHeadDim) + j);
        }
        commit_group();
    };
    const int end = (hi + kBlockTile - 1) / kBlockTile;
    int tile = lo_of(0) / kBlockTile + split, half = 0;
    if (tile < end) ask(tile, 0);
    for (; tile < end; tile += splits, half ^= 1) {
        wait_group();
        __syncthreads();
        if (tile + splits < end) ask(tile + splits, half ^ 1);
        for (int sub = 0; sub < kBlockTile / 16; ++sub) {
            const int sb = tile * kBlockTile + 16 * sub;
            const int g = (tid & 31) >> 2;
            f.take(qa, f.key_at(mem + (half * kBlockTile + 16 * sub) * kRowLd), f.value_at(mem + ((2 + half) * kBlockTile + 16 * sub) * kRowLd),
                   sb < lo_of(T * heads - 1) || sb + 16 > hi, [&](int h, int i) { return sb + i < lo_of(16 * warp + g + 8 * h) || sb + i >= hi; });
        }
    }
    f.leave([&](int i) {
        const int m = 16 * warp + i;
        return m < T * heads ? part + (((size_t) (m / heads) * n_head + kvh * heads + m % heads) * splits + split) * kPart : nullptr;
    });
}

// Block (head, row), a thread a value: the row's splits as one softmax, in the splits' order. A split that held none
// of the row's positions adds exact zeros, and so does one that was not launched: the `slots` that were are taken
// from `start` on and around, which is their splits' order. Eight slots' values are read before the first is added:
// the sums are a chain, the reads are not.
__global__ void __launch_bounds__(kHeadDim) attend_merge_kernel(const float* __restrict__ part, int n_head, int slots,
                                                                 int start, float* __restrict__ out, const int32_t* __restrict__ now,
                                                                 int T, int window, int splits) {
    if (now) {
        const Turn turn = turn_of(*now, T, window, splits);
        slots = turn.slots;
        start = turn.start;
    }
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


}  // namespace

// The splits of a call's tiles: a window's from nothing but the kernel, so a row's bits are the same at any width. A
// chunk's give its launch kChunkBlocks blocks. Over kFar positions or more a block's time is its share of the tiles, and
// the splits are those whose waves of blocks take the least time in all.
int attn_splits(int64_t T, int64_t positions) {
    if (T <= kRows) return kSplits;
    const int64_t tiles = (T + 7) / 8;
    const auto fit = [&](int64_t partials) { return std::clamp<int64_t>(partials / T, 1, kSplits); };
    if (positions < kFar) return (int) std::min((kChunkBlocks + tiles - 1) / tiles, fit(kRows * kSplits));
    const auto waves = [&](int64_t n) { return (tiles * n + kProcessors - 1) / kProcessors; };
    int64_t best = 1;
    for (int64_t n = 2; n <= fit(2 * kRows * kSplits); ++n)
        if (waves(n) * best < waves(best) * n) best = n;
    return (int) best;
}

namespace {

template <int BITS, bool SEGMENT = false>
void attend(const float* q, const WindowCache* ring, const CellCache* cells, int n_head, int64_t pos0, int64_t T,
            int64_t window, float* scratch, float* out, cudaStream_t s, const char* what, const int32_t* tree,
            const int32_t* now = nullptr, const Segment& seg = {}, int asked = 0) {
    const int splits = asked ? asked : attn_splits(T, cells ? pos0 + T : 0);
    need(splits > 0 && splits <= kSplits && (splits == 1 || T * splits <= kPartials) && (T > kRows || !now || splits == kSplits), what);
    need(pos0 + T + kTile < INT32_MAX && window < INT32_MAX && (!ring || ring->cap < INT32_MAX) && (!cells || cells->stride < INT32_MAX),
         what);
    float* part = splits > 1 ? scratch : nullptr;
    need(!part || (reinterpret_cast<uintptr_t>(part) & 15) == 0, what);
    const Turn turn = T <= kRows && splits == kSplits ? turn_of(pos0, (int) T, (int) window, splits) : Turn{splits, 0, 0};
    // a position the kernels read when they run: the blocks of the most tiles any window reaches, the rest return
    const int most = now && window > 0 ? (int) std::min<int64_t>(splits, (window + T + kTile - 3) / kTile + 1) : splits;
    const dim3 grid((unsigned) ((T + 7) / 8), (unsigned) (now ? most : turn.slots));
    const auto launch = [&](auto kernel) {
        kernel<<<grid, 256, 0, s>>>(q, ring ? ring->k : nullptr, ring ? ring->v : nullptr, ring ? (int) ring->cap : 1,
                                    cells ? cells->cells : nullptr, cells ? (int) cells->stride : 0, n_head, (int) pos0, (int) T,
                                    (int) window, splits, turn.slots, turn.rot, part, out, tree, now, seg);
    };
    if constexpr (SEGMENT) launch(attend_kernel<BITS, false, true>);
    else if (tree) launch(attend_kernel<BITS, true>);
    else launch(attend_kernel<BITS, false>);
    check(what);
    if (!part || (SEGMENT && !seg.done)) return;
    attend_merge_kernel<<<dim3((unsigned) n_head, (unsigned) T), kHeadDim, 0, s>>>(part, n_head, turn.slots, turn.start, out, now, (int) T,
                                                                                   (int) window, splits);
    check(what);
}

}  // namespace

size_t attn_scratch_floats() { return (size_t) kPartials * 16 * kPart; }

void attn_prepare(const float* proj, int64_t ld, int64_t T, int n_head, int64_t pos0, float eps, float qk_scale,
                  const float* inv_freq, float* q, const WindowCache* ring, const CellCache* cells, void* stream,
                  const int32_t* tree, const int32_t* now) {
    if (T <= 0) return;
    need(n_head >= 0 && (n_head == 0 || q) && ld >= (int64_t) (2 * n_head + 2) * kHeadDim && pos0 >= 0 &&
             (ring != nullptr) != (cells != nullptr) &&
             (!ring || (ring->cap > 0 && ring->k && ring->v)) && (!cells || (cells->cells && cells->stride >= kv_cell(cells->bits))) &&
             (!cells || cells->bits == 4 || cells->bits == 8) &&
             ((!tree && !now) || T <= kRows),
         "attn_prepare");
    const dim3 grid((unsigned) T, (unsigned) (n_head + 1));
    const auto launch = [&](auto kernel) {
        kernel<<<grid, kHeadDim, 0, (cudaStream_t) stream>>>(
            proj, ld, n_head, pos0, eps, qk_scale, inv_freq, q, ring ? ring->k : nullptr, ring ? ring->v : nullptr,
            ring ? ring->cap : 1, cells ? cells->cells : nullptr, cells ? cells->stride : 0, tree, now);
    };
    if (cells && cells->bits == 8) launch(attn_prepare_kernel<8>);
    else launch(attn_prepare_kernel<4>);
    check("attn_prepare");
}

size_t block_attn_scratch_floats(int64_t T, int n_head) { return (size_t) T * n_head * kBlockSplits * kPart; }

void block_attn(const float* q, const WindowCache& c, int n_head, int n_kv, int64_t from, int64_t pos0, int64_t T, int64_t window,
                float* scratch, float* out, void* stream) {
    if (T <= 0) return;
    need(n_kv > 0 && n_head > 0 && n_head % n_kv == 0 && T * (n_head / n_kv) <= 16 * kBlockWarps && from >= 0 && from <= pos0 && window > 0 &&
             c.cap >= window + T - 1 && c.cap >= kBlockTile && pos0 + T + kBlockTile < INT32_MAX && c.cap < INT32_MAX && c.k && c.v &&
             reinterpret_cast<uintptr_t>(scratch) % 16 == 0,
         "block_attn");
    const int64_t first = std::max(from, pos0 - window + 1) / kBlockTile, tiles = (pos0 + T - 1) / kBlockTile - first + 1;
    const int splits = (int) std::min<int64_t>(kBlockSplits, tiles);
    attend_block_kernel<<<dim3((unsigned) splits, (unsigned) n_kv), 32 * kBlockWarps, 0, (cudaStream_t) stream>>>(
        q, c.k, c.v, (int) c.cap, n_head, n_kv, (int) from, (int) pos0, (int) T, (int) window, scratch);
    check("block_attn");
    attend_merge_kernel<<<dim3((unsigned) n_head, (unsigned) T), kHeadDim, 0, (cudaStream_t) stream>>>(scratch, n_head, splits, 0, out, nullptr, 0, 0, 0);
    check("block_attn");
}

void window_attn(const float* q, const WindowCache& c, int n_head, int64_t pos0, int64_t T, int64_t window, float* scratch,
                 float* out, void* stream, const int32_t* tree, const int32_t* now, int splits) {
    if (T <= 0) return;
    need(n_head > 0 && n_head <= 16 && pos0 >= 0 && window > 0 && c.cap >= window + T - 1 && c.k && c.v && scratch &&
             ((!tree && !now) || T <= kRows),
         "window_attn");
    attend<0>(q, &c, nullptr, n_head, pos0, T, window, scratch, out, (cudaStream_t) stream, "window_attn", tree, now, {}, splits);
}

void cell_attn(const float* q, const CellCache& c, int n_head, int64_t pos0, int64_t T, float* scratch, float* out,
               void* stream, const int32_t* tree, const int32_t* now, int splits) {
    if (T <= 0) return;
    need(n_head > 0 && n_head <= 16 && pos0 >= 0 && c.cells && c.stride >= kv_cell(c.bits) && c.stride % 16 == 0 && (c.bits == 4 || c.bits == 8) &&
             (uintptr_t) c.cells % 16 == 0 && scratch && ((!tree && !now) || T <= kRows),
         "cell_attn");
    if (c.bits == 8) attend<8>(q, nullptr, &c, n_head, pos0, T, 0, scratch, out, (cudaStream_t) stream, "cell_attn", tree, now, {}, splits);
    else attend<4>(q, nullptr, &c, n_head, pos0, T, 0, scratch, out, (cudaStream_t) stream, "cell_attn", tree, now, {}, splits);
}

// A call's rows by its splits are at most a chunk's rows and one split more of each block's eight.
size_t basin_sums_floats() { return (size_t) (kChunk + 8 * kChunkBlocks) * 16 * kSumPart; }

static void ok(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("muse_glimmer basin_prompt_attn: ") + cudaGetErrorString(e));
}
// The tiles [first, last) of `host` into buffer i once what it holds is spent.
static void send_segment(const BasinStage& s, int i, const uint8_t* host, int first, int last) {
    const auto copies = (cudaStream_t) s.copies;
    const auto tile = (size_t) BasinStage::tile_bytes(s.bits);
    ok(cudaStreamWaitEvent(copies, (cudaEvent_t) s.spent[i]));
    ok(cudaMemcpyAsync(s.buffer[i], host + (size_t) first * tile, (size_t) (last - first) * tile,
                       cudaMemcpyHostToDevice, copies));
    ok(cudaEventRecord((cudaEvent_t) s.landed[i], copies));
}

bool basin_prompt_ahead(const BasinStage& s, const uint8_t* host, int64_t pos0) {
    if (pos0 < (int64_t) BasinStage::kTiles * kTile) return false;
    send_segment(s, 0, host, 0, BasinStage::kTiles);
    return true;
}

void basin_prompt_attn(const BasinStage& s, const uint8_t* host, const float* q, int n_head, int64_t pos0, int64_t T,
                       float* scratch, float* out, void* stream, bool ahead) {
    static_assert(kTile == kBasinTile);
    if (T <= 0) return;
    const int splits = attn_splits(T, pos0 + T), tiles = (int) ((pos0 + T - 1) / kTile) + 1;
    need(n_head > 0 && n_head <= 16 && pos0 >= 0 && host && scratch &&
             (size_t) T * n_head * splits * kSumPart <= basin_sums_floats(),
         "basin_prompt_attn");
    const auto st = (cudaStream_t) stream;
    Segment seg;
    seg.sums = s.sums;
    const auto walk = [&](const uint8_t* cells, int first, int last) {
        seg.first = first;
        seg.last = last;
        seg.done = last == tiles;
        const CellCache c{const_cast<uint8_t*>(cells), kv_cell(s.bits), s.bits};
        const auto run = [&](auto bits) {
            attend<decltype(bits)::value, true>(q, nullptr, &c, n_head, pos0, T, 0, scratch, out, st, "basin_prompt_attn", nullptr, nullptr, seg);
        };
        if (s.bits == 8) run(std::integral_constant<int, 8>{});
        else run(std::integral_constant<int, 4>{});
    };
    // the rows' own cells are in host memory once the stream is here
    if (!ahead) ok(cudaEventRecord((cudaEvent_t) s.spent[0], st));
    ok(cudaEventRecord((cudaEvent_t) s.spent[1], st));
    int i = 0;
    for (int first = 0; first < tiles; first += BasinStage::kTiles, i ^= 1) {
        const int last = std::min(tiles, first + BasinStage::kTiles);
        if (!ahead || first > 0) send_segment(s, i, host, first, last);
        ok(cudaStreamWaitEvent(st, (cudaEvent_t) s.landed[i]));
        walk(s.buffer[i], first, last);
        ok(cudaEventRecord((cudaEvent_t) s.spent[i], st));
    }
}

void tree_keep(uint16_t* ring, int planes, int64_t cap, uint8_t* cells, int64_t stride, int64_t pos0, const TreePath& path,
               void* stream) {
    if (path.len < 2) return;
    need(ring && planes > 0 && cap > 0 && (cells ? stride > 0 : stride == 0) && stride % 16 == 0 && (uintptr_t) ring % 16 == 0 &&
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
