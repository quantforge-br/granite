// src/models/muse_glimmer/kernels/products.cu - the products over 4-bit weights and int8 activations
// (granite/models/muse_glimmer/kernels.hpp fq4_rows).
//
// An int8 activation is two nibbles, a = 16 * (a >> 4) + (a & 15), so a group's dot of 256 codes is two 4-bit tensor
// core products per 64 columns (codes x the signed high nibbles, codes x the unsigned low ones), exact in int32. A
// group's scale and offset then take it to fp32:
//
//     y += scale * (16 * hi + lo + offset * sum(a))
//
// A 16-bit activation is four nibbles: its low byte's two products join the group's dot the same way, still in int32.
//
// One warp takes a tile of 16 rows through every group for a block of tokens: a group's four weight loads go out
// together and stay in registers for all the block's token tiles. The weights are read once a block of tokens, in the
// pack's order (a lane's 16 bytes are its operand); the row tiles of one block of tokens run side by side and share the
// tokens' operands in the cache. Each output sums its groups in order, so it does not depend on the tokens beside it.
#include "granite/models/muse_glimmer/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace granite::models::muse_glimmer {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " + cudaGetErrorString(e));
}

// A weight operand, read past L1: a card's share is read once a block of tokens.
__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void mma_u4s4(int (&c)[4], const uint4& a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_u4u4(int (&c)[4], const uint4& a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float h2f(unsigned bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }

// x as FP16 bits: the nearest, the finite range's ends for what lies past them (pair_sum_half's rounding).
__device__ __forceinline__ unsigned half_bits(float x) {
    return __half_as_ushort(__float2half(x != x ? x : fminf(fmaxf(x, -65504.0f), 65504.0f)));
}

// Block (x, y): row tile x for tokens 8 NT y .. 8 NT (y + 1), so the blocks that follow one another share their
// tokens' operands and walk the weights. Lane 4 g + t holds rows g and g + 8 of the tile for the tokens 2 t and 2 t + 1
// of each token tile.
//
// With `peer` a block also writes its sums, as FP16, to the other card: its 32 threads fill one run of bytes, so the
// link carries whole packets and a window's part is on its way before the norm that adds it starts. The words are
// (row tile, token tile, t, g), a uint2 each: the two tokens of row g, then of row g + 8. The pairs of tokens past the
// window's last do not cross.
template <int NT, bool WIDE>
__global__ void __launch_bounds__(32) fq4_rows_kernel(const uint4* __restrict__ wfrag, const uint2* __restrict__ sfrag,
                                                       const uint4* __restrict__ afrag, const uint4* __restrict__ lfrag,
                                                       const float2* __restrict__ asum, const float* __restrict__ sa,
                                                       float* __restrict__ y, int64_t ld, int K, int64_t T, float mult,
                                                       float cap, uint2* __restrict__ peer) {
    const int lane = threadIdx.x, gid = lane >> 2, tg = lane & 3;
    const int G = K / kWGroup, KS = K / 64;
    const int64_t rt = blockIdx.x, tile0 = (int64_t) blockIdx.y * NT;
    float f[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t) f[t][0] = f[t][1] = f[t][2] = f[t][3] = 0.0f;
    const uint4* wp = wfrag + (size_t) rt * KS * 32 + lane;
    const uint2* sp = sfrag + (size_t) rt * G * 8 + gid;
    const uint4* ap = afrag + (size_t) tile0 * KS * 32 + lane;
    const uint4* lp = lfrag + (size_t) tile0 * KS * 32 + lane;
    const float2* as = asum + (size_t) tile0 * G * 4 + tg;
    for (int g = 0; g < G; ++g) {
        uint4 w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = ld_stream(wp + (size_t) (4 * g + j) * 32);
        const uint2 so = sp[(size_t) g * 8];
        const float s0 = h2f(so.x & 0xffffu), o0 = h2f(so.x >> 16), s1 = h2f(so.y & 0xffffu), o1 = h2f(so.y >> 16);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, dh[4] = {0, 0, 0, 0}, dl[4] = {0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 a = ap[((size_t) t * KS + 4 * g + j) * 32];
                mma_u4s4(ch, w[j], a.x, a.y);
                mma_u4u4(cl, w[j], a.z, a.w);
                if (WIDE) {
                    const uint4 b = lp[((size_t) t * KS + 4 * g + j) * 32];
                    mma_u4u4(dh, w[j], b.x, b.y);
                    mma_u4u4(dl, w[j], b.z, b.w);
                }
            }
            int dot[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) dot[e] = WIDE ? 256 * (16 * ch[e] + cl[e]) + 16 * dh[e] + dl[e] : 16 * ch[e] + cl[e];
            const float2 sum = as[((size_t) t * G + g) * 4];
            f[t][0] = __fmaf_rn(s0, __fmaf_rn(o0, sum.x, (float) dot[0]), f[t][0]);
            f[t][1] = __fmaf_rn(s0, __fmaf_rn(o0, sum.y, (float) dot[1]), f[t][1]);
            f[t][2] = __fmaf_rn(s1, __fmaf_rn(o1, sum.x, (float) dot[2]), f[t][2]);
            f[t][3] = __fmaf_rn(s1, __fmaf_rn(o1, sum.y, (float) dot[3]), f[t][3]);
        }
    }
    const int64_t r0 = rt * 16 + gid;
    uint2 part[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int64_t t0 = (tile0 + t) * 8 + 2 * tg;
        part[t] = make_uint2(0u, 0u);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (t0 + e >= T) continue;
            const float a = sa[t0 + e];
            float v0 = f[t][e] * a, v1 = f[t][2 + e] * a;
            if (cap > 0.0f) {
                v0 = cap * tanhf(v0 * mult / cap);
                v1 = cap * tanhf(v1 * mult / cap);
            }
            y[(size_t) (t0 + e) * ld + r0] = v0;
            y[(size_t) (t0 + e) * ld + r0 + 8] = v1;
            part[t].x |= half_bits(v0) << (16 * e);
            part[t].y |= half_bits(v1) << (16 * e);
        }
    }
    if constexpr (NT <= 2) {
        if (!peer) return;
        uint2* const to = peer + (size_t) rt * NT * 32 + 8 * tg + gid;
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (8 * t + 2 * tg < T) to[32 * t] = part[t];
    }
}

// y plus the part that fq4_rows_kernel<NT> on the other card sent, in its order.
template <int NT>
__global__ void __launch_bounds__(256) add_part_kernel(float* __restrict__ y, int64_t rows, int T, const uint2* __restrict__ part,
                                                       int words) {
    for (int i = (int) (blockIdx.x * 256 + threadIdx.x); i < words; i += (int) gridDim.x * 256) {
        const int at = i >> 5, g = i & 7, tg = (i >> 3) & 3, token = 8 * (at % NT) + 2 * tg;
        if (token >= T) continue;
        const uint2 w = __ldcg(part + i);   // written over the link: read past L1
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (token + e >= T) continue;
            float* const p = y + (size_t) (token + e) * rows + (size_t) (at / NT) * 16 + g;
            p[0] += h2f((w.x >> (16 * e)) & 0xffffu);
            p[8] += h2f((w.y >> (16 * e)) & 0xffffu);
        }
    }
}

constexpr int kChunkTiles = 16;   // row tiles a block of a chunk's product takes, a warp each: a block a processor
constexpr int kChunkRows = 4;     // blocks of row tiles a side of the square of blocks that run together
constexpr int kChunkTokens = 8;   // blocks of 64 tokens the other side

// A chunk's product. A block takes kChunkTiles row tiles, a warp each, for 64 tokens. The tokens' operands of a group
// reach every warp of the block through shared memory, read once for all of them. The grid's x counts the blocks of a
// square of kChunkRows row steps by kChunkTokens token steps and its y the squares, so the blocks a card runs together
// share their rows' weights and their tokens' operands: each is read from the card's memory once a square and from the
// cache by the square's other blocks. A row's sums are fq4_rows_kernel's, in its order.
//
// The card runs this under its power limit, and what a block reads costs it more than what it multiplies: a block of
// 16 warps reads a group's operands once for twice the products a block of 8 does. Wider than this the block's
// registers no longer hold a group's weights, the group after's and the sums.
__global__ void __launch_bounds__(32 * kChunkTiles) fq4_chunk_kernel(const uint4* __restrict__ wfrag,
                                                                      const uint2* __restrict__ sfrag,
                                                                      const uint4* __restrict__ afrag,
                                                                      const float2* __restrict__ asum,
                                                                      const float* __restrict__ sa, float* __restrict__ y,
                                                                      int64_t ld, int K, int64_t T, int64_t tiles,
                                                                      int squares_x) {
    constexpr int NT = 8, kStage = NT * 4 * 32;        // a group's operands: [token tile][step][lane]
    constexpr int kBring = kStage / (32 * kChunkTiles);   // the operands a thread brings of a group
    __shared__ uint4 stage[2][kStage];                  // the group in hand and the one after it
    const int lane = threadIdx.x & 31, gid = lane >> 2, tg = lane & 3, warp = threadIdx.x >> 5;
    const int G = K / kWGroup, KS = K / 64;
    const int64_t bx = (int64_t) (blockIdx.y % squares_x) * kChunkRows + blockIdx.x % kChunkRows;
    const int64_t by = (int64_t) (blockIdx.y / squares_x) * kChunkTokens + blockIdx.x / kChunkRows;
    if (bx * kChunkTiles >= tiles || by * 64 >= T) return;
    const int64_t rt = bx * kChunkTiles + warp, tile0 = by * NT;
    const bool live = rt < tiles;
    // A thread brings kBring of a group's operands: its lane of step (warp & 3) for the token tiles (warp >> 2) + 4 i.
    // Every pointer below walks a group at a time, so a group costs its loads and no address arithmetic.
    const uint4* src = afrag + ((size_t) (tile0 + (warp >> 2)) * KS + (warp & 3)) * 32 + lane;
    const size_t src_tiles = (size_t) (kChunkTiles / 4) * KS * 32 * sizeof(uint4);   // bytes between a thread's token tiles
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(&stage[0][threadIdx.x]);
    const auto fetch = [&](int buf) {
#pragma unroll
        for (int i = 0; i < kBring; ++i)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(dst + (uint32_t) ((buf * kStage + i * 32 * kChunkTiles) * sizeof(uint4))),
                            "l"(reinterpret_cast<const char*>(src) + (size_t) i * src_tiles) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
        src += 4 * 32;
    };
    float f[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t) f[t][0] = f[t][1] = f[t][2] = f[t][3] = 0.0f;
    const uint4* wp = wfrag + (size_t) (live ? rt : 0) * KS * 32 + lane;
    const uint2* sp = sfrag + (size_t) (live ? rt : 0) * G * 8 + gid;
    const float2* as = asum + (size_t) tile0 * G * 4 + tg;
    const size_t as_tile = (size_t) G * 4 * sizeof(float2);   // bytes between a lane's sums of two token tiles
    // A group's operands and weights are asked for a group ahead, so the card's memory answers while the group before
    // is multiplied: the block waits for neither.
    uint4 wn[4];
    uint2 son;
    const auto ahead = [&] {
#pragma unroll
        for (int j = 0; j < 4; ++j) wn[j] = ld_stream(wp + j * 32);
        son = *sp;
        wp += 4 * 32;
        sp += 8;
    };
    fetch(0);
    if (live) ahead();
    for (int g = 0; g < G; ++g, as += 4) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // this group's operands have landed, and every warp has read those of the group before
        const bool more = g + 1 < G;
        if (more) fetch((g + 1) & 1);
        if (!live) continue;
        const uint4 w[4] = {wn[0], wn[1], wn[2], wn[3]};
        const uint2 so = son;
        if (more) ahead();
        const uint4* ap = stage[g & 1] + lane;
        const float s0 = h2f(so.x & 0xffffu), o0 = h2f(so.x >> 16), s1 = h2f(so.y & 0xffffu), o1 = h2f(so.y >> 16);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 a = ap[(t * 4 + j) * 32];
                mma_u4s4(ch, w[j], a.x, a.y);
                mma_u4u4(cl, w[j], a.z, a.w);
            }
            const float2 sum = *reinterpret_cast<const float2*>(reinterpret_cast<const char*>(as) + (size_t) t * as_tile);
            f[t][0] = __fmaf_rn(s0, __fmaf_rn(o0, sum.x, (float) (16 * ch[0] + cl[0])), f[t][0]);
            f[t][1] = __fmaf_rn(s0, __fmaf_rn(o0, sum.y, (float) (16 * ch[1] + cl[1])), f[t][1]);
            f[t][2] = __fmaf_rn(s1, __fmaf_rn(o1, sum.x, (float) (16 * ch[2] + cl[2])), f[t][2]);
            f[t][3] = __fmaf_rn(s1, __fmaf_rn(o1, sum.y, (float) (16 * ch[3] + cl[3])), f[t][3]);
        }
    }
    if (!live) return;
    const int64_t r0 = rt * 16 + gid;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int64_t t0 = (tile0 + t) * 8 + 2 * tg;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (t0 + e >= T) continue;
            const float a = sa[t0 + e];
            y[(size_t) (t0 + e) * ld + r0] = f[t][e] * a;
            y[(size_t) (t0 + e) * ld + r0 + 8] = f[t][2 + e] * a;
        }
    }
}

constexpr int kPieceWarps = 8;    // warps of a block of a long chunk's product, four over the rows by two over the tokens
constexpr int kPieceSide = 8;     // token tiles of a warp, and the most row tiles of a pass
constexpr int kStep = 4 * 32;     // operands of a tile's group: [step][lane]
// A block's shared memory, in operands of 16 bytes: the tokens' operands [2][kPieceActs] of the group in hand and of the
// one after it, the weights [2][kPieceWeights] of the pass in hand and of the one after it, and beside them the tokens'
// sums [2][32] and the rows' scales [2][32].
constexpr int kPieceActs = 2 * kPieceSide * kStep, kPieceWeights = kPieceSide * kStep;
constexpr int kAtWeights = 2 * kPieceActs, kAtSums = kAtWeights + 2 * kPieceWeights, kAtScales = kAtSums + 2 * 32;
constexpr int kPieceSmem = (kAtScales + 2 * 32) * 16;

// The product of a chunk of whole 128s of tokens. A block takes 4 ROWS row tiles for 128 of them. A warp has ROWS of the
// row tiles and eight token tiles, whose sums fill its registers, and goes through a group in passes of two row tiles: a
// token's operand read from shared memory feeds four tensor core products, a weight's sixteen. All a pass reads was
// asked for a pass before, so the block waits for no memory in the middle of one. Block i takes the token column i % ny
// of row block i / ny: the blocks that run together read the same weights, once from the card's memory. A row's sums are
// fq4_rows_kernel's, in its order.
//
// Against fq4_chunk_kernel this shape reads a weight from the cache once for twice the tokens, which the power limit
// pays back. A block fills a processor, so ROWS is what divides a product among them (piece_rows_of).
//
// With four rows a warp the registers are all in use. The addresses are worked out where they are used: kept across the
// loop they push sums into local memory, which costs the product more than the arithmetic does.
//
// SWIGLU (fq4_swiglu): the product's rows are a gate's and then as many of the values it gates, and a block's second pass
// has the values of its first pass's gates. A thread then ends with both, writes silu(gate) * value alone, `ld` apart, and
// takes its tokens' largest magnitudes to `peak`.
//
// HALVES (fq4_halves): `y` holds FP16. A row tile's 16 values of a token are then one write of 32 bytes: of each two
// lanes with neighboring rows, one takes the lower rows' pair and the other the pair eight on.
template <int ROWS, bool SWIGLU, bool HALVES = false>
__global__ void __launch_bounds__(32 * kPieceWarps) fq4_piece_kernel(const uint4* __restrict__ wfrag,
                                                                      const uint2* __restrict__ sfrag,
                                                                      const uint4* __restrict__ afrag,
                                                                      const float2* __restrict__ asum,
                                                                      const float* __restrict__ sa, float* __restrict__ y,
                                                                      int64_t ld, int K, int64_t T, int tiles, int ny,
                                                                      uint32_t* __restrict__ peak) {
    constexpr int kPasses = (ROWS + 1) / 2;
    static_assert(!SWIGLU || ROWS == 4);
    extern __shared__ __align__(16) uint4 sm[];
    const int lane = threadIdx.x & 31, gid = lane >> 2, tg = lane & 3, warp = threadIdx.x >> 5;
    const int wr = warp & 3, wt = warp >> 2;   // the warp's place over the rows and over the tokens
    const int G = K / kWGroup, KS = K / 64;
    const int rt0 = (int) (blockIdx.x / ny) * (SWIGLU ? kPieceSide : 4 * ROWS), tile0 = (int) (blockIdx.x % ny) * 2 * kPieceSide;
    const int apart = SWIGLU ? tiles / 2 : kPieceSide;   // row tiles from a pass's to the next one's
    // A thread copies its lane of step (warp & 3) of the tiles (warp >> 2) + 2 i. The pointers walk a group at a time.
    const uint32_t base = (uint32_t) __cvta_generic_to_shared(sm) + lane * 16;
    const size_t two = (size_t) 2 * KS * 32 * 16;
    const char* pa = reinterpret_cast<const char*>(afrag + ((size_t) (tile0 + (warp >> 2)) * KS + (warp & 3)) * 32 + lane);
    const char* pw = reinterpret_cast<const char*>(wfrag + ((size_t) (rt0 + (warp >> 2)) * KS + (warp & 3)) * 32 + lane);
    const char* ps = reinterpret_cast<const char*>(asum + (size_t) (tile0 + (lane >> 1)) * G * 4) + (lane & 1) * 16;
    const char* po = reinterpret_cast<const char*>(sfrag + (size_t) (rt0 + (lane >> 2)) * G * 8) + (lane & 3) * 16;
    const auto bring = [&](int at, const char* from) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(base + (uint32_t) (at * 16)), "l"(from) : "memory");
    };
    const auto bring_tokens = [&](int buf) {
#pragma unroll
        for (int i = 0; i < kPieceSide; ++i)
            bring(buf * kPieceActs + (((warp >> 2) + 2 * i) * 4 + (warp & 3)) * 32, pa + i * two);
        if (warp == 0) bring(kAtSums + buf * 32, ps);
        pa += kStep * 16;
        ps += 4 * sizeof(float2);
    };
    const auto rows_of = [](int pass) { return ROWS - 2 * pass < 2 ? 1 : 2; };   // a warp's row tiles of a pass
    const auto held = [&](int tile) { return ROWS == 4 || rt0 + tile < tiles; };   // blocks of 16 row tiles are whole
    const auto bring_weights = [&](int pass, int buf) {
#pragma unroll
        for (int i = 0; i < 2 * rows_of(pass); ++i)
            if (held(8 * pass + (warp >> 2) + 2 * i))
                bring(kAtWeights + buf * kPieceWeights + (((warp >> 2) + 2 * i) * 4 + (warp & 3)) * 32,
                      pw + (size_t) (pass * apart / 2 + i) * two);
        if (warp == 1 && lane < 16 * rows_of(pass) && held(8 * pass + (lane >> 2)))
            bring(kAtScales + buf * 32, po + (size_t) pass * apart * G * 8 * sizeof(uint2));
        if (pass + 1 == kPasses) {
            pw += kStep * 16;
            po += 8 * sizeof(uint2);
        }
    };
    float f[ROWS][kPieceSide][4];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int t = 0; t < kPieceSide; ++t) f[r][t][0] = f[r][t][1] = f[r][t][2] = f[r][t][3] = 0.0f;
    bring_tokens(0);
    bring_weights(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (int g = 0; g < G; ++g) {
        const uint4* const ap = sm + (g & 1) * kPieceActs + wt * kPieceSide * kStep + lane;
        const float2* const sums = reinterpret_cast<const float2*>(sm + kAtSums + (g & 1) * 32) + wt * kPieceSide * 4 + tg;
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            const int buf = kPasses == 2 ? pass : g & 1, n = rows_of(pass);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();   // this pass's reads have landed, and no warp still reads what the copies below overwrite
            if (pass + 1 < kPasses) {
                bring_weights(pass + 1, buf ^ 1);
            } else if (g + 1 < G) {
                bring_tokens((g + 1) & 1);
                bring_weights(0, buf ^ 1);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            const uint4* const wp = sm + kAtWeights + buf * kPieceWeights + n * wr * kStep + lane;
            const uint2* const scales = reinterpret_cast<const uint2*>(sm + kAtScales + buf * 32) + n * wr * 8 + gid;
            uint2 so[2];
            uint4 w[2][4];
#pragma unroll
            for (int r = 0; r < n; ++r) so[r] = scales[r * 8];
#pragma unroll
            for (int r = 0; r < n; ++r)
#pragma unroll
                for (int j = 0; j < 4; ++j) w[r][j] = wp[(r * 4 + j) * 32];
#pragma unroll
            for (int t = 0; t < kPieceSide; ++t) {
                int ch[2][4] = {}, cl[2][4] = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 a = ap[(t * 4 + j) * 32];
#pragma unroll
                    for (int r = 0; r < n; ++r) {
                        mma_u4s4(ch[r], w[r][j], a.x, a.y);
                        mma_u4u4(cl[r], w[r][j], a.z, a.w);
                    }
                }
                const float2 sum = sums[t * 4];
#pragma unroll
                for (int r = 0; r < n; ++r) {
                    const float s0 = h2f(so[r].x & 0xffffu), o0 = h2f(so[r].x >> 16);
                    const float s1 = h2f(so[r].y & 0xffffu), o1 = h2f(so[r].y >> 16);
                    float (&d)[4] = f[2 * pass + r][t];
                    d[0] = __fmaf_rn(s0, __fmaf_rn(o0, sum.x, (float) (16 * ch[r][0] + cl[r][0])), d[0]);
                    d[1] = __fmaf_rn(s0, __fmaf_rn(o0, sum.y, (float) (16 * ch[r][1] + cl[r][1])), d[1]);
                    d[2] = __fmaf_rn(s1, __fmaf_rn(o1, sum.x, (float) (16 * ch[r][2] + cl[r][2])), d[2]);
                    d[3] = __fmaf_rn(s1, __fmaf_rn(o1, sum.y, (float) (16 * ch[r][3] + cl[r][3])), d[3]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kPieceSide; ++t)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int64_t tok = (tile0 + wt * kPieceSide + t) * 8 + 2 * tg + e;
            if (tok >= T) {   // and so are the lane's next ones: it leaves, and the warp's shuffles below go on without it
                asm volatile("exit;");   // a `return` has the compiler push sums into local memory
                continue;
            }
            const float a = sa[tok];
            if constexpr (SWIGLU) {
                float am = 0.0f;
                float* const to = y + (size_t) tok * ld + (rt0 + 2 * wr) * 16 + gid;
#pragma unroll
                for (int r = 0; r < 4; ++r) {   // row tile r >> 1, its row gid + 8 (r & 1)
                    const float x = f[r >> 1][t][e + 2 * (r & 1)] * a, up = f[2 + (r >> 1)][t][e + 2 * (r & 1)] * a;
                    const float v = x * (1.0f / (1.0f + expf(-x))) * up;
                    to[8 * r] = v;
                    am = fmaxf(am, fabsf(v));
                }
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (gid == 0) atomicMax(peak + tok, __float_as_uint(am));
            } else {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const int pass = r >> 1, tile = 8 * pass + rows_of(pass) * wr + (r & 1);
                    if (!held(tile)) continue;
                    const size_t at = (size_t) tok * ld + (rt0 + tile) * 16;
                    const float v0 = f[r][t][e] * a, v1 = f[r][t][2 + e] * a;
                    if constexpr (HALVES) {
                        const bool odd = gid & 1;
                        const unsigned its = __shfl_xor_sync(0xffffffffu, half_bits(odd ? v0 : v1), 4);
                        reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(y) + at)[(odd ? 4 : 0) + (gid >> 1)] =
                            odd ? its | half_bits(v1) << 16 : half_bits(v0) | its << 16;
                        continue;
                    }
                    y[at + gid] = v0;
                    y[at + gid + 8] = v1;
                }
            }
        }
}

// The row tiles a warp takes: a block's time goes by them, and the blocks run a card's processors at a time. Four only
// where every block is whole.
int piece_rows_of(int tiles, int ny) {
    int device = 0, processors = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device);
    const auto time = [&](int rows) {
        const int blocks = (tiles + 4 * rows - 1) / (4 * rows) * ny;
        return (blocks + processors - 1) / std::max(processors, 1) * rows;
    };
    return tiles % 16 == 0 && time(4) <= std::min(time(3), time(2)) ? 4 : time(3) <= time(2) ? 3 : 2;
}

constexpr int kBfSlices = 16;  // warps a block of bf16_rows: each takes a slice of K

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two floats as a BF16 pair, the first in the low half.
__device__ __forceinline__ uint32_t bf16_pair(const float* p) {
    const float2 v = *reinterpret_cast<const float2*>(p);
    return (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v.x)) | ((uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v.y)) << 16);
}

// The rows as the product's first operand, rounded once: step k / 16's thread (g, q) = (lane / 4, lane % 4) gets rows g
// and g + 8 at columns 2q and 2q + 1 of the step and the 8 after, zero past T. One thread a (step, lane).
__global__ void __launch_bounds__(256) bf16_frag_kernel(const float* __restrict__ x, int64_t ld, int T, int K,
                                                        uint4* __restrict__ frag) {
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= K * 2) return;   // K / 16 steps of 32 lanes
    const int k = (i >> 5) * 16, lane = i & 31, g = lane >> 2, q = lane & 3;
    const bool r0 = g < T, r1 = g + 8 < T;
    const float* x0 = x + (size_t) g * ld + k + 2 * q;
    const float* x1 = x + (size_t) (g + 8) * ld + k + 2 * q;
    frag[i] = make_uint4(r0 ? bf16_pair(x0) : 0u, r1 ? bf16_pair(x1) : 0u, r0 ? bf16_pair(x0 + 8) : 0u, r1 ? bf16_pair(x1 + 8) : 0u);
}

// Rows w [N][K] into the product's order: tile n / 16, step k / 16, then a thread's four words, outputs g and g + 8 of
// the tile at its columns of the step and the 8 after. One thread a word group.
__global__ void __launch_bounds__(256) bf16_pack_kernel(const uint16_t* __restrict__ w, int64_t N, int K, uint4* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * 256 + (int64_t) threadIdx.x;
    const int64_t steps = K / 16;
    if (i >= N / 16 * steps * 32) return;
    const int lane = (int) (i & 31), g = lane >> 2, q = lane & 3;
    const int64_t step = (i >> 5) % steps, tile = (i >> 5) / steps;
    const uint16_t* w0 = w + (size_t) (tile * 16 + g) * (size_t) K + (size_t) step * 16 + 2 * q;
    const uint16_t* w1 = w0 + (size_t) 8 * (size_t) K;
    out[i] = make_uint4(*reinterpret_cast<const uint32_t*>(w0), *reinterpret_cast<const uint32_t*>(w0 + 8),
                        *reinterpret_cast<const uint32_t*>(w1), *reinterpret_cast<const uint32_t*>(w1 + 8));
}

// A block: 16 outputs (two 8-output tiles) against the rows as the product's 16 rows; each warp sums a slice of K in k
// order, and the slices are added in slice order. Both operands come in the product's order, a 16-byte load a thread a
// step each: a warp's loads are whole lines of one stream, where rows read in place are 16 lines of 16 bytes.
__global__ void __launch_bounds__(32 * kBfSlices) bf16_rows_kernel(const uint4* __restrict__ frag, int T, int K,
                                                                   const uint4* __restrict__ w, float* __restrict__ y,
                                                                   int64_t ld_y) {
    __shared__ float part[kBfSlices][32][8];
    const int lane = threadIdx.x & 31, slice = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int n0 = (int) blockIdx.x * 16, steps = K / 16, ss = steps / kBfSlices, s0 = slice * ss;
    const bool r0 = g < T, r1 = g + 8 < T;
    const uint4* f = frag + (size_t) s0 * 32 + lane;
    const uint4* b = w + ((size_t) blockIdx.x * steps + s0) * 32 + lane;
    float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int s = 0; s < ss; ++s) {
        const uint4 v = f[(size_t) s * 32];
        const uint4 u = b[(size_t) s * 32];
        const uint32_t a[4] = {v.x, v.y, v.z, v.w};
        mma_bf16(c0, a, u.x, u.y);
        mma_bf16(c1, a, u.z, u.w);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        part[slice][lane][e] = c0[e];
        part[slice][lane][4 + e] = c1[e];
    }
    __syncthreads();
    if (slice != 0) return;
    float s[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        s[e] = part[0][lane][e];
#pragma unroll
        for (int i = 1; i < kBfSlices; ++i) s[e] += part[i][lane][e];
    }
    // sums 0, 1: row g, outputs 2q and 2q + 1 of a tile; 2, 3: row g + 8
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int n = n0 + 8 * tile + 2 * q;
        if (r0) *reinterpret_cast<float2*>(y + (size_t) g * ld_y + n) = make_float2(s[4 * tile], s[4 * tile + 1]);
        if (r1) *reinterpret_cast<float2*>(y + (size_t) (g + 8) * ld_y + n) = make_float2(s[4 * tile + 2], s[4 * tile + 3]);
    }
}

}  // namespace

void bf16_pack(const uint16_t* w, int64_t N, int64_t K, uint32_t* packed, void* stream) {
    if (N <= 0 || N % 16 || K <= 0 || K % (16 * kBfSlices))
        throw std::runtime_error("muse_glimmer bf16_pack: outputs in whole 16s and K in whole 256s");
    const int64_t groups = N / 16 * (K / 16) * 32;
    bf16_pack_kernel<<<(unsigned) ((groups + 255) / 256), 256, 0, (cudaStream_t) stream>>>(w, N, (int) K,
                                                                                         reinterpret_cast<uint4*>(packed));
    check("bf16_pack");
}

void bf16_rows(const float* x, int64_t ld, int64_t T, int64_t K, const uint32_t* w, int64_t N, float* y, int64_t ld_y,
               uint32_t* frag, void* stream) {
    if (T <= 0) return;
    if (T > 16 || N <= 0 || N % 16 || K <= 0 || K % (16 * kBfSlices) || ld % 2 || ld_y % 2)
        throw std::runtime_error("muse_glimmer bf16_rows: at most 16 rows, outputs in whole 16s and K in whole 256s");
    const cudaStream_t st = (cudaStream_t) stream;
    uint4* f = reinterpret_cast<uint4*>(frag);
    bf16_frag_kernel<<<(unsigned) ((K * 2 + 255) / 256), 256, 0, st>>>(x, ld, (int) T, (int) K, f);
    bf16_rows_kernel<<<(unsigned) (N / 16), 32 * kBfSlices, 0, st>>>(f, (int) T, (int) K, reinterpret_cast<const uint4*>(w), y, ld_y);
    check("bf16_rows");
}

void fq4_rows(const Fq4& w, const Act& a, int64_t T, float* y, int64_t ld, void* stream, float mult, float cap, void* peer) {
    if (T <= 0) return;
    if (peer && T > kRows) throw std::runtime_error("muse_glimmer fq4_rows: a chunk's part is not sent from its product");
    if (!w.w || !w.s || w.rows <= 0 || w.rows % 16 || w.K <= 0 || w.K % kWGroup)
        throw std::runtime_error("muse_glimmer fq4_rows: a share that is not whole 16-row tiles and 256-column groups");
    const int64_t pad = act_tokens(T);
    const int nt = pad <= 32 ? (int) (pad / 8) : 8;
    const dim3 grid((unsigned) (w.rows / 16), (unsigned) (pad / (8 * nt)));
    const cudaStream_t st = (cudaStream_t) stream;
    const uint4* wf = reinterpret_cast<const uint4*>(w.w);
    const uint2* sf = reinterpret_cast<const uint2*>(w.s);
    const uint4* af = reinterpret_cast<const uint4*>(a.frag);
    const uint4* lf = reinterpret_cast<const uint4*>(a.low);
    const float2* as = reinterpret_cast<const float2*>(a.sum);
    const int64_t stride = ld > 0 ? ld : w.rows;
    const auto run = [&](auto kernel) { kernel<<<grid, 32, 0, st>>>(wf, sf, af, lf, as, a.scale, y, stride, (int) w.K, T, mult, cap,
                                                                                static_cast<uint2*>(peer)); };
    if (pad % 128 == 0 && !lf && cap <= 0.0f) {
        const int tiles = (int) (w.rows / 16), ny = (int) (pad / 128);
        const auto piece = [&](auto kernel, int rows) {
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kPieceSmem);
            kernel<<<(unsigned) ((tiles + 4 * rows - 1) / (4 * rows) * ny), 32 * kPieceWarps, kPieceSmem, st>>>(
                wf, sf, af, as, a.scale, y, stride, (int) w.K, T, tiles, ny, nullptr);
        };
        switch (piece_rows_of(tiles, ny)) {
            case 2: piece(fq4_piece_kernel<2, false>, 2); break;
            case 3: piece(fq4_piece_kernel<3, false>, 3); break;
            default: piece(fq4_piece_kernel<4, false>, 4); break;
        }
        check("fq4_rows");
        return;
    }
    if (nt == 8 && !lf && cap <= 0.0f) {
        const int64_t tiles = w.rows / 16, nx = (tiles + kChunkTiles - 1) / kChunkTiles, ny = pad / 64;
        const int sx = (int) ((nx + kChunkRows - 1) / kChunkRows), sy = (int) ((ny + kChunkTokens - 1) / kChunkTokens);
        const dim3 chunk((unsigned) (kChunkRows * kChunkTokens), (unsigned) (sx * sy));
        fq4_chunk_kernel<<<chunk, 32 * kChunkTiles, 0, st>>>(wf, sf, af, as, a.scale, y, stride, (int) w.K, T, tiles, sx);
        check("fq4_rows");
        return;
    }
    if (lf) {
        switch (nt) {
            case 1: run(fq4_rows_kernel<1, true>); break;
            case 2: run(fq4_rows_kernel<2, true>); break;
            case 4: run(fq4_rows_kernel<4, true>); break;
            default: run(fq4_rows_kernel<8, true>); break;
        }
    } else {
        switch (nt) {
            case 1: run(fq4_rows_kernel<1, false>); break;
            case 2: run(fq4_rows_kernel<2, false>); break;
            case 4: run(fq4_rows_kernel<4, false>); break;
            default: run(fq4_rows_kernel<8, false>); break;
        }
    }
    check("fq4_rows");
}

void fq4_halves(const Fq4& w, const Act& a, int64_t T, uint16_t* y, void* stream) {
    if (!halves_rows(T) || a.low || !w.w || !w.s || w.rows <= 0 || w.rows % 16 || w.K <= 0 || w.K % kWGroup)
        throw std::runtime_error("muse_glimmer fq4_halves: invalid arguments");
    const int tiles = (int) (w.rows / 16), ny = (int) (act_tokens(T) / 128);
    const auto piece = [&](auto kernel, int rows) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kPieceSmem);
        kernel<<<(unsigned) ((tiles + 4 * rows - 1) / (4 * rows) * ny), 32 * kPieceWarps, kPieceSmem, (cudaStream_t) stream>>>(
            reinterpret_cast<const uint4*>(w.w), reinterpret_cast<const uint2*>(w.s), reinterpret_cast<const uint4*>(a.frag),
            reinterpret_cast<const float2*>(a.sum), a.scale, reinterpret_cast<float*>(y), w.rows, (int) w.K, T, tiles, ny, nullptr);
    };
    switch (piece_rows_of(tiles, ny)) {
        case 2: piece(fq4_piece_kernel<2, false, true>, 2); break;
        case 3: piece(fq4_piece_kernel<3, false, true>, 3); break;
        default: piece(fq4_piece_kernel<4, false, true>, 4); break;
    }
    check("fq4_halves");
}

bool fq4_swiglu(const Fq4& w, const Act& a, int64_t T, float* y, uint32_t* peak, void* stream) {
    const int64_t pad = act_tokens(T);
    const int tiles = (int) (w.rows / 16), ny = (int) (pad / 128);
    if (T <= 0 || pad % 128 || a.low || !peak || w.rows <= 0 || w.rows % (2 * kWGroup) || w.K <= 0 || w.K % kWGroup) return false;
    static_assert(2 * kWGroup % (32 * kPieceSide) == 0, "whole blocks");
    const auto kernel = fq4_piece_kernel<4, true>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kPieceSmem);
    kernel<<<(unsigned) (tiles / (2 * kPieceSide) * ny), 32 * kPieceWarps, kPieceSmem, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint4*>(w.w), reinterpret_cast<const uint2*>(w.s), reinterpret_cast<const uint4*>(a.frag),
        reinterpret_cast<const float2*>(a.sum), a.scale, y, w.rows / 2, (int) w.K, T, tiles, ny, peak);
    check("fq4_swiglu");
    return true;
}

void add_part(float* y, int64_t rows, int64_t T, const void* part, void* stream) {
    if (T <= 0 || T > kRows || rows <= 0 || rows % 16) throw std::runtime_error("muse_glimmer add_part: invalid arguments");
    const int nt = (int) (act_tokens(T) / 8), words = (int) rows * 2 * nt;
    const unsigned blocks = (unsigned) std::min(32, (words + 255) / 256);
    const auto run = [&](auto kernel) {
        kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(y, rows, (int) T, static_cast<const uint2*>(part), words);
    };
    if (nt == 1) run(add_part_kernel<1>);
    else run(add_part_kernel<2>);
    check("add_part");
}

}  // namespace granite::models::muse_glimmer
