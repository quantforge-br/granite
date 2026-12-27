// src/models/hy_v4_flash/kernels/prompt_heads.cuh - the attention of a prompt's rows in the latents' space. Device code only.
//
// A block has kQueries queries, eight a warp, which read the same cells: a cell is a cached row, its latent int8 under a scale a kKeyGroup
// columns, its rope part BF16. The cells come kCells at a time, a stage ahead. A warp makes its queries' scores of them, and their
// probabilities over the best score so far; then, for everyone's queries, the sum of kKeyGroup columns of the latents, which stays in
// its registers from the first cell to the last. Where a better score came, what is there shrinks first.
//
// The latents' values enter as FP16, a code times its scale: a byte x + 128 is the low half of the FP16 value 1152 + x, so that a mask
// makes two of them. A cell that a query does not see has the probability zero, and adds a zero.
#pragma once

#include "prompts.cuh"
#include "words.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kQueries = 8 * kPromptWarps, kCells = 32, kCellTiles = kCells / 16;
constexpr int kLatentPieces = kLatent / 16, kRopePieces = kRope / 8;
static_assert(kLatent == kPromptWarps * kKeyGroup && kKeyGroup == 64);

struct CellStage {
    uint32_t note[kCells / kPool];                            // what `cells` has to say of them
    // 16-byte pieces, each exchanged with another of its eight so that a fragment's come from different banks
    uint4 latent[kCells][kLatentPieces], rope[kCells][kRopePieces];
    uint16_t scale[kCells][kKeyGroups];
};
struct HeadsMemory {
    union {
        struct {
            int8_t codes[kQueries][kLatent];
            uint16_t turned[kQueries][kRope];
            float scale[kQueries][kKeyGroups];
            CellStage stage[2];
        };
        uint16_t means[kQueries][kLatent];                    // BF16, in the end
    };
    uint16_t p[kQueries][kCells];                             // FP16: the probabilities over the best score's
    float shrink[kQueries];
    float all[kQueries];
};
static_assert(sizeof(HeadsMemory) <= 99 * 1024);

/// window_base on the card.
__device__ __forceinline__ int run_base(int pos) { return pos / kSpan * kSpan - kWindow; }

/// Four 8 x 8 pieces of 16-bit values: of rows `row` .. row + 15 of a, pieces `at` and at + 1.
template <bool TURNED, int N>
__device__ __forceinline__ uint4 fragment(const uint4 (&a)[kCells][N], int row, int at) {
    const int lane = threadIdx.x & 31, r = row + (lane & 15), piece = at + (lane >> 4);
    const uint32_t from = (uint32_t) __cvta_generic_to_shared(&a[r][piece ^ (r & 7)]);
    uint4 v;
    if constexpr (TURNED) asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(from));
    else asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(from));
    return v;
}
/// The lane's values of p of eight queries by 16 cells, the second operand of a product.
__device__ __forceinline__ uint2 shares(const uint16_t (&p)[kQueries][kCells], int group, int tile) {
    const int lane = threadIdx.x & 31;
    const uint32_t from = (uint32_t) __cvta_generic_to_shared(&p[8 * group + (lane & 7)][16 * tile + (lane & 8)]);
    uint2 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(from));
    return v;
}

/// The bytes of w, or its odd ones shifted down, as FP16 values times the two of d: codes of one column and two cells.
__device__ __forceinline__ uint32_t values_of(uint32_t w, uint32_t d) {
    const uint32_t v = ((w ^ 0x80808080u) & 0x00ff00ffu) | 0x64006400u;
    constexpr uint32_t kOffset = 0x64806480u;                 // 1152
    const half2 x = __hmul2(__hsub2(reinterpret_cast<const half2&>(v), reinterpret_cast<const half2&>(kOffset)), reinterpret_cast<const half2&>(d));
    return reinterpret_cast<const uint32_t&>(x);
}
/// The queries of rows and heads into the block's memory: query q's place among them is from(q), below 0: none.
template <class From>
__device__ __forceinline__ void bring_queries(HeadsMemory& S, const HeadQueries& q, const From& from) {
    constexpr int kPieces = kLatentPieces + kRopePieces + kKeyGroups / 4;
#pragma unroll 1
    for (int i = threadIdx.x; i < kQueries * kPieces; i += kPromptThreads) {
        const int e = i / kPieces, piece = i % kPieces;
        const long at = from(e);
        if (at < 0) continue;
        if (piece < kLatentPieces) copy16(S.codes[e] + 16 * piece, q.codes + at * kLatent + 16 * piece);
        else if (piece < kLatentPieces + kRopePieces) copy16(S.turned[e] + 8 * (piece - kLatentPieces), q.turned + at * kRope + 8 * (piece - kLatentPieces));
        else copy16(S.scale[e] + 4 * (piece - kLatentPieces - kRopePieces), q.scale + at * kKeyGroups + 4 * (piece - kLatentPieces - kRopePieces));
    }
}

/// The queries' means of the latents into S.means. `cells` has
///   chunks                  how many times kCells
///   place(chunk, cell)      a cell's row in the cache, below 0: none
///   bring(chunk, note)      copies what the next two read of note, with the chunk's cells
///   any(note, chunk, tile, group)   whether one of the group's queries sees one of 16 cells
///   sees(note, chunk, cell, query)
/// sink(query): the score of what gives nothing.
template <class Cells, class Sink>
__device__ __forceinline__ void latent_means(HeadsMemory& S, const LatentRows& cache, const Cells& cells, const Sink& sink) {
    constexpr int kUnits = kKeyGroup / 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const auto fetch = [&](int chunk) {
        constexpr int kPieces = kLatentPieces + kRopePieces + 1;
        CellStage& to = S.stage[chunk & 1];
#pragma unroll 1
        for (int i = tid; i < kCells * kPieces; i += kPromptThreads) {
            const int cell = i / kPieces, piece = i % kPieces;
            const long p = cells.place(chunk, cell);
            if (p < 0) {
                if (piece == kPieces - 1) *reinterpret_cast<uint4*>(to.scale[cell]) = make_uint4(0u, 0u, 0u, 0u);
            } else if (piece < kLatentPieces) {
                copy16(&to.latent[cell][piece ^ (cell & 7)], cache.latent + p * kLatent + 16 * piece);
            } else if (piece < kLatentPieces + kRopePieces) {
                copy16(&to.rope[cell][(piece - kLatentPieces) ^ (cell & 7)], cache.rope + p * kRope + 8 * (piece - kLatentPieces));
            } else {
                copy16(to.scale[cell], cache.scale + p * kKeyGroups);
            }
        }
        cells.bring(chunk, to.note);
        copies_commit();
    };
    float sum[kPromptWarps][kUnits][2][2];
#pragma unroll
    for (int q = 0; q < kPromptWarps; ++q)
#pragma unroll
        for (int u = 0; u < kUnits; ++u) sum[q][u][0][0] = sum[q][u][0][1] = sum[q][u][1][0] = sum[q][u][1][1] = 0.0f;
    float best[2] = {sink(8 * warp + 2 * t), sink(8 * warp + 2 * t + 1)}, all[2] = {1.0f, 1.0f};
    if (cells.chunks > 0) fetch(0);
#pragma unroll 1
    for (int k = 0; k < cells.chunks; ++k) {
        copies_wait();
        __syncthreads();
        if (k + 1 < cells.chunks) fetch(k + 1);
        const CellStage& at = S.stage[k & 1];
        // ---- the scores of the warp's queries, and their probabilities
        float s[kCellTiles][2][2], top[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int tile = 0; tile < kCellTiles; ++tile) {
            float v[2][2] = {}, turn[2][2] = {};
            const bool any = cells.any(at.note, k, tile, warp);
            if (any) {
#pragma unroll
                for (int n = 0; n < kKeyGroups; ++n) {
                    int c[4];
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const uint4 a = fragment<false>(at.latent, 16 * tile, 2 * (2 * n + half));
                        const int8_t* const q = S.codes[8 * warp + g] + 32 * (2 * n + half) + 4 * t;
                        const uint2 b = make_uint2(*reinterpret_cast<const uint32_t*>(q), *reinterpret_cast<const uint32_t*>(q + 16));
                        if (half == 0) mma8(c, &a.x, b);
                        else mma8_more(c, &a.x, b);
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float d = bk::half_value(at.scale[16 * tile + g + 8 * r][n]);
#pragma unroll
                        for (int i = 0; i < 2; ++i) v[r][i] = __fmaf_rn(whole(c[2 * r + i]), __fmul_rn(d, S.scale[8 * warp + 2 * t + i][n]), v[r][i]);
                    }
                }
#pragma unroll
                for (int n = 0; n < kRope / 16; ++n) {
                    const uint16_t* const q = S.turned[8 * warp + g] + 16 * n + 2 * t;
                    mma_bf16(turn, fragment<false>(at.rope, 16 * tile, 2 * n), make_uint2(*reinterpret_cast<const uint32_t*>(q), *reinterpret_cast<const uint32_t*>(q + 8)));
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    s[tile][r][i] = any && cells.sees(at.note, k, 16 * tile + g + 8 * r, 8 * warp + 2 * t + i) ? __fmaf_rn(turn[r][i], 1.0f / 16, v[r][i]) : -INFINITY;
                    top[i] = fmaxf(top[i], s[tile][r][i]);
                }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], o));
            const int q = 8 * warp + 2 * t + i;
            const float over = fmaxf(best[i], top[i]), less = over == best[i] ? 1.0f : expf(__fsub_rn(best[i], over));
            float more = 0.0f;
#pragma unroll
            for (int tile = 0; tile < kCellTiles; ++tile)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float p = expf(__fsub_rn(s[tile][r][i], over));
                    more = __fadd_rn(more, p);
                    S.p[q][16 * tile + g + 8 * r] = (uint16_t) bk::half_bits(p);
                }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) more = __fadd_rn(more, __shfl_xor_sync(0xffffffffu, more, o));
            all[i] = __fmaf_rn(all[i], less, more), best[i] = over;
            if (g == 0) S.shrink[q] = less;
        }
        __syncthreads();
        // ---- the sums of the warp's columns
#pragma unroll
        for (int q = 0; q < kPromptWarps; ++q) {
            const float2 less = *reinterpret_cast<const float2*>(S.shrink + 8 * q + 2 * t);
            if (less.x == 1.0f && less.y == 1.0f) continue;
#pragma unroll
            for (int u = 0; u < kUnits; ++u)
#pragma unroll
                for (int r = 0; r < 2; ++r) sum[q][u][r][0] = __fmul_rn(sum[q][u][r][0], less.x), sum[q][u][r][1] = __fmul_rn(sum[q][u][r][1], less.y);
        }
#pragma unroll
        for (int tile = 0; tile < kCellTiles; ++tile) {
            uint4 a[kUnits];
            const auto scale = [&](int cell) { return (uint32_t) at.scale[16 * tile + cell][warp]; };
            const uint32_t d[2] = {scale(2 * t) | scale(2 * t + 1) << 16, scale(2 * t + 8) | scale(2 * t + 9) << 16};
#pragma unroll
            for (int n = 0; n < kUnits / 2; ++n) {
                const uint4 x = fragment<true>(at.latent, 16 * tile, 4 * warp + 2 * n);
                a[2 * n] = make_uint4(values_of(x.x, d[0]), values_of(x.x >> 8, d[0]), values_of(x.y, d[1]), values_of(x.y >> 8, d[1]));
                a[2 * n + 1] = make_uint4(values_of(x.z, d[0]), values_of(x.z >> 8, d[0]), values_of(x.w, d[1]), values_of(x.w >> 8, d[1]));
            }
#pragma unroll
            for (int q = 0; q < kPromptWarps; ++q) {
                if (!cells.any(at.note, k, tile, q)) continue;
                const uint2 b = shares(S.p, q, tile);
#pragma unroll
                for (int u = 0; u < kUnits; ++u) mma_f16(sum[q][u], a[u], b);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
        if (g == 0) S.all[8 * warp + 2 * t + i] = __fdiv_rn(1.0f, all[i]);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kPromptWarps; ++q)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 8 * q + 2 * t + i;
            const float inv = S.all[e];
#pragma unroll
            for (int u = 0; u < kUnits; ++u)
                *reinterpret_cast<uint32_t*>(S.means[e] + 64 * warp + 16 * u + 2 * g) = bf_bits(__fmul_rn(sum[q][u][0][i], inv)) | bf_bits(__fmul_rn(sum[q][u][1][i], inv)) << 16;
        }
    __syncthreads();
}

}  // namespace
}  // namespace granite::models::hy_v4_flash
