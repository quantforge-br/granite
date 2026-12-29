// src/models/hy_v4_flash/kernels/prompt_heads.cuh - the attention of a prompt's rows in the latents' space. Device code only.
//
// A block has kQueries queries, which read the same cells: a cell is a cached row, its latent int8 under a scale a kKeyGroup columns, its
// rope part BF16. The cells come kCells at a time, a stage ahead. A warp makes sixteen queries' scores of 16 of them, for which it reads
// the cells once, and, once the warp with the other 16 has its best scores there too, their probabilities over the best so far; then, for
// everyone's queries, the sum of 64 columns of the latents, which stays in its registers from the first cell to the last. Where a better
// score came, what is there shrinks first.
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
constexpr int kEachEights = 2;                                // eights of queries that a warp scores: they share what it reads of the cells
constexpr int kHeadWarps = kQueries / 8 * kCellTiles / kEachEights, kHeadThreads = 32 * kHeadWarps, kWarpColumns = kLatent / kHeadWarps;
static_assert(kKeyGroup % kWarpColumns == 0);

/// What a block shares. A warp reads the same columns of eight rows at once: a row of a matrix is a little longer than its values, so
/// that these are in different banks.
struct CellStage {
    uint4 latent[kCells][kLatentPieces + 1], rope[kCells][kRopePieces + 1];
    uint16_t scale[kCells][kKeyGroups];
};
struct HeadsMemory {
    union {
        struct {
            int8_t codes[kQueries][kLatent + 16];
            uint16_t turned[kQueries][kRope + 8];
            float scale[kQueries][kKeyGroups];
            CellStage stage[2];
            uint32_t note[3][kCells / kPool];                 // what `cells` has to say of a stage's, and of the one after it
        };
        uint16_t means[kQueries][kLatent + 16];               // BF16, in the end
    };
    uint16_t p[kQueries][kCells + 8];                         // FP16: the probabilities over the best score's
    float top[kCellTiles][kQueries];                          // the best score of 16 cells; in the end, the sum of all their probabilities
    float shrink[kQueries];                                   // in the end, one over the sum of all
};
static_assert(sizeof(HeadsMemory) <= 99 * 1024);

/// window_base on the card.
__device__ __forceinline__ int run_base(int pos) { return pos / kSpan * kSpan - kWindow; }

/// Four 8 x 8 pieces of 16-bit values: of rows `row` .. row + 15 of a, pieces `at` and at + 1.
template <bool TURNED, int N>
__device__ __forceinline__ uint4 fragment(const uint4 (&a)[kCells][N], int row, int at) {
    const int lane = threadIdx.x & 31, r = row + (lane & 15), piece = at + (lane >> 4);
    const uint32_t from = (uint32_t) __cvta_generic_to_shared(&a[r][piece]);
    uint4 v;
    if constexpr (TURNED) asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(from));
    else asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(from));
    return v;
}
/// The lane's values of p of eight queries by 16 cells, the second operand of a product.
__device__ __forceinline__ uint2 shares(const uint16_t (&p)[kQueries][kCells + 8], int group, int tile) {
    const int lane = threadIdx.x & 15;   // the other lanes' addresses are not read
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
    for (int i = threadIdx.x; i < kQueries * kPieces; i += kHeadThreads) {
        const int e = i / kPieces, piece = i % kPieces;
        const long at = from(e);
        if (at < 0) continue;
        if (piece < kLatentPieces) copy16(S.codes[e] + 16 * piece, q.codes + at * kLatent + 16 * piece);
        else if (piece < kLatentPieces + kRopePieces) copy16(S.turned[e] + 8 * (piece - kLatentPieces), q.turned + at * kRope + 8 * (piece - kLatentPieces));
        else copy16(S.scale[e] + 4 * (piece - kLatentPieces - kRopePieces), q.scale + at * kKeyGroups + 4 * (piece - kLatentPieces - kRopePieces));
    }
}

__device__ __forceinline__ int8_t* prompt_latent_at(const LatentRows& c, size_t p) {
    if (!c.basin.cold) return c.latent + p * kLatent;
    SparseCache cache;
    cache.latent = c.latent, cache.scale = c.scale, cache.rope = c.rope, cache.basin = c.basin;
    return basin_latent(cache, p);
}
__device__ __forceinline__ uint16_t* prompt_scale_at(const LatentRows& c, size_t p) {
    if (!c.basin.cold) return c.scale + p * kKeyGroups;
    SparseCache cache;
    cache.latent = c.latent, cache.scale = c.scale, cache.rope = c.rope, cache.basin = c.basin;
    return basin_scale(cache, p);
}
__device__ __forceinline__ uint16_t* prompt_rope_at(const LatentRows& c, size_t p) {
    if (!c.basin.cold) return c.rope + p * kRope;
    SparseCache cache;
    cache.latent = c.latent, cache.scale = c.scale, cache.rope = c.rope, cache.basin = c.basin;
    return basin_rope(cache, p);
}
__device__ __forceinline__ int8_t* prompt_latent_at(const SparseCache& c, size_t p) { return basin_latent(c, p); }
__device__ __forceinline__ uint16_t* prompt_scale_at(const SparseCache& c, size_t p) { return basin_scale(c, p); }
__device__ __forceinline__ uint16_t* prompt_rope_at(const SparseCache& c, size_t p) { return basin_rope(c, p); }

/// The queries' means of the latents into S.means. `cells` has
///   chunks                  how many times kCells
///   place(note, chunk, cell)   a cell's row in the cache, below 0: none
///   ahead(chunk, note)      asks for what is to be said of a chunk; once that is there
///   settle(chunk, note)     makes it what place() and the next two read
///   kSkips                  whether groups of queries often see none of 16 cells
///   any(note, chunk, tile, group)   then, whether one of the group's queries sees one of them
///   sees(note, chunk, cell, query)
/// sink(query): the score of what gives nothing.
template <class Cache, class Cells, class Sink>
__device__ __forceinline__ void latent_means(HeadsMemory& S, const Cache& cache, const Cells& cells, const Sink& sink) {
    constexpr int kUnits = kWarpColumns / 16, kGroups = kQueries / 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, tile = warp % kCellTiles;
    const auto eight = [&](int m) { return warp / kCellTiles * kEachEights + m; };
    const auto fetch = [&](int chunk) {
        CellStage& to = S.stage[chunk & 1];
        constexpr int kRowsEach = kHeadThreads / kLatentPieces;
#pragma unroll
        for (int i = 0; i < kCells / kRowsEach; ++i) {
            const int cell = tid / kLatentPieces + i * kRowsEach, piece = tid % kLatentPieces;
            const long p = cells.place(S.note[chunk % 3], chunk, cell);
            if (p >= 0) copy16(&to.latent[cell][piece], prompt_latent_at(cache, p) + 16 * piece);
        }
        static_assert(kHeadThreads >= kCells * kRopePieces);
        if (tid < kCells * kRopePieces) {
            const int cell = tid / kRopePieces, piece = tid % kRopePieces;
            const long p = cells.place(S.note[chunk % 3], chunk, cell);
            if (p >= 0) copy16(&to.rope[cell][piece], prompt_rope_at(cache, p) + 8 * piece);
        }
        if (const int cell = tid - (kHeadThreads - kCells); cell >= 0) {
            const long p = cells.place(S.note[chunk % 3], chunk, cell);
            if (p >= 0) copy16(to.scale[cell], prompt_scale_at(cache, p));
            else *reinterpret_cast<uint4*>(to.scale[cell]) = make_uint4(0u, 0u, 0u, 0u);
        }
        cells.ahead(chunk + 1, S.note[(chunk + 1) % 3]);
        copies_commit();
    };
    float sum[kGroups][kUnits][2][2];
#pragma unroll
    for (int q = 0; q < kGroups; ++q)
#pragma unroll
        for (int u = 0; u < kUnits; ++u) sum[q][u][0][0] = sum[q][u][0][1] = sum[q][u][1][0] = sum[q][u][1][1] = 0.0f;
    // the sink's probability is with the first 16 cells'
    float best[kEachEights][2], all[kEachEights][2];
#pragma unroll
    for (int m = 0; m < kEachEights; ++m)
#pragma unroll
        for (int i = 0; i < 2; ++i) best[m][i] = sink(8 * eight(m) + 2 * t + i), all[m][i] = tile ? 0.0f : 1.0f;
    if (cells.chunks > 0) {
        cells.ahead(0, S.note[0]);
        copies_commit(), copies_wait();
        cells.settle(0, S.note[0]);
        __syncthreads();
        fetch(0);
    }
#pragma unroll 1
    for (int k = 0; k < cells.chunks; ++k) {
        copies_wait();
        cells.settle(k + 1, S.note[(k + 1) % 3]);
        __syncthreads();
        if (k + 1 < cells.chunks) fetch(k + 1);
        const CellStage& at = S.stage[k & 1];
        const uint32_t* const note = S.note[k % 3];
        // ---- the scores of eight queries by 16 cells
        float s[kEachEights][2][2], v[kEachEights][2][2] = {}, turn[kEachEights][2][2] = {};
        const auto scores = [&] {
#pragma unroll
            for (int n = 0; n < kKeyGroups; ++n) {
                int c[kEachEights][4];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint4 a = fragment<false>(at.latent, 16 * tile, 2 * (2 * n + half));
#pragma unroll
                    for (int m = 0; m < kEachEights; ++m) {
                        const int8_t* const q = S.codes[8 * eight(m) + g] + 32 * (2 * n + half) + 4 * t;
                        const uint2 b = make_uint2(*reinterpret_cast<const uint32_t*>(q), *reinterpret_cast<const uint32_t*>(q + 16));
                        if (half == 0) mma8(c[m], &a.x, b);
                        else mma8_more(c[m], &a.x, b);
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float d = bk::half_value(at.scale[16 * tile + g + 8 * r][n]);
#pragma unroll
                    for (int m = 0; m < kEachEights; ++m)
#pragma unroll
                        for (int i = 0; i < 2; ++i) v[m][r][i] = __fmaf_rn(whole(c[m][2 * r + i]), __fmul_rn(d, S.scale[8 * eight(m) + 2 * t + i][n]), v[m][r][i]);
                }
            }
#pragma unroll
            for (int n = 0; n < kRope / 16; ++n) {
                const uint4 a = fragment<false>(at.rope, 16 * tile, 2 * n);
#pragma unroll
                for (int m = 0; m < kEachEights; ++m) {
                    const uint16_t* const q = S.turned[8 * eight(m) + g] + 16 * n + 2 * t;
                    mma_bf16(turn[m], a, make_uint2(*reinterpret_cast<const uint32_t*>(q), *reinterpret_cast<const uint32_t*>(q + 8)));
                }
            }
        };
        if constexpr (Cells::kSkips) {
            bool any = false;                                 // a row's queries see the same cells, and a warp has a row's
#pragma unroll
            for (int m = 0; m < kEachEights; ++m) any |= cells.any(note, k, tile, eight(m));
            if (any) scores();
        } else {
            scores();
        }
#pragma unroll
        for (int e = 0; e < 2 * kEachEights; ++e) {
            const int m = e >> 1, i = e & 1, q = 8 * eight(m) + 2 * t + i;
#pragma unroll
            for (int r = 0; r < 2; ++r) s[m][r][i] = cells.sees(note, k, 16 * tile + g + 8 * r, q) ? __fmaf_rn(turn[m][r][i], 1.0f / 16, v[m][r][i]) : -INFINITY;
            float top = fmaxf(s[m][0][i], s[m][1][i]);
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
            if (g == 0) S.top[tile][q] = top;
        }
        __syncthreads();
        // ---- their probabilities over the best score so far
#pragma unroll
        for (int e = 0; e < 2 * kEachEights; ++e) {
            const int m = e >> 1, i = e & 1, q = 8 * eight(m) + 2 * t + i;
            const float over = fmaxf(best[m][i], fmaxf(S.top[0][q], S.top[1][q])), less = over == best[m][i] ? 1.0f : expf(__fsub_rn(best[m][i], over));
            float more = 0.0f;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float p = expf(__fsub_rn(s[m][r][i], over));
                more = __fadd_rn(more, p);
                S.p[q][16 * tile + 8 * r + g] = (uint16_t) bk::half_bits(p);
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) more = __fadd_rn(more, __shfl_xor_sync(0xffffffffu, more, o));
            all[m][i] = __fmaf_rn(all[m][i], less, more), best[m][i] = over;
            if (g == 0 && tile == 0) S.shrink[q] = less;
        }
        __syncthreads();
        // ---- the sums of the warp's columns
#pragma unroll
        for (int q = 0; q < kGroups; ++q) {
            const float2 less = *reinterpret_cast<const float2*>(S.shrink + 8 * q + 2 * t);
#pragma unroll
            for (int u = 0; u < kUnits; ++u)
#pragma unroll
                for (int r = 0; r < 2; ++r) sum[q][u][r][0] = __fmul_rn(sum[q][u][r][0], less.x), sum[q][u][r][1] = __fmul_rn(sum[q][u][r][1], less.y);
        }
#pragma unroll
        for (int cell = 0; cell < kCells; cell += 16) {
            const auto scale = [&](int i) { return (uint32_t) at.scale[cell + i][warp * kWarpColumns / kKeyGroup]; };
            const uint32_t d[2] = {scale(2 * t) | scale(2 * t + 1) << 16, scale(2 * t + 8) | scale(2 * t + 9) << 16};
            uint4 a[kUnits];
#pragma unroll
            for (int u = 0; u < kUnits; u += 2) {
                const uint4 x = fragment<true>(at.latent, cell, kUnits * warp + u);
                a[u] = make_uint4(values_of(x.x, d[0]), values_of(x.x >> 8, d[0]), values_of(x.y, d[1]), values_of(x.y >> 8, d[1]));
                a[u + 1] = make_uint4(values_of(x.z, d[0]), values_of(x.z >> 8, d[0]), values_of(x.w, d[1]), values_of(x.w >> 8, d[1]));
            }
#pragma unroll
            for (int q = 0; q < kGroups; ++q) {
                if constexpr (Cells::kSkips)
                    if (!cells.any(note, k, cell / 16, q)) continue;
                const uint2 b = shares(S.p, q, cell / 16);
#pragma unroll
                for (int u = 0; u < kUnits; ++u) mma_f16(sum[q][u], a[u], b);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < kEachEights; ++m)
#pragma unroll
        for (int i = 0; i < 2; ++i)
            if (g == 0) S.top[tile][8 * eight(m) + 2 * t + i] = all[m][i];
    __syncthreads();
    if (tid < kQueries) S.shrink[tid] = inverse(__fadd_rn(S.top[0][tid], S.top[1][tid]));
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kGroups; ++q)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 8 * q + 2 * t + i;
            const float inv = S.shrink[e];
#pragma unroll
            for (int u = 0; u < kUnits; ++u)
                *reinterpret_cast<uint32_t*>(S.means[e] + kWarpColumns * warp + 16 * u + 2 * g) = bf_bits(__fmul_rn(sum[q][u][0][i], inv)) | bf_bits(__fmul_rn(sum[q][u][1][i], inv)) << 16;
        }
    __syncthreads();
}

}  // namespace
}  // namespace granite::models::hy_v4_flash
