// src/models/qwen4exp/kernels/gsq_prompt.cuh - device code of the routed experts' prompt products (gsq_prompt.hpp).
//
// A block takes one tile of entries, up to kCols of those routed to one expert, against kRows weight rows of that
// expert at a time. A pass decodes 256 values of every row into int8 words in shared memory, with their scales, and
// takes the tile's dots on the int8 tensor cores in two halves, each scaled into the sums as float. The weight
// blocks and the activation blocks of a pass reach shared memory as asynchronous copies issued a step ahead, so the
// block computes while its next operands travel. When a row is one pass, the block keeps both halves' activations
// and goes on to the next row tiles of the expert.
//
// The weight decodes, the shared-memory layout of the operands, the tensor-core tiles and the order of the sums are
// llama.cpp's MMQ (ggml-cuda/mmq.cuh, mmq-load-tiles.cuh, mmq-vec-dot.cuh, mma.cuh; MIT, llama.cpp commit
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, Copyright (c) 2023-2026 The ggml authors, see THIRD_PARTY_LICENSES) for
// its 128 x 128 tile, so an output has that kernel's bits. What differs: a tile takes no dots for the columns past
// its entries, there is one tile size, the operands and the codebook are copied to shared memory ahead instead of
// loaded where they are used, and the sums leave through shared memory a column a run.
#pragma once

#include "gsq_moe.cuh"

namespace granite::models::qwen4exp::kernels::gsq_prompt {

using gsq::get_int_b2;
using gsq::get_int_b4;
using gsq::kIq1M;
using gsq::kIq2S;
using gsq::kIq2Xs;
using gsq::kIq2Xxs;
using gsq::kIq3S;
using gsq::kIq3Xxs;
using gsq::unpack_ksigns;

constexpr int kRows = 128;     // weight rows of a tile
constexpr int kCols = 128;     // entries of a tile
constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;
constexpr int kPassValues = 256;   // values of a row a pass decodes: one weight block
constexpr int kHalfWords = 32;     // 32-bit words of half a pass
constexpr int kYWords = kHalfWords + 4;   // words of an activation block: 4 scales, then its 128 codes
constexpr int kRowThreads = 8;     // threads that decode one row in a pass

// the formats with a scale per 16 values; the others have one per 32
template<int TY> inline constexpr bool kScale16 = TY == kIq1M || TY == kIq2Xs || TY == kIq2S;
// words of a row in shared memory: the pass's codes, its scales, and 4 words that keep the rows off each other's banks
template<int TY> inline constexpr int kXWords = 2 * kHalfWords + (kScale16<TY> ? 16 : 8) + 4;
// 16-byte words that hold a weight block wherever it starts within a word
template<int TY> inline constexpr int kSlotWords = ((int) gsq::kBlockBytes<TY> + 30) >> 4;
// bytes of the format's codebook
template<int TY>
inline constexpr int kGridBytes = TY == kIq2Xxs  ? (int) sizeof(iq2xxs_grid)
                                  : TY == kIq2Xs ? (int) sizeof(iq2xs_grid)
                                  : TY == kIq2S  ? (int) sizeof(iq2s_grid)
                                  : TY == kIq3Xxs ? (int) sizeof(iq3xxs_grid)
                                  : TY == kIq3S  ? (int) sizeof(iq3s_grid)
                                                 : (int) sizeof(iq1s_grid_gpu);
// the entries' output columns, two activation tiles, the decoded rows, the rows' weight blocks as stored
template<int TY>
inline constexpr int kOperandBytes =
    (kCols + 2 * kCols * kYWords + kRows * kXWords<TY>) * (int) sizeof(int) + kRows * kSlotWords<TY> * 16;
constexpr int kSharedLimit = 99 * 1024;   // dynamic shared memory of a block
// whether the block also keeps the codebook in shared memory
template<int TY> inline constexpr bool kStageGrid = kOperandBytes<TY> + kGridBytes<TY> <= kSharedLimit;
template<int TY> inline constexpr int kSharedBytes = kOperandBytes<TY> + (kStageGrid<TY> ? kGridBytes<TY> : 0);

static_assert(kYWords % 4 == 0 && kCols * kYWords % 4 == 0, "an activation block is whole 16-byte words");
static_assert(kXWords<kIq3S> % 8 == 4 && kXWords<kIq2S> % 8 == 4, "a row's words keep the rows off each other's banks");

struct TileArgs {
    const uint8_t* w;            // expert e's matrix at w + e * expert_bytes, both whole 16-byte words
    size_t expert_bytes;
    int row_blocks;              // weight blocks of a row
    int row_tiles;               // tiles of kRows rows of the matrix
    int group;                   // row tiles a block takes
    const int* xq;               // the entries' activation blocks, block column by block column, 16-byte aligned
    int total_rows;              // entries of the chunk
    const int32_t* bounds;       // each expert's first entry
    const int32_t* ids;          // an entry's output column
    const int32_t* map;          // grid column -> expert << 16 | the expert's tile, or -1
    float* dst;                  // 16-byte aligned
    int ld_dst;                  // a multiple of four values
};

// 16 bytes of global memory into shared memory, past the thread's registers.
__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
// Ends the group of copies issued since the last one.
__device__ __forceinline__ void copies_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
// Until every copy the thread issued has arrived.
__device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// A pass of the tile: row i's weight block is at block(i); its 64 code words go to x_tile[i * kXWords], its scales
// after them.
template<int TY, class Block>
__device__ __forceinline__ void load_tile(Block&& block, int* __restrict__ x_tile, const void* __restrict__ s_grid) {
    constexpr int sram_stride = kXWords<TY>;
    constexpr int nrows = 32 / kRowThreads;
    int* x_qs = x_tile;
    float* x_df = (float*) (x_qs + 2 * kHalfWords);
    const int kqsx = threadIdx.x % kRowThreads;

#pragma unroll
    for (int i0 = 0; i0 < kRows; i0 += kWarps * nrows) {
        const int i = i0 + threadIdx.y * nrows + threadIdx.x / kRowThreads;

        if constexpr (TY == kIq1M) {
            const uint32_t* grid_lut = kStageGrid<TY> ? (const uint32_t*) s_grid : iq1s_grid_gpu;
            const block_iq1_m* bxi = (const block_iq1_m*) block(i);
            const int qs_packed = get_int_b4(bxi->qs, kqsx);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int qhl = bxi->qh[2 * kqsx + l / 2] >> (4 * (l % 2));
                const int grid = grid_lut[packed_byte((uint32_t) qs_packed, l) | ((qhl & 0x07) << 8)];
                const int sub = (qhl & 0x08) ? 0xF7F7F7F7 : 0xF9F9F9F9;   // -9 or -7 in every byte
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = __vadd4(((grid >> 0) & 0x0F0F0F0F) << 3, sub);
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = __vadd4(((grid >> 4) & 0x0F0F0F0F) << 3, sub);
            }
            const uint16_t* sc = (const uint16_t*) bxi->scales;
            iq1m_scale_t scale;
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
            const float d = __half2float(scale.f16) / 8.0f;
            const int tmp = sc[kqsx / 2] >> (6 * (kqsx % 2));
            x_df[i * sram_stride + 2 * kqsx + 0] = d * (2 * ((tmp >> 0) & 0x07) + 1);
            x_df[i * sram_stride + 2 * kqsx + 1] = d * (2 * ((tmp >> 3) & 0x07) + 1);
        } else if constexpr (TY == kIq2Xxs) {
            const uint2* grid_lut = kStageGrid<TY> ? (const uint2*) s_grid : (const uint2*) iq2xxs_grid;
            const block_iq2_xxs* bxi = (const block_iq2_xxs*) block(i);
            const int q2 = get_int_b2(bxi->qs, 2 * kqsx + 0);
            const uint32_t aux32 = get_int_b2(bxi->qs, 2 * kqsx + 1);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint2 grid_pos = grid_lut[packed_byte((uint32_t) q2, l)];
                const uint32_t signs = unpack_ksigns(aux32 >> (7 * l));
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = grid0;
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = grid1;
            }
            const int ls = aux32 >> 27 | 1;
            const float d = bxi->d;
            x_df[i * sram_stride + kqsx] = d * ls / 8;
        } else if constexpr (TY == kIq2Xs) {
            const uint2* grid_lut = kStageGrid<TY> ? (const uint2*) s_grid : (const uint2*) iq2xs_grid;
            const block_iq2_xs* bxi = (const block_iq2_xs*) block(i);
            const int2 q2_packed = make_int2(get_int_b2(bxi->qs, 2 * kqsx + 0), get_int_b2(bxi->qs, 2 * kqsx + 1));
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t q2 = ((uint32_t) (l < 2 ? q2_packed.x : q2_packed.y) >> (16 * (l & 1))) & 0xffffu;
                const uint2 grid_pos = grid_lut[q2 & 0x1FF];
                const uint32_t signs = unpack_ksigns(q2 >> 9);
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = grid_l;
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = grid_h;
            }
            const int ls = bxi->scales[kqsx];
            const float d = bxi->d;
            x_df[i * sram_stride + 2 * kqsx + 0] = ((ls & 0x0F) * d + d / 2) / 4;
            x_df[i * sram_stride + 2 * kqsx + 1] = ((ls >> 4) * d + d / 2) / 4;
        } else if constexpr (TY == kIq2S) {
            const uint2* grid_lut = kStageGrid<TY> ? (const uint2*) s_grid : (const uint2*) iq2s_grid;
            const block_iq2_s* bxi = (const block_iq2_s*) block(i);
            const int qs_packed = get_int_b2(bxi->qs, kqsx);
            const int qh = bxi->qh[kqsx];
            const int signs_packed_32 = get_int_b2(bxi->qs, QK_K / 32 + kqsx);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int* grid_pos =
                    (const int*) (grid_lut + (packed_byte((uint32_t) qs_packed, l) | ((qh << (8 - 2 * l)) & 0x300)));
                const uint32_t sgn = packed_byte((uint32_t) signs_packed_32, l);
                const int signs0 = __vcmpne4(((sgn & 0x03) << 7) | ((sgn & 0x0C) << 21), 0x00000000);
                const int signs1 = __vcmpne4(((sgn & 0x30) << 3) | ((sgn & 0xC0) << 17), 0x00000000);
                const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
                const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = grid_l;
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = grid_h;
            }
            const int ls = bxi->scales[kqsx];
            const float d = bxi->d;
            x_df[i * sram_stride + 2 * kqsx + 0] = ((ls & 0x0F) * d + d / 2) / 4;
            x_df[i * sram_stride + 2 * kqsx + 1] = ((ls >> 4) * d + d / 2) / 4;
        } else if constexpr (TY == kIq3Xxs) {
            const uint32_t* grid_lut = kStageGrid<TY> ? (const uint32_t*) s_grid : iq3xxs_grid;
            const block_iq3_xxs* bxi = (const block_iq3_xxs*) block(i);
            const int2 q3_packed = make_int2(get_int_b2(bxi->qs, 2 * kqsx + 0), get_int_b2(bxi->qs, 2 * kqsx + 1));
            const uint32_t aux32 = get_int_b2(bxi->qs, QK_K / 16 + kqsx);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int2 grid_pos =
                    make_int2(grid_lut[packed_byte(q3_packed, 2 * l + 0)], grid_lut[packed_byte(q3_packed, 2 * l + 1)]);
                const uint32_t signs = unpack_ksigns(aux32 >> (7 * l));
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = grid_l;
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = grid_h;
            }
            const int ls = aux32 >> 28;
            const float d = bxi->d;
            x_df[i * sram_stride + kqsx] = (ls * d + d / 2) / 2;
        } else {
            static_assert(TY == kIq3S, "one of the pack's six formats");
            const uint32_t* grid_lut = kStageGrid<TY> ? (const uint32_t*) s_grid : iq3s_grid;
            const block_iq3_s* bxi = (const block_iq3_s*) block(i);
            const int2 qs_packed = make_int2(get_int_b2(bxi->qs, 2 * kqsx + 0), get_int_b2(bxi->qs, 2 * kqsx + 1));
            const int qh = bxi->qh[kqsx];
            const int signs_packed_32 = get_int_b2(bxi->signs, kqsx);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int2 grid_pos = make_int2(grid_lut[packed_byte(qs_packed, 2 * l + 0) | ((qh << (8 - 2 * l)) & 0x100)],
                                                grid_lut[packed_byte(qs_packed, 2 * l + 1) | ((qh << (7 - 2 * l)) & 0x100)]);
                const uint32_t sgn = packed_byte((uint32_t) signs_packed_32, l);
                const int signs0 = __vcmpne4(((sgn & 0x03) << 7) | ((sgn & 0x0C) << 21), 0x00000000);
                const int signs1 = __vcmpne4(((sgn & 0x30) << 3) | ((sgn & 0xC0) << 17), 0x00000000);
                const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
                const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 0)] = grid_l;
                x_qs[i * sram_stride + 8 * kqsx + (2 * l + 1)] = grid_h;
            }
            const int ls = 1 + 2 * ((bxi->scales[kqsx / 2] >> (((2 * kqsx) << 1) & 0x04)) & 0x0F);
            const float d = bxi->d;
            x_df[i * sram_stride + kqsx] = ls * d;
        }
    }
}

// A warp's share of a tensor-core operand: a row-major I x J matrix of 32-bit words; get_i and get_j place a
// thread's l-th word.
template<int I_, int J_> struct Tile {
    static constexpr int I = I_, J = J_, ne = I * J / 32;
    int x[ne] = {0};
    static __device__ __forceinline__ int get_i(const int l) {
        if constexpr (I == 16) return ((l / 2) * 8) + (threadIdx.x / 4);
        else return threadIdx.x / 4;
    }
    static __device__ __forceinline__ int get_j(const int l) {
        if constexpr (I == 16 && J == 8) return ((threadIdx.x % 4) * 2) + (l % 2);
        else if constexpr (I == 8 && J == 8) return (l * 4) + (threadIdx.x % 4);
        else return threadIdx.x % 4;
    }
};
template<int I, int J>
__device__ __forceinline__ void load_generic(Tile<I, J>& t, const int* __restrict__ xs0, const int stride) {
#pragma unroll
    for (int l = 0; l < t.ne; ++l) t.x[l] = xs0[t.get_i(l) * stride + t.get_j(l)];
}
// 16 rows of 8 words from shared memory (16-byte aligned) into the four registers at `xi`
__device__ __forceinline__ void load_ldmatrix_16x8(int* xi, const int* __restrict__ xs0, const int stride) {
    const int* xs = xs0 + (threadIdx.x % 16) * stride + (threadIdx.x / 16) * 4;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3])
                 : "l"(xs));
}
__device__ __forceinline__ void mma(Tile<16, 8>& D, const Tile<16, 4>& A, const Tile<8, 4>& B) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(D.x[0]), "+r"(D.x[1]), "+r"(D.x[2]), "+r"(D.x[3])
        : "r"(A.x[0]), "r"(A.x[1]), "r"(B.x[0]));
}
__device__ __forceinline__ void mma(Tile<16, 8>& D, const Tile<16, 8>& A, const Tile<8, 8>& B) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(D.x[0]), "+r"(D.x[1]), "+r"(D.x[2]), "+r"(D.x[3])
        : "r"(A.x[0]), "r"(A.x[1]), "r"(A.x[2]), "r"(A.x[3]), "r"(B.x[0]), "r"(B.x[1]));
}

// A pair of warps holds 32 rows against a run of the tile's columns: the even warp the columns [j0, j0 + 8) of every
// 16, the odd warp the next 8. The pairs split the tile into kRows / 32 row groups and kColRuns column runs.
// sum[(jj / 8 + n) * 4 + l] is the thread's l-th value of row tile n against the columns at jj of its run.
constexpr int kPairRows = 32, kPairTiles = 2, kStepCols = 16;
constexpr int kRowGroups = kRows / kPairRows;
constexpr int kColRuns = kWarps / kPairTiles / kRowGroups;
constexpr int kRunCols = kCols / kColRuns;
constexpr int kSums = kCols * kRows / kThreads;
static_assert(kColRuns * kRowGroups * kPairTiles == kWarps && kRunCols % kStepCols == 0, "the warps tile the block");
// the thread's first row and the first column of its run
__device__ __forceinline__ int pair_row() { return (threadIdx.y / kPairTiles) % kRowGroups * kPairRows; }
__device__ __forceinline__ int pair_col() { return (threadIdx.y / kPairTiles) / kRowGroups * kRunCols; }
// The sums leave through shared memory: kOutCols columns at a time where the decoded rows were, or the whole tile
// where the activation tiles and the decoded rows were. A column holds its kRows values and a step that keeps a
// warp's stores on 32 banks.
constexpr int kOutStride = kRows + 4, kOutCols = kCols / 2;
static_assert(kOutCols * kOutStride <= kRows * kXWords<kIq3S>, "half the tile's sums fit where the decoded rows were");
static_assert(kCols * kOutStride <= 2 * kCols * kYWords + kRows * kXWords<kIq3S>, "the tile's sums fit over the operands");
static_assert(kRows == 4 * 32, "a warp writes a column as 32 words of four values");

// Half `k00` (0 or kHalfWords) of the pass, a scale per 32 values, for the columns below `cols`.
template<int TY>
__device__ __forceinline__ void dot_half32(const int* __restrict__ x, const int* __restrict__ y, float* __restrict__ sum,
                                           const int k00, const int cols) {
    typedef Tile<16, 8> tile_A;
    typedef Tile<8, 8> tile_B;
    typedef Tile<16, 8> tile_C;
    constexpr int sram_stride = kXWords<TY>;
    const int own = (threadIdx.y % kPairTiles) * tile_C::J;
    y += own * kYWords;

    const int* x_qs = x;
    const float* x_df = (const float*) x_qs + 2 * kHalfWords;
    const int* y_qs = y + 4;
    const float* y_df = (const float*) y;

    tile_A A[kPairTiles][kHalfWords / 8];
    float dA[kPairTiles][tile_C::ne / 2][kHalfWords / 8];
    const int i0 = pair_row(), jb = pair_col();

#pragma unroll
    for (int n = 0; n < kPairTiles; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < kHalfWords; k01 += 8) {
            const int k0 = k00 + k01;
            load_ldmatrix_16x8(A[n][k01 / 8].x, x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
        }
#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_A::I + tile_C::get_i(2 * l);
#pragma unroll
            for (int k01 = 0; k01 < kHalfWords; k01 += 8) {
                const int k0 = k00 + k01;
                dA[n][l][k01 / 8] = x_df[i * sram_stride + k0 / 8];
            }
        }
    }

#pragma unroll
    for (int jj = 0; jj < kRunCols; jj += kStepCols) {
        const int j0 = jb + jj;
        if (j0 + own >= cols) continue;
#pragma unroll
        for (int k01 = 0; k01 < kHalfWords; k01 += 8) {
            tile_B B;
            float dB[tile_C::ne / 2];
            load_generic(B, y_qs + j0 * kYWords + k01, kYWords);
#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int j = j0 + tile_C::get_j(l);
                dB[l] = y_df[j * kYWords + k01 / 8];
            }
#pragma unroll
            for (int n = 0; n < kPairTiles; ++n) {
                tile_C C;
                mma(C, A[n][k01 / 8], B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(jj / tile_C::J + n) * tile_C::ne + l] += C.x[l] * dA[n][l / 2][k01 / 8] * dB[l % 2];
                }
            }
        }
    }
}

// The same half for the formats with a scale per 16 values: two 16-value products a step, added before the scale of
// the activations.
template<int TY>
__device__ __forceinline__ void dot_half16(const int* __restrict__ x, const int* __restrict__ y, float* __restrict__ sum,
                                           const int k00, const int cols) {
    typedef Tile<16, 4> tile_A;
    typedef Tile<8, 4> tile_B;
    typedef Tile<16, 8> tile_C;
    constexpr int sram_stride = kXWords<TY>;
    const int own = (threadIdx.y % kPairTiles) * tile_C::J;
    y += own * kYWords;

    const int* x_qs = x;
    const float* x_df = (const float*) x_qs + 2 * kHalfWords;
    const int* y_qs = y + 4;
    const float* y_df = (const float*) y;

    tile_A A[kPairTiles][8];
    float dA[kPairTiles][tile_C::ne / 2][8];
    const int i0 = pair_row(), jb = pair_col();

#pragma unroll
    for (int n = 0; n < kPairTiles; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < kHalfWords; k01 += 8) {
            const int k0 = k00 + k01;
            int r[4];
            load_ldmatrix_16x8(r, x_qs + (i0 + n * tile_A::I) * sram_stride + k0, sram_stride);
            A[n][k01 / 4 + 0].x[0] = r[0];
            A[n][k01 / 4 + 0].x[1] = r[1];
            A[n][k01 / 4 + 1].x[0] = r[2];
            A[n][k01 / 4 + 1].x[1] = r[3];
        }
#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_C::I + tile_C::get_i(2 * l);
#pragma unroll
            for (int k01 = 0; k01 < kHalfWords; k01 += 4) {
                const int k0 = k00 + k01;
                dA[n][l][k01 / 4] = x_df[i * sram_stride + k0 / 4];
            }
        }
    }

#pragma unroll
    for (int jj = 0; jj < kRunCols; jj += kStepCols) {
        const int j0 = jb + jj;
        if (j0 + own >= cols) continue;
#pragma unroll
        for (int k01 = 0; k01 < kHalfWords; k01 += 8) {
            tile_B B[2];
            float dB[tile_C::ne / 2];
            load_generic(B[0], y_qs + j0 * kYWords + (k01 + 0), kYWords);
            load_generic(B[1], y_qs + j0 * kYWords + (k01 + tile_B::J), kYWords);
#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int j = j0 + tile_C::get_j(l);
                dB[l] = y_df[j * kYWords + k01 / 8];
            }
#pragma unroll
            for (int n = 0; n < kPairTiles; ++n) {
                tile_C C[2];
                mma(C[0], A[n][k01 / 4 + 0], B[0]);
                mma(C[1], A[n][k01 / 4 + 1], B[1]);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(jj / tile_C::J + n) * tile_C::ne + l] +=
                        dB[l % 2] * (C[0].x[l] * dA[n][l / 2][k01 / 4 + 0] + C[1].x[l] * dA[n][l / 2][k01 / 4 + 1]);
                }
            }
        }
    }
}

// A block takes the tile of grid column blockIdx.y for `group` row tiles from blockIdx.x * group on: the blocks of one
// tile's row tiles are neighbours in the grid.
template<int TY>
__global__ void __launch_bounds__(kThreads, 1) tile_kernel(const TileArgs a) {
    const int m = a.map[blockIdx.y];
    if (m < 0) return;   // a grid column past the tiles that hold entries
    const int e = m >> 16, jt = m & 0xffff;
    const int it0 = (int) blockIdx.x * a.group, row_tiles = min(a.group, a.row_tiles - it0);
    const int lo = a.bounds[e] + jt * kCols;
    const int cols = min(a.bounds[e + 1] - lo, kCols);   // the tile's entries
    const int ycols = (cols + 7) & ~7;                    // ... to the tensor-core tile they end in

    constexpr int kSlot = kSlotWords<TY>;
    constexpr size_t kBlock = gsq::kBlockBytes<TY>;
    extern __shared__ int s_tile[];
    int* s_ids = s_tile;
    int* s_y0 = s_ids + kCols;
    int* s_y1 = s_y0 + kCols * kYWords;
    int* s_x = s_y1 + kCols * kYWords;
    uint8_t* s_raw = (uint8_t*) (s_x + kRows * kXWords<TY>);
    uint32_t* s_grid = (uint32_t*) (s_raw + kRows * kSlot * 16);
    const int t = threadIdx.y * 32 + threadIdx.x;

    if (t < cols) s_ids[t] = a.ids[lo + t];
    if constexpr (kStageGrid<TY>) {
        const uint32_t* grid = TY == kIq2Xxs  ? (const uint32_t*) iq2xxs_grid
                               : TY == kIq2Xs ? (const uint32_t*) iq2xs_grid
                               : TY == kIq2S  ? (const uint32_t*) iq2s_grid
                               : TY == kIq3Xxs ? (const uint32_t*) iq3xxs_grid
                               : TY == kIq3S  ? (const uint32_t*) iq3s_grid
                                              : (const uint32_t*) iq1s_grid_gpu;
        for (int q = t; q < kGridBytes<TY> / 4; q += kThreads) s_grid[q] = grid[q];
    }

    // A step is one pass of one row tile. Row i's block of step s:
    const uint8_t* x = a.w + (size_t) e * a.expert_bytes + (size_t) it0 * kRows * a.row_blocks * kBlock;
    const auto block_at = [&](int i, int s) { return x + ((size_t) i * a.row_blocks + s) * kBlock; };
    // The 16-byte words a step's blocks lie in, each row's into its slot.
    const auto want_blocks = [&](int s) {
        const int tile = s / a.row_blocks, kb = s - tile * a.row_blocks;
        for (int q = t; q < kRows * kSlot; q += kThreads) {
            const int i = q / kSlot, j = q % kSlot;
            const uint8_t* p = block_at(tile * kRows + i, kb);
            const uint8_t* word = p - ((size_t) p & 15) + 16 * j;
            if (word < p + kBlock) copy16(s_raw + 16 * q, word);
        }
    };
    // The tile's activation blocks of block column `column`.
    const uint8_t* y = (const uint8_t*) a.xq + (size_t) lo * sizeof(int) * kYWords;
    const size_t y_column = (size_t) a.total_rows * sizeof(int) * kYWords;
    const auto want_y = [&](int column, int* s_y) {
        const uint8_t* by = y + y_column * (size_t) column;
        for (int q = t; q < ycols * (kYWords / 4); q += kThreads) copy16((uint8_t*) s_y + 16 * q, by + 16 * q);
    };

    // With one pass a row tile both halves' activations stay in shared memory for the block.
    const bool one = a.row_blocks == 1;
    const int steps = row_tiles * a.row_blocks;
    const int own = (threadIdx.y % kPairTiles) * 8;
    const int i0 = pair_row(), jb = pair_col();
    float sum[kSums] = {0.0f};
    want_blocks(0);
    want_y(0, s_y0);
    if (one) want_y(1, s_y1);
    copies_commit();
    for (int s = 0, kb = 0, tile = 0; s < steps; ++s) {
        const bool more = s + 1 < steps, last = kb + 1 == a.row_blocks;
        copies_wait();
        __syncthreads();   // the step's blocks and its first half's activations are in; the last step is done
        load_tile<TY>([&](int i) { return s_raw + 16 * kSlot * i + ((size_t) block_at(tile * kRows + i, kb) & 15); }, s_x,
                      s_grid);
        __syncthreads();
        if (!one) want_y(2 * kb + 1, s_y1);
        if (more) want_blocks(s + 1);
        copies_commit();
        if constexpr (kScale16<TY>) dot_half16<TY>(s_x, s_y0, sum, 0, cols);
        else dot_half32<TY>(s_x, s_y0, sum, 0, cols);
        copies_wait();
        __syncthreads();
        if (more && !one) {
            want_y(last ? 0 : 2 * kb + 2, s_y0);
            copies_commit();
        }
        if constexpr (kScale16<TY>) dot_half16<TY>(s_x, s_y1, sum, kHalfWords, cols);
        else dot_half32<TY>(s_x, s_y1, sum, kHalfWords, cols);
        if (!last) {
            ++kb;
            continue;
        }
        // The row tile's sums: a column a run in shared memory, then a warp writes a column's kRows values as one
        // run of 16-byte words. The block's last row tile has the activation tiles' room too and goes at once.
        float* s_out = more ? (float*) s_x : (float*) s_y0;
        const int out_cols = more ? kOutCols : kCols;
        float* dst = a.dst + (size_t) (it0 + tile) * kRows;
        for (int c0 = 0; c0 < cols; c0 += out_cols) {
            __syncthreads();   // the decoded rows, or the columns before these, are spent
#pragma unroll
            for (int jj = 0; jj < kRunCols; jj += kStepCols) {
#pragma unroll
                for (int n = 0; n < kPairTiles; ++n) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int j = jb + jj + own + Tile<16, 8>::get_j(l);
                        if (j < c0 || j >= c0 + out_cols || j >= cols) continue;
                        const int i = i0 + n * 16 + Tile<16, 8>::get_i(l);
                        s_out[(j - c0) * kOutStride + i] = sum[(jj / 8 + n) * 4 + l];
                    }
                }
            }
            __syncthreads();
            for (int j = c0 + threadIdx.y; j < min(cols, c0 + out_cols); j += kWarps) {
                const float4 v = *(const float4*) (s_out + (j - c0) * kOutStride + 4 * threadIdx.x);
                *(float4*) (dst + (size_t) s_ids[j] * a.ld_dst + 4 * threadIdx.x) = v;
            }
        }
#pragma unroll
        for (int q = 0; q < kSums; ++q) sum[q] = 0.0f;
        kb = 0;
        ++tile;
    }
}

// The six kernels (gsq_prompt_tiles.cu)
template<int TY> void launch_tiles(const TileArgs& a, unsigned grid_columns, cudaStream_t s);
template<int TY> bool warm_tiles();

}  // namespace granite::models::qwen4exp::kernels::gsq_prompt
