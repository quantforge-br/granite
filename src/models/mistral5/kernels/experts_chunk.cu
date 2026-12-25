// src/models/mistral5/kernels/experts_chunk.cu - a prompt chunk's routed experts (expert_rows of
// granite/models/mistral5/kernels.hpp past a window's entries). experts.cuh has the arithmetic.
//
// A warp takes sixteen rows of a matrix and goes along their pieces: it decodes one into its registers and multiplies it by
// up to 8 NT entries' activations, whose sums stay in registers from piece to piece. So a piece is read and decoded once for
// many entries, the parts of a row meet in one thread, and a block waits once a piece, for the activations of the next.
#include "experts.cuh"

#include <algorithm>

namespace granite::models::mistral5 {
namespace {

// 16 or 8 bytes of global memory into shared memory, past the thread's registers; copies_wait() before they are read.
__device__ __forceinline__ void copy16(void* shared, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copy8(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copy4(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((uint32_t) __cvta_generic_to_shared(shared)), "l"(global) : "memory");
}
__device__ __forceinline__ void copies_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void copies_wait() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// A kernel's warps, its tiles of eight entries and the plan's items a block takes on average. UP needs whole groups of 128
// rows. With `split`, half of the warps decode a piece after the products of the one before it, so that the table's loads and
// the products overlap.
template <int F, bool UP>
struct Shape {
    static constexpr int W = UP ? 16 : F == kIq2s ? 8 : 12, NT = UP ? 8 : F == kIq2s ? 16 : 10, share = UP ? 8 : 2;
    static constexpr bool split = !UP;
};

// A piece in a warp's registers: Part's values of rows g and g + 8, the scales 2 s + 1 a byte each.
template <int F>
struct Cell {
    uint32_t w[2][8][2], odd[2][F == kIq2s ? 4 : 2];
    float d[2];
    __device__ __forceinline__ void set(const Raw<F>& r, int t, const uint32_t* table) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            Part<F> p;
            decode<F>(r, h, t, table, p);
#pragma unroll
            for (int i = 0; i < 16; ++i) w[h][i >> 1][i & 1] = p.w[i >> 1][i & 1];
#pragma unroll
            for (int i = 0; i < (F == kIq2s ? 4 : 2); ++i) odd[h][i] = (((p.s[i >> 1] >> (4 * (i & 1))) & 0x0F0F0F0Fu) << 1) | 0x01010101u;
            d[h] = p.d;
        }
    }
    __device__ __forceinline__ int scale(int h, int sb, int half) const {
        const int i = F == kIq2s ? 2 * sb + half : sb;
        return (int) __byte_perm(odd[h][2 * (i >> 3) + (i & 1)], 0u, 0x4440u | (uint32_t) ((i & 7) >> 1));
    }
};

/// A block's step: a piece of 16 W rows of a group's matrix against up to 8 NT of the group's entries.
struct Step {
    const uint8_t* w;   // warp 0's piece; null after the last step
    int e, ne;          // the entries
    int piece, tile;    // of the rows, which 16 W of the matrix
    int turn;           // the block's tiles of entries before
    int item, end;      // the block's item, the group's entries' end
};
/// Where 16 bytes of an entry lie: an odd entry's halves of 128 bytes turned, so that a warp's loads fall on each bank equally.
__device__ __forceinline__ constexpr int x_at(int entry, int i) { return i ^ (entry & 1) << 2; }
template <int F, bool UP>
struct Smem {
    using S = Shape<F, UP>;
    Step steps[4];                // the present one and those after it
    int ids[2][8 * S::NT];        // the plan's ent of a tile of entries, and the next one's on their way
    alignas(16) uint4 x[2][8 * S::NT][16];   // a piece's activations (at x_at), and the next one's on their way
    alignas(16) float2 xs[2][8 * S::NT];
    alignas(16) float part[2][UP ? 8 : 1][UP ? 16 * S::W + 4 : 4];   // UP: eight entries' rows, on their way to the warps of their groups of 128
    uint32_t table[Format<F>::table];
};

/// The items: 16 W rows of a group's matrix (NB pieces a row) against the group's entries. x, y, ent and out as in experts.cu.
/// One thread goes through the plan, steps ahead: held by all of them, the place would take registers the pieces need.
template <int F, int NB, bool UP>
__global__ void __launch_bounds__(32 * Shape<F, UP>::W) expert_chunk_kernel(const Plan plan, const I8Rows x, size_t w_off, int rows, float cap,
                                                                            const I8Rows y, float* __restrict__ out) {
    constexpr int W = Shape<F, UP>::W, NT = Shape<F, UP>::NT, T = 32 * W, R = 16 * W, NE = 8 * NT, bytes = kPieceRows * Format<F>::bytes;
    static_assert((!UP || R % 128 == 0) && NB >= 3);
    extern __shared__ __align__(16) char smem[];
    auto& S = *reinterpret_cast<Smem<F, UP>*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, warp = tid >> 5;
    const auto open = [&](Step& a, int item) {
        const int tiles = rows / R, group = item / tiles;
        a.item = item, a.piece = 0, a.w = nullptr;
        if (group >= *plan.n_groups) return;
        a.tile = item % tiles, a.e = plan.start[group], a.end = plan.start[group + 1], a.ne = min(NE, a.end - a.e);
        a.w = reinterpret_cast<const uint8_t*>(plan.ptr[group]) + w_off + (size_t) (a.tile * W) * NB * bytes;
    };
    const auto after = [&](Step a) {
        if (!a.w) return a;
        if (++a.piece < NB) a.w += bytes;
        else {
            a.w -= (NB - 1) * bytes, a.piece = 0, a.e += NE, a.ne = min(NE, a.end - a.e), ++a.turn;
            if (a.ne <= 0) open(a, a.item + gridDim.x);
        }
        return a;
    };
    Raw<F> raw;
    const auto weights = [&](const Step& a) {
        if (const uint8_t* const w = a.w) raw.load(w + (size_t) warp * NB * bytes, lane);
    };
    const auto names = [&](const Step& a) {   // of the step's entries, if they are new
        if (a.w && !a.piece && tid < a.ne) copy4(&S.ids[a.turn & 1][tid], plan.ent + a.e + tid);
    };
    const auto activations = [&](const Step& a, int buf) {
        if (!a.w) return;
        const int ne = a.ne, p = a.piece;
        const int* const ids = S.ids[a.turn & 1];
        const auto row = [&](int c) { return (size_t) (UP ? ids[c] : a.e + c); };
#pragma unroll 1
        for (int i = tid; i < ne * 16; i += T) copy16(&S.x[buf][i >> 4][x_at(i >> 4, i & 15)], x.q + row(i >> 4) * (64 * NB) + 64 * p + 4 * (i & 15));
        if (tid < ne) copy8(&S.xs[buf][tid], x.s + row(tid) * (2 * NB) + 2 * p);
    };
    if (tid == 0) {
        Step a;
        a.turn = 0;
        open(a, blockIdx.x);
        S.steps[0] = a, a = after(a), S.steps[1] = a, S.steps[2] = after(a);
    }
    table_part<F>(S.table, tid, T);
    __syncthreads();
    if (!S.steps[0].w) return;
    weights(S.steps[0]);
    names(S.steps[0]);
    if constexpr (UP) {
        copies_commit();
        copies_wait();
        __syncthreads();
    }
    activations(S.steps[0], 0);
    copies_commit();
    const bool ahead = Shape<F, UP>::split && (warp & 4);
    Cell<F> cell;
    const auto take = [&](const Step& next) {   // the piece at hand into the registers, the next one's on its way
        cell.set(raw, t, S.table);
        weights(next);
    };
    if constexpr (Shape<F, UP>::split) {
        __syncthreads();
        if (ahead) take(S.steps[1]);
    }
    float total[NT][4] = {};
#pragma unroll 1
    for (int step = 0;; ++step) {
        const int buf = step & 1;
        copies_wait();
        __syncthreads();
        const Step &now = S.steps[step & 3], &next = S.steps[(step + 1) & 3], &third = S.steps[(step + 2) & 3];
        if (!now.w) break;
        if (tid == T - 1) S.steps[(step + 3) & 3] = after(third);
        if (!ahead) take(next);
        names(third);
        activations(next, buf ^ 1);
        copies_commit();
        const int ne = now.ne;
        const bool first = now.piece == 0;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (ne <= 8 * n) break;
            const float2 xs[2] = {S.xs[buf][8 * n + 2 * t], S.xs[buf][8 * n + 2 * t + 1]};
            float acc[4] = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int32_t sum[4] = {};
#pragma unroll
                for (int sb = 4 * half; sb < 4 * half + 4; sb += 2) {
                    const uint4 v = S.x[buf][8 * n + g][x_at(g, 2 * sb + t)];
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const uint32_t a[4] = {cell.w[0][sb + k][0], cell.w[1][sb + k][0], cell.w[0][sb + k][1], cell.w[1][sb + k][1]};
                        const uint32_t b0 = k ? v.z : v.x, b1 = k ? v.w : v.y;
                        int32_t c[4];
                        mma_s8(c, a, b0, F == kIq2s ? 0u : b1);
#pragma unroll
                        for (int i = 0; i < 4; ++i) sum[i] += c[i] * cell.scale(i >> 1, sb + k, 0);
                        if constexpr (F == kIq2s) {   // the group's second half has its own scale
                            mma_s8(c, a, 0u, b1);
#pragma unroll
                            for (int i = 0; i < 4; ++i) sum[i] += c[i] * cell.scale(i >> 1, sb + k, 1);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn((float) sum[i], half ? xs[i & 1].y : xs[i & 1].x, acc[i]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v = __fmul_rn(acc[i], cell.d[i >> 1]);
                total[n][i] = first ? v : __fadd_rn(total[n][i], v);
            }
        }
        if (ahead && next.w) take(S.steps[(step + 2) & 3]);
        if (now.piece + 1 < NB) continue;
#pragma unroll
        for (int n = 0; n < NT; ++n) {   // the rows are whole
            if (ne <= 8 * n) break;
            if constexpr (UP) {   // each warp a group of eight entries' 128 W / 8
#pragma unroll
                for (int i = 0; i < 4; ++i) S.part[n & 1][2 * t + (i & 1)][16 * warp + 8 * (i >> 1) + g] = total[n][i];
                __syncthreads();
                const int c = 8 * n + (warp & 7), half = warp >> 3;
                if (c < ne) {
                    float v[4];
                    load4(v, &S.part[n & 1][warp & 7][128 * half + 4 * lane]);
                    hidden_group(v, cap, lane, y, (size_t) (now.e + c) * (rows / 128) + now.tile * (R / 128) + half);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int c = 8 * n + 2 * t + j;
                    if (c < ne) {
                        float* const to = out + (size_t) S.ids[now.turn & 1][c] * rows + now.tile * R + 16 * warp + g;
                        to[0] = total[n][j], to[8] = total[n][2 + j];
                    }
                }
            }
        }
        if constexpr (UP) __syncthreads();   // part is free again
    }
}

template <int F, int NB, bool UP>
void launch(const ExpertRun& r, const int32_t* ent, const I8Rows& x, size_t off, int rows, const I8Rows& y, float* out, cudaStream_t st) {
    using S = Shape<F, UP>;
    constexpr auto kernel = expert_chunk_kernel<F, NB, UP>;
    constexpr int bytes = sizeof(Smem<F, UP>);
    static_assert(bytes <= 98 * 1024);
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess)
        throw std::runtime_error("mistral5 expert_rows: shared memory");
    const int items = r.groups * (rows / (16 * S::W));
    kernel<<<std::min(items, std::max(82, items / S::share)), 32 * S::W, bytes, st>>>(Plan{r.ptr, r.start, r.n_groups, ent, r.groups, r.entries}, x, off,
                                                                                      rows, r.cap, y, out);
}
template <int F>
void launch_up(const ExpertRun& r, const I8Rows& x, const I8Rows& hidden, cudaStream_t st) {
    launch<F, 3, true>(r, r.tok, x, 0, r.n_ff, hidden, nullptr, st);
}
template <int F>
void launch_down(const ExpertRun& r, const I8Rows& hidden, float* out, cudaStream_t st) {
    const size_t off = (size_t) r.n_ff * 3 * expert_block_bytes(r.up_type);
    if (r.n_ff == 2048) launch<F, 8, false>(r, r.dst, hidden, off, r.n_embd, {}, out, st);
    else launch<F, 16, false>(r, r.dst, hidden, off, r.n_embd, {}, out, st);
}

}  // namespace

void expert_chunk(const ExpertRun& r, const I8Rows& x, const I8Rows& hidden, float* out, cudaStream_t stream) {
    if (r.up_type == kIq3s) launch_up<kIq3s>(r, x, hidden, stream);
    else if (r.up_type == kIq3xxs) launch_up<kIq3xxs>(r, x, hidden, stream);
    else launch_up<kIq2xxs>(r, x, hidden, stream);
    if (r.down_type == kIq3xxs) launch_down<kIq3xxs>(r, hidden, out, stream);
    else if (r.down_type == kIq2s) launch_down<kIq2s>(r, hidden, out, stream);
    else launch_down<kIq3s>(r, hidden, out, stream);
    check("expert_rows");
}

}  // namespace granite::models::mistral5
