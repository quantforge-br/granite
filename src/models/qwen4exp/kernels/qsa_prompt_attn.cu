// src/models/qwen4exp/kernels/qsa_prompt_attn.cu - the prompt rows' attention over the union of eight adjacent rows'
// selections (qsa_prompt_attn.hpp).
//
// Ported from Basalt main 27f1d111 to sm_86: src/models/qwen4exp/kernels/qsa_prompt_union.cu (union_kernel and
// union_attn_kernel's INT8 path), which adapts NInfer's (Apache-2.0, see THIRD_PARTY_LICENSES)
// src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu (qsa_shared_kv) with its staging helpers
// (sparse_gqa/tile.cuh, cache.cuh) and softmax (sparse_gqa/compact.cuh). Eight adjacent rows share a block per KV head
// and part: the block walks its part of the union of their selected 4-cell blocks, each union block carrying a byte of
// membership per cell (a bit per row), so K and V are staged once for the eight rows and every MMA column is a query head
// (QK = K Q^T, PV = V^T P). A row's warp lists its own cells of a stage and multiplies only those: rows of a matrix come
// from any staged cell. QK runs on the codes the cache holds, the queries rounded to int8; V expands to fp16. The union
// is built in ascending block order with a bitmap. Its list holds the widest union eight rows can select, so no tile
// falls back to a per-row kernel. A call of few tiles splits the walk into parts so that it still fills the card, and
// the merge combines the parts' softmax states; a call of many ends each row in the block that walked it.
#include "granite/models/qwen4exp/kernels/qsa_prompt_attn.hpp"

#include "granite/log.hpp"
#include "granite/models/qwen4exp/kernels/i8_rows.cuh"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace granite::models::qwen4exp::kernels {
namespace {

constexpr int UQ = 8;                       // rows a tile
constexpr int G = kA3b.heads / kKvHeads;    // query heads per KV head (the MMA's N)
constexpr int HD = kHeadDim;
constexpr int NSC = HD / KV_Q8_GROUP;       // fp16 scales a cached row
constexpr int NK = 64;                      // keys a stage
constexpr int NB = NK / 4;                  // union blocks a stage
constexpr int UWIN = 32768;                 // blocks a bitmap window
constexpr int UWORDS = UWIN / 32;
constexpr int MAX_PARTS = 8;
constexpr int WAVES = 168;                  // blocks a call of few tiles is split into: two waves of a card
static_assert(G == 8 && HD == 256 && NSC == 4, "the union kernel takes eight query heads of 256 a KV head");

struct UnionBlock {
    int id;
    unsigned membership;   // bit 8 * (cell % 4) + row of the tile
};

// a row selects whole blocks and the cells of the incomplete tail block: at most cap / 4 + 2 blocks
int64_t union_cap(int64_t cap) { return UQ * (cap / 4 + 2); }

__device__ __forceinline__ int swz(int row, int byte) { return byte ^ ((row & 7) << 4); }   // 16-byte pieces
__device__ __forceinline__ unsigned saddr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr(dst)), "l"(src));
}
__device__ __forceinline__ void cp8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(saddr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldsm_x2(unsigned& a, unsigned& b, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8(int* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float2 halves(unsigned v) {
    const __half2 h = *reinterpret_cast<const __half2*>(&v);
    return __half22float2(h);
}
// the sigmoid gate as native_qsa_gate_apply computes it under fast math: x / (1 + 2^(-raw log2 e))
__device__ __forceinline__ float gate_fast(float x, float raw) {
    float y;
    asm("{\n\t.reg .f32 t, e, d, r;\n\t"
        "mul.ftz.f32 t, %2, 0fBFB8AA3B;\n\t"
        "ex2.approx.ftz.f32 e, t;\n\t"
        "add.ftz.f32 d, e, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 r, d;\n\t"
        "mul.ftz.f32 %0, %1, r;\n\t}"
        : "=f"(y) : "f"(x), "f"(raw));
    return y;
}

// ---- the union of a tile's selections: ascending blocks, a byte of membership per cell ----
__global__ void __launch_bounds__(256) union_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                    int n_q, int cap, int ucap, int* __restrict__ counts,
                                                    UnionBlock* __restrict__ blocks) {
    __shared__ unsigned bits[UWORDS];
    __shared__ int pre[UWORDS];
    __shared__ int wsum[8], wmax[8];
    extern __shared__ unsigned memb[];   // [ucap]
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int q = blockIdx.x * UQ + w;
    const int n = q < n_q ? __ldg(steps + (size_t) q * kStepCount + kStepWidth) : 0;
    const int32_t* my = ids + (size_t) q * cap;
    UnionBlock* out = blocks + (size_t) blockIdx.x * ucap;
    for (int i = t; i < ucap; i += 256) memb[i] = 0u;
    if (lane == 0) wmax[w] = n > 0 ? __ldg(my + n - 1) >> 2 : -1;   // the cells ascend
    __syncthreads();
    int hi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) hi = max(hi, wmax[i]);
    int base = 0;
    for (int b0 = 0; b0 <= hi; b0 += UWIN) {
        const int nw = min(UWORDS, ((hi - b0) >> 5) + 1);
        for (int i = t; i < nw; i += 256) bits[i] = 0u;
        __syncthreads();
        for (int i = lane; i < n; i += 32) {
            const int b = (__ldg(my + i) >> 2) - b0;
            if (b >= 0 && b < UWIN) atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        // exclusive scan of the words' bit counts: four words a thread
        int c[4], s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            c[j] = i < nw ? __popc(bits[i]) : 0;
            s += c[j];
        }
        int inc = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        if (lane == 31) wsum[w] = inc;
        __syncthreads();
        int wb = 0, total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wb += i < w ? wsum[i] : 0;
            total += wsum[i];
        }
        int run = base + wb + inc - s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            if (i < nw) {
                pre[i] = run;
                unsigned m = bits[i];
                int r = run;
                while (m) {
                    const int bit = __ffs(m) - 1;
                    m &= m - 1;
                    if (r < ucap) out[r].id = b0 + i * 32 + bit;
                    ++r;
                }
            }
            run += c[j];
        }
        __syncthreads();
        for (int i = lane; i < n; i += 32) {
            const int cell = __ldg(my + i), b = (cell >> 2) - b0;
            if (b >= 0 && b < UWIN) {
                const int r = pre[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
                if (r < ucap) atomicOr(&memb[r], 1u << (8 * (cell & 3) + w));
            }
        }
        base += total;
        __syncthreads();
    }
    const int count = min(base, ucap);
    for (int i = t; i < count; i += 256) out[i].membership = memb[i];
    if (t == 0) counts[blockIdx.x] = count;
}

// ---- the attention over a part of a tile's union: one block per (tile, part, KV head), a warp per row ----
struct Smem {
    union {
        struct {
            alignas(128) uint16_t dec[NK * HD];      // the stage's V in fp16
            alignas(16) uint8_t k_codes[2][NK * HD];   // the stage's K and the next one's
            alignas(16) uint8_t v_codes[NK * HD];      // the next stage's V
            alignas(16) uint16_t k_scales[2][NK * NSC];
            alignas(16) uint16_t v_scales[NK * NSC];
        } c;
        alignas(16) uint8_t queries[UQ * G * HD];
    };
    int rows[NK];
    unsigned mask[NB];
    float q_scales[UQ * G][NSC];
    uint8_t own[UQ][NK];   // each row's cells of the stage, ascending
};

struct Parts {
    float* acc;   // [n_q][parts][n_head][HD], unnormalized
    float* m;     // [n_q][parts][n_head], log2 domain
    float* l;     // [n_q][parts][n_head]
};
struct AttnArgs {
    const float *q, *q_full;
    QsaAttnPools p;
    const int* counts;
    const UnionBlock* blocks;
    int ucap, n_q, n_kv_heads, page_size, parts;
    Parts state;     // !WHOLE: the parts' softmax states
    int8_t* codes;   // WHOLE: the rows' gated attention, [n_q][n_head * HD], and a scale a row
    float* scales;
};

// The lanes' bytes: a lane holds byte b of w for column b of its row gid; it leaves with rows gid & 4 .. + 3 of column gid & 3.
__device__ __forceinline__ unsigned transpose4(unsigned w, int gid) {
    unsigned o = __shfl_xor_sync(0xffffffffu, w, 8);
    w = __byte_perm(w, o, (gid & 2) ? 0x3276 : 0x5410);
    o = __shfl_xor_sync(0xffffffffu, w, 4);
    return __byte_perm(w, o, (gid & 1) ? 0x3715 : 0x6240);
}

template <bool WHOLE>
__global__ void __launch_bounds__(256, 1) union_attn_kernel(const __grid_constant__ AttnArgs a) {
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Smem& s = *reinterpret_cast<Smem*>(smem_raw);
    // the last tiles (the widest unions) first
    const int parts = WHOLE ? 1 : a.parts, tiles = (int) gridDim.x / parts;
    const int group = tiles - 1 - (int) blockIdx.x / parts, part = (int) blockIdx.x % parts, head = blockIdx.y;
    const UnionBlock* tile = a.blocks + (size_t) group * a.ucap;
    const int count = a.counts[group];
    const int stages = (count + NB - 1) / NB, per = (stages + parts - 1) / parts;
    const int start0 = min(stages, part * per) * NK, end = min(count * 4, min(stages, (part + 1) * per) * NK);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int qi = group * UQ + warp;
    const int n_head = a.n_kv_heads * G;

    // queries: a warp rounds a head of a row to int8, one scale a group of 64 (eight lanes)
    for (int i = warp; i < UQ * G; i += 8) {
        const int qq = group * UQ + i / G;
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f), y = x;
        if (qq < a.n_q) {
            const float4* src = reinterpret_cast<const float4*>(a.q + ((size_t) qq * n_head + head * G + i % G) * HD + lane * 8);
            x = __ldg(src);
            y = __ldg(src + 1);
        }
        float top = fmaxf(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))),
                          fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        const float inv = i8::row_inv(top);
        char4* dst = reinterpret_cast<char4*>(s.queries + i * HD + swz(i, lane * 8));
        dst[0] = char4{i8::code(x.x, inv), i8::code(x.y, inv), i8::code(x.z, inv), i8::code(x.w, inv)};
        dst[1] = char4{i8::code(y.x, inv), i8::code(y.y, inv), i8::code(y.z, inv), i8::code(y.w, inv)};
        constexpr float to_log2 = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)
        if ((lane & 7) == 0) s.q_scales[i][lane >> 3] = i8::row_scale(top) * to_log2;
    }
    __syncthreads();
    unsigned qf[8][2];   // B fragments: heads the columns, 32 values a step
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = warp * G + (lane & 7), d = k * 32 + ((lane >> 3) & 1) * 16;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * HD + swz(r, d)));
    }
    float qs[NSC][2];   // the lane's two heads
#pragma unroll
    for (int g = 0; g < NSC; ++g)
#pragma unroll
        for (int h = 0; h < 2; ++h) qs[g][h] = s.q_scales[warp * G + lid * 2 + h][g];
    __syncthreads();

    // rows and membership of the stage starting at union key `start`: fetched a stage ahead into registers (the
    // union's entry, then the page table: dependent loads)
    struct Rows {
        unsigned m;
        int row[4];
    };
    const auto fetch = [&](int start) {
        Rows f{0u, {-1, -1, -1, -1}};
        const int e = start / 4 + t;
        if (t < NB && start < end && e < end / 4) {
            const UnionBlock b = tile[e];
            f.m = b.membership;
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if ((f.m >> (8 * r)) & 0xffu) {
                    const int cell = b.id * 4 + r;
                    const int page = __ldg(a.p.page_table + cell / a.page_size);
                    if (page >= 0) f.row[r] = (page * a.n_kv_heads + head) * a.page_size + (cell % a.page_size);
                    else f.m &= ~(0xffu << (8 * r));   // a cell the cache does not hold: masked for every row
                }
        }
        return f;
    };
    // the rows a stage's copies read; the copies start after a barrier
    const auto publish_rows = [&](const Rows& f) {
        if (t < NB)
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
    };
    // codes and scales of the stage's cells; a cell no row takes is left as it is: no row's list names it
    const auto copy = [&](const int8_t* from, const uint16_t* from_scales, uint8_t* codes, uint16_t* scales, bool turned) {
#pragma unroll
        for (int j = 0; j < NK * 16 / 256; ++j) {
            const int i = j * 256 + t, row = i / 16, at = (i % 16) * 16;
            const int64_t r = s.rows[row];
            if (r >= 0) cp16(codes + row * HD + (turned ? swz(row, at) : at), from + r * HD + at);
        }
        if (t < NK) {
            const int64_t r = s.rows[t];
            if (r >= 0) cp8(scales + t * NSC, from_scales + r * NSC);
        }
    };
    const auto stage = [&](int slot) {
        copy(a.p.k_q, a.p.k_scale, s.c.k_codes[slot], s.c.k_scales[slot], true);
        copy(a.p.v_q, a.p.v_scale, s.c.v_codes, s.c.v_scales, false);
        cp_commit();
    };
    // V's codes times their per-64 scale, as fp16, into dec (exact codes 1024 + (c + 128) - 1152, one rounding)
    const auto expand = [&] {
#pragma unroll 2
        for (int i = t; i < NK * 16; i += 256) {
            const int row = i / 16, d = (i % 16) * 16;
            const uint4 packed = *reinterpret_cast<const uint4*>(s.c.v_codes + row * HD + d);
            const __half sc = __ushort_as_half(s.c.v_scales[row * NSC + d / KV_Q8_GROUP]);
            const __half2 sc2 = __halves2half2(sc, sc);
            unsigned o[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned word = (&packed.x)[j >> 1] ^ 0x80808080u;
                const unsigned b = __byte_perm(word, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
                const unsigned bias = 0x64806480u;
                const __half2 codes =
                    __hsub2(*reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&bias));
                const __half2 v = __hmul2(codes, sc2);
                o[j] = *reinterpret_cast<const unsigned*>(&v);
            }
            uint8_t* to = reinterpret_cast<uint8_t*>(s.c.dec) + row * HD * 2;
            *reinterpret_cast<uint4*>(to + swz(row, 2 * d)) = make_uint4(o[0], o[1], o[2], o[3]);
            *reinterpret_cast<uint4*>(to + swz(row, 2 * d + 16)) = make_uint4(o[4], o[5], o[6], o[7]);
        }
    };

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};   // scores in the log2 domain

    Rows now{}, next{};
    int slot = 0;
    if (start0 < end) {
        now = fetch(start0);
        publish_rows(now);
        __syncthreads();
        stage(0);
        next = fetch(start0 + NK);
    }
    for (int start = start0; start < end; start += NK) {
        const bool more = start + NK < end;
        cp_wait0();
        __syncthreads();   // the stage's codes are there; the last stage's V and lists are done with
        if (t < NB) s.mask[t] = now.m;
        if (more) publish_rows(next);
        expand();
        __syncthreads();
        if (more) stage(slot ^ 1);
        // the row's own cells of the stage
        const unsigned m = lane < NB ? s.mask[lane] >> warp : 0u;
        const unsigned bits = (m & 1u) | ((m >> 7) & 2u) | ((m >> 14) & 4u) | ((m >> 21) & 8u);
        int at = __popc(bits);
        const int mine = at;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, at, o);
            if (lane >= o) at += v;
        }
        const int own = __shfl_sync(0xffffffffu, at, 31);
        at -= mine;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            if ((bits >> r) & 1u) s.own[warp][at++] = (uint8_t) (lane * 4 + r);
        now = next;
        if (more) next = fetch(start + 2 * NK);
        const int k_slot = slot;
        slot ^= 1;
        if (own == 0) continue;   // the row's state stays as it is
        __syncwarp();
        // the staged row of the row's cell i; past its last cell, the last one's: finite, and its score is masked
        const auto cell = [&](int i) { return (int) s.own[warp][min(i, own - 1)]; };

        float score[NK / 16][4];   // of cell 16 n + gid + 8 (j / 2) for head 2 lid + j % 2
#pragma unroll
        for (int n = 0; n < NK / 16; ++n) {
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
            if (n * 16 >= own) continue;
            const int r = cell(n * 16 + (lane & 15));
            float2 ks[2][2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint2 v = *reinterpret_cast<const uint2*>(s.c.k_scales[k_slot] + cell(n * 16 + gid + 8 * j) * NSC);
                ks[j][0] = halves(v.x);
                ks[j][1] = halves(v.y);
            }
#pragma unroll
            for (int g = 0; g < NSC; ++g) {
                int c[4] = {0x4b400000, 0x4b400000, 0x4b400000, 0x4b400000};   // 1.5 * 2^23: the sum lands in the mantissa
#pragma unroll
                for (int k = 2 * g; k < 2 * g + 2; ++k) {
                    unsigned kf[4];
                    ldsm_x4(kf, saddr(s.c.k_codes[k_slot] + r * HD + swz(r, k * 32 + (lane >> 4) * 16)));
                    mma_s8(c, kf, qf[k][0], qf[k][1]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 z = ks[j >> 1][g >> 1];
                    score[n][j] = __fmaf_rn(__int_as_float(c[j]) - 12582912.0f, __fmul_rn((g & 1) ? z.y : z.x, qs[g][j & 1]),
                                            score[n][j]);
                }
            }
        }
        // online softmax over the stage
        float m1[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < NK / 16; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (n * 16 + gid + 8 * (j >> 1) >= own) score[n][j] = -INFINITY;
                m1[j & 1] = fmaxf(m1[j & 1], score[n][j]);
            }
        float alpha[2], ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m1[h] = fmaxf(m1[h], __shfl_xor_sync(0xffffffffu, m1[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(prev, m1[h]);
            alpha[h] = ex2(prev - mx[h]);
        }
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j & 1];
#pragma unroll
        for (int n = 0; n < NK / 16; ++n) {
            if (n * 16 >= own) continue;
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2(score[n][j] - mx[j & 1]);
                ts[j & 1] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + gid / 2;
            unsigned pf[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
            const int r = cell(n * 16 + (lane & 7) + (lane >> 4) * 8);
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                unsigned vf[4];
                ldsm_x4_t(vf, saddr(reinterpret_cast<const uint8_t*>(s.c.dec) + r * HD * 2 +
                                    swz(r, d * 32 + ((lane >> 3) & 1) * 16)));
                mma(acc[d], vf, pf[0], pf[1]);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
    }
    cp_wait0();
    if (qi >= a.n_q) return;
    // acc[n][j] is dim 16 n + gid + 8 (j / 2) of head 2 lid + j % 2
    float l[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        l[h] = sum[h];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) l[h] += __shfl_xor_sync(0xffffffffu, l[h], o);
    }
    if constexpr (WHOLE) {
        // the warp holds the whole row: the output gate, then the row as int8, four dims a store
        const float inv_l[2] = {l[0] > 0.0f ? 1.0f / l[0] : 0.0f, l[1] > 0.0f ? 1.0f / l[1] : 0.0f};
        const float* raw = a.q_full + ((size_t) qi * n_head + lid * 2) * 2 * HD + HD + gid;
        float top = 0.0f;
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[n][j] = gate_fast(acc[n][j] * inv_l[j & 1], __ldg(raw + (j & 1) * 2 * HD + n * 16 + (j >> 1) * 8));
                top = fmaxf(top, fabsf(acc[n][j]));
            }
        top = i8::warp_amax(top);
        const float inv = i8::row_inv(top);
        int8_t* out = a.codes + ((size_t) qi * n_head + lid * 2) * HD + (gid & 4);
#pragma unroll
        for (int n = 0; n < 16; n += 4)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const char4 w{i8::code(acc[n][j], inv), i8::code(acc[n + 1][j], inv), i8::code(acc[n + 2][j], inv),
                              i8::code(acc[n + 3][j], inv)};
                *reinterpret_cast<unsigned*>(out + (j & 1) * HD + (n + (gid & 3)) * 16 + (j >> 1) * 8) =
                    transpose4(*reinterpret_cast<const unsigned*>(&w), gid);
            }
        if (lane == 0) a.scales[qi] = i8::row_scale(top);
        return;
    }
    // the part's state; lanes of even gid write the pair (dim, dim + 1)
    const size_t at = ((size_t) qi * parts + part) * n_head + (size_t) head * G;
    float* pa = a.state.acc + at * HD;
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = acc[n][j];
            const float y = __shfl_xor_sync(0xffffffffu, x, 4);
            if (!(gid & 1)) {
                const int h = lid * 2 + (j & 1), d = n * 16 + gid + (j >> 1) * 8;
                *reinterpret_cast<float2*>(pa + (size_t) h * HD + d) = make_float2(x, y);
            }
        }
    if (gid == 0)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            a.state.m[at + lid * 2 + h] = mx[h];
            a.state.l[at + lid * 2 + h] = l[h];
        }
}

// ---- one row: the parts' states in order, the output gate, the row as int8 ----
__global__ void __launch_bounds__(256) union_merge_kernel(Parts in, int parts, int n_head, const float* __restrict__ q_full,
                                                          int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[8];
    const int qi = blockIdx.x, quads = n_head * HD / 4;
    const size_t first = (size_t) qi * parts * n_head;
    float v[4][4];   // up to 16 heads of 64 quads
    float top = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int at = i * 256 + threadIdx.x, h = at / (HD / 4), d = at % (HD / 4) * 4;
        v[i][0] = v[i][1] = v[i][2] = v[i][3] = 0.0f;
        if (at >= quads) continue;
        float M = -INFINITY, L = 0.0f;
        for (int k = 0; k < parts; ++k) {
            const size_t sl = first + (size_t) k * n_head + h;
            if (in.l[sl] > 0.0f) M = fmaxf(M, in.m[sl]);
        }
        for (int k = 0; k < parts; ++k) {
            const size_t sl = first + (size_t) k * n_head + h;
            const float l = in.l[sl];
            if (!(l > 0.0f)) continue;
            const float w = ex2(in.m[sl] - M);
            L = fmaf(l, w, L);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[i][j] = fmaf(in.acc[sl * HD + d + j], w, v[i][j]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[i][j] = gate_fast(L > 0.0f ? v[i][j] / L : 0.0f, q_full[((size_t) qi * n_head + h) * 2 * HD + HD + d + j]);
            top = fmaxf(top, fabsf(v[i][j]));
        }
    }
    top = i8::block_amax<256>(top, red);
    const float inv = i8::row_inv(top);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (const int at = i * 256 + threadIdx.x; at < quads)
            i8::codes4(codes + (size_t) qi * n_head * HD + at * 4, v[i][0], v[i][1], v[i][2], v[i][3], inv);
    if (threadIdx.x == 0) scales[qi] = i8::row_scale(top);
}

// the attention kernel's dynamic shared memory past 48 KB, once per device
void opt_in() {
    static std::atomic<bool> done[64];
    static std::mutex mu;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        granite::log::error("granite", "qsa_prompt_attn: no current device");
        std::abort();
    }
    if (done[dev].load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(mu);
    if (done[dev].load(std::memory_order_relaxed)) return;
    if (cudaFuncSetAttribute(union_attn_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem)) !=
            cudaSuccess ||
        cudaFuncSetAttribute(union_attn_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem)) !=
            cudaSuccess) {
        granite::log::error("granite", "qsa_prompt_attn: shared-memory opt-in failed");
        std::abort();
    }
    done[dev].store(true, std::memory_order_release);
}

struct Layout {
    Parts parts;
    int* counts;
    UnionBlock* blocks;
};
// The parts a call of `tiles` tiles on `kv` KV heads is split into; 0: none, each block ends its rows (one KV head only).
int parts_of(int64_t tiles, int64_t kv) {
    const int64_t blocks = tiles * kv;
    if (blocks < WAVES) return (int) std::min<int64_t>(MAX_PARTS, (WAVES + blocks - 1) / blocks);
    return kv == 1 ? 0 : 1;
}
// The states a call of n_q rows leaves, at most: the parts of few tiles hold about WAVES blocks of rows between them.
int64_t states_of(int64_t n_q, int64_t n_head, int64_t kv) {
    return std::max<int64_t>(kv == 1 ? 0 : n_q, std::min<int64_t>(n_q * MAX_PARTS, 2 * WAVES * UQ)) * n_head;
}
Layout layout_of(float* scratch, int64_t n_q, int64_t n_head, int64_t kv) {
    const int64_t tiles = (n_q + UQ - 1) / UQ, states = states_of(n_q, n_head, kv);
    Layout L;
    L.parts.acc = scratch;
    L.parts.m = L.parts.acc + states * HD;
    L.parts.l = L.parts.m + states;
    L.counts = reinterpret_cast<int*>(L.parts.l + states);
    const uintptr_t b = reinterpret_cast<uintptr_t>(L.counts + tiles);
    L.blocks = reinterpret_cast<UnionBlock*>((b + 15) & ~(uintptr_t) 15);
    return L;
}

}  // namespace

uint64_t qsa_prompt_attn_scratch_floats(int64_t n_q, int64_t cap, const QsaShapes& s) {
    const uint64_t tiles = (uint64_t) (n_q + UQ - 1) / UQ, states = (uint64_t) states_of(n_q, s.n_head, s.n_head_kv);
    return states * (HD + 2) + tiles + 4 + tiles * (uint64_t) union_cap(cap) * (sizeof(UnionBlock) / sizeof(float));
}

void qsa_prompt_attn(const float* q, const float* q_full, const QsaAttnPools& pools, const int32_t* ids,
                     const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, int8_t* codes, float* scales,
                     int64_t n_q, void* stream, int64_t full_rows) {
    if (n_q <= 0) return;
    const int64_t ucap = union_cap(cap);
    const size_t umem = sizeof(unsigned) * (size_t) ucap;
    if (!qsa_dec_attn_supported(pools, s) || !q || !q_full || !ids || !steps || !scratch || !codes || !scales || cap <= 0 ||
        n_q > 65535 || s.page_size <= 0 || umem + 2 * UWORDS * sizeof(int) + 64 * sizeof(int) > 48 * 1024 ||
        reinterpret_cast<uintptr_t>(scratch) % 16 != 0 || reinterpret_cast<uintptr_t>(codes) % 4 != 0) {
        granite::log::error("granite", "qsa_prompt_attn: unsupported geometry, pools or buffers");
        std::exit(1);
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int64_t tiles = (n_q + UQ - 1) / UQ, kv = s.n_head_kv;
    // Preserve the reduction order of the unsplit prompt when paging KV.
    const int parts = parts_of(full_rows ? std::max(tiles, (full_rows + UQ - 1) / UQ) : tiles, kv);
    const Layout L = layout_of(scratch, n_q, s.n_head, kv);
    union_kernel<<<(unsigned) tiles, 256, umem, st>>>(ids, steps, (int) n_q, (int) cap, (int) ucap, L.counts, L.blocks);
    opt_in();
    AttnArgs a{};
    a.q = q;
    a.q_full = q_full;
    a.p = pools;
    a.counts = L.counts;
    a.blocks = L.blocks;
    a.ucap = (int) ucap;
    a.n_q = (int) n_q;
    a.n_kv_heads = (int) kv;
    a.page_size = (int) s.page_size;
    a.parts = std::max(parts, 1);
    a.state = L.parts;
    a.codes = codes;
    a.scales = scales;
    if (parts == 0) {
        union_attn_kernel<true><<<(unsigned) tiles, 256, sizeof(Smem), st>>>(a);
    } else {
        union_attn_kernel<false><<<dim3((unsigned) (tiles * parts), (unsigned) kv), 256, sizeof(Smem), st>>>(a);
        union_merge_kernel<<<(unsigned) n_q, 256, 0, st>>>(L.parts, parts, (int) s.n_head, q_full, codes, scales);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        granite::log::error("granite", "qsa_prompt_attn: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace granite::models::qwen4exp::kernels
