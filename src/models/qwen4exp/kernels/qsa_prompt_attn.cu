// src/models/qwen4exp/kernels/qsa_prompt_attn.cu - the prompt rows' attention over the union of eight adjacent rows'
// selections (qsa_prompt_attn.hpp).
//
// Ported from Basalt main 27f1d111 to sm_86: src/models/qwen4exp/kernels/qsa_prompt_union.cu (union_kernel and
// union_attn_kernel's INT8 path), which adapts NInfer's (Apache-2.0, see THIRD_PARTY_LICENSES)
// src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu (qsa_shared_kv) with its staging helpers
// (sparse_gqa/tile.cuh, cache.cuh) and softmax (sparse_gqa/compact.cuh). Eight adjacent rows share a block per KV head
// and part: the block walks its part of the union of their selected 4-cell blocks, each union block carrying a byte of
// membership per cell (a bit per row), so K and V are staged and expanded once for the eight rows and every MMA column
// is a query head (QK = K Q^T, PV = V^T P). The union is built in ascending block order with a bitmap. Its list holds
// the widest union eight rows can select, so no tile falls back to a per-row kernel; the walk splits into parts so that
// a narrow call still fills the card, and the merge combines the parts' softmax states and applies the output gate.
#include "granite/models/qwen4exp/kernels/qsa_prompt_attn.hpp"

#include "granite/log.hpp"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
constexpr int MAX_PARTS = 2;
static_assert(G == 8 && HD == 256 && NSC == 4, "the union kernel takes eight query heads of 256 a KV head");

struct UnionBlock {
    int id;
    unsigned membership;   // bit 8 * (cell % 4) + row of the tile
};

// a row selects whole blocks and the cells of the incomplete tail block: at most cap / 4 + 2 blocks
int64_t union_cap(int64_t cap) { return UQ * (cap / 4 + 2); }

__device__ __forceinline__ int swz(int row, int col) { return col ^ ((row & 7) << 3); }   // halves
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
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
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
            alignas(16) uint16_t dec[NK * HD];    // the expanded fp16 tile: K, then V
            alignas(16) uint8_t codes[NK * HD];   // the next codes
            alignas(16) uint16_t scales[NK * NSC];
        } c;
        alignas(16) uint16_t queries[UQ * G * HD];
    };
    int rows[NK];
    unsigned mask[NB];
};

struct Parts {
    float* acc;   // [n_q][parts][n_head][HD], unnormalized
    float* m;     // [n_q][parts][n_head], log2 domain
    float* l;     // [n_q][parts][n_head]
};

__global__ void __launch_bounds__(256, 1)
    union_attn_kernel(const float* __restrict__ q, QsaAttnPools p, const int* __restrict__ counts,
                      const UnionBlock* __restrict__ blocks, int ucap, int n_q, int n_kv_heads, int page_size,
                      int parts, Parts out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem& s = *reinterpret_cast<Smem*>(smem_raw);
    // the last tiles (the widest unions) first
    const int tiles = (int) gridDim.x / parts;
    const int group = tiles - 1 - (int) blockIdx.x / parts, part = (int) blockIdx.x % parts, head = blockIdx.y;
    const UnionBlock* tile = blocks + (size_t) group * ucap;
    const int count = counts[group];
    const int stages = (count + NB - 1) / NB, per = (stages + parts - 1) / parts;
    const int start0 = min(stages, part * per) * NK, end = min(count * 4, min(stages, (part + 1) * per) * NK);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int qi = group * UQ + warp;
    const int n_head = n_kv_heads * G;

    // queries: fp16 rows (row, head) swizzled, then B fragments in registers
    for (int i = t; i < UQ * G * 32; i += 256) {
        const int row = i / 32, d = (i % 32) * 8, qq = group * UQ + row / G, h = row % G;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (qq < n_q) {
            const float4* src = reinterpret_cast<const float4*>(q + ((size_t) qq * n_head + head * G + h) * HD + d);
            const float4 x = __ldg(src), y = __ldg(src + 1);
            v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
        }
        *reinterpret_cast<uint4*>(s.queries + row * HD + swz(row, d)) = v;
    }
    __syncthreads();
    unsigned qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int r = warp * 8 + (lane & 7), d = k * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * HD + swz(r, d)));
    }
    __syncthreads();

    // rows and membership of the stage starting at union key `start`: fetched a stage ahead into registers (the
    // union's entry, then the page table: dependent loads), published at the stage's turn
    struct Rows {
        unsigned m;
        int row[4];
    };
    auto fetch = [&](int start) {
        Rows f{0u, {-1, -1, -1, -1}};
        const int e = start / 4 + t;
        if (t < NB && start < end && e < end / 4) {
            const UnionBlock b = tile[e];
            f.m = b.membership;
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if ((f.m >> (8 * r)) & 0xffu) {
                    const int cell = b.id * 4 + r;
                    const int page = __ldg(p.page_table + cell / page_size);
                    if (page >= 0) f.row[r] = (page * n_kv_heads + head) * page_size + (cell % page_size);
                    else f.m &= ~(0xffu << (8 * r));   // a cell the cache does not hold: masked for every row
                }
        }
        return f;
    };
    auto publish = [&](const Rows& f) {
        if (t < NB) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
        }
        __syncthreads();
    };
    // codes and scales into the packed slot
    auto stage = [&](bool key) {
        const int8_t* codes = key ? p.k_q : p.v_q;
        const uint16_t* sc = key ? p.k_scale : p.v_scale;
        for (int i = t; i < NK * 16; i += 256) {
            const int row = i / 16, c = i % 16;
            const long long r = s.rows[row];
            uint8_t* dst = s.c.codes + row * HD + c * 16;
            if (r >= 0) cp16(dst, codes + (size_t) r * HD + c * 16);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
        if (t < NK) {
            const long long r = s.rows[t];
            if (r >= 0) cp8(s.c.scales + t * NSC, sc + (size_t) r * NSC);
            else *reinterpret_cast<uint2*>(s.c.scales + t * NSC) = make_uint2(0, 0);
        }
    };
    // the packed codes times their per-64 scale, as fp16, into dec (exact codes 1024 + (c + 128) - 1152, one rounding)
    auto expand = [&]() {
        for (int i = t; i < NK * 32; i += 256) {
            const int row = i / 32, d = (i % 32) * 8;
            const uint2 packed = *reinterpret_cast<const uint2*>(s.c.codes + row * HD + d);
            const __half sc = __ushort_as_half(s.c.scales[row * NSC + d / KV_Q8_GROUP]);
            const __half2 sc2 = __halves2half2(sc, sc);
            unsigned o[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned word = (j < 2 ? packed.x : packed.y) ^ 0x80808080u;
                const unsigned b = __byte_perm(word, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
                const unsigned bias = 0x64806480u;
                const __half2 codes =
                    __hsub2(*reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&bias));
                const __half2 v = __hmul2(codes, sc2);
                o[j] = *reinterpret_cast<const unsigned*>(&v);
            }
            *reinterpret_cast<uint4*>(s.c.dec + row * HD + swz(row, d)) = make_uint4(o[0], o[1], o[2], o[3]);
        }
        __syncthreads();
    };

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)

    Rows ahead{};
    if (start0 < end) {
        publish(fetch(start0));
        stage(true);
        cp_commit();
        ahead = fetch(start0 + NK);
    }
    for (int start = start0; start < end; start += NK) {
        cp_wait0();
        __syncthreads();
        expand();   // K
        stage(false);   // V's codes into the packed slot
        cp_commit();
        // a stage none of this warp's row's cells reach leaves its state as it is: skip its MMAs
        const bool mine = __any_sync(0xffffffffu, lane < NB && (s.mask[lane] & (0x01010101u << warp)));
        float score[NK / 16][4];
#pragma unroll
        for (int n = 0; n < NK / 16; ++n) {
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = -INFINITY;
            if (!mine) continue;
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned kf[4];
                const int r = n * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = k * 16 + (lane >> 4) * 8;
                ldsm_x4(kf, saddr(s.c.dec + r * HD + swz(r, d)));
                mma(score[n], kf, qf[k][0], qf[k][1]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = n * 16 + gid + (j / 2) * 8;
                if (!(s.mask[r / 4] & (1u << (8 * (r % 4) + warp)))) score[n][j] = -INFINITY;
            }
        }
        cp_wait0();
        __syncthreads();   // every warp's QK is done with K; V has arrived
        expand();          // V
        if (start + NK < end) {
            publish(ahead);
            stage(true);
            cp_commit();
            ahead = fetch(start + 2 * NK);
        }
        if (!mine) continue;
        // online softmax (log2 domain) over the stage; the columns are heads 2 lid, 2 lid + 1
        float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < NK / 16; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) m[j % 2] = fmaxf(m[j % 2], score[n][j]);
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = mx[h] == -INFINITY ? 0.0f : mx[h] * scale;
            alpha[h] = ex2(__fmaf_rn(prev, scale, -smx[h]));
        }
        unsigned pf[NK / 16][2];
        float ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < NK / 16; ++n) {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2(__fmaf_rn(score[n][j], scale, -smx[j % 2]));
                ts[j % 2] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + gid / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[n][j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
#pragma unroll
            for (int k = 0; k < NK / 16; ++k) {
                unsigned vf[4];
                const int r = k * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = n * 16 + ((lane >> 3) & 1) * 8;
                ldsm_x4_t(vf, saddr(s.c.dec + r * HD + swz(r, d)));
                mma(acc[n], vf, pf[k][0], pf[k][1]);
            }
        }
    }
    cp_wait0();
    if (qi >= n_q) return;
    // the part's state: acc[n][j] is dim 16 n + gid + 8 (j / 2) of head 2 lid + j % 2; lanes of even gid write the pair
    // (dim, dim + 1)
    float l[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        l[h] = sum[h];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) l[h] += __shfl_xor_sync(0xffffffffu, l[h], o);
    }
    const size_t slot = ((size_t) qi * parts + part) * n_head + (size_t) head * G;
    float* pa = out.acc + slot * HD;
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = acc[n][j];
            const float y = __shfl_xor_sync(0xffffffffu, x, 4);
            if (!(gid & 1)) {
                const int h = lid * 2 + j % 2, d = n * 16 + gid + (j / 2) * 8;
                *reinterpret_cast<float2*>(pa + (size_t) h * HD + d) = make_float2(x, y);
            }
        }
    if (gid == 0)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            out.m[slot + lid * 2 + h] = smx[h];
            out.l[slot + lid * 2 + h] = l[h];
        }
}

// ---- one query head of one row: the parts' states in order, then the output gate ----
__global__ void __launch_bounds__(HD) union_merge_kernel(Parts in, int parts, int n_head, const float* __restrict__ q_full,
                                                         float* __restrict__ attn_gated) {
    const int qi = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t slot0 = (size_t) qi * parts * n_head + h;
    float M = -INFINITY;
    for (int k = 0; k < parts; ++k) {
        const size_t sl = slot0 + (size_t) k * n_head;
        if (in.l[sl] > 0.0f) M = fmaxf(M, in.m[sl]);
    }
    float L = 0.0f, acc = 0.0f;
    for (int k = 0; k < parts; ++k) {
        const size_t sl = slot0 + (size_t) k * n_head;
        const float l = in.l[sl];
        if (!(l > 0.0f)) continue;
        const float w = ex2(in.m[sl] - M);
        L = fmaf(l, w, L);
        acc = fmaf(in.acc[sl * HD + d], w, acc);
    }
    const float o = L > 0.0f ? acc / L : 0.0f;
    const size_t at = ((size_t) qi * n_head + h) * HD + d;
    attn_gated[at] = gate_fast(o, q_full[((size_t) qi * n_head + h) * 2 * HD + HD + d]);
}

int sm_count() {
    static std::atomic<int> sms_of[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        dev = 0;
    }
    int sms = sms_of[dev].load(std::memory_order_acquire);
    if (sms == 0) {
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 64;
        sms_of[dev].store(sms, std::memory_order_release);
    }
    return sms;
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
    if (cudaFuncSetAttribute(union_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem)) !=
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
Layout layout_of(float* scratch, int64_t n_q, int64_t n_head, int parts) {
    const int64_t tiles = (n_q + UQ - 1) / UQ, states = n_q * parts * n_head;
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
    const uint64_t tiles = (uint64_t) (n_q + UQ - 1) / UQ, states = (uint64_t) n_q * MAX_PARTS * s.n_head;
    return states * (HD + 2) + tiles + 4 + tiles * (uint64_t) union_cap(cap) * (sizeof(UnionBlock) / sizeof(float));
}

void qsa_prompt_attn(const float* q, const float* q_full, const QsaAttnPools& pools, const int32_t* ids,
                     const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn_gated,
                     int64_t n_q, void* stream, int64_t full_rows) {
    if (n_q <= 0) return;
    const int64_t ucap = union_cap(cap);
    const size_t umem = sizeof(unsigned) * (size_t) ucap;
    if (!qsa_dec_attn_supported(pools, s) || !q || !q_full || !ids || !steps || !scratch || !attn_gated || cap <= 0 ||
        n_q > 65535 || s.page_size <= 0 || umem + 2 * UWORDS * sizeof(int) + 64 * sizeof(int) > 48 * 1024 ||
        reinterpret_cast<uintptr_t>(scratch) % 16 != 0) {
        granite::log::error("granite", "qsa_prompt_attn: unsupported geometry, pools or buffers");
        std::exit(1);
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int64_t tiles = (n_q + UQ - 1) / UQ;
    // two parts while one each would leave the card short of two waves of blocks
    // Preserve the reduction order of the unsplit prompt when paging KV.
    const int64_t full_tiles = full_rows ? (full_rows + UQ - 1) / UQ : tiles;
    const int parts = full_tiles * s.n_head_kv < 2 * sm_count() ? 2 : 1;
    const Layout L = layout_of(scratch, n_q, s.n_head, parts);
    union_kernel<<<(unsigned) tiles, 256, umem, st>>>(ids, steps, (int) n_q, (int) cap, (int) ucap, L.counts, L.blocks);
    opt_in();
    union_attn_kernel<<<dim3((unsigned) (tiles * parts), (unsigned) s.n_head_kv), 256, sizeof(Smem), st>>>(
        q, pools, L.counts, L.blocks, (int) ucap, (int) n_q, (int) s.n_head_kv, (int) s.page_size, parts, L.parts);
    union_merge_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head), HD, 0, st>>>(L.parts, parts, (int) s.n_head, q_full,
                                                                                 attn_gated);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        granite::log::error("granite", "qsa_prompt_attn: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace granite::models::qwen4exp::kernels
