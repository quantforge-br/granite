// src/models/qwen4exp/kernels/qsa_dec_attn.cu - decode attention over the selected cells of the INT8 KV cache, its
// merge, the sigmoid output gate and the gated rows' q8_1 blocks (qsa_dec_attn.hpp).
#include "granite/models/qwen4exp/kernels/qsa_dec_attn.hpp"

#include "granite/kernels/pdl.hpp"
#include "granite/kernels/q8_1_finite.hpp"
#include "granite/log.hpp"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace granite::models::qwen4exp::kernels {
namespace {

using granite::kernels::launch_pdl;
using granite::kernels::pdl_launch_dependents;
using granite::kernels::pdl_wait;
using granite::kernels::q8_1_ds;
using granite::kernels::q8_1_finite;
using ushort = unsigned short;

constexpr int HD = kHeadDim;                // head_dim
constexpr int G = kA3b.heads / kKvHeads;    // query heads per KV head
static_assert(G == 8, "the verify kernel takes the eight query heads of a KV head as the MMA's columns");
constexpr int CHUNK = 64;                   // cells per chunk of the scratch's largest layout
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NSC = HD / KV_Q8_GROUP;       // int8 scales per row

// The draft kernel's cells per CTA, from the window's width: a narrow window gets more CTAs of one tile, a wide one fewer
// of up to four (the merge reads the same rule).
constexpr int DT = 64;
__device__ __forceinline__ int draft_tpc(int n_ids) {
    const int tiles = (n_ids + DT - 1) / DT;
    return tiles >= 256 ? 4 : tiles >= 96 ? 2 : 1;
}
int max_draft_chunks(int64_t cap) {
    const int64_t tiles = (cap + DT - 1) / DT;
    const int64_t m1 = tiles < 95 ? tiles : 95;
    const int64_t m2 = tiles >= 96 ? ((tiles < 255 ? tiles : 255) + 1) / 2 : 0;
    const int64_t m4 = tiles >= 256 ? (tiles + 3) / 4 : 0;
    int64_t m = m1 > m2 ? m1 : m2;
    if (m4 > m) m = m4;
    return (int) (m > 0 ? m : 1);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(gmem));
}

struct AttnArgs {
    const float* q;
    QsaAttnPools p;
    const int32_t* ids;
    const int32_t* steps;
    int n_kv_heads, page_size, n_chunks, cap;
    long long stride;          // scratch floats per query
    float scale;
    float* scratch;
    float* attn;
    const float* q_full;       // non-null: the gated output too
    float* attn_gated;
    void* xq;                  // non-null (with the gated output): the gated rows' q8_1 blocks
    int n_rows = 0;            // verify_attn: the rows (all of one sequence)
};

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

// native_quantize_q8_1's 32-value block (built with fast math) written with the instructions it compiles to, so this
// file, built without fast math, quantizes its own output to the same bits.
struct Q81Fm {
    half2 ds;
    int8_t qs[32];
};
__device__ __forceinline__ float fm_max(float a, float b) { float y; asm("max.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float fm_abs(float a) { float y; asm("abs.ftz.f32 %0, %1;" : "=f"(y) : "f"(a)); return y; }
__device__ __forceinline__ float fm_add(float a, float b) { float y; asm("add.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float fm_div(float a, float b) { float y; asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ int8_t q8_1_code_fm(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float r = roundf(fm_div(xi, d));
    return (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
}
// block `ib` of `y` from a full warp: lane l holds value l of the block
__device__ __forceinline__ void q8_1_store_fm(float xi, Q81Fm* y, size_t ib, int lane) {
    float amax = fm_abs(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fm_max(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = fm_add(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    const float d = q8_1_finite(fm_div(amax, 127.0f));
    y[ib].qs[lane] = q8_1_code_fm(xi, d, amax);
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

// ---- the draft layer's attention over a wide window of one row: tensor cores, fp16 products with fp32 accumulation,
// the softmax online over 64-cell tiles, 256 cells per CTA.  The draft only proposes tokens (verify decides every
// one), so this need not be the reference's arithmetic; the partials have the layout the merge reads, with chunks
// of DCH cells.
constexpr int DCH = 256;   // the most cells one CTA takes
constexpr int DTHREADS = 256;
constexpr int DROW = HD + 16;   // smem row bytes: fragment loads from 8 cells land in distinct banks
struct DSmem {
    alignas(16) unsigned char k[2][DT][DROW];
    alignas(16) unsigned char v[2][DT][DROW];
    alignas(16) uint16_t ks[2][DT][NSC];
    alignas(16) uint16_t vs[2][DT][NSC];
    alignas(16) float s[16][DT + 4];
    alignas(16) __half p[16][DT + 8];
    float alpha[16];
    int row[DCH];
};

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void mma_16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__global__ void __launch_bounds__(DTHREADS) draft_attn_chunk(AttnArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    DSmem& sm = *reinterpret_cast<DSmem*>(smem_raw);
    pdl_launch_dependents();
    pdl_wait();
    const int chunk = blockIdx.x, kvh = blockIdx.y, qi = blockIdx.z;
    const QsaAttnPools& pools = a.p;
    const float* q = a.q + (size_t) qi * (size_t) (a.n_kv_heads * G) * HD + (size_t) kvh * G * HD;
    const int32_t* ids = a.ids + (size_t) qi * (size_t) a.cap;
    const int32_t* step = a.steps + (size_t) qi * kStepCount;
    float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, c4 = lane & 3, g8 = lane >> 2;
    const int n_ids = __ldg(step + kStepWidth);
    const int c0 = chunk * (DT * draft_tpc(n_ids));
    const int n_here = min(DT * draft_tpc(n_ids), n_ids - c0);
    if (n_here <= 0) return;
    const int slot = kvh * a.n_chunks + chunk;
    for (int i = t; i < DCH; i += DTHREADS) {
        int r = -1;
        if (i < n_here) {
            const int cell = ids[c0 + i];
            const long long page = (long long) pools.page_table[cell / a.page_size];
            if (page >= 0) r = (int) ((page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size));
        }
        sm.row[i] = r;
    }
    for (int i = t; i < 16 * (DT + 8); i += DTHREADS) (&sm.p[0][0])[i] = __float2half(0.0f);
    __syncthreads();
    const unsigned char* kb = (const unsigned char*) pools.k_q;
    const unsigned char* vb = (const unsigned char*) pools.v_q;
    auto load_tile = [&](int ti, int buf) {
        for (int i = t; i < DT * (HD / 16); i += DTHREADS) {
            const int c = i / (HD / 16), j = i % (HD / 16);
            const int r = sm.row[ti * DT + c];
            if (r < 0) {
                *reinterpret_cast<uint4*>(&sm.v[buf][c][j * 16]) = make_uint4(0, 0, 0, 0);
                continue;
            }
            cp_async16(&sm.k[buf][c][j * 16], kb + (size_t) r * HD + j * 16);
            cp_async16(&sm.v[buf][c][j * 16], vb + (size_t) r * HD + j * 16);
        }
        if (t < 2 * DT) {
            const int c = t & (DT - 1);
            const int r = sm.row[ti * DT + c];
            if (r >= 0) {
                if (t < DT) cp_async8(&sm.ks[buf][c][0], pools.k_scale + (size_t) r * NSC);
                else cp_async8(&sm.vs[buf][c][0], pools.v_scale + (size_t) r * NSC);
            } else if (t >= DT) {
                *reinterpret_cast<uint2*>(&sm.vs[buf][c][0]) = make_uint2(0, 0);
            }
        }
    };
    // the query rows as the A operand: the G heads, the rows past G zero
    uint32_t qa[HD / 16][4];
#pragma unroll
    for (int s = 0; s < HD / 16; ++s) {
        const int d0 = 16 * s + 2 * c4;
        const float2 x0 = *reinterpret_cast<const float2*>(q + (size_t) g8 * HD + d0);
        const float2 x2 = *reinterpret_cast<const float2*>(q + (size_t) g8 * HD + d0 + 8);
        float2 x1 = make_float2(0.0f, 0.0f), x3 = x1;
        if (g8 + 8 < G) {
            x1 = *reinterpret_cast<const float2*>(q + (size_t) (g8 + 8) * HD + d0);
            x3 = *reinterpret_cast<const float2*>(q + (size_t) (g8 + 8) * HD + d0 + 8);
        }
        qa[s][0] = pack_h2(x0.x, x0.y); qa[s][1] = pack_h2(x1.x, x1.y);
        qa[s][2] = pack_h2(x2.x, x2.y); qa[s][3] = pack_h2(x3.x, x3.y);
    }
    float o[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m_run[2], l_run[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) { m_run[j] = -FLT_MAX; l_run[j] = 0.0f; }
    const int ntiles = (n_here + DT - 1) / DT;
    load_tile(0, 0);
    cp_async_commit();
    for (int ti = 0; ti < ntiles; ++ti) {
        const int buf = ti & 1;
        if (ti + 1 < ntiles) {
            load_tile(ti + 1, buf ^ 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const int base = ti * DT;
        // scores: this warp's 8 cells
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int cell = 8 * warp + g8;
            const unsigned char* kr = sm.k[buf][cell];
#pragma unroll
            for (int s = 0; s < HD / 16; ++s) {
                const float scl = __half2float(__ushort_as_half(sm.ks[buf][cell][s / 4]));
                const ushort w0 = *reinterpret_cast<const ushort*>(kr + 16 * s + 2 * c4);
                const ushort w1 = *reinterpret_cast<const ushort*>(kr + 16 * s + 2 * c4 + 8);
                const uint32_t b0 = pack_h2((float) (int8_t) (w0 & 0xff) * scl, (float) (int8_t) (w0 >> 8) * scl);
                const uint32_t b1 = pack_h2((float) (int8_t) (w1 & 0xff) * scl, (float) (int8_t) (w1 >> 8) * scl);
                mma_16816(sc, qa[s], b0, b1);
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = g8 + ((e >> 1) << 3), col = 8 * warp + 2 * c4 + (e & 1);
            if (row < G) {
                const bool valid = base + col < n_here && sm.row[base + col] >= 0;
                sm.s[row][col] = valid ? sc[e] * a.scale : -FLT_MAX;
            }
        }
        __syncthreads();
        // online softmax: warp w owns heads w and w + 8 (the second only for w < 4)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = warp + 8 * j;
            if (h >= G) continue;
            const float x0 = sm.s[h][lane], x1 = sm.s[h][lane + 32];
            const bool v0 = base + lane < n_here && sm.row[base + lane] >= 0;
            const bool v1 = base + lane + 32 < n_here && sm.row[base + lane + 32] >= 0;
            const float m_new = fmaxf(m_run[j], warp_max(fmaxf(x0, x1)));
            const float p0 = v0 ? __expf(x0 - m_new) : 0.0f, p1 = v1 ? __expf(x1 - m_new) : 0.0f;
            const float alpha = __expf(m_run[j] - m_new);
            l_run[j] = l_run[j] * alpha + warp_sum(p0 + p1);
            m_run[j] = m_new;
            sm.p[h][lane] = __float2half(p0);
            sm.p[h][lane + 32] = __float2half(p1);
            if (lane == 0) sm.alpha[h] = alpha;
        }
        __syncthreads();
        const float alA = sm.alpha[g8], alB = g8 + 8 < G ? sm.alpha[g8 + 8] : 1.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] *= alA; o[nt][1] *= alA; o[nt][2] *= alB; o[nt][3] *= alB;
        }
        // P . V: this warp's 64 dimensions, 4 k-steps of 16 cells
#pragma unroll
        for (int ks = 0; ks < DT / 16; ++ks) {
            uint32_t pa[4];
            pa[0] = *reinterpret_cast<const uint32_t*>(&sm.p[g8][16 * ks + 2 * c4]);
            pa[1] = *reinterpret_cast<const uint32_t*>(&sm.p[g8 + 8][16 * ks + 2 * c4]);
            pa[2] = *reinterpret_cast<const uint32_t*>(&sm.p[g8][16 * ks + 2 * c4 + 8]);
            pa[3] = *reinterpret_cast<const uint32_t*>(&sm.p[g8 + 8][16 * ks + 2 * c4 + 8]);
            const int ca = 16 * ks + 2 * c4;
            const float vs0 = __half2float(__ushort_as_half(sm.vs[buf][ca][warp >> 1])),
                        vs1 = __half2float(__ushort_as_half(sm.vs[buf][ca + 1][warp >> 1])),
                        vs2 = __half2float(__ushort_as_half(sm.vs[buf][ca + 8][warp >> 1])),
                        vs3 = __half2float(__ushort_as_half(sm.vs[buf][ca + 9][warp >> 1]));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dim = 32 * warp + 8 * nt + g8;
                const float v0 = (float) (int8_t) sm.v[buf][ca][dim] * vs0, v1 = (float) (int8_t) sm.v[buf][ca + 1][dim] * vs1,
                            v2 = (float) (int8_t) sm.v[buf][ca + 8][dim] * vs2, v3 = (float) (int8_t) sm.v[buf][ca + 9][dim] * vs3;
                mma_16816(o[nt], pa, pack_h2(v0, v1), pack_h2(v2, v3));
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (warp + 8 * j < G) {
                part_m[slot * G + warp + 8 * j] = m_run[j];
                part_l[slot * G + warp + 8 * j] = l_run[j];
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dim = 32 * warp + 8 * nt + 2 * c4;
        *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + g8) * HD + dim]) = make_float2(o[nt][0], o[nt][1]);
        if (g8 + 8 < G)
            *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + g8 + 8) * HD + dim]) = make_float2(o[nt][2], o[nt][3]);
    }
}


// The draft kernel's merge: four chunk groups per head work in parallel (thread: 4 dimensions of one group), then the
// groups are added.  The order differs from attn_merge_dev's, which only the draft layer sees.
__global__ void __launch_bounds__(THREADS) draft_merge(AttnArgs a) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[WARPS], s_L[4];
    __shared__ __align__(16) float sacc[4][HD];
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, qi = blockIdx.y;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int n_ids = __ldg(a.steps + (size_t) qi * kStepCount + kStepWidth);
    const int chunk_cells = DT * draft_tpc(n_ids);
    const int nc = min(a.n_chunks, (n_ids + chunk_cells - 1) / chunk_cells);
    const int kvh = h / G, hl = h % G;
    const int t = threadIdx.x;
    float mx = -FLT_MAX;
    for (int c = t; c < nc; c += THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl];
        s_w[c] = m;
        s_l[c] = part_l[slot * G + hl];
        mx = fmaxf(mx, m);
    }
    mx = warp_max(mx);
    if ((t & 31) == 0) s_red[t >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) M = fmaxf(M, s_red[w]);
    for (int c = t; c < nc; c += THREADS) {
        const float m = s_w[c];
        s_w[c] = m == -FLT_MAX ? -1.0f : __expf(m - M);
    }
    __syncthreads();
    const int dg = t & 63, cg = t >> 6;
    const size_t cs = (size_t) G * HD;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + 4 * dg;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float L = 0.0f;
#pragma unroll 8
    for (int c = cg; c < nc; c += 4) {
        const float w = s_w[c];
        if (w < 0.0f) continue;
        const float4 v = *reinterpret_cast<const float4*>(pa + (size_t) c * cs);
        acc.x = fmaf(v.x, w, acc.x); acc.y = fmaf(v.y, w, acc.y); acc.z = fmaf(v.z, w, acc.z); acc.w = fmaf(v.w, w, acc.w);
        L = fmaf(s_l[c], w, L);
    }
    *reinterpret_cast<float4*>(&sacc[cg][4 * dg]) = acc;
    if (dg == 0) s_L[cg] = L;
    __syncthreads();
    const float Lt = s_L[0] + s_L[1] + s_L[2] + s_L[3];
    const float tot = (sacc[0][t] + sacc[1][t]) + (sacc[2][t] + sacc[3][t]);
    const int n_head = a.n_kv_heads * G;
    const float o = Lt > 0.0f ? tot / Lt : 0.0f;
    a.attn[((size_t) qi * n_head + h) * HD + t] = o;
    if (a.attn_gated != nullptr) {
        const float raw = a.q_full[((size_t) qi * n_head + h) * 2 * HD + HD + t];
        const float gv = gate_fast(o, raw);
        a.attn_gated[((size_t) qi * n_head + h) * HD + t] = gv;
        if (a.xq != nullptr) q8_1_store_fm(gv, static_cast<Q81Fm*>(a.xq), (((size_t) qi * n_head + h) * HD + t) / 32, t & 31);
    }
}

// ---- verify and batch rows of an INT8 cache on tensor cores (8 query heads per KV head), after NInfer's sparse_gqa compact
// kernel (src/ops/softmax_attention/qsa/sparse_gqa/compact.cuh and cache.cuh, Apache-2.0): the query heads are the MMA's
// eight columns, K . Q^T and V^T . P in fp16 with fp32 accumulation, the INT8 codes expanded to fp16 in shared memory.
// A row's arithmetic is fixed by the row alone: its selection's entries split into spans of VSPAN, a span runs as VT-entry
// tiles with the softmax online, two warps each take 16 entries of every tile, and their two partials combine into the
// span's chunk of the merge.  A block takes up to RP rows of one sequence when all of them select their whole prefix (then they read the same
// cells and share the staged tile), else one row.  So a row's bits depend neither on the window's width nor on its neighbours.
constexpr int VT = 32;               // entries per tile
constexpr int VSPAN = 128;           // entries per span
constexpr int VTPS = VSPAN / VT;     // tiles per span
constexpr int VROW = HD + 8;         // fp16 tile row in halves (528 B): eight ldmatrix rows land in distinct banks
int v_spans(int64_t cap) { return (int) ((cap + VSPAN - 1) / VSPAN); }

// STG tiles' INT8 codes in flight, one fp16 tile (K, then V)
template <int STG> struct VSmem {
    alignas(16) int8_t kc[STG][VT][HD];
    alignas(16) int8_t vc[STG][VT][HD];
    alignas(16) uint16_t ks[STG][VT][NSC];
    alignas(16) uint16_t vs[STG][VT][NSC];
    alignas(16) __half tile[VT][VROW];
    int row[VSPAN];                  // pool row of each entry of the span, -1 masked
};
__device__ __forceinline__ void v_wait(int pending) {   // cp.async groups still allowed in flight
    switch (pending) {
        case 0: cp_async_wait<0>(); break;
        case 1: cp_async_wait<1>(); break;
        case 2: cp_async_wait<2>(); break;
        case 3: cp_async_wait<3>(); break;
        case 4: cp_async_wait<4>(); break;
        case 5: cp_async_wait<5>(); break;
        case 6: cp_async_wait<6>(); break;
        default: cp_async_wait<7>(); break;
    }
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ float v_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
// eight INT8 codes times their fp16 group scale, as eight fp16 (NInfer's sparse_gqa_expand): offset-binary bytes become
// the exact halves 1024 + (code + 128), minus 1152 the code, then one rounding of the product
__device__ __forceinline__ uint4 v_expand8(uint2 packed, __half scale) {
    unsigned out[4];
    const __half2 s2 = __halves2half2(scale, scale);
    const unsigned bias = 0x64806480u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned word = (i < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned bits = __byte_perm(word, 0x64646464u, (i & 1) ? 0x4342 : 0x4140);
        const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&bits), *reinterpret_cast<const __half2*>(&bias));
        const __half2 value = __hmul2(codes, s2);
        out[i] = *reinterpret_cast<const unsigned*>(&value);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// The two warps' partials of a row combined, warp 1's into warp 0's (aliases the tiles once they are read).
template <int RP> struct VCombine {
    float acc[RP][G][HD];
    float m[RP][G], l[RP][G];
};

// RP rows a block, NW warps (two a row, the rest only stage and expand), STG tiles staged ahead
template <int RP, int NW, int STG>
__global__ void __launch_bounds__(32 * NW) verify_attn(AttnArgs a) {
    static_assert(NW >= 2 * RP && sizeof(VCombine<RP>) <= sizeof(VSmem<STG>) && STG <= 4, "verify_attn: shape");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    VSmem<STG>& sm = *reinterpret_cast<VSmem<STG>*>(smem_raw);
    constexpr int NT = 32 * NW;
    pdl_launch_dependents();
    pdl_wait();
    const int span = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    // the packet of RP rows z falls in; it runs as one block when every row selects its whole prefix
    const int leader = z / RP * RP;
    const int pend = min(leader + RP, a.n_rows);
    bool all_prefix = true;
    int max_ids = 0;
    for (int r = leader; r < pend; ++r) {
        const int32_t* st = a.steps + (size_t) r * kStepCount;
        const int w = __ldg(st + kStepWidth);
        all_prefix = all_prefix && w == __ldg(st + kStepNKv);
        max_ids = max(max_ids, w);
    }
    int r0 = leader, nr = pend - leader;
    if (!all_prefix) {
        r0 = z;
        nr = 1;
        max_ids = __ldg(a.steps + (size_t) z * kStepCount + kStepWidth);
    } else if (z != leader) {
        return;
    }
    const int e0 = span * VSPAN;
    if (e0 >= max_ids) return;   // the merge reads only the spans a row's width reaches
    const int ntiles = min(VTPS, (max_ids - e0 + VT - 1) / VT);
    const QsaAttnPools& pools = a.p;
    const int32_t* ids = a.ids + (size_t) r0 * a.cap;
    const int g = warp >> 1, w = warp & 1;   // this warp's row of the packet and its 16 entries of each tile
    const bool live = g < nr && g < RP;
    const int row = r0 + (live ? g : 0);
    const int n_ids = __ldg(a.steps + (size_t) row * kStepCount + kStepWidth);
    // the query heads as the B operand (dimensions x heads), fp16
    uint32_t qf[HD / 16][2];
    {
        const float* q = a.q + ((size_t) row * (a.n_kv_heads * G) + kvh * G + gid) * HD + 2 * lid;
#pragma unroll
        for (int k = 0; k < HD / 16; ++k) {
            const float2 x0 = __ldg(reinterpret_cast<const float2*>(q + 16 * k));
            const float2 x1 = __ldg(reinterpret_cast<const float2*>(q + 16 * k + 8));
            qf[k][0] = pack_h2(x0.x, x0.y);
            qf[k][1] = pack_h2(x1.x, x1.y);
        }
    }
    for (int j = t; j < ntiles * VT; j += NT) {
        const int e = e0 + j;
        int r = -1;
        if (e < max_ids) {
            const int cell = all_prefix ? e : __ldg(ids + e);
            const int page = pools.page_table[cell / a.page_size];
            if (page >= 0) r = (page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size);
        }
        sm.row[j] = r;
    }
    auto stage = [&](int i, bool key) {
        const int* rr = sm.row + i * VT;
        int8_t(*dst)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
        uint16_t(*dsc)[NSC] = key ? sm.ks[i % STG] : sm.vs[i % STG];
        const int8_t* src = key ? pools.k_q : pools.v_q;
        const uint16_t* ssc = key ? pools.k_scale : pools.v_scale;
        for (int j = t; j < VT * (HD / 16); j += NT) {
            const int c = j / (HD / 16), o = j % (HD / 16);
            const long long r = rr[c];
            if (r >= 0) cp_async16(&dst[c][o * 16], src + r * HD + o * 16);
            else *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
        }
        for (int c = t; c < VT; c += NT) {
            const long long r = rr[c];
            if (r >= 0) cp_async8(&dsc[c][0], ssc + r * NSC);
            else *reinterpret_cast<uint2*>(&dsc[c][0]) = make_uint2(0, 0);
        }
    };
    auto expand = [&](int i, bool key) {
        const int8_t(*src)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
        const uint16_t(*sc)[NSC] = key ? sm.ks[i % STG] : sm.vs[i % STG];
        for (int j = t; j < VT * (HD / 8); j += NT) {
            const int c = j / (HD / 8), o = j % (HD / 8);
            const uint2 packed = *reinterpret_cast<const uint2*>(&src[c][o * 8]);
            *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) =
                v_expand8(packed, __ushort_as_half(sc[c][o * 8 / KV_Q8_GROUP]));
        }
    };
    constexpr float SL2 = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(head_dim)
    const float NEG = -INFINITY;
    float acc[HD / 16][4];
#pragma unroll
    for (int n = 0; n < HD / 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m_run[2] = {NEG, NEG}, l_run[2] = {0.0f, 0.0f};   // heads 2 lid and 2 lid + 1, log2 domain
    __syncthreads();   // the span's rows
    // commit groups K0 V0 K1 V1 ...: tile j's K is group 2 j, its V group 2 j + 1
    const int pro = min(STG, ntiles);
    for (int j = 0; j < pro; ++j) {
        stage(j, true);
        cp_async_commit();
        stage(j, false);
        cp_async_commit();
    }
#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
        const int issued = 2 * min(ntiles, STG + i);
        v_wait(issued - (2 * i + 1));
        __syncthreads();
        expand(i, true);
        __syncthreads();
        const bool more = i + STG < ntiles;
        if (more) {
            stage(i + STG, true);
            cp_async_commit();
        }
        uint32_t pb[2] = {0u, 0u};
        float al[2] = {1.0f, 1.0f};
        if (live) {
            // four independent accumulators over the dimensions (k mod 4), added pairwise
            float sq[4][4] = {};
#pragma unroll
            for (int k = 0; k < HD / 16; ++k) {
                uint32_t af[4];
                ldsm_x4(af, &sm.tile[w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][k * 16 + (lane >> 4) * 8]);
                mma_16816(sq[k & 3], af, qf[k][0], qf[k][1]);
            }
            float sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);
            // sc: entries (w*16 + gid, w*16 + gid + 8) x heads (2 lid, 2 lid + 1)
            const int eb = e0 + i * VT + w * 16 + gid;
            const bool v0 = eb < n_ids && sm.row[i * VT + w * 16 + gid] >= 0;
            const bool v1 = eb + 8 < n_ids && sm.row[i * VT + w * 16 + gid + 8] >= 0;
            const float x0 = v0 ? sc[0] * SL2 : NEG, x1 = v0 ? sc[1] * SL2 : NEG;
            const float x2 = v1 ? sc[2] * SL2 : NEG, x3 = v1 ? sc[3] * SL2 : NEG;
            float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
            }
            const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
            // a head with no valid entry yet keeps -inf: zero probabilities, scale one
            const float b0 = mn0 == NEG ? 0.0f : mn0, b1 = mn1 == NEG ? 0.0f : mn1;
            al[0] = mn0 == NEG ? 1.0f : v_ex2(m_run[0] - mn0);
            al[1] = mn1 == NEG ? 1.0f : v_ex2(m_run[1] - mn1);
            m_run[0] = mn0;
            m_run[1] = mn1;
            const float p0 = v_ex2(x0 - b0), p1 = v_ex2(x1 - b1), p2 = v_ex2(x2 - b0), p3 = v_ex2(x3 - b1);
            l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
            l_run[1] = fmaf(l_run[1], al[1], p1 + p3);
            // the probabilities as the B operand (entries x heads), NInfer's compact_probabilities exchange
            const uint32_t pk0 = pack_h2(p0, p1), pk1 = pack_h2(p2, p3);
            const int src = lid * 8 + gid / 2;
            const unsigned sel = (gid & 1) ? 0x7632 : 0x5410;
            pb[0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel);
            pb[1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel);
        }
        v_wait(issued + (more ? 1 : 0) - (2 * i + 2));
        __syncthreads();   // the K tile read, V's codes here
        expand(i, false);
        __syncthreads();
        if (more) {
            stage(i + STG, false);
            cp_async_commit();
        }
        if (live) {
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                acc[n][0] *= al[0];
                acc[n][1] *= al[1];
                acc[n][2] *= al[0];
                acc[n][3] *= al[1];
                uint32_t af[4];
                ldsm_x4_t(af, &sm.tile[w * 16 + (lane & 7) + (lane >> 4) * 8][n * 16 + ((lane >> 3) & 1) * 8]);
                mma_16816(acc[n], af, pb[0], pb[1]);
            }
        }
    }
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
        l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o);
        l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o);
    }
    // warp 1's partial into warp 0's: weights from the larger maximum, acc0 * w0 + acc1 * w1
    VCombine<RP>& cb = *reinterpret_cast<VCombine<RP>*>(smem_raw);
    __syncthreads();   // every tile read
    if (live && w == 1) {
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) {
            cb.acc[g][2 * lid][16 * n + gid] = acc[n][0];
            cb.acc[g][2 * lid + 1][16 * n + gid] = acc[n][1];
            cb.acc[g][2 * lid][16 * n + gid + 8] = acc[n][2];
            cb.acc[g][2 * lid + 1][16 * n + gid + 8] = acc[n][3];
        }
        if (gid == 0) {
            cb.m[g][2 * lid] = m_run[0]; cb.m[g][2 * lid + 1] = m_run[1];
            cb.l[g][2 * lid] = l_run[0]; cb.l[g][2 * lid + 1] = l_run[1];
        }
    }
    __syncthreads();
    if (!live || w != 0) return;
    float w0[2], w1[2], mc[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float m1 = cb.m[g][2 * lid + j], l1 = cb.l[g][2 * lid + j];
        mc[j] = fmaxf(m_run[j], m1);
        w0[j] = l_run[j] > 0.0f ? v_ex2(m_run[j] - mc[j]) : 0.0f;
        w1[j] = l1 > 0.0f ? v_ex2(m1 - mc[j]) : 0.0f;
        l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
    }
    float* part_acc = a.scratch + (size_t) row * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int slot = kvh * a.n_chunks + span;
    float* pa = part_acc + (size_t) slot * G * HD;
#pragma unroll
    for (int n = 0; n < HD / 16; ++n) {
        pa[(2 * lid) * HD + 16 * n + gid] = fmaf(cb.acc[g][2 * lid][16 * n + gid], w1[0], acc[n][0] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n + gid] = fmaf(cb.acc[g][2 * lid + 1][16 * n + gid], w1[1], acc[n][1] * w0[1]);
        pa[(2 * lid) * HD + 16 * n + gid + 8] = fmaf(cb.acc[g][2 * lid][16 * n + gid + 8], w1[0], acc[n][2] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n + gid + 8] =
            fmaf(cb.acc[g][2 * lid + 1][16 * n + gid + 8], w1[1], acc[n][3] * w0[1]);
    }
    if (gid == 0) {
        part_m[slot * G + 2 * lid] = mc[0];
        part_m[slot * G + 2 * lid + 1] = mc[1];
        part_l[slot * G + 2 * lid] = l_run[0];
        part_l[slot * G + 2 * lid + 1] = l_run[1];
    }
}

// One query head of one row: verify_attn's chunks (one a span) in ascending order, in the log2 domain.
__global__ void __launch_bounds__(THREADS) verify_attn_merge(AttnArgs a) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[WARPS];
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, qi = blockIdx.y, d = threadIdx.x;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int n_ids = __ldg(a.steps + (size_t) qi * kStepCount + kStepWidth);
    const int nc = min(a.n_chunks, (n_ids + VSPAN - 1) / VSPAN);
    const int kvh = h / G, hl = h % G;
    float mx = -INFINITY;
    for (int c = d; c < nc; c += THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl], l = part_l[slot * G + hl];
        s_w[c] = m;
        s_l[c] = l;
        if (l > 0.0f) mx = fmaxf(mx, m);
    }
    constexpr int PRE = 36;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = j < nc ? pa[(size_t) j * cs] : 0.0f;
    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) M = fmaxf(M, s_red[w]);
    for (int c = d; c < nc; c += THREADS) s_w[c] = s_l[c] > 0.0f ? v_ex2(s_w[c] - M) : 0.0f;
    __syncthreads();
    float L = 0.0f, acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w == 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    for (int c = PRE; c < nc; ++c) {
        const float w = s_w[c];
        if (w == 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }
    const int n_head = a.n_kv_heads * G;
    const float o = L > 0.0f ? acc / L : 0.0f;
    a.attn[((size_t) qi * n_head + h) * HD + d] = o;
    if (a.attn_gated != nullptr) {
        const float raw = a.q_full[((size_t) qi * n_head + h) * 2 * HD + HD + d];
        const float gv = gate_fast(o, raw);
        a.attn_gated[((size_t) qi * n_head + h) * HD + d] = gv;
        if (a.xq != nullptr) q8_1_store_fm(gv, static_cast<Q81Fm*>(a.xq), (((size_t) qi * n_head + h) * HD + d) / 32, d & 31);
    }
}


bool a16(const void* p) { return ((uintptr_t) p & 15) == 0; }
bool pools_ok(const QsaAttnPools& p) {
    return p.k_q != nullptr && p.v_q != nullptr && p.k_scale != nullptr && p.v_scale != nullptr &&
           p.page_table != nullptr && a16(p.k_q) && a16(p.v_q) && ((uintptr_t) p.k_scale & 7) == 0 &&
           ((uintptr_t) p.v_scale & 7) == 0;
}

int current_device(const char* who) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        granite::log::error("granite", "%s: device %d out of range", who, dev);
        std::abort();
    }
    return dev;
}
void opt_in_check(cudaError_t e, const char* who) {
    if (e != cudaSuccess) {
        granite::log::error("granite", "%s: shared-memory opt-in failed: %s", who, cudaGetErrorString(e));
        std::abort();
    }
}
std::mutex& opt_in_mutex() {
    static std::mutex m;
    return m;
}
// the dynamic shared memory opt-in of a kernel past 48 KB, once per device and size (several cards launch these
// kernels from their own threads)
template <int KIND> void opt_in(void (*kernel)(AttnArgs), size_t bytes) {
    if (bytes <= 48 * 1024) return;
    static std::atomic<size_t> cap_set[64];
    const int dev = current_device("qsa_dec_attn");
    if (bytes > cap_set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (bytes > cap_set[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes),
                         "qsa_dec_attn");
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);   // a hint
            cap_set[dev].store(bytes, std::memory_order_release);
        }
    }
}

// The launch shapes (a row's arithmetic is the same in each): a one-row call takes one row a block with six helper warps
// and all four tiles of a span staged at once; a wider call two rows a block (one sequence's whole-prefix rows share
// the tiles), one tile staged ahead.
constexpr int VNW_ONE = 8, VSTG_ONE = 4;
constexpr int VRP_WIDE = 2, VNW_WIDE = 2 * VRP_WIDE, VSTG_WIDE = 1;
void verify_attn_launch(AttnArgs a, int n_rows, cudaStream_t st, void* merge_after) {
    a.n_chunks = v_spans(a.cap);
    const dim3 grid((unsigned) v_spans(a.cap), (unsigned) a.n_kv_heads, (unsigned) n_rows);
    if (n_rows == 1) {
        constexpr auto k = verify_attn<1, VNW_ONE, VSTG_ONE>;
        constexpr size_t bytes = sizeof(VSmem<VSTG_ONE>);
        opt_in<1>(k, bytes);
        launch_pdl(k, grid, dim3(32 * VNW_ONE), bytes, st, a);
    } else {
        constexpr auto k = verify_attn<VRP_WIDE, VNW_WIDE, VSTG_WIDE>;
        constexpr size_t bytes = sizeof(VSmem<VSTG_WIDE>);
        opt_in<2>(k, bytes);
        launch_pdl(k, grid, dim3(32 * VNW_WIDE), bytes, st, a);
    }
    if (merge_after != nullptr) cudaStreamWaitEvent(st, (cudaEvent_t) merge_after, 0);
    const size_t mbytes = (size_t) 2 * a.n_chunks * sizeof(float);
    opt_in<3>(verify_attn_merge, mbytes);
    launch_pdl(verify_attn_merge, dim3((unsigned) (a.n_kv_heads * G), (unsigned) n_rows), dim3(THREADS), mbytes, st, a);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        granite::log::error("granite", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    // the most chunks of any reader of this scratch: the draft kernel's (at most one per CHUNK cells) or
    // verify_attn's spans, counted twice per 128 cells
    const int64_t c64 = (cap + CHUNK - 1) / CHUNK, c128 = 2 * ((cap + 127) / 128);
    const int64_t chunks = c64 > c128 ? c64 : c128;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s) {
    return qsa_is_model_shape(s) && pools_ok(pools);
}

void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                  const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full,
                  float* attn_gated, void* xq, void* merge_after) {
    if (n_q <= 0) return;
    if (!qsa_dec_attn_supported(pools, s) || cap <= 0 || !scratch || !ids || !steps || n_q > 65535) {
        granite::log::error("granite", "qsa_dec_attn: unsupported geometry, pools or buffers");
        std::exit(1);
    }
    AttnArgs a;
    a.q = q; a.p = pools; a.ids = ids; a.steps = steps;
    a.n_kv_heads = (int) s.n_head_kv; a.page_size = (int) s.page_size;
    a.cap = (int) cap;
    a.stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    a.scale = 1.0f / sqrtf((float) HD);
    a.scratch = scratch; a.attn = attn;
    a.q_full = attn_gated != nullptr ? q_full : nullptr;
    a.attn_gated = q_full != nullptr ? attn_gated : nullptr;
    a.xq = a.attn_gated != nullptr ? xq : nullptr;
    cudaStream_t st = (cudaStream_t) stream;
    if (n_q == 1 && cap >= 8192) {   // the draft layer's wide window (verify's cap is a few thousand cells)
        a.n_chunks = max_draft_chunks(cap);
        constexpr size_t bytes = sizeof(DSmem);
        opt_in<4>(draft_attn_chunk, bytes);
        launch_pdl(draft_attn_chunk, dim3((unsigned) a.n_chunks, (unsigned) s.n_head_kv, 1u), dim3(DTHREADS), bytes,
                   st, a);
        const size_t mbytes = (size_t) (2 * a.n_chunks + WARPS) * sizeof(float);
        if (merge_after != nullptr) cudaStreamWaitEvent(st, (cudaEvent_t) merge_after, 0);
        opt_in<5>(draft_merge, mbytes);
        launch_pdl(draft_merge, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
    } else {
        a.n_rows = (int) n_q;
        verify_attn_launch(a, (int) n_q, st, merge_after);
    }
    check("qsa_dec_attn");
}

}  // namespace granite::models::qwen4exp::kernels
