// src/kernels/cuda/gqa_attn.cu - see include/granite/kernels/gqa_attn.hpp.
#include "granite/kernels/gqa_attn.hpp"
#include "granite/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <type_traits>
#include "granite/log.hpp"

namespace granite::kernels {
namespace {

constexpr int GMAX = 8;               // query heads per KV head
constexpr int CHUNK = 32;             // cells per chunk
constexpr int kSplits = 64;           // a row's blocks per KV head (its chunks dealt round robin)
constexpr float kNeg = -1e30f;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { granite::log::error("granite", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Row t of a window sees positions [lo_t, hi_t): hi_t = pos0 + t + 1 (causal) or `hi`, lo_t = pos0 + t - window + 1
// (pos0 - window + 1 for every row of a block's shared window), and no lo_t lies before `from`, the first position the
// cache holds; position p sits in cache cell p % cap.  Cells are split in CHUNK-position chunks from chunk `base`; block
// b of a row takes chunks b, b + gx, ... (gx from the capacity alone) and folds them in order, so a row's sums depend on
// its own range only, never on the window's rows.
struct Range {
    int64_t pos0 = 0, hi = 0, window = 0, cap = 0, from = 0;
    int causal = 0, base = 0, block = 0;
};
__device__ __forceinline__ int64_t row_hi(const Range& r, int t) { return r.causal ? r.pos0 + t + 1 : r.hi; }
__device__ __forceinline__ int64_t row_lo(const Range& r, int t) {
    return max(r.from, r.pos0 + (r.block ? 0 : t) - r.window + 1);
}

// Block (query head, row t), one thread per dim: the row's splits merged in order.  Splits past the row's last chunk
// saw no cell of it ({max kNeg, sum 0, zeros}: every term they add is an exact zero), so the merge stops at the last
// split that holds one of its cells; the sums and their order are those of the full loop.
template <int HD>
__global__ void __launch_bounds__(HD) window_merge_kernel(const float* part, int n_head, int gx, float* out, const Range r) {
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const float* p = part + ((int64_t) t * n_head + h) * gx * (HD + 2);
    const int64_t chunks = (row_hi(r, t) + CHUNK - 1) / CHUNK - r.base;   // the row's chunks from the first split's
    const int used = (int) max((int64_t) 1, min((int64_t) gx, chunks));
    float m = kNeg;
    for (int b = 0; b < used; ++b) m = fmaxf(m, p[(int64_t) b * (HD + 2)]);
    float l = 0.0f, a = 0.0f;
    for (int b = 0; b < used; ++b) {
        const float* pb = p + (int64_t) b * (HD + 2);
        const float w = exp2f(pb[0] - m);
        l = fmaf(pb[1], w, l);
        a = fmaf(pb[2 + d], w, a);
    }
    out[((int64_t) t * n_head + h) * HD + d] = a / l;
}

// the splits a row's chunks go to: from the capacity's chunks alone
int window_splits(int64_t n_chunks) { return (int) std::max<int64_t>(1, std::min<int64_t>(kSplits, n_chunks)); }

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x2_t(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}

// Block (split b, KV head, 16 query rows): the rows are the window's (row, head) pairs of the KV group, m = t G + h.  Its
// chunks b, b + gx, ... of CHUNK cells: K and V decoded to fp16 in shared memory, S = Q K^T on mma m16n8k16 (fp16 in,
// fp32 accumulate), an online softmax per row over its cells, O = O alpha + P V (P in fp16) on mma; the rows' partials
// {max, sum, O} go to the merge.  Every row's arithmetic is its own (mma columns and rows never meet), the chunks follow
// positions and the splits the capacity, so a row's bits are the same at any window width.
template <int HD, bool I8>
// (launched through launch_pdl: q and the cache come from the kernels before, read after pdl_wait, so not __restrict__)
__global__ void __launch_bounds__(128) window_mma_kernel(const float* q, const __half* kc, const __half* vc, const KvInt8 q8, int n_head,
                                                         int n_kv, const Range r, int T, int n_chunks, float scale, float* part) {
    constexpr int LD = HD + 8;          // padded rows (halves): ldmatrix without bank conflicts
    constexpr int NT = HD / 32;         // P V: a warp's 8-dim tiles
    __shared__ __align__(16) __half qs[16][LD];
    __shared__ __align__(16) __half ks[CHUNK][LD];
    __shared__ __align__(16) __half vs[CHUNK][LD];
    __shared__ float ss[16][CHUNK + 1];
    __shared__ __align__(16) __half ps[16][CHUNK + 8];
    __shared__ float rm[16], rl[16], ra[16];
    __shared__ int64_t rlo[16], rhi[16];
    pdl_launch_dependents();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int kvh = blockIdx.y, gx = gridDim.x, G = n_head / n_kv;
    const int M = T * G, m0 = (int) blockIdx.z * 16;
    // the chunk's cells [from, to) of K and V as fp16 (int8: code x scale), zero past the last row's cells
    const auto load_kv = [&](int64_t c0, int64_t hi_max, int from, int to) {
        const int64_t cell0 = c0 % r.cap;
        for (int idx = tid; idx < CHUNK * HD / 8; idx += 128) {
            const int cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            if (cell < from || cell >= to) continue;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if (c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const int64_t row = ce * n_kv + kvh;
                if (q8.k) {
                    const float sk = __half2float(__ushort_as_half(q8.ks[row * (HD / 64) + d8 / 64]));
                    const float sv = __half2float(__ushort_as_half(q8.vs[row * (HD / 64) + d8 / 64]));
                    int8_t kb[8], vb[8];
                    *reinterpret_cast<int2*>(kb) = *reinterpret_cast<const int2*>(q8.k + row * HD + d8);
                    *reinterpret_cast<int2*>(vb) = *reinterpret_cast<const int2*>(q8.v + row * HD + d8);
                    __half2 kh[4], vh[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        kh[e] = __floats2half2_rn((float) kb[2 * e] * sk, (float) kb[2 * e + 1] * sk);
                        vh[e] = __floats2half2_rn((float) vb[2 * e] * sv, (float) vb[2 * e + 1] * sv);
                    }
                    kw = *reinterpret_cast<uint4*>(kh);
                    vw = *reinterpret_cast<uint4*>(vh);
                } else {
                    kw = *reinterpret_cast<const uint4*>(kc + row * HD + d8);
                    vw = *reinterpret_cast<const uint4*>(vc + row * HD + d8);
                }
            }
            *reinterpret_cast<uint4*>(&ks[cell][d8]) = kw;
            *reinterpret_cast<uint4*>(&vs[cell][d8]) = vw;
        }
    };
    // the next chunk's cells are fetched into registers while this one is computed (the same values, the same order of
    // arithmetic: only when the loads are issued changes); an int8 cache's codes take the first two words
    constexpr int NI = CHUNK * HD / 8 / 128;
    using Word = std::conditional_t<I8, uint2, uint4>;
    Word pk[NI], pv[NI];
    uint16_t psk[NI], psv[NI];
    unsigned pmask = 0;
    const auto fetch = [&](int64_t c0, int64_t hi_max) {
        const int64_t cell0 = c0 % r.cap;
        pmask = 0;
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            if (c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const int64_t row = ce * n_kv + kvh;
                if constexpr (I8) {
                    psk[j] = q8.ks[row * (HD / 64) + d8 / 64];
                    psv[j] = q8.vs[row * (HD / 64) + d8 / 64];
                    pk[j] = *reinterpret_cast<const uint2*>(q8.k + row * HD + d8);
                    pv[j] = *reinterpret_cast<const uint2*>(q8.v + row * HD + d8);
                } else {
                    pk[j] = *reinterpret_cast<const uint4*>(kc + row * HD + d8);
                    pv[j] = *reinterpret_cast<const uint4*>(vc + row * HD + d8);
                }
                pmask |= 1u << j;
            }
        }
    };
    const auto commit = [&]() {
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if ((pmask >> j) & 1u) {
                if constexpr (I8) {
                    const float sk = __half2float(__ushort_as_half(psk[j]));
                    const float sv = __half2float(__ushort_as_half(psv[j]));
                    int8_t kb[8], vb[8];
                    *reinterpret_cast<uint2*>(kb) = pk[j];
                    *reinterpret_cast<uint2*>(vb) = pv[j];
                    __half2 kh[4], vh[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        kh[e] = __floats2half2_rn((float) kb[2 * e] * sk, (float) kb[2 * e + 1] * sk);
                        vh[e] = __floats2half2_rn((float) vb[2 * e] * sv, (float) vb[2 * e + 1] * sv);
                    }
                    kw = *reinterpret_cast<uint4*>(kh);
                    vw = *reinterpret_cast<uint4*>(vh);
                } else {
                    kw = pk[j];
                    vw = pv[j];
                }
            }
            *reinterpret_cast<uint4*>(&ks[cell][d8]) = kw;
            *reinterpret_cast<uint4*>(&vs[cell][d8]) = vw;
        }
    };
    bool staged = false;
    // before the wait: the rows' ranges and, of the block's first chunk, the cells below the window's first position,
    // which earlier windows wrote; the window's own cells and the queries come after it
    if (tid < 16) {
        const int m = m0 + tid;
        rlo[tid] = m < M ? row_lo(r, m / G) : 0;
        rhi[tid] = m < M ? row_hi(r, m / G) : 0;
        rm[tid] = kNeg;
        rl[tid] = 0.0f;
    }
    __syncthreads();
    int64_t hi_max = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) hi_max = max(hi_max, rhi[i]);
    const int64_t first_c0 = (int64_t) (r.base + blockIdx.x) * CHUNK;
    // cells from the window's first position on are this window's (written just before)
    const int pre = (int) max((int64_t) 0, min((int64_t) CHUNK, r.pos0 - first_c0));
    if ((int) blockIdx.x < n_chunks && first_c0 < hi_max && pre > 0) load_kv(first_c0, hi_max, 0, pre);
    pdl_wait();
    for (int idx = tid; idx < 16 * HD; idx += 128) {
        const int i = idx / HD, d = idx - i * HD, m = m0 + i;
        const float v = m < M ? q[((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d] * scale : 0.0f;
        qs[i][d] = __float2half_rn(v);
    }
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    for (int chunk = blockIdx.x; chunk < n_chunks; chunk += gx) {
        const int64_t c0 = (int64_t) (r.base + chunk) * CHUNK;
        if (c0 >= hi_max) break;   // past every row's cells
        if (staged) commit();
        else load_kv(c0, hi_max, chunk == (int) blockIdx.x ? pre : 0, CHUNK);   // the first chunk's earlier cells are in
        staged = false;
        __syncthreads();
        if (chunk + gx < n_chunks) {   // the chunk after this one, in flight while this one is computed
            const int64_t c02 = (int64_t) (r.base + chunk + gx) * CHUNK;
            if (c02 < hi_max) {
                fetch(c02, hi_max);
                staged = true;
            }
        }
        // S = Q K^T: warp w the cells 8w .. 8w + 7
        for (int nc = warp; nc < CHUNK / 8; nc += 4) {
            float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < HD; k += 16) {
                unsigned a0, a1, a2, a3, b0, b1;
                ldsm_x4(a0, a1, a2, a3, &qs[lane & 15][k + (lane >> 4) * 8]);
                ldsm_x2(b0, b1, &ks[nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                mma16816(s4, a0, a1, a2, a3, b0, b1);
            }
            ss[g][nc * 8 + 2 * c] = s4[0];
            ss[g][nc * 8 + 2 * c + 1] = s4[1];
            ss[g + 8][nc * 8 + 2 * c] = s4[2];
            ss[g + 8][nc * 8 + 2 * c + 1] = s4[3];
        }
        __syncthreads();
        // each row: the chunk's max over its cells, p = exp2(s - max') there (0 elsewhere), the running {max, sum}
        for (int i = warp; i < 16; i += 4) {
            float pv[CHUNK / 32], mx = kNeg;
#pragma unroll
            for (int u = 0; u < CHUNK / 32; ++u) {
                const int cc = lane + 32 * u;
                const int64_t pos = c0 + cc;
                pv[u] = pos >= rlo[i] && pos < rhi[i] ? ss[i][cc] : -INFINITY;
                mx = fmaxf(mx, pv[u]);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mold = rm[i], mnew = fmaxf(mold, mx);
            float l = 0.0f;
#pragma unroll
            for (int u = 0; u < CHUNK / 32; ++u) {
                const float p = pv[u] == -INFINITY ? 0.0f : exp2f(pv[u] - mnew);
                ps[i][lane + 32 * u] = __float2half_rn(p);
                l += p;
            }
            l = warp_sum(l);
            if (lane == 0) {
                const float alpha = exp2f(mold - mnew);
                ra[i] = alpha;
                rl[i] = fmaf(rl[i], alpha, l);
                rm[i] = mnew;
            }
        }
        __syncthreads();
        // O = O alpha + P V: warp w the dims w HD / 4 ..
        {
            const float ag = ra[g], ag8 = ra[g + 8];
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc[n][0] *= ag;
                acc[n][1] *= ag;
                acc[n][2] *= ag8;
                acc[n][3] *= ag8;
            }
#pragma unroll
            for (int kk = 0; kk < CHUNK; kk += 16) {
                unsigned a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3, &ps[lane & 15][kk + (lane >> 4) * 8]);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    unsigned b0, b1;
                    ldsm_x2_t(b0, b1, &vs[kk + (lane & 15)][warp * (HD / 4) + n * 8]);
                    mma16816(acc[n], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();   // the shared tiles are free for the next chunk
    }
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int i = g + 8 * hr, m = m0 + i;
        if (m >= M) continue;
        float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + blockIdx.x) * (HD + 2);
        if (warp == 0 && c == 0) {
            out[0] = rm[i];
            out[1] = rl[i];
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int d = warp * (HD / 4) + n * 8 + 2 * c;
            out[2 + d] = acc[n][2 * hr];
            out[3 + d] = acc[n][2 * hr + 1];
        }
    }
}

template <int HD>
void launch_window(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, KvInt8 q8, int n_head, int n_kv,
                   const Range& r, int T, float* scratch, int n_chunks, float* out, cudaStream_t s) {
    const float scale = 1.4426950408889634f / sqrtf((float) HD);
    const int gx = window_splits(n_chunks);
    const dim3 grid((unsigned) gx, (unsigned) n_kv, (unsigned) (T * (n_head / n_kv) + 15) / 16);
    const auto *kc = (const __half*) k_cache, *vc = (const __half*) v_cache;
    if (q8.k) launch_pdl(window_mma_kernel<HD, true>, grid, dim3(128), 0, s, q, kc, vc, q8, n_head, n_kv, r, T, n_chunks, scale, scratch);
    else launch_pdl(window_mma_kernel<HD, false>, grid, dim3(128), 0, s, q, kc, vc, q8, n_head, n_kv, r, T, n_chunks, scale, scratch);
    check("gqa window attention");
    launch_pdl(window_merge_kernel<HD>, dim3((unsigned) n_head, (unsigned) T), dim3(HD), 0, s, (const float*) scratch, n_head, gx,
               out, r);
    check("gqa window attention/merge");
}

}  // namespace

size_t gqa_decode_scratch_floats(int64_t max_cells, int T, int n_head, int head_dim) {
    const int64_t chunks = (max_cells + CHUNK - 1) / CHUNK + 1;
    return (size_t) T * n_head * window_splits(chunks) * (head_dim + 2);
}

void gqa_window_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv, int head_dim,
                     int64_t pos0, int T, int64_t hi, int64_t window, int64_t cap, float* scratch, int64_t scratch_cells,
                     float* out, void* stream, bool block, KvInt8 q8, bool causal, int64_t from) {
    if (T < 1 || T > kGqaMaxWindow || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX || window <= 0 ||
        (head_dim != 128 && head_dim != 256) || from < 0 || pos0 < from || hi < pos0 + T || cap < CHUNK) {   // a chunk wraps once
        granite::log::error("granite", "gqa_window_attn: invalid arguments");
        std::exit(1);
    }
    Range r;
    r.pos0 = pos0;
    r.hi = hi;
    r.window = window;
    r.cap = cap;
    r.from = from;
    r.causal = causal ? 1 : 0;
    r.block = block && !causal ? 1 : 0;
    const int64_t lo = std::max(from, pos0 - window + 1);
    r.base = (int) (lo / CHUNK);
    const int used = (int) ((hi + CHUNK - 1) / CHUNK) - r.base;
    const int n_chunks = (int) ((scratch_cells + CHUNK - 1) / CHUNK) + 1;
    if (used > n_chunks) {
        granite::log::error("granite", "gqa_window_attn: the window passes its scratch");
        std::exit(1);
    }
    const auto launch = head_dim == 128 ? launch_window<128> : launch_window<256>;
    launch(q, k_cache, v_cache, q8, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream);
}

}  // namespace granite::kernels
