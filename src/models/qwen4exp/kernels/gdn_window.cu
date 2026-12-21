// src/models/qwen4exp/kernels/gdn_window.cu - see include/granite/models/qwen4exp/kernels/gdn_window.hpp: the recurrence stage.
//
// Not a fast-math file.  The q8_1 of the norm's output is native_quantize_q8_1's (a fast-math file), its two divisions
// written as the instruction that file compiles them to, so the out projection reads the same blocks either way.
//
// Four blocks per value head; block `rank` owns state columns [32 rank, 32 rank + 32), thread (warp rg, lane c) the
// rows [32 rg, 32 rg + 32) of column 32 rank + c, as the commit splits them (gdn_commit.cuh).  Each column's sums are
// four 32-row fmaf chains added in row-group order.  Every block of a head computes the head's gates and its key head's
// conv and L2 norm itself (no cross-block exchange); the state and every constant are loaded before the grid
// dependency wait (the window never writes the state).
#include "granite/models/qwen4exp/kernels/gdn_window.hpp"
#include "granite/kernels/pdl.hpp"
#include "granite/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include "granite/log.hpp"

namespace granite::models::qwen4exp::kernels {
namespace {

using granite::kernels::launch_pdl;
using granite::kernels::pdl_launch_dependents;
using granite::kernels::pdl_wait;
using granite::kernels::q8_1_ds;
using granite::kernels::q8_1_finite;

constexpr int S = 128;   // state size
constexpr int RG = 4;    // row groups
constexpr int RPG = S / RG;

struct Q81 {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// q8_1_quant with native_mmvq.cu's division
__device__ __forceinline__ int8_t q8_1_quant_fm(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(div_approx_ftz(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// conv1d over [hist(3) | x_0 .. x_t] of one channel (xv[t] = its raw projection of token t), then SiLU
template<int MAXT>
__device__ __forceinline__ float conv_silu(const float (&hist)[3], const float (&w)[4], const float (&xv)[MAXT], int t) {
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;
        win[j] = src < 3 ? hist[src] : xv[src - 3];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = xv[t];
    float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + x * w[3];
    return sum / (1.0f + __expf(-sum));
}

// NJ: uint4 of bf16 per lane in an alpha/beta row (its width / 256).  Every window width keeps kDecMaxT rows.
template<int NJ>
struct RecSmem {
    float qn[kDecMaxT][S], kn[kDecMaxT][S];
    float v[kDecMaxT][32];
    float red_kv[RG][32], red_o[RG][32];
    float part[2][kDecMaxT][RG];   // the q/k L2 partials
    float g[kDecMaxT], b[kDecMaxT];
    uint4 wab[2][32 * NJ];         // the head's alpha and beta rows
};

// alpha and beta of value head `head` for token t: two sums side by side over one read of the token's activations,
// one warp.  The rows' weights are in shared memory.
template<int NJ>
__device__ __forceinline__ void ab_pair(const DecRecArgs& a, const uint4 (&w_sm)[2][32 * NJ], int t, int lane, float dt,
                                        float sa, float& alpha, float& beta) {
    const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * a.n_embd);
    float u = 0.0f, v = 0.0f;
#pragma unroll
    for (int q = 0; q < NJ; ++q) {
        const int j = lane + 32 * q;
        const float4 xa = xt[2 * j], xb = xt[2 * j + 1];
        const uint4 w = w_sm[0][j], z = w_sm[1][j];
        u = fmaf(__uint_as_float(w.x << 16), xa.x, u); u = fmaf(__uint_as_float(w.x & 0xffff0000u), xa.y, u);
        u = fmaf(__uint_as_float(w.y << 16), xa.z, u); u = fmaf(__uint_as_float(w.y & 0xffff0000u), xa.w, u);
        u = fmaf(__uint_as_float(w.z << 16), xb.x, u); u = fmaf(__uint_as_float(w.z & 0xffff0000u), xb.y, u);
        u = fmaf(__uint_as_float(w.w << 16), xb.z, u); u = fmaf(__uint_as_float(w.w & 0xffff0000u), xb.w, u);
        v = fmaf(__uint_as_float(z.x << 16), xa.x, v); v = fmaf(__uint_as_float(z.x & 0xffff0000u), xa.y, v);
        v = fmaf(__uint_as_float(z.y << 16), xa.z, v); v = fmaf(__uint_as_float(z.y & 0xffff0000u), xa.w, v);
        v = fmaf(__uint_as_float(z.z << 16), xb.x, v); v = fmaf(__uint_as_float(z.z & 0xffff0000u), xb.y, v);
        v = fmaf(__uint_as_float(z.w << 16), xb.z, v); v = fmaf(__uint_as_float(z.w & 0xffff0000u), xb.w, v);
    }
    for (int o = 16; o > 0; o >>= 1) {
        u += __shfl_xor_sync(0xffffffffu, u, o);
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    beta = 1.0f / (1.0f + __expf(-v));
    const float g = u + dt;
    const float sp = g > 20.0f ? g : log1pf(__expf(g));
    alpha = sp * sa;
}

// The gated RMS norm of one lane's value (ss: the head's sum of squares) and the q8_1 of its 32-value block.
__device__ __forceinline__ void norm_q8(const DecRecArgs& a, int t, int head, int rank, int lane, float oc, float ss,
                                        float gam, float z) {
    const int value_dim = S * a.h_v, col = rank * 32 + lane;
    const float scale = rsqrtf(ss / (float) S + a.eps);
    const float act = 1.0f / (1.0f + __expf(-z));
    const float yv = oc * scale * gam * act;
    if (a.y) a.y[(size_t) t * value_dim + head * S + col] = yv;
    float amax = fabsf(yv), sum = yv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 32));
        sum += __shfl_xor_sync(0xffffffffu, sum, o, 32);
    }
    const float d = q8_1_finite(div_approx_ftz(amax, 127.0f));
    Q81* blk = reinterpret_cast<Q81*>(a.yq) + (size_t) t * (value_dim / 32) + head * (S / 32) + rank;
    blk->qs[lane] = q8_1_quant_fm(yv, d, amax);
    if (lane == 0) blk->ds = q8_1_ds(d, sum);
}

// sum of squares over the warp's 32 values
__device__ __forceinline__ float sq32(float v) {
    float q = v * v;
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    return q;
}

// One block of value head `head`: columns [32 rank, 32 rank + 32) of its state.  The head's raw output goes to a.o.
template<int MAXT, int NJ>
__device__ __forceinline__ void rec_split_block(const DecRecArgs& a, int T, int head, int rank, RecSmem<NJ>& sm) {
    const int rg = threadIdx.x / 32, lane = threadIdx.x % 32, tid = threadIdx.x;
    const int col = rank * 32 + lane;
    const int qh = head % a.h_k;
    const int qk = S * a.h_k, value_dim = S * a.h_v, C = a.C;
    // ---- constants (the state too: only a one-row single_in_place window writes it, at its end, each block its own slice)
    float s[RPG];
    const float* base = a.state + ((size_t) (rg * RPG) * a.h_v + head) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    const float* hist = a.state + (size_t) S * a.h_v * S;
    const int cq = qh * S + tid, ck = qk + qh * S + tid, cv = 2 * qk + head * S + col;
    float wq[4], wk[4], wv[4], hq[3], hk[3], hv[3];
#pragma unroll
    for (int j = 0; j < 4; ++j) { wq[j] = a.conv_w[cq * 4 + j]; wk[j] = a.conv_w[ck * 4 + j]; wv[j] = a.conv_w[cv * 4 + j]; }
#pragma unroll
    for (int j = 0; j < 3; ++j) { hq[j] = hist[cq * 3 + j]; hk[j] = hist[ck * 3 + j]; hv[j] = hist[cv * 3 + j]; }
    for (int i = tid; i < 2 * 32 * NJ; i += S) {   // the alpha/beta rows into shared memory
        const int r = i / (32 * NJ), k = i % (32 * NJ);
        const uint4* src = reinterpret_cast<const uint4*>((r ? a.w_beta : a.w_alpha) + (size_t) head * a.n_embd) + k;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t) __cvta_generic_to_shared(&sm.wab[r][k])),
                     "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_launch_dependents();
    // alpha and beta read only the block input and constants, a token per warp
    {
        const float dt = a.dt[head], sa = a.ssm_a[head];
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        for (int t = rg; t < T; t += RG) {
            float al, be;
            ab_pair<NJ>(a, sm.wab, t, lane, dt, sa, al, be);
            if (lane == 0) { sm.g[t] = al; sm.b[t] = be; }
        }
    }
    pdl_wait();

    // ---- every load of the projections' outputs, issued together
    float xq[MAXT], xk[MAXT], xv[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        xq[t] = t < T ? a.qkv[(size_t) t * C + cq] : 0.0f;
        xk[t] = t < T ? a.qkv[(size_t) t * C + ck] : 0.0f;
        xv[t] = t < T && rg == 1 ? a.qkv[(size_t) t * C + cv] : 0.0f;
    }

    // ---- conv + SiLU of the key head's q and k channels (L2-normalized) and of the block's v columns
    float yq[MAXT], yk[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) break;
        yq[t] = conv_silu<MAXT>(hq, wq, xq, t);
        yk[t] = conv_silu<MAXT>(hk, wk, xk, t);
        float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
            sk += __shfl_xor_sync(0xffffffffu, sk, o);
        }
        if (lane == 0) { sm.part[0][t][rg] = sq; sm.part[1][t][rg] = sk; }
        if (rg == 1) {
            const float yv = conv_silu<MAXT>(hv, wv, xv, t);
            sm.v[t][lane] = yv;
            a.h[(size_t) t * C + cv] = yv;
        }
    }
    __syncthreads();
    const bool write_qk = rank == 0 && head < a.h_k;   // one block writes each key head's h
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) break;
        const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
        const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
        yq[t] *= rsqrtf(ssq + a.eps);
        yk[t] *= rsqrtf(ssk + a.eps);
        sm.qn[t][tid] = yq[t];
        sm.kn[t][tid] = yk[t];
        if (write_qk) {
            a.h[(size_t) t * C + cq] = yq[t];
            a.h[(size_t) t * C + ck] = yk[t];
        }
    }
    if (tid < T) {   // the gates, for the commit
        if (rank == 0) a.gate[(size_t) tid * a.h_v + head] = sm.g[tid];
        if (rank == 1) a.beta[(size_t) tid * a.h_v + head] = sm.b[tid];
    }
    __syncthreads();

    // ---- the recurrence: per row, kv = S^T k, delta = (v - g kv) beta, S <- g S + k delta, o = S^T q / sqrt(S)
    for (int t = 0; t < T; ++t) {
        const float g = __expf(sm.g[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sm.kn[t][rg * RPG + r], kv);
        sm.red_kv[rg][lane] = kv;
        __syncthreads();
        const float kv_col = sm.red_kv[0][lane] + sm.red_kv[1][lane] + sm.red_kv[2][lane] + sm.red_kv[3][lane];
        const float delta = (sm.v[t][lane] - g * kv_col) * sm.b[t];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sm.kn[t][rg * RPG + r] * delta);
            o = fmaf(s[r], sm.qn[t][rg * RPG + r], o);
        }
        sm.red_o[rg][lane] = o;
        __syncthreads();
        if (rg == 0)
            a.o[(size_t) t * value_dim + head * S + col] =
                (sm.red_o[0][lane] + sm.red_o[1][lane] + sm.red_o[2][lane] + sm.red_o[3][lane]) * rsqrtf((float) S);
    }
    if (a.single_in_place && T == 1) {   // this block's slice of the state after the row, where it was read
        float* sb = const_cast<float*>(base);
#pragma unroll
        for (int r = 0; r < RPG; ++r) sb[r * row_stride] = s[r];
    }
}

template<int MAXT, int NJ>
__global__ void __launch_bounds__(S) rec_split_kernel(const DecRecArgs a, int T) {
    __shared__ RecSmem<NJ> sm;
    rec_split_block<MAXT, NJ>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm);
}

// alpha and beta of every (row, value head) of a window, ab_pair's sums: a block a head, a warp a row
template<int NJ>
__global__ void __launch_bounds__(128) gates_kernel(const DecRecArgs a, int n_tok, float* gates) {
    __shared__ uint4 wab[2][32 * NJ];
    const int gh = blockIdx.x, lane = threadIdx.x % 32, t = blockIdx.y * 4 + threadIdx.x / 32;
    for (int i = threadIdx.x; i < 2 * 32 * NJ; i += 128) {
        const int r = i / (32 * NJ), k = i % (32 * NJ);
        wab[r][k] = reinterpret_cast<const uint4*>((r ? a.w_beta : a.w_alpha) + (size_t) gh * a.n_embd)[k];
    }
    const float dt = a.dt[gh], sa = a.ssm_a[gh];
    pdl_wait();
    __syncthreads();
    if (t >= n_tok) return;
    float al, be;
    ab_pair<NJ>(a, wab, t, lane, dt, sa, al, be);
    if (lane == 0) { gates[(size_t) t * a.h_v + gh] = al; gates[((size_t) n_tok + t) * a.h_v + gh] = be; }
}

// one warp per (token, value head): the head's four 32-value sums of squares in column-group order, then norm_q8 per
// group
__global__ void __launch_bounds__(128) rec_norm_kernel(const DecRecArgs a, int T) {
    pdl_launch_dependents();
    pdl_wait();
    const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (w >= T * a.h_v) return;
    const int t = w / a.h_v, head = w % a.h_v;
    const size_t base = (size_t) t * S * a.h_v + head * S + lane;
    float oc[4], q[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) oc[r] = a.o[base + 32 * r];
#pragma unroll
    for (int r = 0; r < 4; ++r) q[r] = sq32(oc[r]);
    const float ss = q[0] + q[1] + q[2] + q[3];
#pragma unroll
    for (int r = 0; r < 4; ++r) norm_q8(a, t, head, r, lane, oc[r], ss, a.gamma[32 * r + lane], a.z[base + 32 * r]);
}

// The one block width built: NJ = n_embd / 256.
constexpr int kNj = 8;

}  // namespace

bool dec_gdn_rec_supported(int n_embd) { return n_embd == 256 * kNj; }

static bool valid_heads(const DecRecArgs& a) {
    return a.h_k > 0 && a.h_v % a.h_k == 0 && a.C == (2 * a.h_k + a.h_v) * S;
}

void dec_gdn_gates(const DecRecArgs& a, int n_tok, float* gates, void* stream) {
    if (n_tok < 1 || n_tok > kDecBatchRows || !gates || !dec_gdn_rec_supported(a.n_embd) || a.h_v < 1) {
        granite::log::error("granite", "dec_gdn_gates: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) a.h_v, (unsigned) ((n_tok + 3) / 4));
    launch_pdl(gates_kernel<kNj>, grid, dim3(128), 0, (cudaStream_t) stream, a, n_tok, gates);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { granite::log::error("granite", "dec_gdn_gates: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > kDecMaxT || !dec_gdn_rec_supported(a.n_embd) || !valid_heads(a) || !a.o) {
        granite::log::error("granite", "dec_gdn_rec_split: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (a.h_v * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok <= 2) launch_pdl(rec_split_kernel<2, kNj>, grid, block, 0, s, a, n_tok);
    else if (n_tok <= 4) launch_pdl(rec_split_kernel<4, kNj>, grid, block, 0, s, a, n_tok);
    else launch_pdl(rec_split_kernel<8, kNj>, grid, block, 0, s, a, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { granite::log::error("granite", "dec_gdn_rec_split: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > kDecBatchRows || a.h_v < 1 || !a.o || !a.z || !a.gamma || !a.yq) {
        granite::log::error("granite", "dec_gdn_rec_norm: invalid arguments");
        std::exit(1);
    }
    const unsigned blocks = (unsigned) ((n_tok * a.h_v + 3) / 4);
    launch_pdl(rec_norm_kernel, dim3(blocks), dim3(128), 0, (cudaStream_t) stream, a, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { granite::log::error("granite", "dec_gdn_rec_norm: %s", cudaGetErrorString(e)); std::exit(1); }
}

}  // namespace granite::models::qwen4exp::kernels
