// src/models/qwen4exp/kernels/qsa_dec_fused.cu - the QSA decode layer's K/V and query post-processing for a window's
// rows (qsa_dec_fused.hpp), each launch the arithmetic of the separate kernels it replaces.
#include "granite/models/qwen4exp/kernels/qsa_dec_fused.hpp"

#include "granite/kernels/f16_bits.hpp"
#include "granite/log.hpp"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

namespace granite::models::qwen4exp::kernels {
namespace {

using granite::kernels::f16_from_f32;
using granite::kernels::f32_from_f16;
using granite::kernels::RopeKernelArgs;
using granite::kernels::RopeScaling;
using granite::kernels::rope_scaled_angle;
using granite::kernels::rope_scaling_invalid;

constexpr int HD = kHeadDim, ID = kA3b.idx_dim, R = 4, ROT = 64, THREADS = 256;
static_assert(HD == THREADS, "a thread holds one value of an attention head");

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
// IEEE single-precision operations without flush-to-zero, as kv_q8.cu (built without fast math) emits them
__device__ __forceinline__ float abs_ieee(float x) { float y; asm("abs.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float max_ieee(float a, float b) { float y; asm("max.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float div_ieee(float a, float b) { float y; asm("div.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }

// native_qsa.cu's norm<256> for one row of n_cols <= 256 (thread d holds column d, x = 0 past n_cols): the scale
__device__ __forceinline__ float norm_scale256(float x, int d, int n_cols, float epsilon, float* sums) {
    float partial = 0.0f;
    if (d < n_cols) partial += x * x;
    partial = warp_sum(partial);
    const int lane = d % 32;
    if (lane == 0) sums[d / 32] = partial;
    __syncthreads();
    partial = lane < THREADS / 32 ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float mean = partial / n_cols;
    return rsqrtf(mean + epsilon);
}

struct RopeArgs {
    float theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale;
};

// native_rope.cu's apply on a row held in shared memory (pairs below n_rot/2 rotate in place)
__device__ __forceinline__ void rope_row(float* row, int pos, int d, const RopeArgs& ra, const int32_t* grid, int token) {
    float r0 = 0.0f, r1 = 0.0f;
    const int pair = d;
    if (pair < ROT / 2) {
        // Qwen4 interleaves 11 temporal, 11 height and 10 width pairs.
        if (grid) pos = grid[3 * token + pair % 3];
        float c, s;
        const float theta_extrap = pos * powf(ra.theta_scale, float(pair));
        rope_scaled_angle(theta_extrap, ra.freq_scale, ra.corr_low, ra.corr_high, ra.ext_factor, ra.mscale, pair, c, s);
        const float a = row[pair], b = row[pair + ROT / 2];
        r0 = a * c - b * s;
        r1 = a * s + b * c;
    }
    __syncthreads();
    if (pair < ROT / 2) {
        row[pair] = r0;
        row[pair + ROT / 2] = r1;
    }
    __syncthreads();
}

// kv_q8.cu's kv_append_q8_kernel for one row of one KV head: thread d holds value d; groups of 64 are warp pairs
__device__ __forceinline__ void append_q8_row(float x, int d, long long pos, int h, int n_kv_heads, int page_size,
                                              const int32_t* table, int8_t* codes, uint16_t* scales, float* wmax) {
    const int groups = HD / KV_Q8_GROUP, g = d / KV_Q8_GROUP, t = d % KV_Q8_GROUP;
    float a = abs_ieee(x);
    for (int o = 16; o > 0; o >>= 1) a = max_ieee(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((d & 31) == 0) wmax[d >> 5] = a;
    __syncthreads();
    const float amax = max_ieee(wmax[2 * g], wmax[2 * g + 1]);
    const uint16_t sbits = f16_from_f32(div_ieee(amax, 127.0f));
    const float sf = f32_from_f16(sbits);
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(div_ieee(x, sf));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * n_kv_heads + h) * page_size + (pos % page_size);
        codes[row * HD + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) scales[row * groups + g] = sbits;
    }
    __syncthreads();
}

// native_qsa_indexer.cu's append for one row (pos_base 0). Thread d < ID owns column d of the tail, the dead row and
// the pooled rows (it alone reads and writes them), so the loads go out first and no barrier orders them; the RoPE
// angle is taken before the norm's reduction.
__device__ __forceinline__ void indexer_append_row(const float* raw, int pos, const float* gamma, float epsilon,
                                                   float* tail, float* dead, float* pooled, int ps, int32_t* block_pos,
                                                   int max_cells, const RopeArgs& ra, float* values, float* partials,
                                                   int rope_off) {
    const int d = threadIdx.x;
    if (pos < 0 || pos >= max_cells) return;
    const int slot = pos % R;
    const bool fold = pos == 0 || slot == R - 1;       // the row completes a block (or is the first)
    float incoming = 0.0f, tl[R - 1] = {}, g = 0.0f, dd = 0.0f;
    if (d < ID) {
        incoming = raw[d];
        if (fold) {
#pragma unroll
            for (int j = 0; j < R - 1; ++j) tl[j] = tail[j * ID + d];
            g = gamma[d];
            if (pos != 0) dd = dead[d];
        }
    }
    if (d < ID) {
        incoming = __half2float(__float2half_rn(incoming));
        if (slot < R - 1) tail[slot * ID + d] = incoming;
    }
    if (!fold) return;
    const int b = pos / R;
    const int rope_pos = pos == 0 ? 0 : R * b;
    float c = 0.0f, sn = 0.0f;
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        const float theta_extrap = (pos == 0 ? 0 : rope_pos + rope_off) * powf(ra.theta_scale, float(pair));
        rope_scaled_angle(theta_extrap, ra.freq_scale, ra.corr_low, ra.corr_high, ra.ext_factor, ra.mscale, pair, c, sn);
    }
    float mean = 0.0f;
    if (d < ID) {
        float sum = pos == 0 ? incoming : tl[0];
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tl[j]);
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    float square_sum = 0.0f;
    if (d < ID) square_sum += mean * mean;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    const float scale = rsqrtf(square_sum / ID + epsilon);
    if (d < ID) values[d] = scale * mean * g;
    __syncthreads();
    if (d < ID) {
        float y = values[d];
        if (d < ROT) {
            const int pair = d % (ROT / 2);
            const float a = values[pair], z = values[pair + ROT / 2];
            y = d < ROT / 2 ? a * c - z * sn : a * sn + z * c;
        }
        pooled[std::size_t(b) * ps + d] = y;
        if (pos == 0) dead[d] = y;
        else pooled[std::size_t(b + 1) * ps + d] = dd;
        if (d == 0 && pos != 0) *block_pos = rope_pos;
    }
    __syncthreads();
}

// One block per token and KV head, followed by a block for the indexer snapshot and appends.
template <bool Split>
__device__ __forceinline__ void kv_post_dev(const QsaDecKvPost& a, int n, int n_kv, int page_size, const RopeArgs& ra,
                                            int b) {
    __shared__ float row[2 * HD];
    __shared__ float sums[32];
    const int d = threadIdx.x;
    if (b < n * n_kv) {
        const int t = b / n_kv, h = b % n_kv;
        const long long pos = (long long) __ldg(a.steps + (size_t) t * kStepCount + kStepPos);
        float* kp = a.kcur + ((size_t) t * n_kv + h) * HD;
        const float x = kp[d];
        const float scale = norm_scale256(x, d, HD, a.eps, sums);
        row[d] = scale * x * a.k_norm[d];
        __syncthreads();
        rope_row(row, a.pos_k[t * (a.pos_stride > 0 ? a.pos_stride : n_kv) + h], d, ra, a.grid, t);
        const float y = row[d];
        const float v = a.vcur[((size_t) t * n_kv + h) * HD + d];
        kp[d] = y;
        const bool prefix = Split && pos < a.hot_cells;
        const long long at = Split && !prefix ? pos - a.hot_cells : pos;
        append_q8_row(y, d, at, h, n_kv, page_size, a.page_table, prefix ? a.k_hot : a.k_q, prefix ? a.ks_hot : a.k_scale, sums);
        append_q8_row(v, d, at, h, n_kv, page_size, a.page_table, prefix ? a.v_hot : a.v_q, prefix ? a.vs_hot : a.v_scale, sums);
        return;
    }
    // the tail as it was, a thread its own column (it alone writes that column below)
    if (a.tail_snap != nullptr && d < ID)
        for (int j = 0; j < R - 1; ++j) a.tail_snap[j * ID + d] = a.tail[j * ID + d];
    for (int t = 0; t < n; ++t) {
        const int pos = __ldg(a.steps + (size_t) t * kStepCount + kStepPos);
        // the pooled key rotates at the row's K rotary position: the cell plus the window's offset
        const int rope_off =
            a.pos_k != nullptr ? __ldg(a.pos_k + (size_t) t * (a.pos_stride > 0 ? a.pos_stride : n_kv)) - pos : 0;
        indexer_append_row(a.idx_raw + (size_t) t * ID, pos, a.idx_k_norm, a.eps, a.tail, a.dead, a.pooled,
                           a.pooled_stride, a.block_pos, a.max_cells, ra, row, sums, rope_off);
        __syncthreads();
    }
}

// blocks [0, n * n_head): the query heads; then n * idx_n_head blocks: the indexer query heads
__device__ __forceinline__ void q_post_dev(const QsaDecQPost& a, int n, int n_head, int n_idx, const RopeArgs& ra, int b) {
    __shared__ float row[HD];
    __shared__ float sums[32];
    const int d = threadIdx.x;
    if (b < n * n_head) {
        const float x = a.q_full[(size_t) b * 2 * HD + d];
        const float scale = norm_scale256(x, d, HD, a.eps, sums);
        row[d] = scale * x * a.q_norm[d];
        __syncthreads();
        rope_row(row, a.pos_q[b], d, ra, a.grid, b / n_head);
        a.qcur[(size_t) b * HD + d] = row[d];
        return;
    }
    b -= n * n_head;
    float* qp = a.q_idx + (size_t) b * ID;
    const float x = d < ID ? qp[d] : 0.0f;
    const float scale = norm_scale256(x, d, ID, a.eps, sums);
    if (d < ID) row[d] = scale * x * a.idx_q_norm[d];
    __syncthreads();
    rope_row(row, a.pos_i[b], d, ra, a.grid, b / n_idx);
    if (d < ID) qp[d] = row[d];
}

template <bool Split>
__global__ void __launch_bounds__(THREADS) kv_post_kernel(QsaDecKvPost a, int n, int n_kv, int page_size, RopeArgs ra) {
    kv_post_dev<Split>(a, n, n_kv, page_size, ra, blockIdx.x + (a.part == 2 ? n * n_kv : 0));
}

__global__ void __launch_bounds__(THREADS) q_post_kernel(QsaDecQPost a, int n, int n_head, int n_idx, RopeArgs ra) {
    q_post_dev(a, n, n_head, n_idx, ra, blockIdx.x + (a.part == 2 ? n * n_head : 0));
}

RopeArgs rope_args(const RopeScaling& scaling) {
    RopeArgs ra;
    ra.theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    ra.freq_scale = k.freq_scale; ra.corr_low = k.corr_low; ra.corr_high = k.corr_high;
    ra.ext_factor = k.ext_factor; ra.mscale = k.attn_factor;
    return ra;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        granite::log::error("granite", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

bool qsa_dec_fused_supported(const QsaShapes& s) { return qsa_is_model_shape(s); }

void qsa_dec_kv_post(const QsaDecKvPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    if (!qsa_dec_fused_supported(s) || rope_scaling_invalid(scaling) != nullptr ||
        (a.part != 2 && (a.k_q == nullptr || a.v_q == nullptr || a.k_scale == nullptr || a.v_scale == nullptr)) ||
        (a.hot_cells && (a.hot_cells < 0 || a.hot_cells % s.page_size || !a.k_hot || !a.v_hot || !a.ks_hot || !a.vs_hot)) ||
        (a.idx_raw != nullptr && a.part != 1 && a.pooled_stride < s.idx_dim)) {
        granite::log::error("granite", "qsa_dec_kv_post: unsupported geometry, scaling, pools or pooled row stride");
        std::exit(1);
    }
    const RopeArgs ra = rope_args(scaling);
    const unsigned kv_blocks = a.part == 2 ? 0u : (unsigned) (n * s.n_head_kv);
    const unsigned blocks = kv_blocks + (a.idx_raw != nullptr && a.part != 1 ? 1 : 0);
    if (blocks == 0) return;
    const auto kernel = a.hot_cells ? kv_post_kernel<true> : kv_post_kernel<false>;
    kernel<<<blocks, THREADS, 0, (cudaStream_t) stream>>>(a, n, (int) s.n_head_kv, (int) s.page_size, ra);
    check("qsa_dec_kv_post");
}

void qsa_dec_q_post(const QsaDecQPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    if (!qsa_dec_fused_supported(s) || rope_scaling_invalid(scaling) != nullptr) {
        granite::log::error("granite", "qsa_dec_q_post: unsupported geometry or scaling");
        std::exit(1);
    }
    const RopeArgs ra = rope_args(scaling);
    const unsigned blocks = (unsigned) (n * ((a.part != 2 ? s.n_head : 0) +
                                             (a.q_idx != nullptr && a.part != 1 ? s.idx_n_head : 0)));
    if (blocks == 0) return;
    q_post_kernel<<<blocks, THREADS, 0, (cudaStream_t) stream>>>(a, n, (int) s.n_head, (int) s.idx_n_head, ra);
    check("qsa_dec_q_post");
}

}  // namespace granite::models::qwen4exp::kernels
