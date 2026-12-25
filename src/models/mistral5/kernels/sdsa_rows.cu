// src/models/mistral5/kernels/sdsa_rows.cu - sdsa_attend_rows (granite/models/mistral5/kernels.hpp): a prompt chunk's sparse
// attention, a block a row and eight heads, over all its keys in one online softmax.
//
// Neither the width's order nor the keys' matters to a sum, so a lane loads sixteen codes of a cache row at once and they are
// already its operands: of the scores' products a key's codes at places of its own, of the outputs' four keys' codes at sixteen
// dims of its own. Only the scores and the probabilities go through shared memory.
//
// An E4M3 code's fields in BF16's places, exponent bias and all, are 2^-120 of its value (a subnormal code's too), so a code
// widens by moving bits: the queries and the probabilities carry 2^60 and the sums the other 2^60.
#include "granite/models/mistral5/kernels.hpp"
#include "bf16_mma.cuh"

#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

constexpr int kWarps = 8, kHeads = 8;
constexpr int kStep = 16 * kWarps;     // keys: a warp scores 16 over the whole width, then sums 32 over half of it
constexpr int kMostKeys = 2048;
constexpr int kHalf = kSdsaHeadDim / 2;   // of the width: what shares a scale

template <KvFmt F>
constexpr float kUp = F == KvFmt::Fp8 ? 0x1p60f : 1.0f;   // what the other operand carries, and the sums after

/// Two codes as BF16: bytes I of a and J of b.
template <KvFmt F, int I, int J>
__device__ __forceinline__ uint32_t widen(uint32_t a, uint32_t b) {
    if constexpr (F == KvFmt::Fp8) {   // a byte under its sign's copies, moved to its place, the copies cleared
        uint32_t h;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(h) : "r"(a), "r"(b), "n"((I | (8 + I) << 4 | (4 + J) << 8 | (12 + J) << 12)));
        return (h << 4) & 0x87F087F0u;
    } else {
        return pack_bf16((float) (int8_t) (a >> 8 * I), (float) (int8_t) (b >> 8 * J));
    }
}

struct Smem {
    int32_t key[kMostKeys];
    uint2 q[16][32];   // the queries, a lane's operands of each product
    union {
        struct {
            __nv_bfloat16 p[2][kHeads][kStep + 8];   // the probabilities times the half's scale
            float2 most[kWarps][kHeads / 2];
        };
        float o[2][kHeads][kSdsaHeadDim];
        float2 sum[kWarps][kHeads / 2];
    };
};

/// The two values over the lanes that share t.
template <typename Op>
__device__ __forceinline__ float2 over_g(float2 v, Op op) {
#pragma unroll
    for (int i = 16; i > 2; i >>= 1) v.x = op(v.x, __shfl_xor_sync(0xffffffffu, v.x, i)), v.y = op(v.y, __shfl_xor_sync(0xffffffffu, v.y, i));
    return v;
}

// Two blocks an SM: one's products cover the other's loads.
template <KvFmt F>
__global__ void __launch_bounds__(32 * kWarps, 2) attend_rows_kernel(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                                                  const int32_t* __restrict__ sel, int heads, int top_k, float scale,
                                                                  const uint8_t* __restrict__ cache, int64_t stride, float* __restrict__ out) {
    constexpr float up = kUp<F>;
    const int r = blockIdx.x, head0 = kHeads * blockIdx.y, n = pos[r] + 1, nk = min(n, top_k), live = min(heads - head0, kHeads);
    __shared__ __align__(16) Smem sm;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, pair = warp >> 1, half = warp & 1;
#pragma unroll 1
    for (int i = tid; i < kMostKeys / 4; i += 32 * kWarps) {   // past the last key, any row
        int4 id = make_int4(4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3);
        if (n > top_k && 4 * i < top_k) id = reinterpret_cast<const int4*>(sel + (size_t) r * top_k)[i];
        reinterpret_cast<int4*>(sm.key)[i] = make_int4(4 * i < nk ? id.x : 0, 4 * i + 1 < nk ? id.y : 0, 4 * i + 2 < nk ? id.z : 0, 4 * i + 3 < nk ? id.w : 0);
    }
#pragma unroll 1
    for (int k = warp; k < 16; k += kWarps) {   // of 64 dims a lane's sixteen, four a product
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (g < live) v = *reinterpret_cast<const float4*>(q + (size_t) r * ld_q + (size_t) (head0 + g) * kSdsaHeadDim + 64 * (k >> 2) + 16 * t + 4 * (k & 3));
        sm.q[k][lane] = make_uint2(pack_bf16(v.x * up, v.y * up), pack_bf16(v.z * up, v.w * up));
    }
    __syncthreads();

    uint4 key[2][4], value[2][4];
    float4 scales[2];
    const auto fetch_keys = [&](int t0) {
        const int2 id = *reinterpret_cast<const int2*>(sm.key + t0 + 16 * warp + 2 * g);
        const uint8_t* const row[2] = {cache + (size_t) id.x * stride, cache + (size_t) id.y * stride};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int c = 0; c < 4; ++c) key[i][c] = *reinterpret_cast<const uint4*>(row[i] + 64 * c + 16 * t);
            scales[i] = *reinterpret_cast<const float4*>(row[i] + 2 * kSdsaHeadDim);
        }
    };
    const auto fetch_values = [&](int t0) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int4 id = *reinterpret_cast<const int4*>(sm.key + t0 + 32 * pair + 16 * m + 4 * t);
            const int at[4] = {id.x, id.y, id.z, id.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) value[m][i] = *reinterpret_cast<const uint4*>(cache + (size_t) at[i] * stride + kSdsaHeadDim + kHalf * half + 16 * g);
        }
    };

    // a lane's heads are 2 t and 2 t + 1
    float2 most = make_float2(-INFINITY, -INFINITY), sum = make_float2(0.f, 0.f);
    float o[4][2][4] = {};
    fetch_keys(0);
#pragma unroll 1
    for (int t0 = 0; t0 < nk; t0 += kStep) {
        float s[2][2];   // of the lane's two keys
        {
            float acc[2][4] = {};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t a[4] = {key[0][c].x, key[0][c].y, key[0][c].z, key[0][c].w}, b[4] = {key[1][c].x, key[1][c].y, key[1][c].z, key[1][c].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w[4] = {widen<F, 0, 1>(a[j], a[j]), widen<F, 0, 1>(b[j], b[j]), widen<F, 2, 3>(a[j], a[j]), widen<F, 2, 3>(b[j], b[j])};
                    const uint2 x = sm.q[4 * c + j][lane];
                    mma_bf16(acc[c >> 1], w, x.x, x.y);
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const bool in = t0 + 16 * warp + 2 * g + i < nk;
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    s[i][h] = in ? (acc[0][2 * i + h] * scales[i].x + acc[1][2 * i + h] * scales[i].y) * (scale * up) : -INFINITY;
            }
        }
        fetch_values(t0);   // on their way during the softmax
        const float2 vs[2] = {make_float2(scales[0].z, scales[0].w), make_float2(scales[1].z, scales[1].w)};
        const auto larger = [](float a, float b) { return fmaxf(a, b); };
        const float2 mine = over_g(make_float2(fmaxf(s[0][0], s[1][0]), fmaxf(s[0][1], s[1][1])), larger);
        if (g == 0) sm.most[warp][t] = mine;
        __syncthreads();
        float2 top = over_g(sm.most[g][t], larger);
        top.x = fmaxf(top.x, most.x), top.y = fmaxf(top.y, most.y);
        const float2 alpha = make_float2(expf(most.x - top.x), expf(most.y - top.y));
        most = top;
        const float e[2][2] = {{expf(s[0][0] - top.x), expf(s[0][1] - top.y)}, {expf(s[1][0] - top.x), expf(s[1][1] - top.y)}};
        sum.x = sum.x * alpha.x + (e[0][0] + e[1][0]), sum.y = sum.y * alpha.y + (e[0][1] + e[1][1]);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const auto put = [&](int part, float a, float b) { *reinterpret_cast<uint32_t*>(&sm.p[part][2 * t + h][16 * warp + 2 * g]) = pack_bf16(a, b); };
            put(0, e[0][h] * up * vs[0].x, e[1][h] * up * vs[1].x);
            put(1, e[0][h] * up * vs[0].y, e[1][h] * up * vs[1].y);
        }
        __syncthreads();
        uint2 p[2];
#pragma unroll
        for (int m = 0; m < 2; ++m) p[m] = *reinterpret_cast<const uint2*>(&sm.p[half][g][32 * pair + 16 * m + 4 * t]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // four dims of each lane's sixteen
#pragma unroll
            for (int d = 0; d < 2; ++d) o[j][d][0] *= alpha.x, o[j][d][1] *= alpha.y, o[j][d][2] *= alpha.x, o[j][d][3] *= alpha.y;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const auto word = [&](int i) { return j == 0 ? value[m][i].x : j == 1 ? value[m][i].y : j == 2 ? value[m][i].z : value[m][i].w; };
                const uint32_t w[4] = {word(0), word(1), word(2), word(3)};
                const uint32_t a[4] = {widen<F, 0, 0>(w[0], w[1]), widen<F, 1, 1>(w[0], w[1]), widen<F, 0, 0>(w[2], w[3]), widen<F, 1, 1>(w[2], w[3])};
                mma_bf16(o[j][0], a, p[m].x, p[m].y);
                const uint32_t b[4] = {widen<F, 2, 2>(w[0], w[1]), widen<F, 3, 3>(w[0], w[1]), widen<F, 2, 2>(w[2], w[3]), widen<F, 3, 3>(w[2], w[3])};
                mma_bf16(o[j][1], b, p[m].x, p[m].y);
            }
        }
        if (t0 + kStep < nk) fetch_keys(t0 + kStep);
    }
    __syncthreads();
    // the warps' sums into the first ones', half of the pairs at a time
    const auto each = [&](auto f) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int d = 0; d < 2; ++d)
#pragma unroll
                for (int i = 0; i < 4; ++i) f(o[j][d][i], sm.o[pair & 1][2 * t + (i & 1)][kHalf * half + 16 * g + 4 * j + 2 * d + (i >> 1)]);
    };
    if (pair >= 2) each([](float& mine, float& there) { there = mine; });
    __syncthreads();
    if (pair < 2) each([](float& mine, float& there) { there = mine + there; });
    __syncthreads();
    const int head = warp;
    float4 v[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float4 a = reinterpret_cast<const float4*>(sm.o[0][head])[32 * i + lane], b = reinterpret_cast<const float4*>(sm.o[1][head])[32 * i + lane];
        v[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    __syncthreads();
    const auto plus = [](float a, float b) { return a + b; };
    sum = over_g(sum, plus);
    if (g == 0) sm.sum[warp][t] = sum;
    __syncthreads();
    if (head >= live) return;
    float all = 0.f;
#pragma unroll
    for (int k = 0; k < kWarps; ++k) all += reinterpret_cast<const float*>(sm.sum[k])[head];
    const float l = up / all;
    float* const to = out + ((size_t) r * heads + head0 + head) * kSdsaHeadDim;
#pragma unroll
    for (int i = 0; i < 2; ++i) reinterpret_cast<float4*>(to)[32 * i + lane] = make_float4(v[i].x * l, v[i].y * l, v[i].z * l, v[i].w * l);
}

}  // namespace

void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream) {
    if (rows <= 0) return;
    if (top_k % 4 || top_k > kMostKeys || c.fmt == KvFmt::Bf16) throw std::runtime_error("mistral5 sdsa_attend_rows: the keys a row or the cache's format");
    const auto kernel = c.fmt == KvFmt::Fp8 ? attend_rows_kernel<KvFmt::Fp8> : attend_rows_kernel<KvFmt::Int8>;
    kernel<<<dim3((unsigned) rows, (unsigned) ((heads + kHeads - 1) / kHeads)), 32 * kWarps, 0, (cudaStream_t) stream>>>(
        q, ld_q, pos, sel, heads, top_k, scale, c.kv, kv_stride(c), out);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 sdsa_attend_rows: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::mistral5
