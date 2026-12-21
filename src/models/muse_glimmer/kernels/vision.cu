// src/models/muse_glimmer/kernels/vision.cu - the image encoder's glue between its cuBLAS products
// (granite/models/muse_glimmer/vision_kernels.hpp). A block per row where a row reduces, its sums in a fixed order.
#include "granite/models/muse_glimmer/vision_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace granite::models::muse_glimmer {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " + cudaGetErrorString(e));
}

unsigned blocks_for(int64_t n) { return (unsigned) std::min<int64_t>((n + kThreads - 1) / kThreads, 65535); }

__device__ __forceinline__ uint16_t to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float half_at(const uint8_t* p) {
    return __half2float(__ushort_as_half((uint16_t) (p[0] | (p[1] << 8))));
}

// A block's sum, the warps' partial sums added in warp order.
__device__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();
    return t;
}

__device__ float block_max(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t = fmaxf(t, red[i]);
    __syncthreads();
    return t;
}

// ---- stages: `i` is the value, row or block a call's thread or block handles

__device__ __forceinline__ uint16_t dequant_one(const uint8_t* src, int type, int64_t i) {
    switch (type) {
        case kGgmlF32: return to_bf16(reinterpret_cast<const float*>(src)[i]);
        case kGgmlF16: return to_bf16(half_at(src + 2 * i));
        case kGgmlBf16: return reinterpret_cast<const uint16_t*>(src)[i];
        case kGgmlQ4_1: {   // a block: FP16 d, FP16 m, 16 bytes of codes (value j low nibble, j + 16 high)
            const uint8_t* b = src + (i >> 5) * 20;
            const int j = (int) (i & 31);
            const int q = j < 16 ? b[4 + j] & 15 : b[4 + j - 16] >> 4;
            return to_bf16(__fadd_rn(__fmul_rn(half_at(b), (float) q), half_at(b + 2)));
        }
        default: {   // Q8_0: FP16 d, 32 int8 codes
            const uint8_t* b = src + (i >> 5) * 34;
            return to_bf16(__fmul_rn(half_at(b), (float) (int8_t) b[2 + (i & 31)]));
        }
    }
}

__global__ void to_bf16_kernel(const uint8_t* src, int type, int64_t n, uint16_t* out) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = dequant_one(src, type, i);
}

__global__ void patches_kernel(const float* planar, int gx, int gy, int patch, uint16_t* out) {
    const int r = blockIdx.x, py = r / gx, px = r % gx;
    const int W = gx * patch, H = gy * patch, per = patch * patch, slice = 3 * per;
    for (int i = threadIdx.x; i < slice; i += blockDim.x) {
        const int c = i / per, ky = (i % per) / patch, kx = i % patch;
        const uint16_t v = to_bf16(planar[((size_t) c * H + py * patch + ky) * W + px * patch + kx]);
        out[(size_t) r * 2 * slice + i] = v;
        out[(size_t) r * 2 * slice + slice + i] = v;
    }
}

// An axis's two taps and weights of target index `at` of `size`, from a table of `side`, as grid_sample (align_corners
// false, zeros padding) reads it: the release's fp32 arithmetic.
__device__ __forceinline__ void axis_taps(int at, int size, int side, int tap[2], float w[2]) {
    const float src = __fsub_rn(__fdiv_rn(__fmul_rn((float) at + 0.5f, (float) side), (float) size), 0.5f);
    const float f = floorf(src);
    for (int o = 0; o < 2; ++o) {
        const int raw = (int) f + o;
        const float d = fabsf(__fsub_rn(__fsub_rn(src, f), (float) o));
        w[o] = raw >= 0 && raw < side ? fmaxf(1.f - d, 0.f) : 0.f;
        tap[o] = min(max(raw, 0), side - 1);
    }
}

__global__ void pos_embed_kernel(float* x, const float* table, int side, int gx, int gy, int width) {
    const int r = blockIdx.x;
    int ta[2], tb[2];
    float wa[2], wb[2];
    axis_taps(r / gy, gx, side, ta, wa);
    axis_taps(r % gy, gy, side, tb, wb);
    float* row = x + (size_t) r * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float s = 0.f;
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                s = __fadd_rn(s, __fmul_rn(table[(size_t) (ta[a] * side + tb[b]) * width + i], __fmul_rn(wa[a], wb[b])));
        row[i] += s;
    }
}

template <class Out>
__global__ void layernorm_kernel(const float* x, const int32_t* from, const float* w, const float* b, int width, float eps,
                                 Out* out) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    const float* xr = x + (size_t) (from ? from[r] : r) * width;
    float s = 0.f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, red) / (float) width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float d = xr[i] - mean;
        ss += d * d;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        const float v = (xr[i] - mean) * inv * w[i] + b[i];
        if constexpr (sizeof(Out) == 2) out[(size_t) r * width + i] = to_bf16(v);
        else out[(size_t) r * width + i] = v;
    }
}

// grid (rows, 3): y 0 q, 1 k, 2 v
__global__ void qkv_rope_kernel(const float* qkv, const float* bias, const int32_t* pos, const float* inv_freq, int heads,
                                int hd, uint16_t* q, uint16_t* k, uint16_t* v) {
    const int r = blockIdx.x, part = blockIdx.y, W = heads * hd;
    const float* src = qkv + (size_t) r * 3 * W + (size_t) part * W;
    const float* bs = bias + (size_t) part * W;
    uint16_t* dst = (part == 0 ? q : part == 1 ? k : v) + (size_t) r * W;
    if (part == 2) {
        for (int i = threadIdx.x; i < W; i += blockDim.x) dst[i] = to_bf16(src[i] + bs[i]);
        return;
    }
    const int half = hd / 2, quarter = hd / 4;
    const float px = (float) pos[2 * r], py = (float) pos[2 * r + 1];
    for (int t = threadIdx.x; t < W / 2; t += blockDim.x) {
        const int j = t % half;
        const float ang = __fmul_rn(j < quarter ? px : py, inv_freq[j < quarter ? j : j - quarter]);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const float a = src[2 * t] + bs[2 * t], b = src[2 * t + 1] + bs[2 * t + 1];
        dst[2 * t] = to_bf16(a * cs - b * sn);
        dst[2 * t + 1] = to_bf16(b * cs + a * sn);
    }
}

__global__ void softmax_kernel(const float* s, int n, uint16_t* p) {
    __shared__ float red[32];
    const float* row = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    m = block_max(m, red);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += expf(row[i] - m);
    const float inv = 1.f / block_sum(sum, red);
    for (int i = threadIdx.x; i < n; i += blockDim.x) p[(size_t) blockIdx.x * n + i] = to_bf16(expf(row[i] - m) * inv);
}

__global__ void add_bias_kernel(float* x, const float* b, int64_t count, int width) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x)
        x[i] += b[i % width];
}

__global__ void gelu_kernel(const float* x, const float* b, int64_t count, int width, uint16_t* out) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = b ? x[i] + b[i % width] : x[i];
        out[i] = to_bf16(0.5f * v * (1.f + erff(v * 0.70710678118654752f)));
    }
}

__global__ void shuffle_kernel(const uint16_t* x, int gx, int width, uint16_t* out) {
    const int o = blockIdx.x, mx = gx / 2, oy = o / mx, ox = o % mx;
    for (int i = threadIdx.x; i < 4 * width; i += blockDim.x) {
        const int c = i / 4, s = i % 4;
        out[(size_t) o * 4 * width + i] = x[((size_t) (2 * oy + s / 2) * gx + 2 * ox + s % 2) * width + c];
    }
}

__global__ void rms_kernel(const float* x, int width, float eps, float* out) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) out[(size_t) blockIdx.x * width + i] = xr[i] * inv;
}

}  // namespace

int64_t v_type_bytes(int type, int64_t n) {
    switch (type) {
        case kGgmlF32: return n * 4;
        case kGgmlF16:
        case kGgmlBf16: return n * 2;
        case kGgmlQ4_1: return n / 32 * 20;
        case kGgmlQ8_0: return n / 32 * 34;
        default: return -1;
    }
}

void v_to_bf16(const void* src, int type, int64_t n, uint16_t* out, void* stream) {
    if (n <= 0) return;
    if (v_type_bytes(type, n) < 0 || ((type == kGgmlQ4_1 || type == kGgmlQ8_0) && n % 32))
        throw std::runtime_error("muse_glimmer v_to_bf16: a type the encoder does not read");
    to_bf16_kernel<<<blocks_for(n), kThreads, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(src), type, n, out);
    check("v_to_bf16");
}

void v_patches(const float* planar, int gx, int gy, int patch, uint16_t* out, void* stream) {
    patches_kernel<<<gx * gy, kThreads, 0, (cudaStream_t) stream>>>(planar, gx, gy, patch, out);
    check("v_patches");
}

void v_pos_embed(float* x, const float* table, int side, int gx, int gy, int width, void* stream) {
    pos_embed_kernel<<<gx * gy, kThreads, 0, (cudaStream_t) stream>>>(x, table, side, gx, gy, width);
    check("v_pos_embed");
}

void v_layernorm(const float* x, const int32_t* from, const float* w, const float* b, int rows, int width, float eps,
                 float* out, void* stream) {
    layernorm_kernel<float><<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, from, w, b, width, eps, out);
    check("v_layernorm");
}

void v_layernorm_bf16(const float* x, const int32_t* from, const float* w, const float* b, int rows, int width, float eps,
                      uint16_t* out, void* stream) {
    layernorm_kernel<uint16_t><<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, from, w, b, width, eps, out);
    check("v_layernorm_bf16");
}

void v_qkv_rope(const float* qkv, const float* bias, const int32_t* pos, const float* inv_freq, int rows, int heads, int hd,
                uint16_t* q, uint16_t* k, uint16_t* v, void* stream) {
    if (rows <= 0) return;
    qkv_rope_kernel<<<dim3(rows, 3), kThreads, 0, (cudaStream_t) stream>>>(qkv, bias, pos, inv_freq, heads, hd, q, k, v);
    check("v_qkv_rope");
}

void v_softmax_bf16(const float* s, int64_t rows, int n, uint16_t* p, void* stream) {
    softmax_kernel<<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(s, n, p);
    check("v_softmax_bf16");
}

void v_add_bias(float* x, const float* b, int rows, int width, void* stream) {
    const int64_t n = (int64_t) rows * width;
    add_bias_kernel<<<blocks_for(n), kThreads, 0, (cudaStream_t) stream>>>(x, b, n, width);
    check("v_add_bias");
}

void v_gelu_bf16(const float* x, const float* b, int rows, int width, uint16_t* out, void* stream) {
    const int64_t n = (int64_t) rows * width;
    gelu_kernel<<<blocks_for(n), kThreads, 0, (cudaStream_t) stream>>>(x, b, n, width, out);
    check("v_gelu_bf16");
}

void v_shuffle(const uint16_t* x, int gx, int gy, int width, uint16_t* out, void* stream) {
    shuffle_kernel<<<(gx / 2) * (gy / 2), kThreads, 0, (cudaStream_t) stream>>>(x, gx, width, out);
    check("v_shuffle");
}

void v_rms(const float* x, int rows, int width, float eps, float* out, void* stream) {
    rms_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, width, eps, out);
    check("v_rms");
}

}  // namespace granite::models::muse_glimmer
