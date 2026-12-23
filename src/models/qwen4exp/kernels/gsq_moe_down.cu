// src/models/qwen4exp/kernels/gsq_moe_down.cu - the routed experts' SwiGLU, down rows and launches (gsq_moe.hpp).
#include "granite/models/qwen4exp/kernels/gsq_moe.hpp"

#include "gsq_moe.cuh"

#include "granite/log.hpp"

#include <cstdlib>

namespace granite::models::qwen4exp::kernels {
namespace gsq {
namespace {

constexpr int kDownRows = 32;    // down rows a block, eight lanes each
constexpr int kGridGroups = 24;  // the most block rows a call launches; more groups stride

// h = silu(gate) * up as q8_1 blocks, over the call's own entries [grp_start[0], grp_start[*n_groups]). n_ff is a
// multiple of 32, so a warp is one q8_1 block and the bounds are warp-uniform. The product is rounded on its own: it
// must not contract into the first add of the block's sum.
__global__ void __launch_bounds__(256) swiglu_q8_1_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups, int n_ff,
                                                          block_q8_1* __restrict__ hq) {
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = gate[i];
        const float h = __fmul_rn(g / (1.0f + __expf(-g)), up[i]);
        q8_1_store(h, hq, i);
    }
}

// Row r of every group's down rows against its entries' h, four rows a warp. Entry e's value goes to row ent_dst[e] of
// `out`. A block asks for its first group's rows before it reads the plan's entries.
template<int TD, int FF>
__global__ void __launch_bounds__(256) down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                   const int32_t* __restrict__ grp_start,
                                                   const int32_t* __restrict__ n_groups,
                                                   const int32_t* __restrict__ ent_dst,
                                                   const block_q8_1* __restrict__ hq, size_t down_off,
                                                   float* __restrict__ out) {
    constexpr size_t kRowBytes = (FF / 256) * kBlockBytes<TD>;
    constexpr int KC = FF / 32, hb = FF / 32;
    const int ng = *n_groups, gr = group_rows<FF>(ng);
    if ((int) blockIdx.y >= min(ng, gr)) return;
    {
        const int r0 = blockIdx.x * kDownRows, nr = min(kDownRows, kEmbd - r0);
        const uint8_t* p = (const uint8_t*) grp_ptr[blockIdx.y] + down_off + (size_t) r0 * kRowBytes;
        for (int o = threadIdx.x * 128; o < nr * (int) kRowBytes; o += 256 * 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
    }
    const int r = blockIdx.x * kDownRows + (threadIdx.x >> 3), t = threadIdx.x & 7;
    if (r >= kEmbd) return;   // whole 8-lane groups leave together: the shuffles stay within the group
    const size_t w_off = down_off + (size_t) r * kRowBytes;
    for (int g = blockIdx.y; g < ng; g += gr) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += kPass) {
            const int n = min(kPass, e1 - e);
            if (n == 1) {
                const int off1[1] = {e * hb};
                float s1[1];
                row_dot_sub8<TD, 1, true, KC>(wr, hq, off1, 1, KC, t, s1);
                if (t == 0) out[(size_t) ent_dst[e] * kEmbd + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = {e * hb, (e + 1) * hb};
                float s2[2];
                row_dot_sub8<TD, 2, true, KC>(wr, hq, off2, 2, KC, t, s2);
                if (t < 2) out[(size_t) ent_dst[e + t] * kEmbd + r] = t == 0 ? s2[0] : s2[1];
            } else {
                int off[kPass];
#pragma unroll
                for (int c = 0; c < kPass; ++c) off[c] = (e + min(c, n - 1)) * hb;
                float s[kPass];
                row_dot_sub8<TD, kPass, false, KC>(wr, hq, off, n, KC, t, s);
#pragma unroll
                for (int c = 0; c < kPass; ++c)
                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * kEmbd + r] = s[c];
            }
        }
    }
}

template<int TD, int FF>
void launch(unsigned grid_groups, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
            const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, size_t down_off, float* out) {
    down_kernel<TD, FF><<<dim3(kEmbd / kDownRows, grid_groups), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq,
                                                                              down_off, out);
}

bool launch_down(int d_type, int n_ff, unsigned grid_groups, cudaStream_t s, const unsigned long long* grp_ptr,
                 const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq,
                 size_t down_off, float* out) {
    switch (d_type * 1000 + n_ff) {
#define GSQ_DOWN(T) \
        case T * 1000 + 256: launch<T, 256>(grid_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, down_off, out); return true; \
        case T * 1000 + 512: launch<T, 512>(grid_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, down_off, out); return true;
        GSQ_DOWN(kIq3S) GSQ_DOWN(kIq3Xxs) GSQ_DOWN(kIq2S)
#undef GSQ_DOWN
        default: return false;
    }
}

size_t block_bytes(int type) {
    switch (type) {
        case kIq2Xxs: return kBlockBytes<kIq2Xxs>;
        case kIq2Xs: return kBlockBytes<kIq2Xs>;
        case kIq2S: return kBlockBytes<kIq2S>;
        case kIq3Xxs: return kBlockBytes<kIq3Xxs>;
        case kIq3S: return kBlockBytes<kIq3S>;
        case kIq1M: return kBlockBytes<kIq1M>;
        default: return 0;
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        granite::log::error("granite", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace
}  // namespace gsq

bool gsq_supported(int gu_type, int d_type, int64_t n_ff) noexcept {
    const bool gu = gsq::block_bytes(gu_type) != 0;
    const bool down = d_type == gsq::kIq3S || d_type == gsq::kIq3Xxs || d_type == gsq::kIq2S;
    return gu && down && (n_ff == 256 || n_ff == 512);
}

ExpertBlob gsq_layout(int gu_type, int d_type, int64_t n_ff) noexcept {
    ExpertBlob L;
    if (!gsq_supported(gu_type, d_type, n_ff)) return L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.n_ff = n_ff;
    L.gu_row = (size_t) (gsq::kEmbd / 256) * gsq::block_bytes(gu_type);
    L.d_row = (size_t) (n_ff / 256) * gsq::block_bytes(d_type);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) gsq::kEmbd * L.d_row;
    return L;
}

size_t gsq_moe_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    return 2 * ((f + 255) & ~(size_t) 255) + (((size_t) cap * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255);
}

void gsq_moe(const ExpertBlob& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
             const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap, const void* x_q8_1, void* scratch, float* out,
             void* stream) {
    if (cap <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const int ff = (int) L.n_ff;
    const size_t f = (size_t) cap * (size_t) ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 2 * fa);
    const unsigned gy = (unsigned) (cap < gsq::kGridGroups ? cap : gsq::kGridGroups);
    if (!gsq::launch_gu(L.gu_type, ff, gy, s, grp_ptr, grp_start, n_groups, ent_tok, (const block_q8_1*) x_q8_1, gate, up)) {
        granite::log::error("granite", "gsq_moe: gate/up type %d at n_ff %d", L.gu_type, ff);
        std::exit(1);
    }
    gsq::check("gsq_moe/gu");
    const long long nh = (long long) cap * ff;
    gsq::swiglu_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups, ff, hq);
    gsq::check("gsq_moe/swiglu");
    if (!gsq::launch_down(L.d_type, ff, gy, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L.down_off, out)) {
        granite::log::error("granite", "gsq_moe: down type %d at n_ff %d", L.d_type, ff);
        std::exit(1);
    }
    gsq::check("gsq_moe/down");
}

}  // namespace granite::models::qwen4exp::kernels
