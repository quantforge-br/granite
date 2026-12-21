// src/models/qwen4exp/kernels/gsq_moe_gu.cu - the routed experts' gate and up rows (gsq_moe.hpp).
#include "gsq_moe.cuh"

namespace granite::models::qwen4exp::kernels::gsq {
namespace {

constexpr int kGuRows = 8;   // gate or up rows a block, a warp each

// the calls of a row unrolled where every group has its own block row, else counted at run time
template<int TG, int FF>
inline constexpr int kGuCalls = FF == 256 && (TG == kIq3S || TG == kIq3Xxs) ? kRowCalls : 0;

// Group g is computed by block row g % gridDim.y: rows y, y + gridDim.y, ... below *n_groups. A group's entries are
// taken kPass at a time, each weight part decoded once a pass. Row r of a group's gate (or up) output is entry e's
// value at dst[e * FF + r].
template<int TG, int FF>
__global__ void __launch_bounds__(256) gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                 const int32_t* __restrict__ grp_start,
                                                 const int32_t* __restrict__ n_groups,
                                                 const int32_t* __restrict__ ent_tok,
                                                 const block_q8_1* __restrict__ xq, float* __restrict__ gate,
                                                 float* __restrict__ up) {
    constexpr bool STAGE = kStageIqGrid<TG>;
    constexpr int KC = kGuCalls<TG, FF>;
    constexpr size_t kRowBytes = (kEmbd / 256) * kBlockBytes<TG>;
    const int ng = *n_groups, gr = group_rows<FF>(ng);
    if ((int) blockIdx.y >= min(ng, gr)) return;
    __shared__ alignas(16) uint32_t s_grid_buf[IqGridWords<TG, STAGE>::value];
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE>(s_grid_buf, threadIdx.x, 256);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * kGuRows + warp;   // 0 .. 2 FF: the gate rows, then the up rows
    if (row >= 2 * FF) return;
    const bool is_up = row >= FF;
    const int r = is_up ? row - FF : row;
    const size_t w_off = (is_up ? FF * kRowBytes : 0) + (size_t) r * kRowBytes;
    constexpr int nb = kEmbd / 256, xb = kEmbd / 32;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gr) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += kPass) {
            const int n = min(kPass, e1 - e);
            if (n == 1) {
                const int off1[1] = {ent_tok[e] * xb};
                float s1[1];
                row_dot_multi<TG, 1, true, STAGE, KC>(wr, xq, off1, 1, nb, lane, s1, s_grid);
                if (lane == 0) dst[(size_t) e * FF + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = {ent_tok[e] * xb, ent_tok[e + 1] * xb};
                float s2[2];
                row_dot_multi<TG, 2, true, STAGE, KC>(wr, xq, off2, 2, nb, lane, s2, s_grid);
                if (lane < 2) dst[(size_t) (e + lane) * FF + r] = s2[lane];
            } else {
                int off[kPass];
#pragma unroll
                for (int c = 0; c < kPass; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
                float s[kPass];
                row_dot_multi<TG, kPass, false, STAGE, KC>(wr, xq, off, n, nb, lane, s, s_grid);
#pragma unroll
                for (int c = 0; c < kPass; ++c)
                    if (c < n && lane == c) dst[(size_t) (e + c) * FF + r] = s[c];
            }
        }
    }
}

template<int TG, int FF>
void launch(unsigned grid_groups, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
            const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* xq, float* gate, float* up) {
    gu_kernel<TG, FF><<<dim3(2 * FF / kGuRows, grid_groups), 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, gate,
                                                                          up);
}

}  // namespace

bool launch_gu(int gu_type, int n_ff, unsigned grid_groups, cudaStream_t s, const unsigned long long* grp_ptr,
               const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* xq,
               float* gate, float* up) {
    switch (gu_type * 1000 + n_ff) {
#define GSQ_GU(T) \
        case T * 1000 + 256: launch<T, 256>(grid_groups, s, grp_ptr, grp_start, n_groups, ent_tok, xq, gate, up); return true; \
        case T * 1000 + 512: launch<T, 512>(grid_groups, s, grp_ptr, grp_start, n_groups, ent_tok, xq, gate, up); return true;
        GSQ_GU(kIq2Xxs) GSQ_GU(kIq2Xs) GSQ_GU(kIq3Xxs) GSQ_GU(kIq3S) GSQ_GU(kIq2S) GSQ_GU(kIq1M)
#undef GSQ_GU
        default: return false;
    }
}

}  // namespace granite::models::qwen4exp::kernels::gsq
