// src/models/muse_glimmer/kernels/norm_product.cu - a decode window's norm between two sublayers and the product that reads the
// rows it leaves, in one launch (granite/models/muse_glimmer/kernels.hpp norm_rows).
//
// Apart, the card's memory stands by while the norm's few blocks meet, and again while the product's first weights come. Here
// every block of the product is on the card from the start: the first of them run the norm (norm_quant_split) and all ask for
// their tiles' first weights meanwhile. The product starts when the last block of the norm has passed the gate, two counts in the
// memory the blocks meet in, so the launch is one stream's alone and needs all its blocks on the card at once, as Meet does.
//
// The weights ahead go out in quarters of a group, 512 bytes a warp, a few at each of the norm's stages: sent all together they
// stand before the norm's own round trips through device memory and take back most of the gain.
#include "codes.cuh"
#include "window.cuh"

#include <stdexcept>
#include <string>

namespace granite::models::muse_glimmer {
namespace {

constexpr int kSide = 8;   // warps of a block

// What the product reads of the norm is not __restrict__: the compiler may take a const pointer that is for memory which no block
// of the launch writes.
struct Rows {
    const uint4* weights;
    const uint2* words;
    const uint4* acts;
    const float2* sums;
    const float* scales;
    float* y;
    int64_t rows;
    int K;
};

__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// The quarters of eight that are on their way after a stage of the norm.
__device__ constexpr int quarters_by(int stage) { return stage < 0 ? 0 : stage == 0 ? 2 : stage == 1 ? 3 : stage == 2 ? 5 : stage == 3 ? 7 : 8; }

// NT token tiles. S warps take a row tile's groups by turns, and the first of them folds the S values of a round in the groups'
// order, so the bits are fq4_rows_kernel's. A warp holds the weights of D of its groups ahead.
template <int NT, int S, int D>
__global__ void __launch_bounds__(32 * kSide, 2) norm_rows_kernel(float* h, const float* upd, const float* post_gain, float post_eps,
                                                               const float* gain, float eps, int64_t T, uint32_t* frag, float* sum,
                                                               float* scales, PeerPart link, uint4* box, const Rows p,
                                                               uint32_t* gate) {
    constexpr int PARTS = NT == 1 ? 8 : 4, kNorm = NT * 8 * PARTS;
    __shared__ float round_of[S > 1 ? 2 : 1][S > 1 ? kSide : 1][S > 1 ? 4 * NT + 2 : 1][32];   // [round & 1][warp][value][lane]
    const int lane = threadIdx.x & 31, gid = lane >> 2, tg = lane & 3, warp = threadIdx.x >> 5, block = (int) blockIdx.x;
    const int at = block * kSide + warp, rt = at / S, sub = at % S, G = p.K / kWGroup, KS = p.K / 64;
    const bool on = rt < (int) (p.rows / 16);
    uint4 w[D][4];
    uint2 ahead[D];
    const uint4* wp = p.weights + ((size_t) rt * G + sub) * 128 + lane;
    const uint2* sp = p.words + ((size_t) rt * G + sub) * 8 + gid;
    const auto quarter = [&](int i) {   // quarter i of the warp's first D groups
        const int d = i >> 2, j = i & 3;
        if (!on || sub + d * S >= G) return;
        w[d][j] = ld_stream(wp + (d * S * 4 + j) * 32);
        if (j == 0) ahead[d] = sp[d * S * 8];
    };
    unsigned odd = 0;
    const auto between = [&](int stage) {
        if (stage < 0) {   // no row to round: two quarters on their way at a time, each waited for by a use of it
#pragma unroll
            for (int i = 0; i < 4 * D; ++i) {
                if (i >= 2 && on && sub + ((i - 2) >> 2) * S < G) odd += w[(i - 2) >> 2][(i - 2) & 3].w == 0x5a17c3e9u;
                __syncwarp();
                quarter(i);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4 * D; ++i)
                if (i >= D * quarters_by(stage - 1) / 2 && i < D * quarters_by(stage) / 2) quarter(i);
        }
    };
    if (block < kNorm) {
        norm_quant_split<PARTS>(block, between, h, upd, post_gain, post_eps, gain, eps, T, frag, sum, scales, link, box);
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            atomicAdd(gate, 1u);
        }
    } else {
        between(-1);
    }
    if (threadIdx.x == 0) {
        for (unsigned polls = 0; ld_acquire(gate) != (uint32_t) kNorm; ++polls)
            if (polls == kMeetPolls) __trap();
        if (atomicAdd(gate + 1, 1u) == gridDim.x - 1) gate[0] = gate[1] = 0u;   // all are through: the next launch's zeros
        if (odd == ~0u) __trap();   // never: it keeps the uses above
    }
    __syncthreads();

    int next = sub + D * S;
    wp += D * S * 128;
    sp += D * S * 8;
    const auto ask = [&](int d) {
        if (on && next < G) {
#pragma unroll
            for (int j = 0; j < 4; ++j) w[d][j] = ld_stream(wp + j * 32);
            ahead[d] = *sp;
        }
        next += S;
        wp += S * 128;
        sp += S * 8;
    };
    float f[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t) f[t][0] = f[t][1] = f[t][2] = f[t][3] = 0.0f;
    const uint4* const ap = p.acts + lane;
    const float2* const as = p.sums + tg;
    const int rounds = (G + S - 1) / S;
    for (int r0 = 0; r0 < rounds; r0 += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int r = r0 + d, g = r * S + sub;
            if (r >= rounds) break;
            const bool mine = on && g < G;
            float v[NT][4];
            uint2 so = make_uint2(0u, 0u);
            if (mine) {
                so = ahead[d];
                const float o0 = h2f(so.x >> 16), o1 = h2f(so.y >> 16);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint4 a = ap[((size_t) t * KS + 4 * g + j) * 32], c = w[d][j];
                        mma_u4s4(ch, c, a.x, a.y);
                        mma_u4u4(cl, c, a.z, a.w);
                    }
                    const float2 s = as[((size_t) t * G + g) * 4];
                    v[t][0] = __fmaf_rn(o0, s.x, (float) (16 * ch[0] + cl[0]));
                    v[t][1] = __fmaf_rn(o0, s.y, (float) (16 * ch[1] + cl[1]));
                    v[t][2] = __fmaf_rn(o1, s.x, (float) (16 * ch[2] + cl[2]));
                    v[t][3] = __fmaf_rn(o1, s.y, (float) (16 * ch[3] + cl[3]));
                }
            }
            ask(d);
            const float s0 = h2f(so.x & 0xffffu), s1 = h2f(so.y & 0xffffu);
            if constexpr (S == 1) {
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int e = 0; e < 4; ++e) f[t][e] = __fmaf_rn(e < 2 ? s0 : s1, v[t][e], f[t][e]);
            } else {
                float (&out)[4 * NT + 2][32] = round_of[r & 1][warp];
                if (mine) {
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int e = 0; e < 4; ++e) out[4 * t + e][lane] = v[t][e];
                    out[4 * NT][lane] = s0;
                    out[4 * NT + 1][lane] = s1;
                }
                __syncthreads();
                if (on && sub == 0)
#pragma unroll
                    for (int k = 0; k < S; ++k) {
                        if (r * S + k >= G) break;
                        const float (&in)[4 * NT + 2][32] = round_of[r & 1][warp + k];
                        const float i0 = in[4 * NT][lane], i1 = in[4 * NT + 1][lane];
#pragma unroll
                        for (int t = 0; t < NT; ++t)
#pragma unroll
                            for (int e = 0; e < 4; ++e) f[t][e] = __fmaf_rn(e < 2 ? i0 : i1, in[4 * t + e][lane], f[t][e]);
                    }
            }
        }
    }
    if (!on || sub != 0) return;
    const int64_t row = (int64_t) rt * 16 + gid;
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int64_t token = t * 8 + 2 * tg + e;
            if (token >= T) continue;
            const float scale = p.scales[token];
            p.y[(size_t) token * p.rows + row] = f[t][e] * scale;
            p.y[(size_t) token * p.rows + row + 8] = f[t][2 + e] * scale;
        }
}

}  // namespace

bool norm_rows(float* h, const float* upd, const float* post_gain, float post_eps, const float* gain, float eps, int64_t T, int64_t E,
               const Act& act, const PeerPart& link, void* meet, const Fq4& w, float* y, void* stream) {
    if (T <= 0 || T > kRows || E != kOwn * kThreads || !upd || !post_gain || !link.recv || !meet || act.low || !w.w || !w.s || w.rows <= 0 ||
        w.rows % 16 || w.K != E)
        return false;
    const int64_t tiles = w.rows / 16;
    static std::atomic<signed char> known[4][kCards];   // of each kernel: the blocks a processor holds, plus one
    const auto run = [&](auto kernel, int which, int warps) {
        int device = 0, processors = 0, each = 0;
        const int blocks = (int) ((tiles * warps + kSide - 1) / kSide);
        if (cudaGetDevice(&device) != cudaSuccess || device >= kCards) return false;
        std::atomic<signed char>& fit = known[which][device];
        if (fit == 0)
            fit = (signed char) (1 + (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&each, kernel, 32 * kSide, 0) == cudaSuccess ? each : 0));
        if (cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return false;
        if (blocks < 64 || blocks > processors * (fit - 1)) return false;   // the norm has 64
        const Rows rows{reinterpret_cast<const uint4*>(w.w), reinterpret_cast<const uint2*>(w.s), reinterpret_cast<const uint4*>(act.frag),
                        reinterpret_cast<const float2*>(act.sum), act.scale, y, w.rows, (int) w.K};
        kernel<<<(unsigned) blocks, 32 * kSide, 0, (cudaStream_t) stream>>>(
            h, upd, post_gain, post_eps, gain, eps, T, act.frag, act.sum, act.scale, link, static_cast<uint4*>(meet), rows,
            reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(meet) + kMeetGate));
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
            throw std::runtime_error(std::string("muse_glimmer norm_rows: ") + cudaGetErrorString(e));
        return true;
    };
    // a share of few row tiles gives each to four warps, or its blocks would be fewer than the norm's
    if (tiles >= 64 * kSide) return T <= 8 ? run(norm_rows_kernel<1, 1, 2>, 0, 1) : run(norm_rows_kernel<2, 1, 2>, 1, 1);
    return T <= 8 ? run(norm_rows_kernel<1, 4, 1>, 2, 4) : run(norm_rows_kernel<2, 4, 1>, 3, 4);
}

}  // namespace granite::models::muse_glimmer
