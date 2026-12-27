// src/models/mistral5/kernels/gdp_prompt.cu - the DeltaProduct of a prompt chunk's rows (gdp_prompt,
// granite/models/mistral5/kernels.hpp): the convolution, and the recurrence in blocks of 16 tokens on the tensor cores.
//
// A token is N steps, so a block is M = 16 N of them, i = N t + j. With P_t the product of the block's decays up to token t
// and D(s, t) of those after s up to t, the state before the block S0 and pred_i = S0 k_i:
//   d_i = beta_i (v_i - P_t pred_i - sum_{l < i} D(t_l, t) (k_l . k_i) d_l)
//   o_t = P_t S0 q_t + sum_{l of tokens up to t} D(t_l, t) (k_l . q_t) d_l
//   S = P_15 S0 + sum_l D(t_l, 15) d_l k_l
// A head's products of k and q and the solve's coefficients do not depend on the value row: gdp_blocks_kernel convolves a head's
// block and makes them once, all blocks at once. gdp_scan_blocks_kernel then takes the blocks in order, a warp eight value rows of the state, which stays
// in fp32 in its registers as a product's sums and enters a product rounded to BF16; the solve runs in TF32.
#include "granite/models/mistral5/kernels.hpp"
#include "bf16_mma.cuh"
#include "gdp_row.cuh"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace granite::models::mistral5 {
namespace {

constexpr int kN = 3, kTaps = 4, kDim = kGdpK, kKeyTiles = kDim / 16;
constexpr int kTiles = kN;                      // of 16 steps
constexpr int kPieces = kTiles * (kTiles + 1) / 2 + kTiles;   // 16 x 16: the solve's, then the queries'

/// A head's block as the scan reads it.
struct alignas(16) Vectors {
    __nv_bfloat16 k[kTiles][16 * kDim], q[16 * kDim];   // at vector_at
};
struct alignas(16) Solve {
    float piece[kPieces][256];   // for a TF32 product: at a lane, by eight columns, (row g, g + 8) of its columns 2 t, 2 t + 1
    float beta[16 * kTiles], beta_p[16 * kTiles], after[16 * kTiles];   // a step's beta, beta P_t, D(t, 15)
    float p[16];                 // P_t
};
struct alignas(16) Values {
    float4 v[kGdpV / 8][kTiles][32];   // by eight value rows and tile of steps: a lane's as a product's sums lie
};
struct Block {
    Vectors x;
    Solve s;
    Values v;   // the scan's warps read their own
};
constexpr int kStaged = offsetof(Block, v);
static_assert(kStaged % 16 == 0 && sizeof(Block) % 16 == 0);
/// Of steps' tile a against the earlier tile b (a = b: the inverse of the solve's own tile), and of the queries' against tile b.
__host__ __device__ constexpr int solve_piece(int a, int b) { return a * (a + 1) / 2 + b; }
__host__ __device__ constexpr int query_piece(int b) { return kTiles * (kTiles + 1) / 2 + b; }
/// A row turns with its number, so that ldmatrix's eight rows hit all the banks.
__host__ __device__ constexpr int vector_at(int row, int col) { return row * kDim + (col ^ (row * 8)); }

__device__ __forceinline__ uint32_t flip8(uint32_t pair) {   // the transpose of a warp's 8 x 8 of 16 bits
    uint32_t v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], const uint4& a, float b0, float b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
}
__device__ __forceinline__ void load_rows(uint32_t (&a)[4], const __nv_bfloat16* m, int col, int lane) {
    ldsm_x4(a, m + vector_at(lane & 15, col + 8 * (lane >> 4)));
}
__device__ __forceinline__ void load_cols(uint32_t (&a)[4], const __nv_bfloat16* m, int col, int lane) {
    ldsm_x4_t(a, m + vector_at((lane & 7) + 8 * (lane >> 4), col + (lane & 8)));
}

// A block of threads a head's block. First the convolution, a warp 128 of the head's channels (q, each step's k, the steps' v)
// over eight tokens; then a warp a piece.
constexpr int kChannels = kDim * (1 + kN) + kGdpV * kN, kVectors = (kChannels + kDim - 1) / kDim, kBlockWarps = 2 * kVectors;
static_assert(kBlockWarps >= kPieces);
/// x / (1 + e^-x)
__device__ __forceinline__ float silu(float x) {
    float e, y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(1.0f + e));
    return x * y;
}
/// The warp's sums of eight values a lane, to every lane.
__device__ __forceinline__ void warp_sums(float (&v)[8], int lane) {
#pragma unroll
    for (int n = 4; n; n >>= 1) {   // a lane keeps the half of the sums that its bit names
        const bool high = lane & (4 * n);
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float keep = high ? v[n + i] : v[i], give = high ? v[i] : v[n + i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, give, 4 * n);
        }
    }
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
    const float all = v[0] + __shfl_xor_sync(0xffffffffu, v[0], 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __shfl_sync(0xffffffffu, all, 4 * i);
}
struct Inputs {
    const float *proj, *w, *hist, *ab, *a_log, *dt_bias;
    int64_t ld, ld_ab;
    int rows, heads;
};
__global__ void __launch_bounds__(32 * kBlockWarps) gdp_blocks_kernel(const Inputs in, Block* __restrict__ out) {
    __shared__ __align__(16) Vectors sm;
    __shared__ __align__(16) Values sv;
    __shared__ float s_decay[16], s_dec[17][16], s_beta[16 * kTiles];   // s_dec [s + 1][t]: D(s, t), of s = -1 P_t
    __shared__ float s_l[kTiles][16][16], s_inv[kTiles][16][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int h = blockIdx.x, r0 = 16 * blockIdx.y, n = min(16, in.rows - r0), H = in.heads;
    Block* const to = out + (size_t) blockIdx.y * H + h;
    if (tid < 16) s_decay[tid] = tid < n ? gdp_decay(in.ab[(r0 + tid) * in.ld_ab + h], in.a_log[h], in.dt_bias[h]) : 1.f;
    if (tid < 16 * kTiles) s_beta[tid] = tid / kN < n ? gdp_beta(in.ab[(r0 + tid / kN) * in.ld_ab + H + h * kN + tid % kN]) : 0.f;
    {
        const int vec = warp >> 1, first = 8 * (warp & 1), channel = vec * kDim + 4 * lane, live = min(max(n - first, 0), 8);
        // the head's channels among all: q [heads][128], k [heads][steps][128], v [heads][steps][64]
        const int all = 4 * lane + (vec == 0 ? h : vec <= kN ? H + h * kN + vec - 1 : 0) * kDim + (vec > kN ? H * (1 + kN) * kDim + h * kN * kGdpV + (vec - kN - 1) * kDim : 0);
        if (channel < kChannels) {
            float4 x[kTaps - 1 + 8];
#pragma unroll
            for (int k = 0; k < kTaps - 1 + 8; ++k) {   // past the last row, that one again
                const int row = r0 + min(first + k - (kTaps - 1), n - 1);
                x[k] = *reinterpret_cast<const float4*>(row >= 0 ? in.proj + row * in.ld + all : in.hist + (size_t) (kTaps - 1 + row) * H * kChannels + all);
            }
            float w[4][4], y[8][4];
#pragma unroll
            for (int c = 0; c < 4; ++c) *reinterpret_cast<float4*>(w[c]) = reinterpret_cast<const float4*>(in.w + (size_t) all * kTaps)[c];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const auto sum = [&](float a, float b, float c, float d, const float (&u)[4]) { return k < live ? silu(u[0] * a + u[1] * b + u[2] * c + u[3] * d) : 0.f; };
                y[k][0] = sum(x[k].x, x[k + 1].x, x[k + 2].x, x[k + 3].x, w[0]), y[k][1] = sum(x[k].y, x[k + 1].y, x[k + 2].y, x[k + 3].y, w[1]);
                y[k][2] = sum(x[k].z, x[k + 1].z, x[k + 2].z, x[k + 3].z, w[2]), y[k][3] = sum(x[k].w, x[k + 1].w, x[k + 2].w, x[k + 3].w, w[3]);
            }
            if (vec <= kN) {
                float square[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) square[k] = y[k][0] * y[k][0] + y[k][1] * y[k][1] + y[k][2] * y[k][2] + y[k][3] * y[k][3];
                warp_sums(square, lane);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float unit = rsqrtf(square[k] + 1e-6f);
                    const int row = vec ? kN * (first + k) + vec - 1 : 16 * kTiles + first + k;
                    *reinterpret_cast<uint2*>(sm.k[0] + (row >> 4) * 16 * kDim + vector_at(row & 15, 4 * lane)) =
                        make_uint2(pack_bf16(y[k][0] * unit, y[k][1] * unit), pack_bf16(y[k][2] * unit, y[k][3] * unit));
                }
            } else {
                const int v = channel - kDim * (1 + kN), col = v % kGdpV;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int step = kN * (first + k) + v / kGdpV;
                    float2* const at = reinterpret_cast<float2*>(&sv.v[col >> 3][step >> 4][4 * (step & 7) + (col & 7) / 2]) + (step >> 3 & 1);
                    at[0] = make_float2(y[k][0], y[k][1]), at[2] = make_float2(y[k][2], y[k][3]);
                }
            }
        }
    }
    __syncthreads();
    if (tid < 17) {
        float p = 1.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (k >= tid) p *= s_decay[k];
            s_dec[tid][k] = p;
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int i = tid; i < (int) (sizeof(Vectors) / 16); i += 32 * kBlockWarps) reinterpret_cast<uint4*>(&to->x)[i] = reinterpret_cast<const uint4*>(&sm)[i];
#pragma unroll 1
    for (int i = tid; i < (int) (sizeof(Values) / 16); i += 32 * kBlockWarps) reinterpret_cast<uint4*>(&to->v)[i] = reinterpret_cast<const uint4*>(&sv)[i];
    if (tid < 16 * kTiles) {
        const int k = tid / kN;
        to->s.beta[tid] = s_beta[tid], to->s.beta_p[tid] = s_beta[tid] * s_dec[0][k], to->s.after[tid] = s_dec[k + 1][15];
    }
    if (tid < 16) to->s.p[tid] = s_dec[0][tid];
    if (warp >= kPieces) return;
    // the warp's piece: rows of tile a (the queries': kTiles), columns of tile b
    int a = 0, b = warp;
    while (b > a && a < kTiles) b -= ++a;
    if (warp >= kTiles * (kTiles + 1) / 2) a = kTiles, b = warp - kTiles * (kTiles + 1) / 2;
    float acc[2][4] = {};
#pragma unroll
    for (int k = 0; k < kDim; k += 16) {
        uint32_t x[4], y[2];
        load_rows(x, sm.k[0] + a * 16 * kDim, k, lane);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            ldsm_x2(y[0], y[1], sm.k[b] + vector_at(8 * c + (lane & 7), k + (lane & 8)));
            mma_bf16(acc[c], x, y[0], y[1]);
        }
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g + 8 * (i >> 1), step = 16 * b + 8 * c + 2 * t + (i & 1), sk = step / kN;
            const int tok = a < kTiles ? (16 * a + row) / kN : row;
            float v = acc[c][i] * s_dec[sk + 1][tok];
            if (a < kTiles) v = step < 16 * a + row ? -v * s_beta[16 * a + row] : 0.f;
            else if (sk > tok) v = 0.f;
            acc[c][i] = v;
            if (a == b) s_l[a][row][8 * c + 2 * t + (i & 1)] = v;
        }
    if (a == b) {   // (I + L)^-1, a lane a column
        __syncwarp();
        float x[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            float v = r == (lane & 15) ? 1.f : 0.f;
#pragma unroll
            for (int j = 0; j < r; ++j) v = __fmaf_rn(s_l[a][r][j], x[j], v);
            x[r] = v;
            if (lane < 16) s_inv[a][r][lane] = v;
        }
        __syncwarp();
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[c][i] = s_inv[a][g + 8 * (i >> 1)][8 * c + 2 * t + (i & 1)];
    }
#pragma unroll
    for (int c = 0; c < 2; ++c)
        reinterpret_cast<float4*>(to->s.piece[warp])[32 * c + lane] = make_float4(acc[c][0], acc[c][2], acc[c][1], acc[c][3]);
}

// The scan: a block of threads kValueRows value rows of a head's state, a warp eight, and a warp that brings the blocks into a
// ring of stages, each one's arrival and release an mbarrier. A warp never waits for another's sums.
constexpr int kValueRows = 16, kScanWarps = kValueRows / 8, kStages = 3;
struct Stage {
    Vectors x;
    Solve s;
};
static_assert(sizeof(Stage) == kStaged);
struct Ring {
    Stage stage[kStages];
    uint64_t full[kStages], empty[kStages];
};
__device__ __forceinline__ void bar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, int parity) {
    asm volatile("{\n.reg .pred done;\nwait_%=:\nmbarrier.test_wait.parity.shared.b64 done, [%0], %1;\n@!done bra wait_%=;\n}" ::"r"(smem_u32(b)), "r"(parity)
                 : "memory");
}

/// A product's sums x (lane 4 g + t: rows g and g + 8, columns 2 t and 2 t + 1) as a TF32 product's second operand.
struct Turned {
    float v[2][2];
};
__device__ __forceinline__ Turned turned(const float (&x)[4]) {
    Turned o;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t a = __float_as_uint(x[2 * i]), b = __float_as_uint(x[2 * i + 1]);
        const uint32_t low = flip8(__byte_perm(a, b, 0x5410)), high = flip8(__byte_perm(a, b, 0x7632));
        o.v[i][0] = __uint_as_float(__byte_perm(low, high, 0x5410)), o.v[i][1] = __uint_as_float(__byte_perm(low, high, 0x7632));
    }
    return o;
}
__device__ __forceinline__ void add_piece(float (&acc)[4], const float* piece, const Turned& x, int lane) {
#pragma unroll
    for (int i = 0; i < 2; ++i) mma_tf32(acc, reinterpret_cast<const uint4*>(piece)[32 * i + lane], x.v[i][0], x.v[i][1]);
}

__global__ void __launch_bounds__(32 * (kScanWarps + 1)) gdp_scan_blocks_kernel(const Block* __restrict__ blocks,
                                                                                const float* __restrict__ state, float* __restrict__ state_out, int rows,
                                                                                int heads, float* __restrict__ out) {
    extern __shared__ __align__(16) char smem[];
    Ring& ring = *reinterpret_cast<Ring*>(smem);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int h = blockIdx.x / (kGdpV / kValueRows), v0 = blockIdx.x % (kGdpV / kValueRows) * kValueRows + 8 * warp + 2 * t;
    const int nb = (rows + 15) / 16;
    if (threadIdx.x == 0)
#pragma unroll
        for (int i = 0; i < kStages; ++i) bar_init(&ring.full[i], 32), bar_init(&ring.empty[i], kScanWarps);
    __syncthreads();
    if (warp == kScanWarps) {
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const int s = b % kStages;
            if (b >= kStages) bar_wait(&ring.empty[s], (b / kStages - 1) & 1);
#pragma unroll 4
            for (int i = lane; i < kStaged / 16; i += 32)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(reinterpret_cast<uint4*>(&ring.stage[s]) + i)),
                             "l"(reinterpret_cast<const uint4*>(blocks + (size_t) b * heads + h) + i));
            asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_u32(&ring.full[s])) : "memory");
        }
        return;
    }
    const float* const from = state + ((size_t) h * kGdpV + v0) * kDim;
    float s[kKeyTiles][4];
#pragma unroll
    for (int m = 0; m < kKeyTiles; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[m][i] = from[(i & 1) * kDim + 16 * m + g + 8 * (i >> 1)];
    float4 v[kTiles];
    const auto fetch = [&](int b) {   // the steps' values
#pragma unroll
        for (int i = 0; i < kTiles; ++i) v[i] = blocks[(size_t) b * heads + h].v.v[blockIdx.x % (kGdpV / kValueRows) * (kValueRows / 8) + warp][i][lane];
    };
    fetch(0);
    const float unit = 1.0f / sqrtf((float) kDim);
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const int at = b % kStages;
        bar_wait(&ring.full[at], (b / kStages) & 1);
        const Vectors& x = ring.stage[at].x;
        const Solve& c = ring.stage[at].s;
        float d[kTiles][4] = {}, o[4] = {};
#pragma unroll
        for (int m = 0; m < kKeyTiles; ++m) {   // S0 k and S0 q
            const uint32_t b0 = flip8(pack_bf16(s[m][0], s[m][1])), b1 = flip8(pack_bf16(s[m][2], s[m][3]));
            uint32_t a[4];
#pragma unroll
            for (int i = 0; i < kTiles; ++i) load_rows(a, x.k[i], 16 * m, lane), mma_bf16(d[i], a, b0, b1);
            load_rows(a, x.q, 16 * m, lane), mma_bf16(o, a, b0, b1);
        }
#pragma unroll
        for (int i = 0; i < kTiles; ++i) {
            const float b0 = c.beta[16 * i + g], b1 = c.beta[16 * i + g + 8], p0 = c.beta_p[16 * i + g], p1 = c.beta_p[16 * i + g + 8];
            d[i][0] = b0 * v[i].x - p0 * d[i][0], d[i][1] = b0 * v[i].y - p0 * d[i][1];
            d[i][2] = b1 * v[i].z - p1 * d[i][2], d[i][3] = b1 * v[i].w - p1 * d[i][3];
        }
        if (b + 1 < nb) fetch(b + 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= c.p[g + 8 * (i >> 1)];
        uint32_t db[kTiles][2];
#pragma unroll
        for (int i = 0; i < kTiles; ++i) {   // the solve, a tile of steps at a time
            const Turned r = turned(d[i]);
            float y[4] = {};
            add_piece(y, c.piece[solve_piece(i, i)], r, lane);
            const Turned done = turned(y);
#pragma unroll
            for (int k = i + 1; k < kTiles; ++k) add_piece(d[k], c.piece[solve_piece(k, i)], done, lane);
            add_piece(o, c.piece[query_piece(i)], done, lane);
            const float w0 = c.after[16 * i + g], w1 = c.after[16 * i + g + 8];
            db[i][0] = flip8(pack_bf16(y[0] * w0, y[1] * w0)), db[i][1] = flip8(pack_bf16(y[2] * w1, y[3] * w1));
        }
#pragma unroll
        for (int k = 0; k < 2; ++k)
            if (const int r = 16 * b + g + 8 * k; r < rows && out)
                *reinterpret_cast<float2*>(out + ((size_t) r * heads + h) * kGdpV + v0) = make_float2(o[2 * k] * unit, o[2 * k + 1] * unit);
        const float decay = c.p[15];
#pragma unroll
        for (int m = 0; m < kKeyTiles; ++m) {
#pragma unroll
            for (int i = 0; i < 4; ++i) s[m][i] *= decay;
#pragma unroll
            for (int i = 0; i < kTiles; ++i) {
                uint32_t a[4];
                load_cols(a, x.k[i], 16 * m, lane);
                mma_bf16(s[m], a, db[i][0], db[i][1]);
            }
        }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(&ring.empty[at])) : "memory");
    }
    float* const to = state_out + ((size_t) h * kGdpV + v0) * kDim;
#pragma unroll
    for (int m = 0; m < kKeyTiles; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i) to[(i & 1) * kDim + 16 * m + g + 8 * (i >> 1)] = s[m][i];
}

}  // namespace

size_t gdp_prompt_bytes(int rows, const GdpShape& s) { return (size_t) ((rows + 15) / 16) * s.heads * sizeof(Block); }

void gdp_prompt(const GdpPrompt& a, int rows, const GdpShape& s, void* scratch, void* stream) {
    if (rows <= 0) return;
    if (s.n != kN || s.conv != kTaps) throw std::runtime_error("mistral5 gdp_prompt: the steps a token or the convolution's taps");
    const cudaStream_t st = (cudaStream_t) stream;
    auto* const blocks = static_cast<Block*>(scratch);
    const Inputs in{a.in, a.conv, a.hist, a.ab, a.a_log, a.dt_bias, a.ld, a.ld_ab, rows, s.heads};
    gdp_blocks_kernel<<<dim3((unsigned) s.heads, (unsigned) (rows + 15) / 16), 32 * kBlockWarps, 0, st>>>(in, blocks);
    cudaFuncSetAttribute(gdp_scan_blocks_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Ring));
    gdp_scan_blocks_kernel<<<(unsigned) (s.heads * (kGdpV / kValueRows)), 32 * (kScanWarps + 1), sizeof(Ring), st>>>(blocks, a.state, a.state_out, rows,
                                                                                                                     s.heads, a.out);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 gdp_prompt: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::mistral5
