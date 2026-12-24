// src/models/qwen4exp/kernels/hc_read.cu - the hyper-connection read (hc_read.hpp): one launch of 64 blocks per window
// of up to eight rows.
//
// The read is a chain of short stages (share, encode, down, up) whose time is latency, not bytes or products, so the blocks
// do ahead of the chain whatever does not depend on it, as long as the chain's own words do not queue behind it: the L2
// answers in order, and the matrices' 4 MB keep it busy for 5 us.
//   - 32 down blocks (8 rank rows each, all 16 segments) first send the card's share of the write, to this launch's encoders
//     and to the other card. Then they ask for their weights, clear the words of the read before and wait for the codes.
//   - 32 up blocks (64 features of all four streams each): the first 4 T of them encode one stream each (R', the norm, xn,
//     its E4M3 codes and segment scales, then the injection partials). They ask for their weights once xn is there.
// Both take their weights in groups, each used as soon as it is in.
//
// The stages hand over words that are their own signal: a zero is an empty word, and what is stored is the value's
// complement, which only one NaN pattern turns into a zero (it is stored as another NaN). There are three banks of them.
// A window's first read fills bank 0 and the others 1 and 2 in turn; each clears the bank of the read before, whose readers
// ended with that launch, and the first one clears 1 and 2. All 64 blocks fit on the card at once, one an SM, so a block may
// wait for any other.
//
// The write, the norm, the codes and the injections are hc_read.cuh's arithmetic: R' and inject have the same bits here and
// in a prompt chunk (hc_prompt.cu).
#include "granite/models/qwen4exp/kernels/hc_read.hpp"

#include "hc_read.cuh"
#include "granite/kernels/peer_exchange.cuh"

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace granite::models::qwen4exp {
namespace {

using namespace hc;

constexpr int kDownRows = 8;             // rank rows a down block
constexpr int kDownBlocks = kLr / kDownRows;
constexpr int kUpFeat = 64;              // features an up block (of every stream)
constexpr int kUpBlocks = kH / kUpFeat;
constexpr int kBlocks = kDownBlocks + kUpBlocks;
constexpr int kEncThreads = kH / 8;      // the threads that encode a stream, 8 values each
constexpr int kWeightBytes = 8 * 16 * kThreads;   // a block's weights, down or up
constexpr int kLoStride = kLr / 4 + 2;   // shared row stride of lo's operands, in uint2: neighbouring rows 16 bytes apart in the banks
static_assert(kUpBlocks == kS * kHcReadRows, "one stream an up block at the widest window");
static_assert(kThreads / 32 == kSegs && kSeg == 8 * 64, "a down block's warp takes one segment, 64 bytes a step");
static_assert(kThreads / 32 == kS * (kUpFeat / 16), "an up block's warp takes 16 features of one stream");
static_assert(kWeightBytes == kDownRows * kD && kWeightBytes == kUpFeat * kS * kLr, "eight steps of 16 bytes a thread");
static_assert(kThreads / 32 == 2 * kHcReadRows, "an up block's warp takes one q8_1 block of one row");

struct Row {   // every word the complement of its value, zero while empty
    uint32_t codes[kD / 4];        // E4M3, four a word (pack_codes)
    uint32_t xn[kD / 2];           // bf16, two a word
    uint32_t lo[kLr];              // f32
    uint32_t inj[kSegs][4];        // f32
    uint32_t scale[kSegs];         // f32
    uint32_t pad[48];
    uint32_t share[kH / 2];        // the card's share of the write, f16, two a word (peer_exchange.hpp)
};
struct Words {
    Row bank[3][kHcReadRows];
};
constexpr int kRowWords = sizeof(Row) / sizeof(uint4);
static_assert(sizeof(Row) % 128 == 0, "a row starts on a cache line");
/// The bank read `index` of a window fills: 0, then 1 and 2 in turn. The next read clears it. A window's first read clears 1
/// and 2, whichever the window before ended on.
__device__ __forceinline__ int bank_of(int index) { return index == 0 ? 0 : 2 - (index & 1); }

// ---- words -------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t word_of(uint32_t v) { return v != 0xFFFFFFFFu ? ~v : 0x80000000u; }
__device__ __forceinline__ void put(uint32_t* p, uint32_t w) { *(volatile uint32_t*) p = w; }
__device__ __forceinline__ void put(uint32_t* p, float v) { put(p, word_of(__float_as_uint(v))); }
__device__ __forceinline__ uint4 look4(const uint32_t* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t least(const uint4& v) { return min(min(v.x, v.y), min(v.z, v.w)); }
/// The four words at p once they are full, still complemented.
__device__ __forceinline__ uint4 take4(const uint32_t* p) {
    uint4 v;
    do v = look4(p);
    while (least(v) == 0u);
    return v;
}
/// Steps M0 .. M1 - 1 of a row's codes, 64 bytes apart, once all of them are full, still complemented.
template <int M0, int M1>
__device__ __forceinline__ void take_steps(const uint32_t* p, uint4 (&v)[8]) {
    uint32_t low;
    do {
        low = ~0u;
#pragma unroll
        for (int m = M0; m < M1; ++m) {
            v[m] = look4(p + 16 * m);
            low = min(low, least(v[m]));
        }
    } while (low == 0u);
}
__device__ __forceinline__ float take(const uint32_t* p) {
    uint32_t v;
    do v = *(const volatile uint32_t*) p;
    while (v == 0u);
    return __uint_as_float(~v);
}
// xn's codes travel packed for the products: of each four codes, bytes 0 and 2 already are the f16 pair that e4m3_even
// makes (bits 15 and 13..7 of each half), and bytes 1 and 3 sit in the bits that pair leaves zero (sign in 14, the rest in
// 6..0). Four finite codes never pack to all ones, so their complement is never an empty word.
__device__ __forceinline__ uint32_t pack_codes(uint32_t c) {
    return e4m3_even(c) | ((c >> 1) & 0x40004000u) | ((c >> 8) & 0x007F007Fu);
}
/// The f16 pairs of a stored (complemented) word.
__device__ __forceinline__ uint32_t packed_even(uint32_t w) { return ~w & 0xBF80BF80u; }
__device__ __forceinline__ uint32_t packed_odd(uint32_t w) {
    const uint32_t v = ((w << 7) & 0x7FFF7FFFu) | ((w << 1) & 0x80008000u);
    return ~v & 0xBF80BF80u;
}

/// The block's weights on their way into shared memory: 16 bytes a thread and step, a group a step, so a step can be used
/// as soon as it is there (loads into registers would share one scoreboard and all wait for the last one).
__device__ __forceinline__ void fetch(uint4* to, const uint8_t* from) {
    const uint32_t at = (uint32_t) __cvta_generic_to_shared(to);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(at), "l"(from));
}
__device__ __forceinline__ void fetched() { asm volatile("cp.async.commit_group;"); }
/// Every step is there but the last N.
template <int N> __device__ __forceinline__ void arrived() { asm volatile("cp.async.wait_group %0;" : : "n"(N)); }

// ---- the write -----------------------------------------------------------------------------------------------------------

/// A thread's values of the routed experts' combine for row t, with native_moe.cu's bits: w0 p0, then fma over the other
/// picks, then the (gated) shared row.
__device__ __forceinline__ void combine(const HcReadArgs& a, int t, int d, float (&b)[8]) {
    const float* p = a.c_parts + (size_t) t * kHcPicks * kH + d;
    const float* w = a.c_w + (size_t) t * kHcPicks;
    float x[kHcPicks][8], wj[kHcPicks], shared[8], gate = 0.f;   // every load before the sum
#pragma unroll
    for (int j = 0; j < kHcPicks; ++j) load8(p + (size_t) j * kH, x[j]);
    if (a.c_shared != nullptr) load8(a.c_shared + (size_t) t * kH + d, shared);
    if (a.c_shared_gate != nullptr) gate = a.c_shared_gate[t];
#pragma unroll
    for (int j = 0; j < kHcPicks; ++j) wj[j] = w[j];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        b[k] = __fmul_rn(x[0][k], wj[0]);
#pragma unroll
        for (int j = 1; j < kHcPicks; ++j) b[k] = fmaf(x[j][k], wj[j], b[k]);
    }
    if (a.c_shared != nullptr) {
        const float g = __fdividef(1.f, 1.f + __expf(-gate));
#pragma unroll
        for (int k = 0; k < 8; ++k) b[k] = __fadd_rn(b[k], a.c_shared_gate != nullptr ? __fmul_rn(shared[k], g) : shared[k]);
    }
}
/// The card's share of the write, eight values a thread, to this read's encoders and to the other card's. Every block of
/// `blocks` calls it, and returns once its words are on their way.
__device__ __forceinline__ void send_share(const HcReadArgs& a, Row* rows, int block, int blocks) {
    const int i = block * (kH / 8 / blocks) * a.T + threadIdx.x, t = i / (kH / 8), d = i % (kH / 8) * 8;
    if ((int) threadIdx.x < kH / 8 / blocks * a.T) {
        using granite::kernels::ll_word;
        float b[8];
        if (a.c_parts != nullptr) combine(a, t, d, b);
        else load8(a.bo_prev + (size_t) t * kH + d, b);
        const uint4 w = make_uint4(ll_word(b[0], b[1]), ll_word(b[2], b[3]), ll_word(b[4], b[5]), ll_word(b[6], b[7]));
        if (a.send_ll[0] != nullptr) granite::kernels::ll_send(a.send_ll[a.index & 1] + ((size_t) t * kH + d) / 2, w);
        granite::kernels::ll_send(&rows[t].share[d / 2], w);
    }
    __syncthreads();
}

// ---- the two kinds of block ----------------------------------------------------------------------------------------------

__device__ __forceinline__ void down_block(const HcReadArgs& a, Words* ws, uint4* s_weights, int item) {
    __shared__ float s_part[kSegs][kDownRows][8];
    __shared__ float s_scale[8][kSegs];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, q = lane & 3;
    const int r0 = item * kDownRows, T = a.T;
    Row* rows = ws->bank[bank_of(a.index)];
    if (a.apply) send_share(a, rows, item, kDownBlocks);
    // A = the rank rows (8 real, 8 zero): warp w on segment w
    const uint8_t* wr = a.down_codes + (size_t) (r0 + g) * kD + (size_t) w * kSeg + 16 * q;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        fetch(&s_weights[m * kThreads + tid], wr + 64 * m);
        fetched();
    }
    const float sd = granite::kernels::f32_from_bf16(a.down_scales[r0 + ((tid >> 3) & 7)]);
    {   // the words of the read before
        uint4* to = reinterpret_cast<uint4*>(ws->bank[a.index == 0 ? 1 : bank_of(a.index - 1)]);
        const int n = (a.index == 0 ? 2 * kHcReadRows : T) * kRowWords;
        for (int i = item * kThreads + tid; i < n; i += kDownBlocks * kThreads) to[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    // B = the rows' xn codes (column = row of the window), in two halves: the second one's registers are the first
    // weights' until those are used
    const uint32_t* xc = &rows[g].codes[w * (kSeg / 4) + 4 * q];
    uint4 xb[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) xb[m] = make_uint4(~0u, ~0u, ~0u, ~0u);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const auto step = [&](int m) {   // once its weights are there
        const uint4 wa = s_weights[m * kThreads + tid];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t bw = word(xb[m], j), aw = word(wa, j);
            mma16816(c, e4m3_even(aw), 0u, e4m3_odd(aw), 0u, packed_even(bw), packed_odd(bw));
        }
    };
    if (g < T) {
        xb[0] = take4(xc);   // one step of the eight while the row is not there, not to flood the L2
        take_steps<1, 4>(xc, xb);
    }
    arrived<7>();
    step(0);
    if (g < T)
#pragma unroll
        for (int m = 4; m < 8; ++m) xb[m] = look4(xc + 16 * m);
    arrived<6>();
    step(1);
    arrived<5>();
    step(2);
    arrived<4>();
    step(3);
    if (g < T && min(min(least(xb[4]), least(xb[5])), min(least(xb[6]), least(xb[7]))) == 0u) take_steps<4, 8>(xc, xb);
    arrived<3>();
    step(4);
    arrived<2>();
    step(5);
    arrived<1>();
    step(6);
    arrived<0>();
    step(7);
    s_part[w][g][2 * q] = c[0];
    s_part[w][g][2 * q + 1] = c[1];
    if (tid < T * kSegs) s_scale[tid / kSegs][tid % kSegs] = take(&rows[tid / kSegs].scale[tid % kSegs]) * kProdScale;
    __syncthreads();
    // the segments' partials times their scales, one fma chain per (rank row, window row) in segment order
    if (tid < kDownRows * 8) {
        const int r = tid >> 3, tt = tid & 7;
        if (tt < T) {
            float sum = 0.f;
#pragma unroll
            for (int p = 0; p < kSegs; ++p) sum = fmaf(s_part[p][r][tt], s_scale[tt][p], sum);
            put(&rows[tt].lo[r0 + r], hc_silu(sum * sd * .25f));
        }
    }
}

__device__ __forceinline__ void up_block(const HcReadArgs& a, Words* ws, uint4* s_weights, int item) {
    __shared__ __align__(16) uint2 s_lo[kHcReadRows][kLoStride];
    __shared__ __align__(16) uint16_t s_xn[kHcReadRows][kS][kUpFeat];
    __shared__ float s_g[kHcReadRows][kS][kUpFeat];
    __shared__ float s_lmax[kThreads / 32], s_lscale[kHcReadRows], s_sums[8], s_max[8], s_dots[4][8];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, q = lane & 3;
    const int T = a.T, d0 = item * kUpFeat, s = w >> 2, f0 = 16 * (w & 3);
    // the encoded stream: row et, stream es, the thread's values ed .. ed + 7
    const bool enc = item < kS * T && tid < kEncThreads;
    const int et = item / kS, es = item % kS, ed = tid * 8;
    float v[8], wn[8], b[8];
    Row* rows = ws->bank[bank_of(a.index)];
    if (enc) {
        load8(a.R + (size_t) item * kH + ed, v);
        load8(a.w_norm + (size_t) es * kH + ed, wn);
    }
    const float inj_prev = enc && a.apply ? a.inj_prev[item] : 0.f;
    if (enc && a.apply) {
        const size_t at = ((size_t) et * kH + ed) / 2;
        granite::kernels::ll_take(&rows[et].share[ed / 2], b, nullptr);
        if (a.peer_ll[0] != nullptr) {
            float p[8];
            granite::kernels::ll_take(a.peer_ll[a.index & 1] + at, p, a.abort);
#pragma unroll
            for (int k = 0; k < 8; ++k) b[k] += p[k];
        }
    }
    if (a.edit != nullptr) edit_write(b, a.edit, a.edit_scale, ed, 0, w & 7, lane, enc);
    if (enc) {
        if (a.apply) {
            const float gate = hc_gate(inj_prev);
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = fmaf(b[k], gate, v[k]);
        }
        if (a.R_out != nullptr && (a.apply || a.R_out != a.R)) store8(a.R_out + (size_t) item * kH + ed, v);
        // the stream's RMS: thread sums, warps (shfl down), the 8 warps
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += v[k] * v[k];
        sum = sum_down(sum);
        if (lane == 0) s_sums[w] = sum;
    }
    __syncthreads();
    float x[8];
    uint32_t xb[4];
    if (enc) {
        const float partial = lane < 8 ? s_sums[lane] : 0.f;
        const float rms = sum_down<8>(partial);
        const float inverse = rsqrtf(__shfl_sync(0xffffffffu, rms, 0) * (1.f / kH) + a.eps);
        const float maximum = norm_values(v, wn, inverse, x, xb);
        if (lane == 0) s_max[w] = maximum;
    }
    __syncthreads();
    if (enc) {   // a segment is two warps
        const int seg = es * 4 + (w >> 1);
        const float scale = fmaxf(s_max[w], s_max[w ^ 1]) / 448.f;
        const float inv = scale > 0.f ? 1.f / scale : 0.f;
        uint32_t c[2] = {0u, 0u};
#pragma unroll
        for (int k = 0; k < 8; ++k) c[k >> 2] |= e4m3_code(x[k] * inv) << (8 * (k & 3));
        uint32_t* to = &rows[et].codes[(es * kH + ed) / 4];
        asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" : : "l"(to), "r"(~pack_codes(c[0])), "r"(~pack_codes(c[1])) : "memory");
        if ((w & 1) == 0 && lane == 0) put(&rows[et].scale[seg], scale);
        to = &rows[et].xn[(es * kH + ed) / 2];
        asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" : : "l"(to), "r"(word_of(xb[0])), "r"(word_of(xb[1])),
                     "r"(word_of(xb[2])), "r"(word_of(xb[3])) : "memory");
    }
    if (tid < 32 * T) {
        const int tt = tid >> 5, ss = (tid >> 3) & 3, c8 = (tid & 7) * 8;
        const uint4 u = take4(&rows[tt].xn[(ss * kH + d0 + c8) / 2]);
        *reinterpret_cast<uint4*>(&s_xn[tt][ss][c8]) = make_uint4(~u.x, ~u.y, ~u.z, ~u.w);
    }
    __syncthreads();   // xn is there, so the codes are out: nothing the chain waits for queues behind these loads
    uint4 wi[4];
    if (enc && a.w_inject != nullptr)
#pragma unroll
        for (int j = 0; j < 4; ++j) wi[j] = *reinterpret_cast<const uint4*>(a.w_inject + (size_t) (j * kS + es) * kH + ed);
    // the up rows' weights, behind the down blocks': features f0 + g and f0 + g + 8, 64 bytes a step
    const size_t row = (size_t) s * kH + d0 + f0 + g;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        fetch(&s_weights[2 * m * kThreads + tid], a.up_codes + row * kLr + 64 * m + 16 * q);
        fetch(&s_weights[(2 * m + 1) * kThreads + tid], a.up_codes + (row + 8) * kLr + 64 * m + 16 * q);
        fetched();
    }
    const float su0 = granite::kernels::f32_from_bf16(a.up_scales[row]);
    const float su8 = granite::kernels::f32_from_bf16(a.up_scales[row + 8]);
    if (a.w_inject != nullptr) {
        if (enc)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float acc = sum_down(inject_dot(wi[j], x));
                if (lane == 0) s_dots[j][w] = acc;
            }
        __syncthreads();
        if (enc && (w & 1) == 0 && lane < 4) put(&rows[et].inj[es * 4 + (w >> 1)][lane], s_dots[lane][w] + s_dots[lane][w + 1]);
    }
    if (a.peer_ll[0] != nullptr) {
        // This block holds a value of xn of every stream of every row, and each comes from its stream's norm, so from all
        // the words of its row: every word has been read.
        __syncthreads();
        constexpr int n = kUpFeat / 8;   // uint4 a row
        if (tid < n * T) reinterpret_cast<uint4*>(a.peer_ll[a.index & 1])[item * n * T + tid] = make_uint4(0u, 0u, 0u, 0u);
    }
    // lo to E4M3: row tt = tid / 64, four values a thread; its amax over two warps
    {
        const int tt = tid >> 6, l = tid & 63;
        float lv[4] = {0.f, 0.f, 0.f, 0.f}, mx = 0.f;
        if (tt < T) {
            const uint4 u = take4(&rows[tt].lo[4 * l]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                lv[k] = __uint_as_float(~word(u, k));
                mx = fmaxf(mx, fabsf(lv[k]));
            }
        }
        mx = warp_amax(mx);
        if (lane == 0) s_lmax[w] = mx;
        __syncthreads();
        if (tt < T) {
            const float scale = fmaxf(s_lmax[2 * tt], s_lmax[2 * tt + 1]) / 448.f;
            const float inv = scale > 0.f ? 1.f / scale : 0.f;
            uint32_t c = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) c |= e4m3_code(lv[k] * inv) << (8 * k);
            s_lo[tt][l] = make_uint2(e4m3_even(c), e4m3_odd(c));
            if (l == 0) s_lscale[tt] = scale * kProdScale;
        }
        __syncthreads();
    }
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const auto step = [&](int m) {   // once its weights are there
        const uint4 u0 = s_weights[2 * m * kThreads + tid], u8 = s_weights[(2 * m + 1) * kThreads + tid];
        const uint4* p = reinterpret_cast<const uint4*>(&s_lo[g][16 * m + 4 * q]);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u), y[2] = {g < T ? p[0] : z, g < T ? p[1] : z};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t w0 = word(u0, j), w8 = word(u8, j);
            mma16816(c, e4m3_even(w0), e4m3_even(w8), e4m3_odd(w0), e4m3_odd(w8), word(y[j >> 1], 2 * (j & 1)),
                     word(y[j >> 1], 2 * (j & 1) + 1));
        }
    };
    arrived<3>();
    step(0);
    arrived<2>();
    step(1);
    arrived<1>();
    step(2);
    arrived<0>();
    step(3);
    // c0, c1: feature f0 + g, rows 2q, 2q + 1; c2, c3: feature f0 + g + 8
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int tt = 2 * q + k;
        if (tt < T) {
            const float ls = s_lscale[tt];
            const float x0 = granite::kernels::f32_from_bf16(s_xn[tt][s][f0 + g]);
            const float x8 = granite::kernels::f32_from_bf16(s_xn[tt][s][f0 + g + 8]);
            s_g[tt][s][f0 + g] = hc_sigmoid(c[k] * ls * su0) * x0;
            s_g[tt][s][f0 + g + 8] = hc_sigmoid(c[2 + k] * ls * su8) * x8;
        }
    }
    __syncthreads();
    const int tt = w >> 1, f = 32 * (w & 1) + lane;
    if (tt < T) {
        float acc = 0.f;
#pragma unroll
        for (int ss = 0; ss < kS; ++ss) acc += s_g[tt][ss][f];
        const float y = granite::kernels::half_value(granite::kernels::half_bits(acc * .25f));
        a.mixed[(size_t) tt * kH + d0 + f] = y;
        if (a.xq != nullptr) {
            const float amax = warp_amax(fabsf(y)), sum = sum_xor(y);
            const float dq = granite::kernels::q8_1_finite(amax / 127.0f);
            uint8_t* blk = static_cast<uint8_t*>(a.xq) + ((size_t) tt * (kH / 32) + (d0 + 32 * (w & 1)) / 32) * 36;
            blk[4 + lane] = (uint8_t) granite::kernels::q8_1_quant(y, dq, amax);
            if (lane == 0) *reinterpret_cast<half2*>(blk) = granite::kernels::q8_1_ds(dq, sum);
        }
    }
    // the injections' 16 segment partials in segment order
    static_assert(kSegs == 16 && kUpBlocks >= 4 * kHcReadRows);
    if (a.w_inject != nullptr && item < 4 * T && tid < kSegs) {
        const float part = take(&rows[item / 4].inj[tid][item & 3]);
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < kSegs; ++i) dot += __shfl_sync(0xffffu, part, i);
        if (tid == 0) a.inject_out[item] = dot;
    }
}

__global__ void __launch_bounds__(kThreads, 1) hc_read_kernel(const HcReadArgs a) {
    Words* ws = static_cast<Words*>(a.scratch);
    extern __shared__ __align__(16) uint4 s_weights[];
    if (blockIdx.x < kDownBlocks) down_block(a, ws, s_weights, blockIdx.x);
    else up_block(a, ws, s_weights, blockIdx.x - kDownBlocks);
}

// the shared-memory opt-in is per device
void raise_smem() {
    static std::atomic<bool> raised[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) throw std::runtime_error("qwen4exp hc_read: no device");
    if (raised[dev].load(std::memory_order_acquire)) return;
    if (cudaFuncSetAttribute(hc_read_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kWeightBytes) != cudaSuccess)
        throw std::runtime_error("qwen4exp hc_read: the shared-memory opt-in failed");
    raised[dev].store(true, std::memory_order_release);
}

bool aligned(const void* p, size_t n) { return (reinterpret_cast<uintptr_t>(p) % n) == 0; }

void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("qwen4exp hc_read: ") + what);
}

}  // namespace

size_t hc_read_scratch_bytes() { return sizeof(Words); }

void hc_read(const HcReadArgs& a, void* stream) {
    need(a.T >= 1 && a.T <= kHcReadRows && a.index >= 0, "rows and index");
    need(a.R && aligned(a.R, 16) && a.mixed && a.w_norm && a.scratch && aligned(a.scratch, 16), "buffers");
    need(a.down_codes && aligned(a.down_codes, 16) && a.down_scales && a.up_codes && aligned(a.up_codes, 16) &&
             a.up_scales,
         "the matrices");
    need(!a.w_inject || (aligned(a.w_inject, 16) && a.inject_out), "the injection");
    need(!a.R_out || aligned(a.R_out, 16), "R_out");
    need(!a.xq || aligned(a.xq, 4), "xq");
    if (a.apply) {
        need(a.R_out && a.inj_prev, "the fold's R_out and gate");
        if (a.c_parts) {
            need(aligned(a.c_parts, 16) && a.c_w && a.c_k == kHcPicks && (!a.c_shared || aligned(a.c_shared, 16)),
                 "the combine");
        } else {
            need(a.bo_prev && aligned(a.bo_prev, 16), "bo_prev");
        }
    }
    need(!a.edit || (a.apply && aligned(a.edit, 16)), "the write's edit");
    need(!a.peer_ll[0] == !a.send_ll[0], "both cards' LL buffers");
    if (a.peer_ll[0]) {
        need(a.apply && a.abort, "the exchange's write and abort word");
        for (int p = 0; p < 2; ++p)
            need(a.peer_ll[p] && aligned(a.peer_ll[p], 16) && a.send_ll[p] && aligned(a.send_ll[p], 16), "the LL buffers");
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    raise_smem();
    hc_read_kernel<<<kBlocks, kThreads, kWeightBytes, s>>>(a);
    const cudaError_t e = stream ? cudaGetLastError() : cudaDeviceSynchronize();
    if (e != cudaSuccess) throw std::runtime_error(std::string("qwen4exp hc_read: ") + cudaGetErrorString(e));
}

}  // namespace granite::models::qwen4exp
