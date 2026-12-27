// src/models/mistral5/kernels/experts.cu - the routed experts' IQ rows on the integer tensor cores
// (granite/models/mistral5/kernels.hpp): the pieces' order and a window's kernel. experts.cuh has the arithmetic.
//
// A piece is a 256-value block of sixteen rows, in the order of expert_order: what a lane reads of it lies in whole vectors,
// so its weights go straight into registers. A warp goes along the pieces of its rows alone, the next one's weights and
// activations on their way while one computes, and the parts of a row meet in one thread.
#include "experts.cuh"

#include <algorithm>

namespace granite::models::mistral5 {
namespace {

__device__ __forceinline__ uint32_t word2(const uint8_t* p) {   // a 2-byte aligned word
    const auto* a = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) a[0] | ((uint32_t) a[1] << 16);
}
/// Lane `lane`'s part of a piece from the file's blocks (row r's at in + r * stride) to `out`.
template <int F>
__device__ __forceinline__ void piece_order(const uint8_t* in, int stride, uint8_t* out, int lane) {
    using L = Fields<F>;
    constexpr bool iq3 = F == kIq3xxs || F == kIq3s, xxs = F == kIq3xxs || F == kIq2xxs;
    const int g = lane >> 2, t = lane & 3, l = t >> 1, q = 2 * g + l;
    if (L::pair && (t & 1)) return;
    uint32_t w[L::words + 1] = {}, tail[2] = {}, sc[4] = {}, d = 0;
    const auto put = [&](int at, uint32_t v) {
        w[at >> 5] |= v << (at & 31);
        if (at & 31) w[(at >> 5) + 1] |= v >> (32 - (at & 31));
    };
    for (int h8 = 0; h8 < 2; ++h8) {   // row g, then row g + 8
        const uint8_t* b = in + (size_t) (g + 8 * h8) * stride;
        for (int i = 0; i < 16; ++i) {
            const int s = i >> 1, h = i & 1, at = L::row * h8 + L::bits * i;
            uint32_t n;   // the signs of the pair's eight values
            if constexpr (xxs) {   // a file keeps seven: the eighth makes their number even
                const uint32_t v = (word2(F == kIq3xxs ? b + 66 + 4 * s : b + 6 + 8 * s) >> (7 * (2 * h + l))) & 127u;
                n = v ^ ((__popc(v) & 1u) << 7);
            } else {
                n = b[(F == kIq3s ? 74 : 34) + 4 * s + 2 * h + l];
            }
            const uint32_t mine = (n >> (4 * (t & 1))) & 15u, parity = __popc(n & 15u) & 1u;
            if constexpr (iq3) {
                const uint32_t index = b[2 + 8 * s + 4 * h + t];
                if constexpr (F == kIq3s) put(at, mine | (index | (((uint32_t) b[66 + s] >> (4 * h + t)) & 1u) << 8) << 4);
                else put(at, (mine & 7u) | index << 3), tail[h8] |= parity << i;
            } else {
                const uint32_t index = b[2 + (F == kIq2s ? 4 : 8) * s + 2 * h + l];
                if constexpr (F == kIq2s) put(at, (n & 15u) | (index | (((uint32_t) b[66 + s] >> (4 * h + 2 * l)) & 3u) << 8) << 4 | (n >> 4) << 14);
                else put(at, (n & 7u) | index << 3 | parity << 11 | ((n >> 4) & 7u) << 12);
            }
        }
        if constexpr (xxs) {
            uint32_t v = 0;
            for (int s = 0; s < 4; ++s) v |= (word2(F == kIq3xxs ? b + 66 + 4 * (4 * l + s) : b + 6 + 8 * (4 * l + s)) >> 28) << (4 * s);
            if constexpr (F == kIq3xxs) tail[h8] |= v << 16;
            else put(L::row * h8 + 240, v);
        } else if constexpr (F == kIq3s) {
            sc[h8] = word2(b + 106);
        } else {
            sc[2 * h8] = word2(b + 74), sc[2 * h8 + 1] = word2(b + 78);
        }
        d |= (uint32_t) *reinterpret_cast<const uint16_t*>(b) << (16 * h8);
    }
    const auto store = [&](int at, uint32_t v) { *reinterpret_cast<uint32_t*>(out + at) = v; };
    for (int i = 0; i < L::words; ++i) store(word_at<F>(i, L::pair ? q : lane), w[i]);
    if (F == kIq3xxs && !(t & 1)) store(L::after + 8 * q, tail[0]), store(L::after + 8 * q + 4, tail[1]);
    if (t == 0) {
        if constexpr (!xxs)
            for (int i = 0; i < (F == kIq3s ? 2 : 4); ++i) store(L::scales + (F == kIq3s ? 8 : 16) * g + 4 * i, sc[i]);
        store(L::d + 4 * g, d);
    }
}
constexpr int kMostBlocks = 16;   // a row's blocks of 256 values at most
// A block of threads sixteen rows of a matrix, a warp a piece.
template <int F>
__global__ void __launch_bounds__(256) expert_order_kernel(uint8_t* first, int64_t stride, int n, int tiles, int nb) {
    constexpr int B = Format<F>::bytes;
    __shared__ __align__(16) uint32_t in[kPieceRows * kMostBlocks * B / 4];
    const int bytes = kPieceRows * nb * B;
    for (int64_t i = blockIdx.x; i < (int64_t) n * tiles; i += gridDim.x) {
        uint8_t* const at = first + i / tiles * stride + i % tiles * bytes;
        for (int k = threadIdx.x; k < bytes / 4; k += blockDim.x) in[k] = reinterpret_cast<const uint32_t*>(at)[k];
        __syncthreads();
        for (int p = threadIdx.x >> 5; p < nb; p += blockDim.x / 32)
            piece_order<F>(reinterpret_cast<const uint8_t*>(in) + p * B, nb * B, at + (size_t) p * kPieceRows * B, threadIdx.x & 31);
        __syncthreads();
    }
}

// A window's experts run beside its other kernels: on part of the SMs (a short prompt's on all), and asking for more than half of
// an SM's shared memory, since an SM that holds a small request keeps what fits of it for this kernel's own blocks and none for
// another's.
constexpr int kFewEntries = 480;   // the entries at most: a block keeps the plan
constexpr int kWarps = 16, kWindowBlocks = 50, kRoomBytes = (64 << 10) + 16;
template <int F, bool UP>
struct Smem {
    alignas(16) float part[UP ? kWarps / 8 : 1][2][8][UP ? 128 + 4 : 4];   // UP: eight entries' rows of a team, on their way to its warps
    uint32_t table[Format<F>::table];
    unsigned long long ptr[kFewEntries];
    int32_t start[kFewEntries + 1], ent[kFewEntries];
};
/// A barrier of the eight warps of a team.
__device__ __forceinline__ void team_sync(int team) { asm volatile("barrier.sync.aligned %0, 256;\n" ::"r"(team + 1) : "memory"); }

// The items: 16 TW rows of a group's matrix (NB pieces a row) against the group's entries, eight a pass, for a team of TW warps.
// UP: an entry's activations are row ent[e] of x and its values go through the squared ReLU into y as int8, one group of 128
// a team; else they are row e of x and its values go to row ent[e] of out, fp32 [.][rows].
template <int F, int NB, bool UP>
__global__ void __launch_bounds__(32 * kWarps) expert_rows_kernel(const Plan plan, const I8Rows x, size_t w_off, int rows, const SquaredRelu relu2,
                                                                  const I8Rows y, float* __restrict__ out) {
    constexpr int TW = UP ? 8 : 1, T = 32 * kWarps, bytes = kPieceRows * Format<F>::bytes;
    static_assert(T > kFewEntries);
    extern __shared__ __align__(16) char smem[];
    auto& S = *reinterpret_cast<Smem<F, UP>*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, warp = tid >> 5, team = warp / TW, own = warp % TW;
    const int tiles = rows / (16 * TW), items = *plan.n_groups * tiles, stride = gridDim.x * (kWarps / TW);
    {
        unsigned long long at = 0;
        int32_t from = 0, e = 0;
        if (tid < plan.groups) at = plan.ptr[tid];
        if (tid < plan.entries) e = plan.ent[tid];
        if (tid <= plan.groups) from = plan.start[tid];
        if (tid < plan.groups) S.ptr[tid] = at;
        if (tid < plan.entries) S.ent[tid] = e;
        if (tid <= plan.groups) S.start[tid] = from;
    }
    __syncthreads();
    struct At {   // a step: piece p of an item against its entries from e
        int item, e, e1, p;
        const uint8_t* w;
    };
    const auto open = [&](At& a, int item) {
        a.item = item;
        if (item >= items) return;
        const int group = item / tiles;
        a.e = S.start[group], a.e1 = S.start[group + 1], a.p = 0;
        a.w = reinterpret_cast<const uint8_t*>(S.ptr[group]) + w_off + (size_t) (item % tiles * TW + own) * NB * bytes;
    };
    const auto after = [&](At a) {
        if (++a.p == NB) {
            a.p = 0, a.e += 8;
            if (a.e >= a.e1) open(a, a.item + stride);
        }
        return a;
    };
    struct In {   // what a lane reads for a step: weights, its entry's values and the scales of two entries
        Raw<F> w;
        uint4 x[4];
        float2 s[2];
    };
    const auto load = [&](In& in, const At& a) {
        if (a.item >= items) return;
        in.w.load(a.w + a.p * bytes, lane);
        const int ne = a.e1 - a.e;
        const auto row = [&](int c) { return (size_t) (UP ? S.ent[a.e + c] : a.e + c); };
#pragma unroll
        for (int i = 0; i < 4; ++i) in.x[i] = make_uint4(0u, 0u, 0u, 0u);
        if (g < ne) {
            const uint32_t* const q = x.q + row(g) * (64 * NB) + 64 * a.p + 4 * t;
#pragma unroll
            for (int i = 0; i < 4; ++i) in.x[i] = __ldg(reinterpret_cast<const uint4*>(q + 16 * i));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            in.s[i] = make_float2(0.f, 0.f);
            if (2 * t + i < ne) in.s[i] = __ldg(reinterpret_cast<const float2*>(x.s + row(2 * t + i) * (2 * NB) + 2 * a.p));
        }
    };
    At at;
    open(at, blockIdx.x + gridDim.x * team);
    In next;
    load(next, at);
    table_part<F>(S.table, tid, T);
    __syncthreads();
    float total[4] = {};
#pragma unroll 1
    for (int buf = 0; at.item < items;) {
        const At now = at;
        Part<F> wr[2];   // rows g and g + 8
#pragma unroll
        for (int h = 0; h < 2; ++h) decode<F>(next.w, h, t, S.table, wr[h]);
        float acc[4] = {};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int32_t sum[4] = {};
#pragma unroll
            for (int sb = 4 * half; sb < 4 * half + 4; ++sb) {
                const uint4 v = next.x[sb >> 1];
                const uint32_t a[4] = {wr[0].w[sb][0], wr[1].w[sb][0], wr[0].w[sb][1], wr[1].w[sb][1]};
                const uint32_t b0 = sb & 1 ? v.z : v.x, b1 = sb & 1 ? v.w : v.y;
                int32_t c[4];
                mma_s8(c, a, b0, F == kIq2s ? 0u : b1);
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[i] += c[i] * wr[i >> 1].odd(sb, 0);
                if constexpr (F == kIq2s) {   // the group's second half has its own scale
                    mma_s8(c, a, 0u, b1);
#pragma unroll
                    for (int i = 0; i < 4; ++i) sum[i] += c[i] * wr[i >> 1].odd(sb, 1);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn((float) sum[i], half ? next.s[i & 1].y : next.s[i & 1].x, acc[i]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) total[i] = __fmaf_rn(acc[i], wr[i >> 1].d, now.p ? total[i] : 0.f);
        at = after(now);
        load(next, at);
        if (now.p + 1 < NB) continue;
        const int ne = now.e1 - now.e, tile = now.item % tiles;
        if constexpr (UP) {   // the rows of an entry go to one warp; the other buffer keeps the last ones until the next barrier
            auto& part = S.part[team][buf];
#pragma unroll
            for (int i = 0; i < 4; ++i) part[2 * t + (i & 1)][16 * own + 8 * (i >> 1) + g] = total[i];
            team_sync(team);
            if (own < ne) {
                float v[4];
                load4(v, &part[own][4 * lane]);
                hidden_group(v, relu2, lane, y, (size_t) (now.e + own) * tiles + tile);
            }
            buf ^= 1;
        } else {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (2 * t + j >= ne) continue;
                float* const to = out + (size_t) S.ent[now.e + 2 * t + j] * rows + 16 * tile + g;
                to[0] = total[j], to[8] = total[2 + j];
            }
        }
    }
}

template <int F, int NB, bool UP>
void launch(const ExpertRun& r, const int32_t* ent, const I8Rows& x, size_t off, int rows, const I8Rows& y, float* out, cudaStream_t st) {
    constexpr auto kernel = expert_rows_kernel<F, NB, UP>;
    constexpr int bytes = std::max<int>(sizeof(Smem<F, UP>), kRoomBytes);
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess)
        throw std::runtime_error("mistral5 expert_rows: shared memory");
    const int blocks = r.entries > kRows * 16 ? 82 : kWindowBlocks;
    kernel<<<std::min(r.groups * (rows / 16), blocks), 32 * kWarps, bytes, st>>>(Plan{r.ptr, r.start, r.n_groups, ent, r.groups, r.entries}, x,
                                                                                        off, rows, SquaredRelu(r.cap), y, out);
}
template <int F>
void launch_up(const ExpertRun& r, const I8Rows& x, const I8Rows& hidden, cudaStream_t st) {
    launch<F, 3, true>(r, r.tok, x, 0, r.n_ff, hidden, nullptr, st);
}
template <int F>
void launch_down(const ExpertRun& r, const I8Rows& hidden, float* out, cudaStream_t st) {
    const size_t off = (size_t) r.n_ff * 3 * expert_block_bytes(r.up_type);
    if (r.n_ff == 2048) launch<F, 8, false>(r, r.dst, hidden, off, r.n_embd, {}, out, st);
    else launch<F, 16, false>(r, r.dst, hidden, off, r.n_embd, {}, out, st);
}

}  // namespace

void expert_order(void* first, int64_t stride, int n, int rows, int width, int type, void* stream) {
    if (((size_t) first | (size_t) stride) & 15 || rows % kPieceRows || width % 256 || width > 256 * kMostBlocks)
        throw std::invalid_argument("mistral5 expert_order: the matrices' place or shape");
    const auto launch = [&](auto kernel) {
        const int tiles = rows / kPieceRows;
        kernel<<<(unsigned) std::min<int64_t>((int64_t) n * tiles, 1 << 16), 256, 0, (cudaStream_t) stream>>>(static_cast<uint8_t*>(first), stride, n,
                                                                                                              tiles, width / 256);
    };
    switch (type) {
        case kIq2xxs: launch(expert_order_kernel<kIq2xxs>); break;
        case kIq3xxs: launch(expert_order_kernel<kIq3xxs>); break;
        case kIq3s: launch(expert_order_kernel<kIq3s>); break;
        case kIq2s: launch(expert_order_kernel<kIq2s>); break;
        default: throw std::invalid_argument("mistral5 expert_order: the experts' format");
    }
    check("expert_order");
}

void expert_rows(const ExpertRun& r, const I8Rows& x, const I8Rows& hidden, float* out, void* stream) {
    if (r.groups <= 0) return;
    if (r.entries < r.groups) throw std::invalid_argument("mistral5 expert_rows: fewer entries than groups");
    if (r.n_embd != 768 || (r.n_ff != 2048 && r.n_ff != 4096) || !expert_format(r.up_type, true) || !expert_format(r.down_type, false))
        throw std::invalid_argument("mistral5 expert_rows: the experts' shapes or formats");
    const auto st = (cudaStream_t) stream;
    if (r.entries > kFewEntries) return expert_chunk(r, x, hidden, out, st);
    if (r.up_type == kIq3s) launch_up<kIq3s>(r, x, hidden, st);
    else if (r.up_type == kIq3xxs) launch_up<kIq3xxs>(r, x, hidden, st);
    else launch_up<kIq2xxs>(r, x, hidden, st);
    if (r.down_type == kIq3xxs) launch_down<kIq3xxs>(r, hidden, out, st);
    else if (r.down_type == kIq2s) launch_down<kIq2s>(r, hidden, out, st);
    else launch_down<kIq3s>(r, hidden, out, st);
    check("expert_rows");
}

}  // namespace granite::models::mistral5
