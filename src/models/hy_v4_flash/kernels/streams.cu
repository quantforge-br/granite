// src/models/hy_v4_flash/kernels/streams.cu - the four streams between two sublayers (granite/models/hy_v4_flash/kernels.hpp), and what the
// n-gram table adds to them.
//
// A step over a row needs three of the row's sums, each of what the one before it made: the norm of the sublayer's output, the norm
// of the streams with it in them, the norm of their mix. With v the output times its weights and k_s what stream s takes of it,
// the new streams are h_s + k_s v, and every one of those sums is a combination of products of h_s, v and the mixer's rows, whose
// coefficients are known once all of them are. So the row is read once and summed once.
//
// kStreamParts blocks share a row. Each leaves its sums in memory and counts itself, waits until all have, and adds the parts in
// their order; so the row's bits depend on the row alone. It then writes its columns, which it still has in registers.
//
// A prompt's rows go to kStreamGroups groups of blocks, all of them on the card at once: a block goes from row to row, with the
// mixer's columns in the processor's cache, and never waits for one that has no place yet. A group's turns count on, and
// the sums of two of them have a place each: a block that adds a turn's parts may be behind one that leaves the next turn's.
#include "words.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kCols = kEmbd / kStreamParts, kWarps = kCols / 32, kSums = kStreamSums / kStreamParts;
static_assert(kCols == 32 * kWarps && kWarps == 6 && kSums == 64);

/// What a launch adds to the streams, of a thread's column.
struct Added {
    float v;         ///< the sublayer's output times its weights, not normed; a token's embedding
    float u;         ///< not weighted
    bool normed;     ///< whether the output is still to be normed
    float post[kStreams];
};

/// The words of a block's columns, 192 values as 96 words, by eight columns a thread; everyone's after it.
__device__ __forceinline__ void take_block(uint32_t (&got)[kCols / 2], uint32_t* from, uint32_t* abort) {
    const int tid = threadIdx.x;
    if ((tid & 7) == 0) {
        *reinterpret_cast<uint4*>(got + tid / 2) = take_words(from + tid / 2, abort);
        *reinterpret_cast<uint4*>(from + tid / 2) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
}

__device__ __forceinline__ Added added_by(const Update& u, const float* post, int t, int first, uint32_t (&got)[kCols / 2], uint32_t* abort) {
    const int tid = threadIdx.x, col = first + tid;
    Added a = {0.0f, 0.0f, false, {0.0f, 0.0f, 0.0f, 0.0f}};
    if (u.tokens != nullptr) {
        const int row = u.tokens[t] - u.first;
        uint32_t w;
        if (row >= 0 && row < kVocab / 2) {
            const uint16_t* const e = u.embd + (size_t) row * kEmbd;
            if ((tid & 7) == 0 && u.link.to != nullptr) {
                const uint4 x = __ldg(reinterpret_cast<const uint4*>(e + col));
                bk::ll_send(u.link.to + ((size_t) t * kEmbd + col) / 2, make_uint4(filled(x.x), filled(x.y), filled(x.z), filled(x.w)));
            }
            w = __ldg(e + col);
        } else if (u.embd_other != nullptr) {
            w = u.embd_other[(size_t) (u.tokens[t] - (kVocab / 2 - u.first)) * kEmbd + col];
        } else {
            take_block(got, u.link.from + ((size_t) t * kEmbd + first) / 2, abort);
            w = ~got[tid / 2] >> (16 * (tid & 1)) & 0xffffu;
        }
        a.v = bf(w);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) a.post[s] = 1.0f;
    } else if (u.own != nullptr) {
        a.u = bk::half_value(u.own[(size_t) t * kEmbd + col]);
        if (u.other != nullptr) {
            a.u = __fadd_rn(a.u, bk::half_value(u.other[(size_t) t * kEmbd + col]));
        } else if (u.link.from != nullptr) {
            take_block(got, u.link.from + ((size_t) t * kEmbd + first) / 2, abort);
            a.u = __fadd_rn(a.u, bk::half_value(~got[tid / 2] >> (16 * (tid & 1)) & 0xffffu));
        }
        a.v = __fmul_rn(a.u, __ldg(u.norm + col));
        a.normed = true;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) a.post[s] = post[t * kStreams + s];
    }
    return a;
}

/// The sums over a row of each thread's x, for everyone in `all`: over the warp, the block's warps, the row's blocks. `turn`: how many rows
/// the group has had before it; `last`: it has none after it.
__device__ __forceinline__ void sum_row(float (&x)[kSums], float (&part)[kWarps][kSums], float (&all)[kSums], float* sums, uint32_t* arrived, int turn, bool last,
                                        uint32_t* abort) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = blockIdx.y;
    // a step halves the sums that a lane still has a part of: lane l ends with 2 l and 2 l + 1
    const auto fold = [&](auto count, int apart) {
        constexpr int n = decltype(count)::value;
        const bool high = lane & apart;
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float give = high ? x[i] : x[i + n], keep = high ? x[i + n] : x[i];
            x[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, give, apart));
        }
    };
    fold(std::integral_constant<int, 32>{}, 16), fold(std::integral_constant<int, 16>{}, 8), fold(std::integral_constant<int, 8>{}, 4);
    fold(std::integral_constant<int, 4>{}, 2), fold(std::integral_constant<int, 2>{}, 1);
    part[warp][2 * lane] = x[0], part[warp][2 * lane + 1] = x[1];
    __syncthreads();
    volatile float* const mine = sums + (size_t) (2 * group + (turn & 1)) * kStreamSums;
    if (tid < kSums) {
        float s = part[0][tid];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) s = __fadd_rn(s, part[w][tid]);
        mine[blockIdx.x * kSums + tid] = s;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        atomicAdd(arrived + group, 1u);
        volatile uint32_t* const count = arrived + group;
        for (Patience wait(abort); *count < (uint32_t) (turn + 1) * kStreamParts && wait.more();) {}
        // the last block that has seen them all empties the counts for the next launch
        if (last && atomicAdd(arrived + kRows + group, 1u) == kStreamParts - 1) arrived[group] = arrived[kRows + group] = 0u;
        __threadfence();
    }
    __syncthreads();
    if (tid < kSums) {
        float s = mine[tid];
#pragma unroll
        for (int p = 1; p < kStreamParts; ++p) s = __fadd_rn(s, mine[p * kSums + tid]);
        all[tid] = s;
    }
    __syncthreads();
}

/// f(s, z) for each pair of streams s <= z.
template <class F>
__device__ __forceinline__ void pairs(const F& f) {
    int at = 0;
#pragma unroll
    for (int s = 0; s < kStreams; ++s)
#pragma unroll
        for (int z = s; z < kStreams; ++z) f(s, z, at++);
}
constexpr int kWith = 10, kOwn = 14, kPlainOwn = 15, kMixed = 16, kMixedOwn = 32;   // places in the sums

__global__ void __launch_bounds__(kCols) streams_kernel(float* __restrict__ h, float* __restrict__ post, const Update u, const Read r, int T,
                                                        float* sums, uint32_t* arrived, uint32_t* abort) {
    __shared__ __align__(16) uint32_t got[kCols / 2];
    __shared__ float part[kWarps][kSums], all[kSums];
    __shared__ struct {
        float take[kStreams], read[kStreams], post[kStreams], inv;
    } C;
    const int tid = threadIdx.x, lane = tid & 31, first = blockIdx.x * kCols, col = first + tid;
#pragma unroll 1
    for (int t = blockIdx.y, turn = 0; t < T; t += gridDim.y, ++turn) {
        float* const row = h + (size_t) t * kStreams * kEmbd + col;
        if (u.done != nullptr && tid < kExpertWidth / 4 / kStreamParts / 4)
            reinterpret_cast<uint4*>(u.done + (size_t) t * (kExpertWidth / 4) + blockIdx.x * (kExpertWidth / 4 / kStreamParts))[tid] = make_uint4(0u, 0u, 0u, 0u);
        const Added a = added_by(u, post, t, first, got, abort);
        float y[kStreams], x[kSums];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) y[s] = u.tokens != nullptr ? 0.0f : row[s * kEmbd];
#pragma unroll
        for (int i = 0; i < kSums; ++i) x[i] = 0.0f;
        pairs([&](int s, int z, int at) { x[at] = __fmul_rn(y[s], y[z]); });
#pragma unroll
        for (int s = 0; s < kStreams; ++s) x[kWith + s] = __fmul_rn(y[s], a.v);
        x[kOwn] = __fmul_rn(a.v, a.v), x[kPlainOwn] = __fmul_rn(a.u, a.u);
#pragma unroll
        for (int j = 0; j < kMixes; ++j) {
            if (j >= r.mixes) continue;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const float f = __ldg(r.mix.fn + (size_t) (j * kStreams + s) * kEmbd + col);
                x[kMixed + j] = __fmaf_rn(f, y[s], x[kMixed + j]);
                x[kMixedOwn + j * kStreams + s] = __fmul_rn(f, a.v);
            }
        }
        sum_row(x, part, all, sums, arrived, turn, t + (int) gridDim.y >= T, abort);
        if (tid < 32) {
            const float scale = a.normed ? rsqrtf(__fmaf_rn(all[kPlainOwn], 1.0f / kEmbd, kNormEps)) : 1.0f;
            float k[kStreams], g[10], flat = 0.0f, square = 0.0f, mix[kStreams];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) k[s] = __fmul_rn(scale, a.post[s]);
            pairs([&](int s, int z, int at) {
                g[at] = __fmaf_rn(__fmul_rn(k[s], k[z]), all[kOwn], __fmaf_rn(k[z], all[kWith + s], __fmaf_rn(k[s], all[kWith + z], all[at])));
                if (s == z) flat = __fadd_rn(flat, g[at]);
            });
            const float norm = rsqrtf(__fmaf_rn(flat, 1.0f / (kStreams * kEmbd), kNormEps));
            const int j = lane % kMixes, group = j / kStreams;
            float m = all[kMixed + j];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) m = __fmaf_rn(k[s], all[kMixedOwn + j * kStreams + s], m);
            m = j < r.mixes ? sigmoid(__fmaf_rn(__fmul_rn(m, norm), r.mix.scale[group], r.mix.base[j])) : 0.0f;
            m = __fadd_rn(group ? __fmul_rn(m, 2.0f) : m, kStreamEps);
#pragma unroll
            for (int s = 0; s < kStreams; ++s) mix[s] = __shfl_sync(0xffffffffu, m, s);
            pairs([&](int s, int z, int at) {
                const float both = __fmul_rn(__fmul_rn(mix[s], mix[z]), g[at]);
                square = __fadd_rn(square, s == z ? both : __fmul_rn(2.0f, both));
            });
            if (lane < kStreams) C.take[lane] = k[lane], C.read[lane] = m;
            else if (lane < kMixes) C.post[lane - kStreams] = m;
            if (lane == 0) C.inv = rsqrtf(__fmaf_rn(square, 1.0f / kEmbd, kNormEps));
        }
        __syncthreads();
        float v = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            y[s] = __fmaf_rn(C.take[s], a.v, y[s]);
            if (u.tokens != nullptr || u.own != nullptr) row[s * kEmbd] = y[s];
            v = __fmaf_rn(C.read[s], y[s], v);
        }
        v = __fmul_rn(__fmul_rn(v, C.inv), __ldg(r.norm + col));
        if (r.b != nullptr) r.b[(size_t) t * kEmbd + col] = (uint16_t) bf_bits(v);
        if (r.q.q != nullptr) put_unit(v, r.q, ((size_t) t * kEmbd + first) / kUnit + (tid >> 5));
        if (blockIdx.x == 0 && r.mixes == kMixes && tid < kStreams) post[t * kStreams + tid] = C.post[tid];
    }
}

// ---- the n-gram table -----------------------------------------------------------------------------------------------------

constexpr int kVectors = kStreams + 1, kHalf = kEmbd / kCards;
constexpr float kRowEps = 1.1920928955078125e-7f;
constexpr int kOpenWarps = 4;

// A layer's rows for one token, from the host's memory
constexpr int kFetchThreads = kEngramIn / 8;
__global__ void __launch_bounds__(kFetchThreads) engram_fetch_kernel(const EngramFeed from, const Place* at, int layer, int T, uint16_t* __restrict__ rows,
                                                                     int32_t* __restrict__ valid, uint32_t* abort) {
    const int tid = threadIdx.x, t = blockIdx.x, e = layer + blockIdx.y;
    const uint32_t turn = at->turn, slot = turn % kFeedSlots;
    if (tid == 0) {
        volatile const uint32_t* const ready = from.ready + 2 * slot + (layer > 0);
        for (Patience wait(abort); *ready != turn && wait.more();) {}
        __threadfence_system();
    }
    __syncthreads();
    // volatile: what an earlier window left of this slot in a cache is not this window's
    const uint4 v = peek(reinterpret_cast<const uint32_t*>(from.rows + ((size_t) slot * kEngramLayers * kRows + e * T + t) * kEngramIn) + 4 * tid);
    reinterpret_cast<uint4*>(rows + ((size_t) e * kRows + t) * kEngramIn)[tid] = v;
    if (layer == 0 && tid == 0) valid[t] = *const_cast<volatile const int32_t*>(from.valid + slot * kRows + t);
}

// 32 of the card's columns of a key or of the value: the rows normed and weighed, then their product with the warps' columns
__global__ void __launch_bounds__(32 * kOpenWarps) engram_open_kernel(const EngramWeights w, int card, const uint16_t* __restrict__ rows,
                                                                      const int32_t* __restrict__ valid, int T, const Link kv) {
    __shared__ uint16_t x[kPass][kEngramIn];
    __shared__ float ss[kPass][kEngramRows][kEngramWidth / 32];
    __shared__ Left<4> part[kOpenWarps];
    constexpr int kUnits = kEngramIn / 16 / kOpenWarps, kGroups = kEngramIn / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, tile = blockIdx.x, vector = tile / (kHalf / 32);
    const int column = card * kHalf + tile % (kHalf / 32) * 32;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
#pragma unroll 1
        for (int i = warp; i < n * kGroups; i += kOpenWarps) {
            const int e = i / kGroups, g = i % kGroups;
            const float v = bf(__ldg(rows + (size_t) (first + e) * kEngramIn + 32 * g + lane));
            const float s = warp_sum(__fmul_rn(v, v));
            if (lane == 0) ss[e][g / 3][g % 3] = s;
        }
        __syncthreads();
#pragma unroll 1
        for (int i = warp; i < n * kGroups; i += kOpenWarps) {
            const int e = i / kGroups, g = i % kGroups;
            const float* const s = ss[e][g / 3];
            const float inv = valid[first + e] ? rsqrtf(__fmaf_rn(__fadd_rn(__fadd_rn(s[0], s[1]), s[2]), 1.0f / kEngramWidth, kRowEps)) : 0.0f;
            const float v = bf(__ldg(rows + (size_t) (first + e) * kEngramIn + 32 * g + lane));
            x[e][32 * g + lane] = (uint16_t) bf_bits(__fmul_rn(__fmul_rn(v, inv), __ldg(w.row_norm + 32 * g + lane)));
        }
        __syncthreads();
        UnitSums f;
        const int entry = lane >> 2;
        run_units(f, w.kv + (size_t) tile * (kEngramIn / 16) * kUnitBytes, warp * kUnits, kUnits,
                  [&](int unit) { return entry < n ? *reinterpret_cast<const uint2*>(x[entry] + 16 * unit + 4 * (lane & 3)) : make_uint2(0u, 0u); });
        part[warp].put(f);
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < 4 * n; i += 32 * kOpenWarps) {
            const int e = i >> 2, r = 8 * (i & 3);
            uint32_t o[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float s = part[0].at(r + 2 * k + j, e);
#pragma unroll
                    for (int p = 1; p < kOpenWarps; ++p) s = __fadd_rn(s, part[p].at(r + 2 * k + j, e));
                    v[j] = __fadd_rn(s, __ldg(w.kv_bias + vector * kEmbd + column + r + 2 * k + j));
                }
                o[k] = filled(half2_bits(v[0], v[1]));
            }
            const size_t at = (((size_t) (first + e) * kVectors + vector) * kEmbd + column + r) / 2;
            *reinterpret_cast<uint4*>(kv.from + at) = make_uint4(o[0], o[1], o[2], o[3]);
            if (kv.to != nullptr) bk::ll_send(kv.to + at, make_uint4(o[0], o[1], o[2], o[3]));
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kCols) engram_add_kernel(const EngramWeights w, float* __restrict__ h, const float* __restrict__ post, const Update u,
                                                           const EngramKeys kv, const int32_t* __restrict__ valid, int T, float* sums, uint32_t* arrived,
                                                           uint32_t* abort) {
    __shared__ __align__(16) uint32_t got[kCols / 2], words[kVectors][kCols / 2];
    __shared__ float part[kWarps][kSums], all[kSums];
    const int tid = threadIdx.x, first = blockIdx.x * kCols, col = first + tid;
#pragma unroll 1
    for (int t = blockIdx.y, turn = 0; t < T; t += gridDim.y, ++turn) {
        float* const row = h + (size_t) t * kStreams * kEmbd + col;
        if (u.done != nullptr && tid < kExpertWidth / 4 / kStreamParts / 4)
            reinterpret_cast<uint4*>(u.done + (size_t) t * (kExpertWidth / 4) + blockIdx.x * (kExpertWidth / 4 / kStreamParts))[tid] = make_uint4(0u, 0u, 0u, 0u);
        const Added a = added_by(u, post, t, first, got, abort);
        float y[kStreams], key[kVectors], x[kSums];
#pragma unroll
        for (int i = 0; i < kVectors; ++i) {
            if (kv.halves[0] != nullptr) {
                key[i] = bk::half_value(kv.halves[col / kHalf][((size_t) t * kVectors + i) * kHalf + col % kHalf]);
                continue;
            }
            take_block(words[i], kv.link.from + (((size_t) t * kVectors + i) * kEmbd + first) / 2, abort);
            key[i] = bk::half_value(~words[i][tid / 2] >> (16 * (tid & 1)) & 0xffffu);
        }
#pragma unroll
        for (int i = 0; i < kSums; ++i) x[i] = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            y[s] = row[s * kEmbd];
            const float k = __fmul_rn(key[s], __ldg(w.gate + s * kEmbd + col));
            x[s] = __fmul_rn(y[s], y[s]), x[4 + s] = __fmul_rn(y[s], a.v), x[8 + s] = __fmul_rn(key[s], key[s]);
            x[12 + s] = __fmul_rn(y[s], k), x[16 + s] = __fmul_rn(a.v, k);
        }
        x[20] = __fmul_rn(a.v, a.v), x[21] = __fmul_rn(a.u, a.u), x[22] = __fmul_rn(key[kStreams], key[kStreams]);
        sum_row(x, part, all, sums, arrived, turn, t + (int) gridDim.y >= T, abort);
        const float scale = a.normed ? rsqrtf(__fmaf_rn(all[21], 1.0f / kEmbd, kNormEps)) : 1.0f;
        const float value = valid[t] ? key[kStreams] * rsqrtf(__fmaf_rn(all[22], 1.0f / kEmbd, kRowEps)) * __ldg(w.gain + col) : 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float k = __fmul_rn(scale, a.post[s]);
            const float hh = __fmaf_rn(__fmul_rn(k, k), all[20], __fmaf_rn(__fmul_rn(2.0f, k), all[4 + s], all[s]));
            const float dot = __fmaf_rn(k, all[16 + s], all[12 + s]) * rsqrtf(__fmaf_rn(hh, 1.0f / kEmbd, kRowEps)) *
                              rsqrtf(__fmaf_rn(all[8 + s], 1.0f / kEmbd, kRowEps)) * 0.018042195912175804f;   // kEmbd^-1/2
            const float gate = sigmoid(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
            row[s * kEmbd] = __fmaf_rn(value, __fadd_rn(gate, __ldg(w.scale + s * kEmbd + col)), __fmaf_rn(k, a.v, y[s]));
        }
    }
}

int stream_groups(int T) { return T <= kRows ? T : kStreamGroups; }

}  // namespace

void streams(float* h, float* post, const Update& u, const Read& r, int T, float* sums, uint32_t* arrived, uint32_t* abort, void* stream) {
    require(T >= 1 && T <= kChunk && (T <= kRows || u.link.from == nullptr) && (r.mixes == kMixes || r.mixes == kStreams), "streams: rows");
    streams_kernel<<<dim3(kStreamParts, stream_groups(T)), kCols, 0, (cudaStream_t) stream>>>(h, post, u, r, T, sums, arrived, abort);
    check_launch("streams");
}
void engram_fetch(const EngramFeed& from, const Place* at, bool first, int T, uint16_t* rows, int32_t* valid, uint32_t* abort, void* stream) {
    require(T >= 1 && T <= kRows, "engram_fetch: rows");
    engram_fetch_kernel<<<dim3(T, first ? 1 : kEngramLayers - 1), kFetchThreads, 0, (cudaStream_t) stream>>>(from, at, first ? 0 : 1, T, rows, valid, abort);
    check_launch("engram_fetch");
}
void engram_open(const EngramWeights& w, int card, const uint16_t* rows, const int32_t* valid, int T, const Link& kv, void* stream) {
    require(T >= 1 && T <= kRows, "engram_open: rows");
    engram_open_kernel<<<kVectors * kHalf / 32, 32 * kOpenWarps, 0, (cudaStream_t) stream>>>(w, card, rows, valid, T, kv);
    check_launch("engram_open");
}
void engram_add(const EngramWeights& w, float* h, const float* post, const Update& u, const EngramKeys& kv, const int32_t* valid, int T, float* sums,
                uint32_t* arrived, uint32_t* abort, void* stream) {
    require(T >= 1 && T <= kChunk && (T <= kRows || kv.link.from == nullptr) && u.tokens == nullptr, "engram_add: rows");
    engram_add_kernel<<<dim3(kStreamParts, stream_groups(T)), kCols, 0, (cudaStream_t) stream>>>(w, h, post, u, kv, valid, T, sums, arrived, abort);
    check_launch("engram_add");
}

}  // namespace granite::models::hy_v4_flash
