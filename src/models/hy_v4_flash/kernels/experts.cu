// src/models/hy_v4_flash/kernels/experts.cu - a window's experts (granite/models/hy_v4_flash/kernels.hpp): what they read, which of them, their
// products in the narrow width, and the way back with the shared expert's part.
//
// How fast weights stream bounds every kernel here but the choice, so a warp goes along the tiles of its rows alone, straight
// from memory into registers, and the experts' work goes to the blocks in small items, one a group and part of a matrix, so that all
// processors have as much of it. An item of the way back leaves in memory what its expert makes of the group's rows; the block that
// leaves the last one for some columns adds them up, a row's experts in the order of their numbers, whatever else the window's other
// rows read.
#include "words.cuh"

namespace granite::models::hy_v4_flash {
namespace {

constexpr int kHalfLatent = kExpertWidth / kCards, kHalfUnits = kHalfLatent / kUnit;   // a card's half of a row in the experts' width
constexpr int kCodeWords = kHalfLatent / 4;
static_assert(kLatentWords == kCodeWords + kHalfUnits && kLatentWords % 4 == 0);
constexpr uint32_t kCodeBias = 0x80808080u;                // a word of codes, none of them -128, is never empty with it

template <int N>
__device__ __forceinline__ float added(const Left<4> (&part)[N], int first, int n, int r, int e) {
    float v = part[first].at(r, e);
    for (int p = 1; p < n; ++p) v = __fadd_rn(v, part[first + p].at(r, e));
    return v;
}

// ---- the scores, the input and the shared expert's hidden values ----

constexpr int kOpenWarps = 8, kEmbdUnits = kEmbd / 16, kEmbdTiles = kEmbd / kTileCols;
union OpenParts {
    Left<4> unit[kOpenWarps];
    Left<2> tile[kOpenWarps];
};

/// 32 rows of the router or of the card's half of routed_down, by a block of kOpenWarps: a part of the columns a warp.
__device__ __forceinline__ void open_rows(OpenParts& part, const uint8_t* w, bool down, int tile, int card, const uint16_t* b, int T, const ExpertWork& k) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int kUnits = kEmbdUnits / kOpenWarps;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
        UnitSums f;
        run_units(f, w + (size_t) tile * kEmbdUnits * kUnitBytes, warp * kUnits, kUnits, BfRows(b, kEmbd, first, T));
        part.unit[warp].put(f);
        __syncthreads();
#pragma unroll 1
        for (int e = warp; e < n; e += kOpenWarps) {
            const float v = added(part.unit, 0, kOpenWarps, lane, e);
            if (!down) {
                k.scores[(size_t) (first + e) * kExperts + 32 * tile + lane] = v;
                continue;
            }
            // the codes four a word, eight words in two stores; then the unit's scale
            const Scale s(warp_max(fabsf(v)));
            uint32_t q = (uint32_t) (s.code(v) & 255) << (8 * (lane & 3));
            q |= __shfl_xor_sync(0xffffffffu, q, 1), q |= __shfl_xor_sync(0xffffffffu, q, 2);
            q ^= kCodeBias;
            const uint32_t q1 = __shfl_sync(0xffffffffu, q, (lane & ~15) + 4), q2 = __shfl_sync(0xffffffffu, q, (lane & ~15) + 8);
            const uint32_t q3 = __shfl_sync(0xffffffffu, q, (lane & ~15) + 12);
            const size_t row = (size_t) (first + e) * kCards * kLatentWords;
            if ((lane & 15) == 0) {
                const uint4 words = make_uint4(q, q1, q2, q3);
                const size_t at = 8 * tile + (lane >> 2);
                *reinterpret_cast<uint4*>(k.input + row + card * kLatentWords + at) = words;
                if (k.input_link.to != nullptr) bk::ll_send(k.input_link.to + row + card * kLatentWords + at, words);
            }
            if (lane == 0) {
                const uint32_t word = __float_as_uint(s.s) | 1u;
                k.input[row + card * kLatentWords + kCodeWords + tile] = word;
                if (k.input_link.to != nullptr) *const_cast<volatile uint32_t*>(k.input_link.to + row + card * kLatentWords + kCodeWords + tile) = word;
            }
        }
        __syncthreads();
    }
}

/// 32 of the shared expert's hidden values, by a block of kOpenWarps: a warp a tile of 16 rows, one of the two projections and half of the columns.
__device__ __forceinline__ void shared_hidden(OpenParts& part, const Tiles& w, int item, const Act8& x, int T, const Act8& hidden) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = 2 * item + (warp >> 2), kind = warp >> 1 & 1;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
        TileSums f;
        run_tiles<iq::Q8_0, true>(f, w.w + (size_t) (2 * tile + kind) * kEmbdTiles * kTileBytes<iq::Q8_0>, nullptr,
                                  entries(x, kEmbd, lane, [&](int e) { return e < n ? first + e : -1; }), (warp & 1) * (kEmbdTiles / 2), kEmbdTiles / 2);
        part.tile[warp].put(f);
        __syncthreads();
#pragma unroll 1
        for (int e = warp; e < n; e += kOpenWarps) {
            const Left<2>* const p = part.tile + 4 * (lane >> 4);
            const int r = lane & 15;
            const float g = __fadd_rn(p[0].at(r, e), p[1].at(r, e)), u = __fadd_rn(p[2].at(r, e), p[3].at(r, e));
            put_unit(__fmul_rn(silu(g), u), hidden, (size_t) (first + e) * (kFfShare / kUnit) + item);
        }
        __syncthreads();
    }
}

constexpr int kRouterBlocks = kExperts / 32, kDownBlocks = kHalfUnits, kSharedBlocks = kFfShare / 32;

// A block has 32 rows of one of the two matrices.
__global__ void __launch_bounds__(32 * kOpenWarps) open_kernel(const ExpertWeights w, int card, const uint16_t* __restrict__ b, int T, const ExpertWork k) {
    __shared__ OpenParts part;
    const bool down = blockIdx.x >= kRouterBlocks;
    open_rows(part, down ? w.down : w.router, down, blockIdx.x - (down ? kRouterBlocks : 0), card, b, T, k);
}

// ---- the choice ----

/// Order of floats as unsigned integers.
__device__ __forceinline__ uint32_t order_key(float x) {
    const uint32_t b = __float_as_uint(x);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}
constexpr int kEach = kExperts / 32, kLaid = kEach / kOpenWarps;

/// A warp a row picks its experts; then a thread lays out the groups of kLaid of them. By a block of kOpenWarps.
__device__ __forceinline__ void choose(const float* __restrict__ scores, const float* __restrict__ bias, int T, Plan* plan) {
    __shared__ uint32_t rows[kExperts];
    __shared__ uint8_t rank[kRows][kExperts];
    __shared__ int before[kOpenWarps];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int i = 0; i < kLaid; ++i) rows[tid * kLaid + i] = 0;
    __syncthreads();
#pragma unroll 1
    for (int row = warp; row < T; row += kOpenWarps) {
        float p[kEach];
        uint32_t key[kEach];
#pragma unroll
        for (int i = 0; i < kEach; ++i) {   // a lane has consecutive experts: the lowest lane of a tie has the lowest number
            const int e = lane * kEach + i;
            p[i] = sigmoid(scores[(size_t) row * kExperts + e]);
            key[i] = order_key(__fadd_rn(p[i], __ldg(bias + e)));
        }
        uint32_t picked = 0;
#pragma unroll 1
        for (int n = 0; n < kUsed; ++n) {
            uint32_t best = 0;
            int at = 0;
#pragma unroll
            for (int i = kEach - 1; i >= 0; --i)
                if (key[i] >= best) best = key[i], at = i;
            uint32_t top;
            asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(top) : "r"(best));
            if (__ffs(__ballot_sync(0xffffffffu, best == top)) - 1 == lane) {
                picked |= 1u << at;
#pragma unroll
                for (int i = 0; i < kEach; ++i)
                    if (i == at) key[i] = 0;
            }
        }
        // the picks' sum in the order of their numbers: each lane's, then the lanes'
        float all = 0.0f;
#pragma unroll
        for (int i = 0; i < kEach; ++i)
            if (picked >> i & 1) all = __fadd_rn(all, p[i]);
        const float scale = __fdiv_rn(kExpertScale, fmaxf(warp_sum(all), 6.103515625e-5f));
        int to = __popc(picked);
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, to, o);
            if (lane >= o) to += v;
        }
        to -= __popc(picked);
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            if (!(picked >> i & 1)) continue;
            atomicOr(rows + lane * kEach + i, 1u << row);
            rank[row][lane * kEach + i] = (uint8_t) to, plan->weight[row][to] = __fmul_rn(p[i], scale);
            ++to;
        }
    }
    __syncthreads();
    int groups = 0;
#pragma unroll
    for (int i = 0; i < kLaid; ++i) groups += (__popc(rows[tid * kLaid + i]) + kPass - 1) / kPass;
    int at = groups;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, at, o);
        if (lane >= o) at += v;
    }
    if (lane == 31) before[warp] = at;
    __syncthreads();
    at -= groups;
#pragma unroll 1
    for (int w = 0; w < warp; ++w) at += before[w];
    if (tid == 32 * kOpenWarps - 1) plan->groups = at + groups;
#pragma unroll 1
    for (int e = tid * kLaid; e < (tid + 1) * kLaid; ++e)
#pragma unroll 1
        for (uint32_t left = rows[e]; left; ++at) {
            plan->expert[at] = e;
#pragma unroll 1
            for (int i = 0; i < kPass; ++i) {
                const int t = left ? __ffs(left) - 1 : -1;
                plan->row[at][i] = (int8_t) t;
                if (t < 0) continue;
                plan->rank[at][i] = (int8_t) rank[t][e];
                left &= left - 1;
            }
        }
}

// The choice reads next to nothing and is one block's work: the shared expert's first products, which nobody needs before the way back,
// stream their weights beside it.
__global__ void __launch_bounds__(32 * kOpenWarps) choose_kernel(const ExpertWeights w, const Act8 x, int T, const ExpertWork k) {
    if (blockIdx.x == 0) {
        choose(k.scores, w.bias, T, k.plan);
        return;
    }
    __shared__ OpenParts part;
    shared_hidden(part, w.shared_in, blockIdx.x - 1, x, T, k.shared);
}

// ---- the experts ----

/// A row of TILES tiles, all on their way at once: an item's products are few, over before one more tile could come.
template <int TY, int TILES>
struct Held {
    iq::Iq<TY> tile[TILES];
    __device__ __forceinline__ Held(const uint8_t* w, int lane) {
#pragma unroll
        for (int k = 0; k < TILES; ++k) tile[k].load(w + (size_t) k * kTileBytes<TY>, lane);
    }
    template <class E>
    __device__ __forceinline__ void run(TileSums& f, const uint32_t* grid, const E& x, int lane) {
#pragma unroll
        for (int k = 0; k < TILES; ++k) {
            iq::Iq<TY>& now = tile[k];
            now.open(lane);
            const auto one = [&](auto step) {
                constexpr int S = decltype(step)::value;
                if constexpr (iq::Iq<TY>::kFlush < 8)
                    if constexpr (S % iq::Iq<TY>::kFlush == 0) now.open_part(S / iq::Iq<TY>::kFlush);
                float s[2];
                const float none[2] = {};
                x.scales(k * (kTileCols / kUnit) + S, s);
                f.add<S>(now, grid, lane, x.codes(k * kTileCols + S * kUnit), s, none);
            };
            one(std::integral_constant<int, 0>{}); one(std::integral_constant<int, 1>{}); one(std::integral_constant<int, 2>{});
            one(std::integral_constant<int, 3>{}); one(std::integral_constant<int, 4>{}); one(std::integral_constant<int, 5>{});
            one(std::integral_constant<int, 6>{}); one(std::integral_constant<int, 7>{});
        }
    }
};

/// Entries' codes are a piece of 32 bytes longer than they are: a warp, which reads the same columns of eight, then does from every bank.
constexpr int kApart = 32;

constexpr int kInWarps = 4, kLatentTiles = kExpertWidth / kTileCols, kInItems = kFfShare / 32;

// An item is 32 of a group's hidden values: a warp a tile of 16 rows of one of the two projections.
template <int TY>
__global__ void __launch_bounds__(32 * kInWarps) in_kernel(const uint8_t* __restrict__ w, const uint32_t* __restrict__ input, const Plan* __restrict__ plan,
                                                           const Act8 hidden, uint32_t* abort) {
    __shared__ uint32_t grid[iq::Grid<TY>::kWords > 0 ? iq::Grid<TY>::kWords : 1];
    __shared__ __align__(16) uint32_t codes[kPass][kCards * kCodeWords + kApart / 4];
    __shared__ __align__(16) float scale[kPass][kCards * kHalfUnits];
    __shared__ int8_t rows[kPass];
    __shared__ Left<2> part[kInWarps];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, items = plan->groups * kInItems;
    stage_grid<TY>(grid);
    if (tid < kPass) rows[tid] = -2;
    __syncthreads();
#pragma unroll 1
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int group = item / kInItems, unit = item % kInItems, e = plan->expert[group];
        // the group's rows, of which a block's last item may have left some; the other card's half once it is here
#pragma unroll 1
        for (int i = tid; i < kPass * kCards * kLatentWords / 4; i += 32 * kInWarps) {
            constexpr int kRowWords = kCards * kLatentWords / 4, kHalfWords = kLatentWords / 4;
            const int entry = i / kRowWords, at = i % kRowWords, half = at / kHalfWords, place = at % kHalfWords, row = plan->row[group][entry];
            if (row < 0 || rows[entry] == row) continue;
            const uint4 v = take_words(input + ((size_t) row * kRowWords + at) * 4, abort);
            if (place < kCodeWords / 4)
                *reinterpret_cast<uint4*>(codes[entry] + 4 * (half * (kCodeWords / 4) + place)) = make_uint4(v.x ^ kCodeBias, v.y ^ kCodeBias, v.z ^ kCodeBias, v.w ^ kCodeBias);
            else
                *reinterpret_cast<uint4*>(scale[entry] + half * kHalfUnits + 4 * (place - kCodeWords / 4)) = make_uint4(v.x & ~1u, v.y & ~1u, v.z & ~1u, v.w & ~1u);
        }
        __syncthreads();
        if (tid < kPass) rows[tid] = plan->row[group][tid];
        __syncthreads();
        struct {
            const uint32_t (&codes_)[kPass][kCards * kCodeWords + kApart / 4];
            const float (&scale)[kPass][kCards * kHalfUnits];
            const int8_t* rows;
            int lane;
            __device__ __forceinline__ uint2 codes(int column) const {
                const int e = lane >> 2;
                return rows[e] < 0 ? make_uint2(0u, 0u) : *reinterpret_cast<const uint2*>(codes_[e] + column / 4 + 2 * (lane & 3));
            }
            __device__ __forceinline__ void scales(int unit, float (&s)[2]) const {
                s[0] = rows[2 * (lane & 3)] < 0 ? 0.0f : scale[2 * (lane & 3)][unit], s[1] = rows[2 * (lane & 3) + 1] < 0 ? 0.0f : scale[2 * (lane & 3) + 1][unit];
            }
            __device__ __forceinline__ void sums(int, float (&)[2]) const {}
        } x = {codes, scale, rows, lane};
        TileSums f;
        const int tile = 2 * unit + (warp >> 1);
        run_tiles<TY>(f, w + (((size_t) e * 2 * kInItems + tile) * 2 + (warp & 1)) * kLatentTiles * kTileBytes<TY>, grid, x, 0, kLatentTiles);
        part[warp].put(f);
        __syncthreads();
#pragma unroll 1
        for (int i = warp; i < kPass; i += kInWarps) {
            if (rows[i] < 0) continue;
            const Left<2>* const p = part + 2 * (lane >> 4);
            const float g = fminf(silu(p[0].at(lane & 15, i)), kExpertClamp), u = fmaxf(fminf(p[1].at(lane & 15, i), kExpertClamp), -kExpertClamp);
            put_unit(__fmul_rn(g, u), hidden, ((size_t) group * kPass + i) * (kFfShare / kUnit) + unit);
        }
        __syncthreads();
    }
}

constexpr int kOutWarps = 4, kOutTiles = kFfShare / kTileCols, kOutCols = kOutWarps * kTileRows;
constexpr int kHiddenPieces = kFfShare / 16, kHiddenUnits = kFfShare / kUnit;
static_assert(kOutParts * kOutCols == kExpertWidth && kHalfLatent % kOutCols == 0 && kHiddenUnits % 4 == 0);

/// The shared expert's part of kOutCols of the block's output: a warp a tile of 16 rows.
constexpr int kSharedOutBlocks = kEmbd / kOutCols;
__device__ __forceinline__ void shared_part(const Tiles& w, int block, const Act8& x, int T, float* to) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = block * kOutWarps + warp;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
        TileSums f;
        run_tiles<iq::Q8_0>(f, w.w + (size_t) tile * kOutTiles * kTileBytes<iq::Q8_0>, nullptr,
                            entries(x, kFfShare, lane, [&](int e) { return e < n ? first + e : -1; }), 0, kOutTiles);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = 2 * (lane & 3) + i;
            if (e >= n) continue;
            float* const row = to + (size_t) (first + e) * kEmbd + tile * kTileRows + (lane >> 2);
            row[0] = f.v[0][i], row[8] = f.v[1][i];
        }
    }
}

// An item is a group's part of the down projection, kOutCols of the experts' width: a warp a tile of 16 of them. These leave the card's
// memory idle for most of their time; the launch's first blocks have the shared expert's second product meanwhile.
template <int TY>
__global__ void __launch_bounds__(32 * kOutWarps) out_kernel(const uint8_t* __restrict__ w, const Tiles shared_out, int card, int T, const ExpertWork k) {
    __shared__ uint32_t grid[iq::Grid<TY>::kWords > 0 ? iq::Grid<TY>::kWords : 1];
    __shared__ __align__(16) int8_t codes[kPass][kFfShare + kApart];
    __shared__ __align__(16) float scale[kPass][kHiddenUnits];
    __shared__ Left<2> part[kOutWarps];
    __shared__ int whole_part;
    if (blockIdx.x < kSharedOutBlocks) {
        shared_part(shared_out, blockIdx.x, k.shared, T, k.shared_sum);
        return;
    }
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, block = blockIdx.x - kSharedOutBlocks, blocks = gridDim.x - kSharedOutBlocks;
    const Plan& plan = *k.plan;
    const int groups = plan.groups;
    stage_grid<TY>(grid);
    // the input's words of the other card, which nobody reads any more: the launch that read them is over
    if (k.input_link.from != nullptr)
#pragma unroll 1
        for (int i = block * 32 * kOutWarps + tid; i < T * kLatentWords / 4; i += blocks * 32 * kOutWarps) {
            const int row = i / (kLatentWords / 4), at = i % (kLatentWords / 4);
            reinterpret_cast<uint4*>(k.input_link.from + ((size_t) row * kCards + 1 - card) * kLatentWords)[at] = make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll 1
    for (int item = block; item < groups * kOutParts; item += blocks) {
        const int group = item / kOutParts, at = item % kOutParts;
        Held<TY, kOutTiles> held(w + ((size_t) plan.expert[group] * (kExpertWidth / kTileRows) + at * kOutWarps + warp) * kOutTiles * kTileBytes<TY>, lane);
        const uint64_t mine = *reinterpret_cast<const uint64_t*>(plan.row[group]);      // eight rows, a byte each
        static_assert(kPass == 8);
        const int n = kPass - __popcll(mine & 0x8080808080808080ull);
#pragma unroll 1
        for (int i = tid; i < n * (kHiddenPieces + kHiddenUnits / 4); i += 32 * kOutWarps) {
            const int e = i / (kHiddenPieces + kHiddenUnits / 4), piece = i % (kHiddenPieces + kHiddenUnits / 4);
            const size_t row = (size_t) group * kPass + e;
            if (piece < kHiddenPieces) reinterpret_cast<uint4*>(codes[e])[piece] = reinterpret_cast<const uint4*>(k.hidden.q + row * kFfShare)[piece];
            else reinterpret_cast<uint4*>(scale[e])[piece - kHiddenPieces] = reinterpret_cast<const uint4*>(k.hidden.s + row * kHiddenUnits)[piece - kHiddenPieces];
        }
        __syncthreads();
        struct {
            const int8_t (&codes_)[kPass][kFfShare + kApart];
            const float (&scale)[kPass][kHiddenUnits];
            int n, lane;
            __device__ __forceinline__ uint2 codes(int column) const {
                const int e = lane >> 2;
                return e < n ? *reinterpret_cast<const uint2*>(codes_[e] + column + 8 * (lane & 3)) : make_uint2(0u, 0u);
            }
            __device__ __forceinline__ void scales(int unit, float (&s)[2]) const {
                const int e = 2 * (lane & 3);
                s[0] = e < n ? scale[e][unit] : 0.0f, s[1] = e + 1 < n ? scale[e + 1][unit] : 0.0f;
            }
        } x = {codes, scale, n, lane};
        TileSums f;
        held.run(f, grid, x, lane);
        part[warp].put(f);
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < n * (kOutCols / 4); i += 32 * kOutWarps) {
            const int e = i / (kOutCols / 4), c = i % (kOutCols / 4) * 4;
            const Left<2>& p = part[c / kTileRows];
            const int r = c % kTileRows, t = (int) (mine >> (8 * e) & 15u);
            static_assert(kRows == 16);
            float* const to = k.parts + (((size_t) t * kUsed + plan.rank[group][e]) * kExpertWidth + at * kOutCols + c);
            *reinterpret_cast<float4*>(to) = make_float4(p.at(r, e), p.at(r + 1, e), p.at(r + 2, e), p.at(r + 3, e));
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) whole_part = atomicAdd(k.made + at, 1u) == (uint32_t) groups - 1;
        __syncthreads();
        if (!whole_part) {
            __syncthreads();   // `whole_part` is read
            continue;
        }
        // every group has left its part of these columns: the rows' sums, two columns a thread
        __threadfence();
        if (tid == 0) k.made[at] = 0u;
        const int owner = at / (kHalfLatent / kOutCols);
#pragma unroll 1
        for (int i = tid; i < T * (kOutCols / 2); i += 32 * kOutWarps) {
            const int t = i / (kOutCols / 2), c = at * kOutCols + i % (kOutCols / 2) * 2;
            const float* const from = k.parts + (size_t) t * kUsed * kExpertWidth + c;
            float2 v[kUsed];
#pragma unroll
            for (int u = 0; u < kUsed; ++u) asm volatile("ld.volatile.global.v2.f32 {%0, %1}, [%2];" : "=f"(v[u].x), "=f"(v[u].y) : "l"(from + (size_t) u * kExpertWidth) : "memory");
            float a = 0.0f, b = 0.0f;
#pragma unroll
            for (int u = 0; u < kUsed; ++u) {
                const float share = plan.weight[t][u];
                a = __fmaf_rn(share, v[u].x, a), b = __fmaf_rn(share, v[u].y, b);
            }
            // the half of the width that this card sums, or the other's
            const size_t to = (size_t) t * kHalfLatent + c % kHalfLatent;
            if (owner == card) *reinterpret_cast<float2*>(k.sum + to) = make_float2(a, b);
            else if (k.sum_link.to != nullptr) *const_cast<volatile uint32_t*>(k.sum_link.to + to / 2) = filled(half2_bits(a, b));
        }
        __syncthreads();
    }
}

// ---- the way back ----

constexpr int kCloseWarps = 2;

// 32 of the residual's columns: routed_up, half of its columns a warp, and what the shared expert has made of them.
__global__ void __launch_bounds__(32 * kCloseWarps) close_kernel(const uint8_t* __restrict__ w, int T, const ExpertWork k, const ToBoth to, uint32_t* abort) {
    __shared__ uint16_t x[kPass][kHalfLatent];
    __shared__ Left<4> up[kCloseWarps];
    constexpr int kUnits = kHalfLatent / 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, tile = blockIdx.x;
#pragma unroll 1
    for (int first = 0; first < T; first += kPass) {
        const int n = min(T - first, kPass);
        // a warp asks for its weights before it waits for the other card's half of the sum
        UnitsAsked asked(w + (size_t) tile * kUnits * kUnitBytes, warp * (kUnits / kCloseWarps), kUnits / kCloseWarps);
#pragma unroll 1
        for (int i = tid; i < n * kHalfLatent / 8; i += 32 * kCloseWarps) {   // eight values a thread
            const size_t at = (size_t) first * kHalfLatent + 8 * i;
            float other[8] = {};
            if (k.sum_link.from != nullptr) {
                const uint4 v = take_words(k.sum_link.from + at / 2, abort);
                other[0] = half_low(~v.x), other[1] = half_high(~v.x), other[2] = half_low(~v.y), other[3] = half_high(~v.y);
                other[4] = half_low(~v.z), other[5] = half_high(~v.z), other[6] = half_low(~v.w), other[7] = half_high(~v.w);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) x[0][8 * i + j] = (uint16_t) bf_bits(__fadd_rn(k.sum[at + j], other[j]));
        }
        __syncthreads();
        UnitSums f;
        asked.run(f, [&](int unit) { return (lane >> 2) < n ? *reinterpret_cast<const uint2*>(x[lane >> 2] + 16 * unit + 4 * (lane & 3)) : make_uint2(0u, 0u); });
        up[warp].put(f);
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < 4 * n; i += 32 * kCloseWarps) {
            const int e = i >> 2, r = 8 * (i & 3);
            const float* const shared = k.shared_sum + (size_t) (first + e) * kEmbd + 32 * tile + r;
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = __fadd_rn(__fadd_rn(up[0].at(r + j, e), up[1].at(r + j, e)), shared[j]);
            to.put(first + e, 32 * tile + r, v);
        }
        __syncthreads();
    }
}

bool window_rows(int T) { return T >= 1 && T <= kRows; }
constexpr int kInBlocks = 82 * 6;

}  // namespace

void experts_open(const ExpertWeights& w, int card, const uint16_t* b, int T, const ExpertWork& k, void* stream) {
    require(window_rows(T), "experts_open: rows");
    open_kernel<<<kRouterBlocks + kDownBlocks, 32 * kOpenWarps, 0, (cudaStream_t) stream>>>(w, card, b, T, k);
    check_launch("experts_open");
}
void experts_choose(const ExpertWeights& w, const Act8& x, int T, const ExpertWork& k, void* stream) {
    require(window_rows(T) && w.shared_in.type == iq::Q8_0, "experts_choose: rows");
    choose_kernel<<<1 + kSharedBlocks, 32 * kOpenWarps, 0, (cudaStream_t) stream>>>(w, x, T, k);
    check_launch("experts_choose");
}
void experts_in(const Tiles& w, int T, const ExpertWork& k, uint32_t* abort, void* stream) {
    require(window_rows(T), "experts_in: rows");
    const int most = T * kUsed * kInItems, blocks = most < kInBlocks ? most : kInBlocks;
    switch (w.type) {
#define GRANITE_HY_CASE(TY) \
    case iq::TY: in_kernel<iq::TY><<<blocks, 32 * kInWarps, 0, (cudaStream_t) stream>>>(w.w, k.input, k.plan, k.hidden, abort); break;
        GRANITE_HY_EXPERT_TYPES(GRANITE_HY_CASE)
#undef GRANITE_HY_CASE
        default: throw std::runtime_error("hy_v4_flash experts_in: no kernel for its type");
    }
    check_launch("experts_in");
}
void experts_out(const ExpertWeights& w, int card, int T, const ExpertWork& k, void* stream) {
    require(window_rows(T) && w.shared_out.type == iq::Q8_0, "experts_out: rows");
    const int most = T * kUsed * kOutParts + kSharedOutBlocks, blocks = most < kInBlocks ? most : kInBlocks;
    switch (w.out.type) {
#define GRANITE_HY_CASE(TY) \
    case iq::TY: out_kernel<iq::TY><<<blocks, 32 * kOutWarps, 0, (cudaStream_t) stream>>>(w.out.w, w.shared_out, card, T, k); break;
        GRANITE_HY_EXPERT_TYPES(GRANITE_HY_CASE)
#undef GRANITE_HY_CASE
        default: throw std::runtime_error("hy_v4_flash experts_out: no kernel for its type");
    }
    check_launch("experts_out");
}
void experts_close(const ExpertWeights& w, int T, const ExpertWork& k, uint16_t* own, const Link& link, uint32_t* abort, void* stream) {
    require(window_rows(T), "experts_close: rows");
    close_kernel<<<kEmbd / 32, 32 * kCloseWarps, 0, (cudaStream_t) stream>>>(w.up, T, k, ToBoth{own, link}, abort);
    check_launch("experts_close");
}

}  // namespace granite::models::hy_v4_flash
