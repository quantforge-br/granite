// src/models/qwen4exp/kernels/w4_experts.cu - a decode window's int4 experts, and their tiles (w4_experts.hpp).
//
// Two kernels, a group a block row. The first takes 32 rows of h: their gate and up tiles, a tile's columns split
// between four warps, SwiGLU and h's codes. The second takes 128 down rows, a tile a warp. What bounds both is how fast
// the weights stream, so a lane has several units of its tile on their way at a time and reads each byte once; the first
// kernel's last groups also call the second's first down rows into L2, so memory works on while the grids change.
#include "w4_experts.cuh"

#include "granite/log.hpp"

#include <cstdlib>

namespace granite::models::qwen4exp::kernels::w4 {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        granite::log::error("granite", "w4 experts, %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

namespace {

constexpr int kQ4_0 = 2;
constexpr size_t kQ4Block = 18;     // a Q4_0 block: an fp16 scale, then 32 codes, value k and k + 16 in byte k
constexpr int kParts = 4;           // warps a gate or up tile's columns are split between
constexpr int kGuWarps = 4 * kParts;
constexpr int kDownWarps = 8;
constexpr int kAhead = 4;           // units a lane has on their way
constexpr int kCalled = 8;          // groups whose down rows the first kernel calls into L2

// Tile x of blob y at `at`: its rows are the same run of bytes in both orders.
__global__ void __launch_bounds__(256) tile_kernel(uint8_t* __restrict__ experts, size_t stride, size_t at, int steps) {
    extern __shared__ __align__(4) uint8_t src[];
    const size_t row = (size_t) steps * kQ4Block, bytes = kTileRows * row;
    uint8_t* tile = experts + (size_t) blockIdx.y * stride + at + (size_t) blockIdx.x * bytes;
    for (size_t i = threadIdx.x; i < bytes / 4; i += blockDim.x)
        reinterpret_cast<uint32_t*>(src)[i] = reinterpret_cast<const uint32_t*>(tile)[i];
    __syncthreads();
    for (int i = threadIdx.x; i < kTileRows * steps; i += blockDim.x) {
        const int r = i % kTileRows, k = i / kTileRows, g = r & 7, lower = r >> 3;
        const uint16_t* b = reinterpret_cast<const uint16_t*>(src + (size_t) r * row + (size_t) k * kQ4Block);
        uint8_t* unit = tile + (size_t) (k >> 1) * kUnitBytes;
        reinterpret_cast<uint16_t*>(unit + 512)[g * 4 + (k & 1) * 2 + lower] = b[0];
        for (int half = 0; half < 2; ++half) {   // bytes 0 .. 7, then 8 .. 15: columns 8 t for t = half and half + 2
            const uint32_t w0 = b[1 + 4 * half] | (uint32_t) b[2 + 4 * half] << 16, w1 = b[3 + 4 * half] | (uint32_t) b[4 + 4 * half] << 16;
            const uint32_t lo = (w0 & 0x0f0f0f0fu) << 4 | (w1 & 0x0f0f0f0fu), hi = (w0 & 0xf0f0f0f0u) | (w1 >> 4 & 0x0f0f0f0fu);
            uint32_t* words = reinterpret_cast<uint32_t*>(unit) + 16 * g + (k & 1) * 2 + lower;   // lane 4 g
            words[4 * half] = lo ^ 0x88888888u;
            words[4 * (half + 2)] = hi ^ 0x88888888u;
        }
    }
}

struct Q81 {   // ggml's block_q8_1
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36);

struct Plan {
    const unsigned long long* ptr;
    const int32_t *start, *n_groups, *dst, *tok;
};

struct Group {
    const uint8_t* blob;
    int first, n, groups;   // n: its entries, 0 past the window's groups
};
__device__ __forceinline__ int plan_word(const int32_t* p) {
    int v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
// The words are asked for together: past the window's groups they are what an earlier plan left, and go unused.
__device__ __forceinline__ Group group_of(const Plan& p, int y) {
    const uint2 ptr = weights2(reinterpret_cast<const uint8_t*>(p.ptr + y));
    const int e0 = plan_word(p.start + y), e1 = plan_word(p.start + y + 1), groups = plan_word(p.n_groups);
    return {reinterpret_cast<const uint8_t*>((unsigned long long) ptr.y << 32 | ptr.x), e0, y < groups ? e1 - e0 : 0, groups};
}

// The activations of a group's entries as the products take them: K steps, zero past the entries.
template <int K>
struct Acts {
    uint2 x[K][32];
    uint32_t d[K][4];
};

// The step's product, onto the lane's sums.
template <int S, int K>
__device__ __forceinline__ void step(const Unit& u, const Acts<K>& act, int k, int lane, float (&f)[4]) {
    uint32_t a[4];
    const float2 dw = u.step<S>(a);
    int c[4];
    product(c, a, act.x[k + S][lane]);
    add(f, c, act.d[k + S][lane & 3], dw);
}

// `units` units of the tile at `w`, the first kAhead of them on their way in `u`, against steps k0 ..
template <int UNITS, int K>
__device__ __forceinline__ void run(Unit (&u)[kAhead], const uint8_t* w, const Acts<K>& act, int k0, int lane, float (&f)[4]) {
    static_assert(UNITS % kAhead == 0);
#pragma unroll
    for (int i = 0; i < UNITS; ++i) {
        Unit& v = u[i % kAhead];
        step<0>(v, act, k0 + 2 * i, lane, f);
        step<1>(v, act, k0 + 2 * i, lane, f);
        if (i + kAhead < UNITS) v.load(w + (size_t) (i + kAhead) * kUnitBytes, lane);
    }
}

// Block (x, y): rows 32 x .. + 31 of group y's h. Tiles 0 and 1 are their gate rows, 2 and 3 their up rows.
__global__ void __launch_bounds__(32 * kGuWarps) gate_up_kernel(const Plan p, const Q81* __restrict__ xq, const ExpertBlob L,
                                                                Rec* __restrict__ h) {
    const Group g = group_of(p, blockIdx.y);
    if (g.n == 0) return;
    constexpr int kSteps = kEmbd / 32, kUnits = kEmbd / kUnitCols / kParts;
    __shared__ __align__(16) Acts<kSteps> act;
    __shared__ float sum[4][kParts][4][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tile = warp / kParts, part = warp % kParts;
    const uint8_t* w = g.blob + (tile & 2 ? L.up_off : 0) + (size_t) (blockIdx.x * 2 + (tile & 1)) * kGuTile + part * kUnits * kUnitBytes;
    Unit u[kAhead];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) u[i].load(w + i * kUnitBytes, lane);
    {
        const int e = lane >> 2, t = lane & 3;
        const Q81* row = e < g.n ? xq + (size_t) p.tok[g.first + e] * kSteps : nullptr;
        for (int k = warp; k < kSteps; k += kGuWarps) {   // a block's codes start on 4 bytes, not on 8
            const uint32_t* q = row ? reinterpret_cast<const uint32_t*>(row[k].qs) + 2 * t : nullptr;
            act.x[k][lane] = q ? make_uint2(q[0], q[1]) : make_uint2(0, 0);
        }
        __syncwarp();
        // lanes 4 e + 0 and + 1 hold entry e's row: a pair of entries' scales a word
        if (t < 2)
            for (int k = 2 * warp + t; k < kSteps; k += 2 * kGuWarps)
                reinterpret_cast<uint16_t*>(act.d[k])[e] = row ? *reinterpret_cast<const uint16_t*>(&row[k].ds) : (uint16_t) 0;
    }
    __syncthreads();
    float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    run<kUnits>(u, w, act, part * kUnits * 2, lane, f);
#pragma unroll
    for (int j = 0; j < 4; ++j) sum[tile][part][j][lane] = f[j];
    // the last groups of the window call the first ones' down rows, which the next kernel starts with
    const int called = (int) blockIdx.y - max(g.groups - kCalled, 0);
    if (called >= 0) {
        const size_t share = kEmbd * L.d_row / gridDim.x;
        const uint8_t* down = reinterpret_cast<const uint8_t*>(p.ptr[called]) + L.down_off + blockIdx.x * share;
        for (size_t o = (size_t) threadIdx.x * 32; o < share; o += (size_t) blockDim.x * 32) asm volatile("prefetch.global.L2 [%0];" ::"l"(down + o));
    }
    __syncthreads();
    if (warp >= g.n) return;
    // entry `warp`, a lane a row of the block: row r is row g = r % 8, or g + 8, of tile r / 16
    const int from = 4 * (lane & 7) + (warp >> 1), j = 2 * (lane >> 3 & 1) + (warp & 1);
    const auto whole = [&](int at) {
        float v = sum[at][0][j][from];
#pragma unroll
        for (int i = 1; i < kParts; ++i) v = __fadd_rn(v, sum[at][i][j][from]);
        return __fmul_rn(v, kCodeScale);
    };
    const float v = silu_mul(whole(lane >> 4), whole(2 + (lane >> 4)));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const Scale s(amax);
    Rec& to = h[(size_t) (g.first + warp) * (L.n_ff / 256) + blockIdx.x / 8];
    to.q[(blockIdx.x & 7) * 32 + lane] = (int8_t) s.code(v);
    if (lane == 0) to.d[blockIdx.x & 7] = s.bits();
}

// Block (x, y): rows 128 x .. + 127 of group y's down matrix.
template <int FF>
__global__ void __launch_bounds__(32 * kDownWarps) down_kernel(const Plan p, const Rec* __restrict__ h, size_t down_off,
                                                               float* __restrict__ out) {
    const Group g = group_of(p, blockIdx.y);
    if (g.n == 0) return;
    constexpr int kSteps = FF / 32, kUnits = FF / kUnitCols, kRecs = FF / 256;
    __shared__ __align__(16) Acts<kSteps> act;
    const int lane = threadIdx.x & 31, t = lane & 3, tile = blockIdx.x * kDownWarps + (threadIdx.x >> 5);
    const uint8_t* w = g.blob + down_off + (size_t) tile * kUnits * kUnitBytes;
    Unit u[kAhead];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) u[i].load(w + i * kUnitBytes, lane);
    {
        const int e = threadIdx.x & 7;   // the entry whose words the thread brings
        const Rec* row = e < g.n ? h + (size_t) (g.first + e) * kRecs : nullptr;
        for (int i = threadIdx.x >> 3; i < 2 * kSteps; i += 4 * kDownWarps)
            *reinterpret_cast<uint4*>(&act.x[i >> 1][4 * e + 2 * (i & 1)]) =
                row ? reinterpret_cast<const uint4*>(row[i >> 4].q)[i & 15] : make_uint4(0, 0, 0, 0);
        for (int k = threadIdx.x >> 3; k < kSteps; k += 4 * kDownWarps)
            reinterpret_cast<uint16_t*>(act.d[k])[e] = row ? row[k >> 3].d[k & 7] : (uint16_t) 0;
    }
    __syncthreads();
    float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    run<kUnits>(u, w, act, 0, lane, f);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (2 * t + j >= g.n) break;
        float* o = out + (size_t) p.dst[g.first + 2 * t + j] * kEmbd + tile * kTileRows + (lane >> 2);
        o[0] = __fmul_rn(f[j], kCodeScale);
        o[8] = __fmul_rn(f[2 + j], kCodeScale);
    }
}

void tile_rows(uint8_t* experts, size_t stride, size_t at, int rows, int cols, int n, cudaStream_t s) {
    const int steps = cols / 32;
    tile_kernel<<<dim3((unsigned) (rows / kTileRows), (unsigned) n), 256, (size_t) kTileRows * steps * kQ4Block, s>>>(experts, stride, at, steps);
    check("tiles");
}

}  // namespace

bool supported(int gu_type, int d_type, int64_t n_ff) noexcept {
    return gu_type == kQ4_0 && d_type == kQ4_0 && (n_ff == 256 || n_ff == 512);
}

ExpertBlob layout(int64_t n_ff) noexcept {
    ExpertBlob L;
    if (!supported(kQ4_0, kQ4_0, n_ff)) return L;
    L.gu_type = L.d_type = kQ4_0;
    L.n_ff = n_ff;
    L.gu_row = kEmbd / 32 * kQ4Block;
    L.d_row = (size_t) n_ff / 32 * kQ4Block;
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + kEmbd * L.d_row;
    return L;
}

void tile(const ExpertBlob& L, uint8_t* experts, int n, void* stream) {
    tile_rows(experts, L.bytes, 0, 2 * (int) L.n_ff, kEmbd, n, (cudaStream_t) stream);   // the up rows follow the gate's
    tile_rows(experts, L.bytes, L.down_off, kEmbd, (int) L.n_ff, n, (cudaStream_t) stream);
}

void window(const ExpertBlob& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
            const int32_t* ent_dst, const int32_t* ent_tok, int cap, const void* x_q8_1, void* scratch, float* out,
            void* stream) {
    if (cap <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const Plan p{grp_ptr, grp_start, n_groups, ent_dst, ent_tok};
    Rec* h = static_cast<Rec*>(scratch);
    gate_up_kernel<<<dim3((unsigned) L.n_ff / 32, (unsigned) cap), 32 * kGuWarps, 0, s>>>(p, static_cast<const Q81*>(x_q8_1), L, h);
    check("a window's gate and up");
    const dim3 grid(kEmbd / (kTileRows * kDownWarps), (unsigned) cap);
    if (L.n_ff == 256) down_kernel<256><<<grid, 32 * kDownWarps, 0, s>>>(p, h, L.down_off, out);
    else down_kernel<512><<<grid, 32 * kDownWarps, 0, s>>>(p, h, L.down_off, out);
    check("a window's down");
}

}  // namespace granite::models::qwen4exp::kernels::w4
