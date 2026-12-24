// src/models/muse_glimmer/kernels/iq_apart.cu - the columns a chunk's products take apart, out of a weight's blocks
// (granite/models/muse_glimmer/kernels.hpp, "Columns apart").
//
// The products themselves decode them, whatever the types: over a row that is 1 in one column and 0 in the others a
// weight's outputs are that column.
#include "granite/models/muse_glimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace granite::models::muse_glimmer {
namespace {

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("muse_glimmer iq_apart: ") + cudaGetErrorString(e));
}

struct Memory {
    void* p = nullptr;
    explicit Memory(size_t n) { check(cudaMalloc(&p, n)); }
    ~Memory() { cudaFree(p); }
    template <class T> T* as() const { return static_cast<T*>(p); }
};

// Block (x, y): 16 of the columns, y[column][row], of the 16 rows of tile y, in the products' order: a lane's words are
// rows g and g + 8's columns 2 t and 2 t + 1, then their columns 2 t + 8 and 2 t + 9.
__global__ void order_kernel(const float* __restrict__ y, int64_t ld, uint16_t* __restrict__ out) {
    const int r = threadIdx.x & 15, c = threadIdx.x >> 4;
    const size_t step = (size_t) blockIdx.y * (kIqApart / 16) + blockIdx.x;
    const float v = y[(size_t) (blockIdx.x * 16 + c) * ld + blockIdx.y * 16 + r];
    out[(step * 32 + 4 * (r & 7) + ((c & 7) >> 1)) * 8 + 4 * (c >> 3) + 2 * (r >> 3) + (c & 1)] = __half_as_ushort(__float2half_rn(v));
}

}  // namespace

std::vector<uint16_t> iq_apart_map(const int32_t* columns, int64_t K) {
    std::vector<uint16_t> map((size_t) (K / 8));
    for (int i = 0; i < kIqApart; ++i) {
        const int32_t c = columns[i];
        if (c < 0 || c >= K || (i && c <= columns[i - 1]))
            throw std::runtime_error("muse_glimmer: columns apart that do not ascend within the input");
        map[(size_t) c / 8] |= (uint16_t) (1u << (c & 7));
    }
    int before = 0;
    for (uint16_t& e : map) {
        const int here = __builtin_popcount(e);
        e = (uint16_t) (e | before << 8);
        before += here;
    }
    return map;
}

void iq_apart_fill(const Iq* w, int parts, const int32_t* columns, void* stream) {
    if (!w || parts < 1 || parts > 4) throw std::runtime_error("muse_glimmer iq_apart_fill: one to four parts");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t K = w->K, T = kIqApart;
    Iq whole[4];   // the weights as a product that takes nothing apart reads them
    int64_t rows = 0;
    for (int i = 0; i < parts; ++i) {
        whole[i] = w[i];
        whole[i].apart = nullptr;
        rows += w[i].rows;
    }
    std::vector<float> one((size_t) (T * K));
    for (int64_t t = 0; t < T; ++t) one[(size_t) (t * K + columns[t])] = 1.0f;
    const Memory x(one.size() * 4), frag(iq_frag_bytes(T, K)), rec(iq_rec_bytes(T, K)), sums(iq_sums_bytes(T, K));
    const Memory y((size_t) (T * rows) * 4);
    // on the stream itself: cudaMemcpy may return before its last bytes land, and a non-blocking stream does not wait for them
    check(cudaMemcpyAsync(x.p, one.data(), one.size() * 4, cudaMemcpyHostToDevice, st));
    const IqAct a{frag.as<uint32_t>(), rec.as<uint32_t>(), sums.as<int16_t>()};
    iq_act(x.as<float>(), K, T, K, a, stream);
    iq_rows(whole, parts, a, T, y.as<float>(), rows, stream);
    int64_t first = 0;
    for (int i = 0; i < parts; ++i) {
        order_kernel<<<dim3(kIqApart / 16, (unsigned) (w[i].rows / 16)), 256, 0, st>>>(y.as<float>() + first, rows,
                                                                                       const_cast<uint16_t*>(w[i].apart));
        first += w[i].rows;
    }
    check(cudaGetLastError());
    check(cudaStreamSynchronize(st));
}

}  // namespace granite::models::muse_glimmer
