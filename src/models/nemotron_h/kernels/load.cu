// src/models/nemotron_h/kernels/load.cu - what a start makes of the pack's weights once they are on the card (granite/models/
// nemotron_h/kernels.hpp): Mamba's projections from BF16 to the 11 bits that the products read.
#include "units.cuh"

namespace granite::models::nemotron_h {
namespace {

/// The FP16 bits of a BF16 value over kSmallScale: the same seven bits of mantissa, and below 2^-6 the nearest of the steps of 2^-13.
__device__ __forceinline__ uint32_t small_bits(uint32_t bf16, bool& beyond) {
    const float size = __uint_as_float((bf16 & 0x7fffu) << 16);
    const int e = max((int) (bf16 >> 7 & 0xffu) - 127, -6);
    if (!(size < 2.0f)) {
        beyond = true;
        return 0;
    }
    return (bf16 & 0x8000u) | ((uint32_t) (e + 6) * 128u + (uint32_t) rintf(ldexpf(size, 7 - e))) << 3;
}

// A block has a unit, 16 rows by 64 columns: four steps of the operand words that half of a BF16 unit holds.
__global__ void __launch_bounds__(32) small_kernel(const uint8_t* __restrict__ from, int cols, uint8_t* __restrict__ to, uint32_t* __restrict__ beyond) {
    const int lane = threadIdx.x, across = cols / Small::cols, row = blockIdx.x / across, col = blockIdx.x % across;
    uint32_t w[16];
    bool wide = false;
#pragma unroll
    for (int step = 0; step < Small::steps; ++step) {
        const uint8_t* const unit = from + ((size_t) (row / 2) * (cols / 16) + Small::steps * col + step) * kBfUnit + row % 2 * (kBfUnit / 2);
        const uint4 v = *reinterpret_cast<const uint4*>(unit + 16 * lane);
        const uint32_t o[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) w[4 * step + i] = small_bits(o[i] & 0xffffu, wide) | small_bits(o[i] >> 16, wide) << 16;
    }
    Small::store(to + (size_t) blockIdx.x * Small::bytes, lane, w);
    if (wide) atomicAdd(beyond, 1u);
}

}  // namespace

void small_units(const uint8_t* bf16, int rows, int cols, uint8_t* to, uint32_t* beyond, void* stream) {
    if (rows % kUnit || cols % Small::cols) throw std::runtime_error("nemotron_h small_units: rows or columns");
    small_kernel<<<rows / Small::rows * (cols / Small::cols), 32, 0, (cudaStream_t) stream>>>(bf16, cols, to, beyond);
    check_launch("Mamba's units");
}

}  // namespace granite::models::nemotron_h
