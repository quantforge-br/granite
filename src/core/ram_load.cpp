// src/core/ram_load.cpp - the RAM tier's memory: allocation, pinning and registration.
#include "granite/core/ram_load.hpp"
#include "granite/platform/memory.hpp"

#include <cuda_runtime.h>

#include <utility>

namespace granite::core {

RamPin pin_ram(void* base, uint64_t register_bytes, uint64_t lock_bytes, bool mapped, const uint8_t** device) {
    RamPin p;
    const unsigned flags = cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0u);
    cudaError_t e = cudaHostRegister(base, (size_t) register_bytes, flags);
    if (e == cudaSuccess) {
        if (device == nullptr) {
            p.registered_bytes = register_bytes;
            return p;
        }
        void* alias = nullptr;
        e = cudaHostGetDevicePointer(&alias, base, 0);
        if (e == cudaSuccess && alias != nullptr) {
            *device = (const uint8_t*) alias;
            p.registered_bytes = register_bytes;
            return p;
        }
        (void) cudaHostUnregister(base);
    }
    p.refused = e == cudaSuccess ? "no device address for the pinned memory" : cudaGetErrorString(e);
    // read here: an error left set would be reported by the next unrelated call that checks
    (void) cudaGetLastError();
    p.locked_bytes = platform::lock_resident(base, lock_bytes).locked_bytes;
    return p;
}

void unpin_ram(void* base, const RamPin& p) {
    if (p.locked_bytes > 0) platform::unlock_resident(base, p.locked_bytes);
    if (p.registered_bytes > 0) (void) cudaHostUnregister(base);
}

uint64_t ram_padded(uint64_t bytes) {
    constexpr uint64_t kHuge = 2ull << 20;
    return (bytes + kHuge - 1) / kHuge * kHuge;
}

uint8_t* alloc_ram(uint64_t bytes) {
    return (uint8_t*) platform::alloc_aligned((size_t) ram_padded(bytes), 2ull << 20);
}

RamAllocation::~RamAllocation() { reset(); }

RamAllocation::RamAllocation(RamAllocation&& other) noexcept { *this = std::move(other); }

RamAllocation& RamAllocation::operator=(RamAllocation&& other) noexcept {
    if (this == &other) return *this;
    reset();
    data_ = std::exchange(other.data_, nullptr);
    bytes_ = std::exchange(other.bytes_, 0);
    capacity_ = std::exchange(other.capacity_, 0);
    return *this;
}

bool RamAllocation::allocate(uint64_t bytes) {
    reset();
    if (!bytes) return true;
    if (bytes > SIZE_MAX - ((2ull << 20) - 1)) return false;
    data_ = alloc_ram(bytes);
    if (!data_) return false;
    capacity_ = ram_padded(bytes);
    bytes_ = bytes;
    return true;
}

void RamAllocation::reset() {
    platform::free_aligned(data_);
    data_ = nullptr;
    bytes_ = capacity_ = 0;
}

RamPin pin_ram(const RamAllocation& allocation, bool mapped, const uint8_t** device) {
    if (device) *device = nullptr;
    if (!allocation.data()) return {};
    return pin_ram(allocation.data(), allocation.capacity(), allocation.bytes(), mapped, device);
}

}  // namespace granite::core
