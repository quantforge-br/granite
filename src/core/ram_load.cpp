// src/core/ram_load.cpp - the RAM tier's memory: allocation, pinning and registration.
#include "granite/core/ram_load.hpp"
#include "granite/platform/file.hpp"
#include "granite/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>

namespace granite::core {

std::vector<uint64_t> ram_pin_slices(std::vector<uint64_t> starts, uint64_t end, uint64_t page, uint64_t target) {
    std::vector<uint64_t> cuts{0};
    if (!end) return cuts;
    page = std::max<uint64_t>(page, 1);
    target = std::max<uint64_t>(target, 1);
    std::sort(starts.begin(), starts.end());
    for (uint64_t at : starts)
        if (at < end && at % page == 0 && at - cuts.back() >= target) cuts.push_back(at);
    cuts.push_back(end);
    return cuts;
}

RamPin pin_ram(void* base, uint64_t register_bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device) {
    RamPin p;
    const unsigned flags = cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0u);
    const auto lock_rest = [&](uint64_t from) {
        const platform::LockResult lr = platform::lock_resident((uint8_t*) base + from, lock_bytes - from);
        p.locked_bytes = lr.locked_bytes;
        p.lock_off = from;
        p.lock_note = lr.note;
    };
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
    if (bounds.size() < 2) {
        lock_rest(0);
        return p;
    }
    // Pin slice by slice from the start, up to the driver's refusal.
    p.sliced = true;
    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        const uint64_t off = bounds[i], n = bounds[i + 1] - bounds[i];
        if (cudaHostRegister((uint8_t*) base + off, (size_t) n, flags) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        p.slice_starts.push_back(off);
        p.registered_bytes = off + n;
        ++p.slices;
    }
    if (p.registered_bytes < lock_bytes) lock_rest(p.registered_bytes);
    return p;
}

void unpin_ram(void* base, const RamPin& p) {
    if (p.locked_bytes > 0) platform::unlock_resident((uint8_t*) base + p.lock_off, p.locked_bytes);
    if (p.sliced) {
        for (uint64_t off : p.slice_starts) (void) cudaHostUnregister((uint8_t*) base + off);
    } else if (p.registered_bytes > 0) {
        (void) cudaHostUnregister(base);
    }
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

RamPin pin_ram(const RamAllocation& allocation, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device) {
    if (device) *device = nullptr;
    if (!allocation.data()) return {};
    return pin_ram(allocation.data(), allocation.capacity(), allocation.bytes(), bounds, mapped, device);
}

std::vector<RamPin> pin_ram_spans(const std::vector<RamAllocation>& allocations, bool mapped) {
    std::vector<uint8_t*> spans;
    std::vector<uint64_t> bytes;
    for (const auto& a : allocations) {
        spans.push_back(a.data());
        bytes.push_back(a.bytes());
    }
    return pin_ram_spans(spans, bytes, mapped);
}

std::vector<RamPin> pin_ram_spans(const std::vector<uint8_t*>& spans, const std::vector<uint64_t>& bytes, bool mapped) {
    std::vector<RamPin> pins(spans.size());
    for (size_t i = 0; i < spans.size(); ++i)
        if (spans[i] != nullptr) pins[i] = pin_ram(spans[i], ram_padded(bytes[i]), bytes[i], {}, mapped);
    return pins;
}

}  // namespace granite::core
