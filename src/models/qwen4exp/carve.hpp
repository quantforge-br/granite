// src/models/qwen4exp/carve.hpp - one allocation handed out in 256-byte aligned pieces: a pass with no base counts the
// bytes, a pass with the allocation's base places the same pieces in it.
#pragma once

#include <cstdint>

namespace granite::models::qwen4exp {

class Carve {
public:
    explicit Carve(uint8_t* base) : base_(base) {}
    template <class T>
    T* take(uint64_t n) {
        off_ = (off_ + 255) & ~uint64_t(255);
        T* p = base_ ? reinterpret_cast<T*>(base_ + off_) : nullptr;
        off_ += n * sizeof(T);
        return p;
    }
    uint64_t bytes() const { return off_ + 255; }

private:
    uint8_t* base_;
    uint64_t off_ = 0;
};

}  // namespace granite::models::qwen4exp
