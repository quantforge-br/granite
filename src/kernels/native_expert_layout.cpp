// src/kernels/native_expert_layout.cpp - see include/granite/kernels/native_expert_layout.hpp.
#include "granite/kernels/native_expert_layout.hpp"

namespace granite::kernels {

size_t iq_row_bytes(int t, int64_t n) noexcept {
    const NativeBlock b = native_block(t);
    return (size_t) (n / b.values) * (size_t) b.bytes;
}

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, float swiglu_limit,
                                        int up_type) {
    constexpr int kNvfp4 = 40;
    NativeExpertLayout L;
    L.swiglu_limit = swiglu_limit;
    L.gu_type = gu_type;
    L.up_type = up_type < 0 ? gu_type : up_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.up_row = iq_row_bytes(L.up_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = L.up_off + (size_t) n_ff * L.up_row;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row + (gu_type == kNvfp4 ? kNvfp4Tail : 0);
    return L;
}

}  // namespace granite::kernels
