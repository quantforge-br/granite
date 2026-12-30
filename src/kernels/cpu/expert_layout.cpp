// src/kernels/cpu/expert_layout.cpp - see the header.
#include "granite/kernels/cpu/expert_layout.hpp"

#include <cstring>
#include <string>
#include "granite/platform/compiler.hpp"

namespace granite::kernels::cpu {

int cpu_isa_cap() { return 3; }   // no cap

bool cpu_avx512_ok() {
    static const bool ok = [] {
        if (cpu_isa_cap() < 3) return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) { platform::cpuid(leaf, sub, r); };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        if (!((r[2] >> 27) & 1u)) return false;             // OSXSAVE
        const unsigned long long xcr0 = platform::xgetbv0();
        if ((xcr0 & 0xE6) != 0xE6) return false;          // the OS saves the AVX-512 state
        cpuid(7, 0);
        const unsigned ebx = r[1], ecx = r[2];
        // F, BW, VL, VNNI, VBMI, and BMI2 (the i-quant rows' sign masks)
        return ((ebx >> 16) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u) && ((ecx >> 11) & 1u) && ((ecx >> 1) & 1u) &&
               ((ebx >> 8) & 1u);
    }();
    return ok;
}

bool cpu_avx2_ok() {
    static const bool ok = [] {
        if (cpu_isa_cap() < 2) return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) { platform::cpuid(leaf, sub, r); };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        const unsigned ecx1 = r[2];
        // FMA (12), OSXSAVE (27), AVX (28), F16C (29)
        if (!((ecx1 >> 12) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 29) & 1u)) return false;
        const unsigned long long xcr0 = platform::xgetbv0();
        if ((xcr0 & 0x6) != 0x6) return false;            // the OS saves the SSE and AVX state
        cpuid(7, 0);
        return ((r[1] >> 5) & 1u) != 0;                    // AVX2
    }();
    return ok;
}

bool cpu_avxvnni_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[0] < 7) return false;
        platform::cpuid(7, 0, r);
        if (r[0] < 1) return false;                        // leaf 7 has no sub-leaf 1
        if (!((r[1] >> 8) & 1u)) return false;             // BMI2 (the i-quant rows' grid indices)
        platform::cpuid(7, 1, r);
        return ((r[0] >> 4) & 1u) != 0;                    // AVX-VNNI
    }();
    return ok;
}

bool cpu_avxvnni_int8_ok() {
    static const bool ok = [] {
        if (!cpu_avx2_ok()) return false;
        unsigned r[4] = {0, 0, 0, 0};
        platform::cpuid(0, 0, r);
        if (r[0] < 7) return false;
        platform::cpuid(7, 0, r);
        if (r[0] < 1) return false;                        // leaf 7 has no sub-leaf 1
        platform::cpuid(7, 1, r);
        return ((r[3] >> 4) & 1u) != 0;                    // AVX-VNNI-INT8
    }();
    return ok;
}

std::string cpu_name() {
    unsigned r[12] = {};
    {
        unsigned x[4];
        platform::cpuid(0x80000000u, 0, x);
        if (x[0] < 0x80000004u) return "unknown";
    }
    for (unsigned i = 0; i < 3; ++i) {
        unsigned x[4];
        platform::cpuid(0x80000002u + i, 0, x);
        for (int j = 0; j < 4; ++j) r[i * 4 + j] = x[j];
    }
    char s[49] = {};
    std::memcpy(s, r, 48);
    std::string name(s);
    const size_t b0 = name.find_first_not_of(' '), b1 = name.find_last_not_of(' ');
    return b0 == std::string::npos ? std::string("unknown") : name.substr(b0, b1 - b0 + 1);
}

void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1) {
    if (cpu_avx512_ok()) q2_0_gguf_rows_multi(w, row_bytes, nblocks, a, nt, out, r0, r1);
    else q2_0_gguf_rows_multi_avx2(w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void act_quant_any(const float* x, int n, ActQ& a) {
    if (cpu_avx512_ok()) act_quant_q8_1(x, n, a);
    else act_quant_q8_1_avx2(x, n, a);
}

}  // namespace granite::kernels::cpu
