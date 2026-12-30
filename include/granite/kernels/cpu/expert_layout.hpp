// include/granite/kernels/cpu/expert_layout.hpp - which expert kernels this CPU runs, and the Q2_0 kernels through that
// choice.
#pragma once

#include "granite/kernels/cpu/expert.hpp"

#include <cstdint>
#include <string>

namespace granite::kernels::cpu {

/// Plan v0.3 P6: whether this CPU (and its OS) runs the AVX-512 kernels (F, BW, VL, VNNI, VBMI, and BMI2).  Probed in a
/// file compiled without AVX-512, so asking is safe everywhere.
bool cpu_avx512_ok();
/// Whether this CPU (and its OS) runs the AVX2 kernels (AVX, AVX2, FMA, F16C): the floor of every expert kernel
/// (q2_avx2.cpp, iq_avx2.cpp, and the ggml dot products).
bool cpu_avx2_ok();
/// Whether this CPU (and its OS) also has the 256-bit AVX-VNNI instructions (`vpdpwssd`, `vpdpbusd`) and BMI2.
bool cpu_avxvnni_ok();
/// Whether this CPU (and its OS) also has the 256-bit AVX-VNNI-INT8 instructions (`vpdpbssd`).
bool cpu_avxvnni_int8_ok();
/// The cap on the probes above (3 = no cap, 2 = AVX2, 1 = AVX, 0 = SSE4.2); always 3.
int cpu_isa_cap();
/// Whether a layer of this ggml type runs on the engine's own Q2_0 kernels (AVX2 / AVX-512).
inline bool q2_native_kernels(int type) { return type == 42 && cpu_avx2_ok(); }
/// The CPU's brand string (CPUID 0x80000002..4), for messages; "unknown" when it has none.
std::string cpu_name();
/// Q2_0 GGUF rows / activation quantizer on the kernels this CPU has.
void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1);
void act_quant_any(const float* x, int n, ActQ& a);

}  // namespace granite::kernels::cpu
