// tests/kernels/native_expert_parity.cpp - one native expert three ways.
//
//     build/native_expert_parity <shard.gguf> [layer ...]     real rows (a split model's shards are found by name)
//     build/native_expert_parity --synthetic GU/DOWN ...      random weights quantized by ggml (e.g. q4_K/q5_1)
//     build/native_expert_parity --q5_1-min                   the Q5_1 min term on weights with large mins
//     build/native_expert_parity --synthetic nvfp4/nvfp4      NVFP4: the CPU tier and the GPU's generic kernels
//     build/native_expert_parity --experts FILE [layer ...]   NVFP4 experts of a pack's experts.bin or a .granite
//
// (a) float reference: ggml's own dequantizer (`to_float`) and a float SwiGLU expert, (b) the CPU path
// (ggml-cpu vec_dot with its quantized activations), (c) the GPU path (`native_expert_grouped`, q8_1
// activations).  (b) and (c) each differ from (a) by their activation rounding only (a few 1e-3 relative).
// (d) the GPU dequantizer of the token embedding against `to_float` (Q8_0: bit for bit).
#include "granite/artifact/gguf_reader.hpp"
#include "granite/kernels/cpu/native_expert.hpp"
#include "granite/kernels/cpu/expert.hpp"
#include "granite/kernels/cpu/iq_avx512.hpp"
#include "granite/kernels/cpu/iq_avx2.hpp"
#include "granite/kernels/cpu/nvfp4_avx2.hpp"
#include "granite/kernels/cpu/expert_layout.hpp"
#include "granite/kernels/iq_kernels.hpp"
#include "granite/kernels/native_mmvq.hpp"

#include "granite/ggml/ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace cpu = granite::kernels::cpu;

static double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n += std::fabs((double) a[i] - b[i]); d += std::fabs((double) b[i]); }
    return n / (d + 1e-30);
}


namespace {
constexpr int NT = 3, E = 7;
constexpr int64_t H = 2560, FF = 640;

// One expert on the GPU with a call's plan: one group, whose entry i reads token i and writes row i.
struct GpuExpert {
    granite::kernels::NativeExpertLayout L;
    cudaStream_t s;
    uint8_t *blob = nullptr, *xq = nullptr, *scratch = nullptr;
    float *x = nullptr, *out = nullptr;
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *n_groups = nullptr, *idx = nullptr;

    GpuExpert(const cpu::NativeFmt& f, const std::vector<uint8_t>& b, const std::vector<float>& tokens, cudaStream_t stream)
        : L(granite::kernels::native_expert_layout(f.gu_type, f.d_type, H, FF)), s(stream) {
        const size_t scratch_bytes = granite::kernels::native_expert_scratch_bytes(NT, FF);
        cudaMalloc(&blob, b.size());
        cudaMalloc(&x, tokens.size() * 4);
        cudaMalloc(&xq, granite::kernels::native_q8_1_bytes(H, NT));
        cudaMalloc(&scratch, scratch_bytes);
        cudaMalloc(&out, (size_t) NT * H * 4);
        cudaMalloc(&ptr, 8);
        cudaMalloc(&start, 8);
        cudaMalloc(&n_groups, 4);
        cudaMalloc(&idx, NT * 4);
        cudaMemcpy(blob, b.data(), b.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(x, tokens.data(), tokens.size() * 4, cudaMemcpyHostToDevice);
        const unsigned long long p = (unsigned long long) blob;
        const int32_t one = 1, i[NT] = {0, 1, 2};
        cudaMemcpy(ptr, &p, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(n_groups, &one, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(idx, i, NT * 4, cudaMemcpyHostToDevice);
        cudaMemset(scratch, 0, scratch_bytes);
        entries(NT);
        granite::kernels::native_quantize_q8_1(x, xq, H, NT, s);
    }
    GpuExpert(const GpuExpert&) = delete;
    GpuExpert& operator=(const GpuExpert&) = delete;
    ~GpuExpert() {
        cudaFree(blob); cudaFree(x); cudaFree(xq); cudaFree(scratch); cudaFree(out); cudaFree(ptr);
        cudaFree(start); cudaFree(n_groups); cudaFree(idx);
    }
    void entries(int n) {
        const int32_t st[2] = {0, n};
        cudaMemcpy(start, st, 8, cudaMemcpyHostToDevice);
    }
    void run(int n) {
        granite::kernels::native_expert_grouped(L, ptr, start, n_groups, idx, idx, 1, n, xq, scratch, out, s);
    }
    template<typename T>
    std::vector<T> read(const T* p, size_t n) const {
        cudaStreamSynchronize(s);
        std::vector<T> v(n);
        cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }
    // the scratch of a call of NT entries: gate, up and a third fp32 plane (NT x FF each, 256-byte aligned), then the
    // hidden activations as q8_1
    static constexpr size_t kPlane = ((size_t) NT * FF * 4 + 255) & ~(size_t) 255;
    std::vector<float> gate() const { return read((const float*) scratch, (size_t) NT * FF); }
    std::vector<float> up() const { return read((const float*) (scratch + kPlane), (size_t) NT * FF); }
    std::vector<uint8_t> hidden() const { return read(scratch + 3 * kPlane, granite::kernels::native_q8_1_bytes(FF, NT)); }
};

struct Q81 { ggml_fp16_t d, s; int8_t qs[32]; };   // ggml's block_q8_1: {d, s} halves, 32 codes
static_assert(sizeof(Q81) == 36, "block_q8_1 layout");
// the values of token `k`'s row of n in q8_1 rows
std::vector<double> dequant_q8_1(const std::vector<uint8_t>& rows, int k, int64_t n) {
    const Q81* b = (const Q81*) rows.data() + (size_t) k * (n / 32);
    std::vector<double> v((size_t) n);
    for (int64_t i = 0; i < n; ++i) v[(size_t) i] = (double) ggml_fp16_to_fp32(b[i / 32].d) * b[i / 32].qs[i % 32];
    return v;
}

// The three ways and the dequantizer for one expert blob; returns the number of failed checks.
int check_blob(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, int seed, const std::string& label,
               cudaStream_t s) {
    int failures = 0;
    // (a) the float reference
    const auto* tg = ggml_get_type_traits((ggml_type) f.gu_type);
    const auto* td = ggml_get_type_traits((ggml_type) f.d_type);
    std::vector<float> G((size_t) FF * H), U((size_t) FF * H), D((size_t) H * FF);
    for (int64_t r = 0; r < FF; ++r) {
        tg->to_float(blob.data() + r * f.gu_row, G.data() + r * H, H);
        tg->to_float(blob.data() + f.up_off + r * f.gu_row, U.data() + r * H, H);
    }
    for (int64_t r = 0; r < H; ++r) td->to_float(blob.data() + f.down_off + r * f.d_row, D.data() + r * FF, FF);
    std::mt19937 rng(11 + seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NT * H);
    for (auto& v : x) v = nd(rng);
    std::vector<float> ref((size_t) NT * H), got_c((size_t) NT * H), got_g((size_t) NT * H);
    for (int k = 0; k < NT; ++k) {
        std::vector<float> h(FF);
        for (int64_t r = 0; r < FF; ++r) {
            double g = 0, u = 0;
            for (int64_t i = 0; i < H; ++i) { g += (double) G[r * H + i] * x[k * H + i]; u += (double) U[r * H + i] * x[k * H + i]; }
            h[r] = (float) (g / (1.0 + std::exp(-g)) * u);
        }
        for (int64_t r = 0; r < H; ++r) {
            double o = 0;
            for (int64_t i = 0; i < FF; ++i) o += (double) D[r * FF + i] * h[i];
            ref[k * H + r] = (float) o;
        }
    }
    // (b) the CPU
    {
        std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(NT, std::vector<uint8_t>(cpu::kNativeHBytes));
        std::vector<std::vector<float>> ff(NT, std::vector<float>(FF));
        const void* a[NT];
        float* ffp[NT];
        const void* hp[NT];
        float* op[NT];
        for (int k = 0; k < NT; ++k) {
            cpu::native_quant_act(f, x.data() + k * H, act[k].data());
            a[k] = act[k].data();
            ffp[k] = ff[k].data();
        }
        cpu::native_gu_rows(f, blob.data(), a, NT, ffp, 0, (int) FF);
        // either multi-token kernel: IQ4_XS has an AVX-2 one and no AVX-512 one, so the gate cannot be
        // iq512_supported alone - that would leave the format untested on every CPU.
        if (cpu::iq512_supported(f.gu_type) || cpu::iq256_supported(f.gu_type)) {
            // ggml's own vec_dot, same Q8_K activations: the reference for both multi-token kernels
            // (float-order differences only)
            const auto* tc = ggml_get_type_traits_cpu((ggml_type) f.gu_type);
            std::vector<float> gref((size_t) NT * FF);
            for (int k = 0; k < NT; ++k)
                for (int64_t r = 0; r < FF; ++r)
                    tc->vec_dot((int) H, &gref[k * FF + r], 0, blob.data() + r * f.gu_row, 0, a[k], 0, 1);
            double usg = 0.0;
            {   // ggml single-token throughput, the weights cache-resident (compute bound)
                const int it = 50;
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < it; ++i)
                    for (int64_t r = 0; r < FF; ++r) {
                        float gg, uu;
                        tc->vec_dot((int) H, &gg, 0, blob.data() + r * f.gu_row, 0, a[0], 0, 1);
                        tc->vec_dot((int) H, &uu, 0, blob.data() + f.up_off + r * f.gu_row, 0, a[0], 0, 1);
                    }
                auto t1 = std::chrono::steady_clock::now();
                usg = std::chrono::duration<double, std::micro>(t1 - t0).count() / it;
            }
            // one multi-token kernel: parity against ggml's vec_dot, then one-token and NT-token throughput
            auto check = [&](const char* tag, bool is512) {
                std::vector<float> g((size_t) NT * FF);
                float* gp[NT];
                for (int k = 0; k < NT; ++k) gp[k] = g.data() + k * FF;
                (is512 ? cpu::iq512_rows : cpu::iq256_rows)(f.gu_type, blob.data(), f.gu_row, (int) H, a, NT, gp, 0, (int) FF);
                const double rg = rel(g, gref);
                std::printf("          %s %s gate rows vs ggml vec_dot: rel %.2e\n",
                            ggml_type_name((ggml_type) f.gu_type), tag, rg);
                if (rg > 1e-5) {   // ggml's own vec_dot is the reference: above 1e-5 it is a real mismatch,
                    std::printf("          %s %s gate rows MISMATCH (rel %.2e > 1e-5)\n",
                                ggml_type_name((ggml_type) f.gu_type), tag, rg);   // not rounding
                    ++failures;
                }
                float* f1[1] = {ffp[0]};
                const int it = 50;
                const auto gu = is512 ? cpu::iq512_gu_rows : cpu::iq256_gu_rows;
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < it; ++i) gu(f.gu_type, blob.data(), f.gu_row, f.up_off, (int) H, a, 1, f1, 0, (int) FF);
                auto t1 = std::chrono::steady_clock::now();
                for (int i = 0; i < it; ++i) gu(f.gu_type, blob.data(), f.gu_row, f.up_off, (int) H, a, NT, ffp, 0, (int) FF);
                auto t2 = std::chrono::steady_clock::now();
                const double us1 = std::chrono::duration<double, std::micro>(t1 - t0).count() / it;
                const double usn = std::chrono::duration<double, std::micro>(t2 - t1).count() / it;
                std::printf("          gate+up one token one thread: %s %.0f us (%.2f GB/s), ggml %.0f us (%.2f GB/s)\n",
                            tag, us1, 2.0 * f.up_off / us1 / 1e3, usg, 2.0 * f.up_off / usg / 1e3);
                std::printf("          gate+up %d tokens one thread: %s %.0f us vs ggml %d x %.0f us\n", NT, tag, usn, NT, usg);
            };
            // guarded: the binary runs on AVX-2 CPUs too, and IQ4_XS has no AVX-512 kernel (an empty switch)
            if (cpu::cpu_avx512_ok() && cpu::iq512_supported(f.gu_type)) check("avx512", true);
            if (cpu::cpu_avx2_ok() && cpu::iq256_supported(f.gu_type)) check("avx2", false);   // no AVX2: ggml-cpu only
        }
        for (int k = 0; k < NT; ++k) {
            cpu::native_quant_h(f, ff[k].data(), hq[k].data());
            hp[k] = hq[k].data();
            op[k] = got_c.data() + k * H;
        }
        cpu::native_down_rows(f, blob.data(), hp, NT, op, 0, (int) H);
        {   // a token's rows must not depend on how many tokens share the call - each token alone (nt = 1)
            // against its row of the NT-token call above, bit for bit, gate/up and down
            size_t gu_diff = 0, dn_diff = 0;
            std::vector<float> one_ff(FF), one_out(H);
            // the NT-token gate/up rows again: the throughput loops above overwrote ff with other kernels' rows
            for (int k = 0; k < NT; ++k) ffp[k] = ff[k].data();
            cpu::native_gu_rows(f, blob.data(), a, NT, ffp, 0, (int) FF);
            for (int k = 0; k < NT; ++k) {
                const void* a1[1] = {a[k]};
                float* f1[1] = {one_ff.data()};
                cpu::native_gu_rows(f, blob.data(), a1, 1, f1, 0, (int) FF);
                for (int64_t r = 0; r < FF; ++r) gu_diff += std::memcmp(&one_ff[r], &ff[k][r], 4) != 0;
                const void* h1[1] = {hp[k]};
                float* o1[1] = {one_out.data()};
                cpu::native_down_rows(f, blob.data(), h1, 1, o1, 0, (int) H);
                for (int64_t r = 0; r < H; ++r) dn_diff += std::memcmp(&one_out[r], &got_c[k * H + r], 4) != 0;
            }
            std::printf("          width invariance (1 vs %d tokens): gate/up %zu, down %zu rows differ\n", NT,
                        gu_diff, dn_diff);
            if (gu_diff || dn_diff) ++failures;
        }
        if (cpu::q2_native_kernels(f.d_type)) {
            // (b2) the GGUF-layout Q2_0 kernel the pool uses for Q2_0 down projections - the AVX-512 one
            // where the CPU has it, the AVX-2 one (q2_avx2.cpp) where it does not.  Calling the AVX-512
            // kernel unconditionally faults on a Zen 2/3 CPU.
            std::vector<cpu::ActQ> a2(NT);
            const cpu::ActQ* ap[NT];
            std::vector<float> alt((size_t) NT * H);
            float* altp[NT];
            for (int k = 0; k < NT; ++k) {
                cpu::act_quant_any(ff[k].data(), (int) FF, a2[k]);   // gated: AVX-512 or AVX-2 per CPU
                ap[k] = &a2[k];
                altp[k] = alt.data() + k * H;
            }
            cpu::q2_rows_any(blob.data() + f.down_off, f.d_row, (int) (FF / 64), ap, NT, altp, 0, (int) H);
            std::printf("          q2_0 %s down vs ggml down: rel %.2e\n",
                        cpu::cpu_avx512_ok() ? "AVX-512" : "AVX-2", rel(alt, got_c));
        }
        if (f.d_type == 20 && cpu::cpu_avx2_ok()) {
            // (b3) the IQ4_NL multi-token AVX-2 kernel the pool now uses for IQ4_NL down projections,
            // against ggml-cpu's single-token vec_dot on the SAME Q8_0 activations (h), plus timing.
            std::vector<float> alt((size_t) NT * H), refd((size_t) NT * H);
            float* altp[NT];
            for (int k = 0; k < NT; ++k) altp[k] = alt.data() + k * H;
            cpu::iq4nl256_down_rows(blob.data() + f.down_off, f.d_row, (int) FF, hp, NT, altp, 0, (int) H);
            const auto* tdc = ggml_get_type_traits_cpu((ggml_type) f.d_type);
            for (int k = 0; k < NT; ++k)
                for (int64_t r = 0; r < H; ++r)
                    tdc->vec_dot((int) FF, refd.data() + k * H + r, 0,
                                 blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[k], 0, 1);
            const double rdn = rel(alt, refd);
            std::printf("          iq4_nl AVX-2 multi-token down vs ggml down: rel %.2e\n", rdn);
            if (rdn > 1e-5) {   // same reasoning as the gate/up rows above
                std::printf("          iq4_nl down MISMATCH (rel %.2e > 1e-5)\n", rdn);
                ++failures;
            }
            const int it = 50;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < it; ++i)
                cpu::iq4nl256_down_rows(blob.data() + f.down_off, f.d_row, (int) FF, hp, NT, altp, 0, (int) H);
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < it; ++i)
                for (int k = 0; k < NT; ++k)
                    for (int64_t r = 0; r < H; ++r)
                        tdc->vec_dot((int) FF, refd.data() + k * H + r, 0,
                                    blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[k], 0, 1);
            const auto t2 = std::chrono::steady_clock::now();
            const double usn = std::chrono::duration<double, std::micro>(t1 - t0).count() / it;
            const double usg = std::chrono::duration<double, std::micro>(t2 - t1).count() / it;
            std::printf("          down %d tokens one thread: avx2 %.0f us (%.2f GB/s) vs ggml %.0f us (%.2f GB/s)\n",
                        NT, usn, (double) (f.bytes - f.down_off) / usn / 1e3, usg,
                        (double) (f.bytes - f.down_off) / usg / 1e3);
        }
    }
    // (c) the GPU: one group holding the NT entries
    {
        GpuExpert g(f, blob, x, s);
        g.run(NT);
        got_g = g.read(g.out, got_g.size());
        // (d) each matrix as an embedding table of FF rows of H values, its rows gathered in reverse order
        std::vector<int32_t> tk((size_t) FF);
        for (int64_t r = 0; r < FF; ++r) tk[(size_t) r] = (int32_t) (FF - 1 - r);
        int32_t* dtk = nullptr;
        float* dq = nullptr;
        cudaMalloc(&dtk, tk.size() * 4);
        cudaMalloc(&dq, (size_t) FF * H * 4);
        cudaMemcpy(dtk, tk.data(), tk.size() * 4, cudaMemcpyHostToDevice);
        double dq_err = 0.0;
        size_t differ = 0;
        const struct { const uint8_t* src; int type; const std::vector<float>* want; } mats[3] = {
            {g.blob, f.gu_type, &G}, {g.blob + f.up_off, f.gu_type, &U}, {g.blob + f.down_off, f.d_type, &D}};
        for (const auto& m : mats) {
            granite::kernels::iq_embed_rows(m.type, m.src, granite::kernels::iq_row_bytes(m.type, H), dtk, FF, H, dq, s);
            const auto got = g.read(dq, (size_t) FF * H);
            std::vector<float> want(got.size());
            for (int64_t r = 0; r < FF; ++r)
                std::memcpy(&want[(size_t) (r * H)], m.want->data() + (FF - 1 - r) * H, (size_t) H * 4);
            dq_err = (std::max)(dq_err, rel(got, want));
            for (size_t i = 0; i < got.size(); ++i) differ += std::memcmp(&got[i], &want[i], 4) != 0;
        }
        cudaFree(dtk); cudaFree(dq);
        std::printf("          GPU dequant vs ggml to_float: rel %.2e, %zu of %lld values differ in any bit\n", dq_err,
                    differ, (long long) (3 * FF * H));
        // exact where there is one product (Q8_0), a rounding at most elsewhere (fused multiply-adds)
        if (!(dq_err < 1e-6) || (f.gu_type == 8 && f.d_type == 8 && differ)) ++failures;
    }
    const double ec = rel(got_c, ref), eg = rel(got_g, ref), ecg = rel(got_c, got_g);
    const bool ok = ec < 3e-2 && eg < 3e-2 && std::isfinite(ec) && std::isfinite(eg);
    std::printf("%-9s %-8s/%-7s blob %8zu  cpu rel %.2e  gpu rel %.2e  cpu-gpu %.2e  %s\n", label.c_str(),
                ggml_type_name((ggml_type) f.gu_type), ggml_type_name((ggml_type) f.d_type), f.bytes, ec, eg, ecg,
                ok ? "ok" : "FAIL");
    return failures + (ok ? 0 : 1);
}

int type_of(std::string name) {
    for (auto& c : name) c = (char) std::tolower((unsigned char) c);
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char* n = ggml_type_name((ggml_type) t);
        if (n == nullptr) continue;
        std::string m(n);
        for (auto& c : m) c = (char) std::tolower((unsigned char) c);
        if (m == name) return t;
    }
    return -1;
}

// Random weights (rows of different magnitudes) quantized by ggml into the blob layout.
std::vector<uint8_t> synthetic_blob(const cpu::NativeFmt& f, int seed) {
    std::vector<uint8_t> blob(f.bytes);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto quant = [&](int type, int64_t rows, int64_t cols, uint8_t* dst) {
        std::vector<float> w((size_t) (rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            const float scale = 0.02f * (0.5f + (float) (r % 7) / 7.0f);
            for (int64_t c = 0; c < cols; ++c) w[(size_t) (r * cols + c)] = scale * nd(rng);
        }
        ggml_quantize_chunk((ggml_type) type, w.data(), dst, 0, rows, cols);
    };
    quant(f.gu_type, FF, H, blob.data());
    quant(f.gu_type, FF, H, blob.data() + f.up_off);
    quant(f.d_type, H, FF, blob.data() + f.down_off);
    return blob;
}

// NVFP4 random weights with the pack's magnitudes: block values in the thousands, FP32 per-expert scales in the
// blob's tail bring them back ({s_gate, s_up, s_down, 0}, s_gate == s_up).
std::vector<uint8_t> synthetic_nvfp4_blob(const cpu::NativeFmt& f, int seed) {
    std::vector<uint8_t> blob(f.bytes);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    const float sgu = 4e-5f * (1.f + 0.1f * (float) (seed % 5)), sd = 9e-5f;
    auto quant = [&](float scale, int64_t rows, int64_t cols, uint8_t* dst) {
        std::vector<float> w((size_t) (rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            const float rs = 0.02f * (0.5f + (float) (r % 7) / 7.0f) / scale;
            for (int64_t c = 0; c < cols; ++c) w[(size_t) (r * cols + c)] = rs * nd(rng);
        }
        ggml_quantize_chunk(GGML_TYPE_NVFP4, w.data(), dst, 0, rows, cols);
    };
    quant(sgu, FF, H, blob.data());
    quant(sgu, FF, H, blob.data() + f.up_off);
    quant(sd, H, FF, blob.data() + f.down_off);
    const float tail[4] = {sgu, sgu, sd, 0.f};
    std::memcpy(blob.data() + f.bytes - f.tail, tail, sizeof tail);
    return blob;
}

// NVFP4 on the CPU tier: (1) the AVX2 and AVX-512 vec_dot against the plain-C one on the expert's own rows and Q8_0
// activations (the same integer sums: float order only); (2) the CPU expert (native_gu_rows / native_down_rows, the
// tail's scales applied) against a double-precision expert on ggml's to_float weights with s_gate/s_up before SwiGLU
// and s_down on the output; (3) a single-thread microbench line; (4) the GPU (gpu_nvfp4).
int gpu_nvfp4(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, const std::vector<float>& x,
              const std::vector<float>& G, const std::vector<float>& U, const std::vector<float>& D, const float* sc,
              const std::vector<float>& ref, const std::vector<float>& got_c, cudaStream_t s);

// NVFP4 multi-token AVX-512 kernel against the single-token ggml dot this CPU would otherwise run (gate/up with s_gate,
// s_up and SwiGLU, down with s_down): bitwise equal for every token count 1..9 (9 crosses the 8-token pass) and for
// a row range that splits a down row pair; then a single-thread microbench, ggml dot vs the kernel, 1/2/4/8 tokens.
int check_nvfp4_multi(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, int seed, bool avx2) {
    const char* isa = avx2 ? "avx2" : "avx512";
    if (!avx2 && !cpu::cpu_avx512_ok()) { std::printf("          nvfp4 multi-token avx512: no AVX-512 on this CPU\n"); return 0; }
    if (avx2 && !cpu::cpu_avx2_ok()) { std::printf("          nvfp4 multi-token avx2: no AVX2 on this CPU\n"); return 0; }
    constexpr int MT = 9;
    float sc[4];
    std::memcpy(sc, blob.data() + f.bytes - f.tail, sizeof sc);
    const ggml_vec_dot_t dot = (avx2 ? ggml_get_type_traits_cpu_avx2(GGML_TYPE_NVFP4)
                                      : ggml_get_type_traits_cpu_avx512(GGML_TYPE_NVFP4))->vec_dot;
    std::mt19937 rng(23 + seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<uint8_t>> act(MT, std::vector<uint8_t>(f.act_bytes)), hq(MT, std::vector<uint8_t>(f.h_bytes));
    std::vector<float> x(H), h(FF);
    const void* a[MT];
    const void* hp[MT];
    const void* const* a_ = a;
    const void* const* hp_ = hp;
    // the kernel under test: the AVX2 one is called directly, so an AVX-512 CPU checks it too
    auto new_gu = [&](int nt, float* const* ff, int r0, int r1) {
        if (avx2) cpu::nvfp4_256_gu_rows(blob.data(), f.gu_row, f.up_off, (int) H, sc[0], sc[1], {}, a_, nt, ff, r0, r1);
        else cpu::native_gu_rows(f, blob.data(), a_, nt, ff, r0, r1);
    };
    auto new_down = [&](int nt, float* const* out, int r0, int r1) {
        if (avx2) cpu::nvfp4_256_down_rows(blob.data() + f.down_off, f.d_row, (int) FF, sc[2], hp_, nt, out, r0, r1);
        else cpu::native_down_rows(f, blob.data(), hp_, nt, out, r0, r1);
    };
    for (int t = 0; t < MT; ++t) {
        for (auto& v : x) v = nd(rng) * (t == 4 ? 30.f : 1.f);
        for (auto& v : h) v = 0.05f * nd(rng);
        cpu::native_quant_act(f, x.data(), act[t].data());
        cpu::native_quant_h(f, h.data(), hq[t].data());
        a[t] = act[t].data();
        hp[t] = hq[t].data();
    }
    // the old path: one ggml dot per row and token
    auto old_gu = [&](int nt, float* const* ff, int r0, int r1) {
        for (int r = r0; r < r1; ++r)
            for (int t = 0; t < nt; ++t) {
                float g = 0.f, u = 0.f;
                dot((int) H, &g, 0, blob.data() + r * f.gu_row, 0, a[t], 0, 1);
                dot((int) H, &u, 0, blob.data() + f.up_off + r * f.gu_row, 0, a[t], 0, 1);
                g *= sc[0];
                u *= sc[1];
                ff[t][r] = (g / (1.f + std::exp(-g))) * u;
            }
    };
    auto old_down = [&](int nt, float* const* out, int r0, int r1) {
        for (int r = r0; r < r1; ++r)
            for (int t = 0; t < nt; ++t) {
                float v = 0.f;
                dot((int) FF, &v, 0, blob.data() + f.down_off + r * f.d_row, 0, hp[t], 0, 1);
                out[t][r] = v * sc[2];
            }
    };
    std::vector<std::vector<float>> f0(MT, std::vector<float>(FF)), f1(MT, std::vector<float>(FF));
    std::vector<std::vector<float>> o0(MT, std::vector<float>(H)), o1(MT, std::vector<float>(H));
    float* pf0[MT]; float* pf1[MT]; float* po0[MT]; float* po1[MT];
    for (int t = 0; t < MT; ++t) { pf0[t] = f0[t].data(); pf1[t] = f1[t].data(); po0[t] = o0[t].data(); po1[t] = o1[t].data(); }
    size_t diff = 0, total = 0;
    old_gu(MT, pf0, 0, (int) FF);
    old_down(MT, po0, 0, (int) H);
    for (int nt = 1; nt <= MT; ++nt) {
        for (int t = 0; t < MT; ++t) { std::fill(f1[t].begin(), f1[t].end(), -1.f); std::fill(o1[t].begin(), o1[t].end(), -1.f); }
        new_gu(nt, pf1, 0, 7);   // two calls: a split row range
        new_gu(nt, pf1, 7, (int) FF);
        new_down(nt, po1, 0, 5);
        new_down(nt, po1, 5, (int) H);
        for (int t = 0; t < nt; ++t) {
            diff += std::memcmp(f0[t].data(), f1[t].data(), FF * 4) != 0;
            diff += std::memcmp(o0[t].data(), o1[t].data(), H * 4) != 0;
            total += 2;
        }
    }
    std::printf("          nvfp4 %s multi-token vs ggml dot: %zu token-rowsets, %zu differ  %s\n", isa, total, diff,
                diff == 0 ? "bitwise ok" : "FAIL");
    // microbench: one thread, the blob cache-resident across passes
    const int it = 30;
    std::string line = std::string("          bench: nvfp4 ") + isa + " expert 1 thread, us per expert (ggml dot / multi-token):";
    for (int nt : {1, 2, 4, 8}) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < it; ++i) { old_gu(nt, pf0, 0, (int) FF); old_down(nt, po0, 0, (int) H); }
        const double us0 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < it; ++i) {
            new_gu(nt, pf1, 0, (int) FF);
            new_down(nt, po1, 0, (int) H);
        }
        const double us1 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
        char b[128];
        std::snprintf(b, sizeof b, "  %dt %.0f/%.0f (x%.2f, %.1f GB/s)", nt, us0, us1, us0 / us1,
                      (double) f.bytes / us1 * 1e-3);
        line += b;
    }
    std::printf("%s\n", line.c_str());
    return diff == 0 ? 0 : 1;
}

int check_nvfp4_cpu(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, int seed, const std::string& label,
                    cudaStream_t s) {
    int failures = 0;
    float sc[4];
    std::memcpy(sc, blob.data() + f.bytes - f.tail, sizeof sc);
    std::mt19937 rng(11 + seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NT * H);
    for (auto& v : x) v = nd(rng);
    // (1) the dots
    {
        const ggml_type_traits_cpu* isa[2] = {ggml_get_type_traits_cpu_avx2(GGML_TYPE_NVFP4),
                                              cpu::cpu_avx512_ok() ? ggml_get_type_traits_cpu_avx512(GGML_TYPE_NVFP4)
                                                                   : nullptr};
        const char* name[2] = {"avx2", "avx512"};
        std::vector<uint8_t> xq(ggml_row_size(GGML_TYPE_Q8_0, H)), hq(ggml_row_size(GGML_TYPE_Q8_0, FF));
        std::vector<float> h(FF);
        for (auto& v : h) v = 0.05f * nd(rng);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, x.data(), xq.data(), 0, 1, H);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, h.data(), hq.data(), 0, 1, FF);
        for (int i = 0; i < 2; ++i) {
            if (isa[i] == nullptr) { std::printf("          nvfp4 %s dot: not on this CPU\n", name[i]); continue; }
            std::vector<float> want, got;
            for (int64_t r = 0; r < FF; ++r) {
                float a = 0.f, b = 0.f;
                ggml_vec_dot_nvfp4_q8_0_ref((int) H, &a, blob.data() + r * f.gu_row, xq.data());
                isa[i]->vec_dot((int) H, &b, 0, blob.data() + r * f.gu_row, 0, xq.data(), 0, 1);
                want.push_back(a); got.push_back(b);
            }
            for (int64_t r = 0; r < H; ++r) {
                float a = 0.f, b = 0.f;
                ggml_vec_dot_nvfp4_q8_0_ref((int) FF, &a, blob.data() + f.down_off + r * f.d_row, hq.data());
                isa[i]->vec_dot((int) FF, &b, 0, blob.data() + f.down_off + r * f.d_row, 0, hq.data(), 0, 1);
                want.push_back(a); got.push_back(b);
            }
            const double e = rel(got, want);
            std::printf("          nvfp4 %-6s dot vs plain C: %zu rows, rel %.2e  %s\n", name[i], want.size(), e,
                        e < 1e-6 ? "ok" : "FAIL");
            if (!(e < 1e-6)) ++failures;
        }
    }
    // (2) the expert
    const auto* tt = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> G((size_t) FF * H), U((size_t) FF * H), D((size_t) H * FF);
    for (int64_t r = 0; r < FF; ++r) {
        tt->to_float(blob.data() + r * f.gu_row, G.data() + r * H, H);
        tt->to_float(blob.data() + f.up_off + r * f.gu_row, U.data() + r * H, H);
    }
    for (int64_t r = 0; r < H; ++r) tt->to_float(blob.data() + f.down_off + r * f.d_row, D.data() + r * FF, FF);
    std::vector<float> ref((size_t) NT * H), got((size_t) NT * H);
    for (int k = 0; k < NT; ++k) {
        std::vector<double> h(FF);
        for (int64_t r = 0; r < FF; ++r) {
            double g = 0, u = 0;
            for (int64_t i = 0; i < H; ++i) { g += (double) G[r * H + i] * x[k * H + i]; u += (double) U[r * H + i] * x[k * H + i]; }
            g *= sc[0];
            u *= sc[1];
            h[r] = g / (1.0 + std::exp(-g)) * u;
        }
        for (int64_t r = 0; r < H; ++r) {
            double o = 0;
            for (int64_t i = 0; i < FF; ++i) o += (double) D[r * FF + i] * h[i];
            ref[k * H + r] = (float) (o * sc[2]);
        }
    }
    std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<std::vector<uint8_t>> hqv(NT, std::vector<uint8_t>(cpu::kNativeHBytes));
    std::vector<std::vector<float>> ff(NT, std::vector<float>(FF));
    const void* a[NT];
    const void* hp[NT];
    float* ffp[NT];
    float* op[NT];
    for (int k = 0; k < NT; ++k) {
        cpu::native_quant_act(f, x.data() + k * H, act[k].data());
        a[k] = act[k].data();
        ffp[k] = ff[k].data();
        op[k] = got.data() + k * H;
        hp[k] = hqv[k].data();
    }
    cpu::native_gu_rows(f, blob.data(), a, NT, ffp, 0, (int) FF);
    for (int k = 0; k < NT; ++k) cpu::native_quant_h(f, ff[k].data(), hqv[k].data());
    cpu::native_down_rows(f, blob.data(), hp, NT, op, 0, (int) H);
    // (3) one token, one thread: gate/up rows and down rows (the blob stays cache-resident across passes)
    const int it = 20;
    float* f1[1] = {ffp[0]};
    float* o1[1] = {op[0]};
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < it; ++i) {
        cpu::native_gu_rows(f, blob.data(), a, 1, f1, 0, (int) FF);
        cpu::native_down_rows(f, blob.data(), hp, 1, o1, 0, (int) H);
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
    for (int k = 0; k < NT; ++k) {   // the timing loop overwrote token 0
        cpu::native_gu_rows(f, blob.data(), a, 1, ffp + k, 0, (int) FF);
        cpu::native_down_rows(f, blob.data(), hp + k, 1, op + k, 0, (int) H);
    }
    // the same double expert on the CPU's own Q8_0 activations (x and h as the CPU rounded them): what is left is
    // float order, so the scales sit where the reference puts them
    std::vector<float> ref_q((size_t) NT * H);
    {
        const auto* t8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
        std::vector<float> xd(H), hd(FF);
        for (int k = 0; k < NT; ++k) {
            t8->to_float(act[k].data(), xd.data(), H);
            t8->to_float(hqv[k].data(), hd.data(), FF);
            for (int64_t r = 0; r < H; ++r) {
                double o = 0;
                for (int64_t i = 0; i < FF; ++i) o += (double) D[r * FF + i] * hd[i];
                ref_q[k * H + r] = (float) (o * sc[2]);
            }
        }
    }
    const double e = rel(got, ref), eq = rel(got, ref_q);
    const bool ok = e < 3e-2 && std::isfinite(e) && eq < 1e-5;
    std::printf("%-9s nvfp4/nvfp4 blob %8zu  scales g %.3g u %.3g d %.3g  cpu rel %.2e (vs its own q8_0 h: %.2e)  %s\n",
                label.c_str(), f.bytes, sc[0], sc[1], sc[2], e, eq, ok ? "ok" : "FAIL");
    std::printf("          bench: cpu expert 1 token 1 thread %.0f us (%.2f GB/s of weights)\n", us,
                (double) f.bytes / us * 1e-3);
    failures += check_nvfp4_multi(f, blob, seed, false);
    failures += check_nvfp4_multi(f, blob, seed, true);
    failures += gpu_nvfp4(f, blob, x, G, U, D, sc, ref, got, s);
    return failures + (ok ? 0 : 1);
}

// NVFP4 on the GPU's generic grouped kernels (native_expert_grouped: Fmt<40> dp4a dot, the tail's scales applied in
// the gate/up and down kernels).  Checks, on one group of NT entries:
//  - gate, up (scaled, read back from the scratch) and the output against a double-precision expert on the GPU's
//    OWN q8_1 activations (x and h as the kernels rounded them, from the scratch): the same integer sums, so only
//    float order and the fp32 products are left -> rel < 1e-5 (measured ~1e-7);
//  - the output against the double expert on the unrounded x (rel < 3e-2, as every format: the q8_1 rounding of x
//    and h) and against the CPU tier (printed; the two round their activations differently, q8_0 vs q8_1);
//  - a microbench line: one token, the blob L2-resident.
int gpu_nvfp4(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, const std::vector<float>& x,
              const std::vector<float>& G, const std::vector<float>& U, const std::vector<float>& D, const float* sc,
              const std::vector<float>& ref, const std::vector<float>& got_c, cudaStream_t s) {
    namespace K = granite::kernels;
    int failures = 0;
    if (!K::native_expert_supported(f.gu_type, f.d_type, H, FF)) {
        std::printf("          gpu: NVFP4 is not a pair the GPU expert kernels take  FAIL\n");
        return 1;
    }
    const auto L = K::native_expert_layout(f.gu_type, f.d_type, H, FF);
    if (L.bytes != f.bytes || L.up_off != f.up_off || L.down_off != f.down_off) {
        std::printf("          gpu layout %zu B differs from the CPU's %zu B  FAIL\n", L.bytes, f.bytes);
        return 1;
    }
    GpuExpert g(f, blob, x, s);
    g.run(NT);
    const auto got = g.read(g.out, (size_t) NT * H), gate = g.gate(), up = g.up();
    const auto hq = g.hidden(), xq = g.read(g.xq, K::native_q8_1_bytes(H, NT));
    const cudaError_t ce = cudaGetLastError();
    std::vector<float> rg((size_t) NT * FF), ru((size_t) NT * FF), ro((size_t) NT * H);
    for (int k = 0; k < NT; ++k) {
        const auto xd = dequant_q8_1(xq, k, H), hd = dequant_q8_1(hq, k, FF);
        for (int64_t r = 0; r < FF; ++r) {
            double a = 0, u = 0;
            for (int64_t i = 0; i < H; ++i) { a += (double) G[r * H + i] * xd[i]; u += (double) U[r * H + i] * xd[i]; }
            rg[k * FF + r] = (float) (a * sc[0]);
            ru[k * FF + r] = (float) (u * sc[1]);
        }
        for (int64_t r = 0; r < H; ++r) {
            double o = 0;
            for (int64_t i = 0; i < FF; ++i) o += (double) D[r * FF + i] * hd[i];
            ro[k * H + r] = (float) (o * sc[2]);
        }
    }
    const double eg = rel(gate, rg), eu = rel(up, ru), eo = rel(got, ro), e = rel(got, ref), ecg = rel(got, got_c);
    const bool ok = ce == cudaSuccess && eg < 1e-5 && eu < 1e-5 && eo < 1e-5 && e < 3e-2 && std::isfinite(e);
    std::printf("          gpu: gate %.2e up %.2e down %.2e vs double on its own q8_1 x/h; vs double ref %.2e; "
                "cpu-gpu %.2e  %s\n", eg, eu, eo, e, ecg, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
    {   // microbench: one entry, one group, the blob L2-resident (repeated launches)
        g.entries(1);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        for (int i = 0; i < 20; ++i) g.run(1);
        const int it = 200;
        cudaEventRecord(a, s);
        for (int i = 0; i < it; ++i) g.run(1);
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        const double us = 1e3 * ms / it;
        std::printf("          bench: gpu expert (native_expert_grouped, 1 entry) %.1f us (%.0f GB/s of weights)\n", us,
                    (double) f.bytes / us * 1e-3);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    return failures;
}

// Expert `e` of `layer` from an NVFP4 pack: a native experts.bin (its native_experts.txt beside it) or a .granite
// (its `experts` section and `experts.layout`).  Blobs are layer-major, `blob` bytes each.
bool read_pack_expert(const std::string& path, int layer, int e, const cpu::NativeFmt& f, std::vector<uint8_t>& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint64_t base = 0, n_expert = 512;
    char magic[8] = {};
    in.read(magic, 8);
    if (std::memcmp(magic, "GRANITMF", 8) == 0) {   // header (64 B) then 128-byte entries: name[64], off, size, ...
        uint32_t ver = 0, n = 0;
        in.read((char*) &ver, 4);
        in.read((char*) &n, 4);
        for (uint32_t i = 0; i < n; ++i) {
            char ent[128];
            in.seekg(64 + (std::streamoff) i * 128);
            in.read(ent, 128);
            uint64_t off, size;
            std::memcpy(&off, ent + 64, 8);
            std::memcpy(&size, ent + 72, 8);
            if (std::strncmp(ent, "experts", 64) == 0) base = off;
            if (std::strncmp(ent, "experts.layout", 64) == 0) {
                std::string text(size, '\0');
                in.seekg((std::streamoff) off);
                in.read(text.data(), (std::streamsize) size);
                const size_t at = text.find("(n_expert ");
                if (at != std::string::npos) n_expert = std::strtoull(text.c_str() + at + 10, nullptr, 10);
            }
        }
        if (base == 0) return false;
    }
    out.assign(f.bytes, 0);
    in.clear();
    in.seekg((std::streamoff) (base + ((uint64_t) layer * n_expert + (uint64_t) e) * f.bytes));
    in.read((char*) out.data(), (std::streamsize) f.bytes);
    return (size_t) in.gcount() == f.bytes;
}

// The Q5_1 min term, in the down product of a Q4_K / Q5_1 expert.  The GPU dot must take the sum of the QUANTIZED
// hidden activations, d * sum(q), as ggml-cpu's vec_dot does, and not the block's stored sum of the original ones (what
// llama.cpp CUDA multiplies the min by): equal to a double reference on the call's own q8_1 blocks, and far from the
// same reference with the stored sums.  Down weights with large mins make the difference visible.
int check_q5_1_min(cudaStream_t s) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, H, FF, f, err)) {
        std::printf("q5_1 min: %s\n", err.c_str());
        return 1;
    }
    auto blob = synthetic_blob(f, 5);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w((size_t) (H * FF)), x((size_t) (NT * H)), D(w.size());
    for (auto& v : w) v = 0.3f + 0.05f * nd(rng);        // positive weights: a large min per block
    for (auto& v : x) v = nd(rng);
    ggml_quantize_chunk(GGML_TYPE_Q5_1, w.data(), blob.data() + f.down_off, 0, H, FF);
    ggml_get_type_traits(GGML_TYPE_Q5_1)->to_float(blob.data() + f.down_off, D.data(), H * FF);
    GpuExpert g(f, blob, x, s);
    g.run(NT);
    const auto got = g.read(g.out, (size_t) (NT * H));
    const auto hq = g.hidden();
    std::vector<float> want(got.size()), stored(got.size());
    double shift = 0.0;
    for (int k = 0; k < NT; ++k) {
        const auto hd = dequant_q8_1(hq, k, FF);
        const Q81* h = (const Q81*) hq.data() + (size_t) k * (FF / 32);
        std::vector<double> extra((size_t) (FF / 32));   // the stored sum less d * sum(q), per block
        for (size_t b = 0; b < extra.size(); ++b) {
            double sum = 0.0;
            for (int i = 0; i < 32; ++i) sum += hd[b * 32 + (size_t) i];
            extra[b] = (double) ggml_fp16_to_fp32(h[b].s) - sum;
            shift = (std::max)(shift, std::fabs(extra[b]));
        }
        for (int64_t r = 0; r < H; ++r) {
            const uint8_t* row = blob.data() + f.down_off + (size_t) r * f.d_row;
            double q = 0.0, o = 0.0;
            for (int64_t i = 0; i < FF; ++i) q += (double) D[(size_t) (r * FF + i)] * hd[(size_t) i];
            for (size_t b = 0; b < extra.size(); ++b) {
                ggml_fp16_t dm[2];   // a Q5_1 block starts with its scale and its min
                std::memcpy(dm, row + b * (f.d_row / extra.size()), 4);
                o += (double) ggml_fp16_to_fp32(dm[1]) * extra[b];
            }
            want[(size_t) (k * H + r)] = (float) q;
            stored[(size_t) (k * H + r)] = (float) (q + o);
        }
    }
    const double e_q = rel(got, want), e_s = rel(got, stored);
    const bool ok = e_q < 1e-5 && e_s > 100 * e_q && shift > 0.0;
    std::printf("q5_1 min   row 0: GPU %.6g, quantized sum %.6g, stored sum %.6g\n", got[0], want[0], stored[0]);
    std::printf("q5_1 min   GPU vs a double reference with d * sum(q): rel %.2e; with the stored sum(x) (llama.cpp "
                "CUDA's): rel %.2e (largest per-block sum shift %.3g)  %s\n", e_q, e_s, shift, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

// the BF16 token embedding - iq_embed_rows on a random BF16 table against
// the exact widening (bits << 16), every bit; rows gathered out of order, with repeats
int check_bf16_embd(cudaStream_t s) {
    constexpr int kBf16 = 30;
    const int64_t H = 2560, V = 61, NT = 97;
    int failures = 0;
    if (granite::kernels::iq_row_bytes(kBf16, H) != (size_t) H * 2) {
        std::printf("bf16 embedding: row bytes wrong\n");
        return 1;
    }
    std::mt19937 rng(290);
    std::vector<uint16_t> table((size_t) (V * H));
    for (auto& v : table) {   // any bit pattern but NaN (a NaN's payload is not what the test is about)
        do v = (uint16_t) (rng() & 0xffff); while ((v & 0x7f80) == 0x7f80 && (v & 0x7f));
    }
    std::vector<int32_t> tok((size_t) NT);
    for (auto& t : tok) t = (int32_t) (rng() % V);
    void* dt = nullptr;
    int32_t* dtok = nullptr;
    float* dout = nullptr;
    cudaMalloc(&dt, table.size() * 2);
    cudaMalloc((void**) &dtok, tok.size() * 4);
    cudaMalloc((void**) &dout, (size_t) (NT * H) * 4);
    cudaMemcpy(dt, table.data(), table.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
    auto widen = [](uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; };
    std::vector<float> got((size_t) (NT * H));
    granite::kernels::iq_embed_rows(kBf16, dt, (size_t) H * 2, dtok, NT, H, dout, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(got.data(), dout, (size_t) (NT * H) * 4, cudaMemcpyDeviceToHost);
    size_t rows_differ = 0;
    for (int64_t r = 0; r < NT; ++r)
        for (int64_t d = 0; d < H; ++d) {
            const float want = widen(table[(size_t) (tok[(size_t) r] * H + d)]);
            if (std::memcmp(&got[(size_t) (r * H + d)], &want, 4) != 0) { ++rows_differ; break; }
        }
    cudaFree(dt); cudaFree(dtok); cudaFree(dout);
    std::printf("bf16 embedding: %lld gathered rows, %zu differ\n", (long long) NT, rows_differ);
    if (rows_differ) ++failures;
    return failures;
}

// The CPU tier alone on random blobs of one pair (no GPU): each ISA build of the ggml dot against a double
// reference over the dequantized weights and activations, the multi-row expert against the float expert, and the
// time of one thread's gate/up rows.
extern "C" {
const ggml_type_traits_cpu* ggml_get_type_traits_cpu_avx2(ggml_type type);
const ggml_type_traits_cpu* ggml_get_type_traits_cpu_avx512(ggml_type type);
}

int check_cpu_pair(int gu, int dn, int seed) {
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu, dn, H, FF, f, err)) {
        std::printf("%s/%s: %s\n", ggml_type_name((ggml_type) gu), ggml_type_name((ggml_type) dn), err.c_str());
        return 1;
    }
    const std::vector<uint8_t> blob = synthetic_blob(f, seed);
    const auto* tg = ggml_get_type_traits((ggml_type) gu);
    const auto* td = ggml_get_type_traits((ggml_type) dn);
    std::mt19937 rng(11 + seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NT * H);
    for (auto& v : x) v = nd(rng);
    std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(cpu::kNativeActBytes));
    const void* a[NT];
    for (int k = 0; k < NT; ++k) {
        cpu::native_quant_act(f, x.data() + k * H, act[k].data());
        a[k] = act[k].data();
    }
    // the activations the dot sees (Q8_K), dequantized
    std::vector<float> xd((size_t) NT * H);
    for (int k = 0; k < NT; ++k) {
        if (f.gu_act != GGML_TYPE_Q8_K) {
            std::printf("  the pair's activation is not Q8_K\n");
            return 1;
        }
        // block_q8_K: float d, int8 qs[256], int16 bsums[16]
        for (int64_t b = 0; b < H / 256; ++b) {
            const uint8_t* blk = act[k].data() + b * 292;
            float d;
            std::memcpy(&d, blk, 4);
            for (int i = 0; i < 256; ++i) xd[k * H + b * 256 + i] = d * (float) (int8_t) blk[4 + i];
        }
    }
    std::vector<float> G((size_t) FF * H), U((size_t) FF * H), D((size_t) H * FF);
    for (int64_t r = 0; r < FF; ++r) {
        tg->to_float(blob.data() + r * f.gu_row, G.data() + r * H, H);
        tg->to_float(blob.data() + f.up_off + r * f.gu_row, U.data() + r * H, H);
    }
    for (int64_t r = 0; r < H; ++r) td->to_float(blob.data() + f.down_off + r * f.d_row, D.data() + r * FF, FF);
    const struct { const char* name; const ggml_type_traits_cpu* (*get)(ggml_type); bool ok; } isas[] = {
        {"avx2", ggml_get_type_traits_cpu_avx2, cpu::cpu_avx2_ok()},
        {"avx512", ggml_get_type_traits_cpu_avx512, cpu::cpu_avx512_ok()}};
    for (const auto& isa : isas) {
        if (!isa.ok) continue;
        const auto* tc = isa.get((ggml_type) gu);
        if (tc == nullptr || tc->vec_dot == nullptr) {
            std::printf("          %s: no dot for %s\n", isa.name, ggml_type_name((ggml_type) gu));
            ++failures;
            continue;
        }
        double worst = 0.0;
        for (int k = 0; k < NT; ++k)
            for (int64_t r = 0; r < FF; ++r) {
                float got = 0.f;
                tc->vec_dot((int) H, &got, 0, blob.data() + r * f.gu_row, 0, a[k], 0, 1);
                double want = 0.0, mag = 0.0;
                for (int64_t i = 0; i < H; ++i) {
                    const double t = (double) G[r * H + i] * xd[k * H + i];
                    want += t;
                    mag += std::fabs(t);
                }
                worst = std::max(worst, std::fabs(got - want) / (mag + 1e-30));
            }
        std::printf("          %s %s dot vs double reference: worst error / sum|terms| %.2e\n", isa.name,
                    ggml_type_name((ggml_type) gu), worst);
        if (worst > 1e-5) {
            std::printf("          %s %s dot MISMATCH\n", isa.name, ggml_type_name((ggml_type) gu));
            ++failures;
        }
        const int it = 50;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < it; ++i)
            for (int64_t r = 0; r < FF; ++r) {
                float gg, uu;
                tc->vec_dot((int) H, &gg, 0, blob.data() + r * f.gu_row, 0, a[0], 0, 1);
                tc->vec_dot((int) H, &uu, 0, blob.data() + f.up_off + r * f.gu_row, 0, a[0], 0, 1);
            }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
        std::printf("          gate+up one token one thread: %s %s %.0f us (%.2f GB/s, weights cache-resident)\n",
                    isa.name, ggml_type_name((ggml_type) gu), us, 2.0 * f.up_off / us / 1e3);
    }
    // the expert through the tier's own entry points against the float expert
    std::vector<std::vector<uint8_t>> hq(NT, std::vector<uint8_t>(cpu::kNativeHBytes));
    std::vector<std::vector<float>> ff(NT, std::vector<float>(FF));
    std::vector<float> got((size_t) NT * H), ref((size_t) NT * H);
    float* ffp[NT];
    const void* hp[NT];
    float* op[NT];
    for (int k = 0; k < NT; ++k) ffp[k] = ff[k].data();
    cpu::native_gu_rows(f, blob.data(), a, NT, ffp, 0, (int) FF);
    for (int k = 0; k < NT; ++k) {
        cpu::native_quant_h(f, ff[k].data(), hq[k].data());
        hp[k] = hq[k].data();
        op[k] = got.data() + k * H;
    }
    cpu::native_down_rows(f, blob.data(), hp, NT, op, 0, (int) H);
    for (int k = 0; k < NT; ++k) {
        std::vector<float> h(FF);
        for (int64_t r = 0; r < FF; ++r) {
            double g = 0, u = 0;
            for (int64_t i = 0; i < H; ++i) { g += (double) G[r * H + i] * x[k * H + i]; u += (double) U[r * H + i] * x[k * H + i]; }
            h[r] = (float) (g / (1.0 + std::exp(-g)) * u);
        }
        for (int64_t r = 0; r < H; ++r) {
            double o = 0;
            for (int64_t i = 0; i < FF; ++i) o += (double) D[r * FF + i] * h[i];
            ref[k * H + r] = (float) o;
        }
    }
    const double ec = rel(got, ref);
    std::printf("  %s/%s cpu expert vs float reference: rel %.2e\n", ggml_type_name((ggml_type) gu),
                ggml_type_name((ggml_type) dn), ec);
    if (ec > 3e-2) ++failures;
    return failures;
}

// the Q6_K token embedding - iq_embed_rows on random blocks against ggml's dequantize_row_q6_K
int check_q6k_embd(cudaStream_t s) {
    constexpr int kQ6K = 14;
    const int64_t H = 2560, V = 61, NT = 97;
    if (granite::kernels::iq_row_bytes(kQ6K, H) != (size_t) (H / 256) * 210) {
        std::printf("q6_K embedding: row bytes wrong\n");
        return 1;
    }
    const size_t rb = granite::kernels::iq_row_bytes(kQ6K, H);
    std::mt19937 rng(614);
    std::vector<uint8_t> table(V * rb);
    for (auto& b : table) b = (uint8_t) (rng() & 0xff);
    for (size_t blk = 0; blk < table.size() / 210; ++blk) {   // d (the last two bytes of a block): a finite half
        const ggml_fp16_t d = ggml_fp32_to_fp16(((float) (rng() % 2000) - 1000.0f) / 4096.0f);
        std::memcpy(&table[blk * 210 + 208], &d, 2);
    }
    std::vector<float> ref((size_t) (V * H));
    const auto* tg = ggml_get_type_traits(GGML_TYPE_Q6_K);
    tg->to_float(table.data(), ref.data(), V * H);
    std::vector<int32_t> tok((size_t) NT);
    for (auto& t : tok) t = (int32_t) (rng() % V);
    void* dt = nullptr;
    int32_t* dtok = nullptr;
    float* dout = nullptr;
    cudaMalloc(&dt, table.size());
    cudaMalloc((void**) &dtok, tok.size() * 4);
    cudaMalloc((void**) &dout, (size_t) (NT * H) * 4);
    cudaMemcpy(dt, table.data(), table.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
    std::vector<float> got((size_t) (NT * H));
    granite::kernels::iq_embed_rows(kQ6K, dt, rb, dtok, NT, H, dout, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(got.data(), dout, (size_t) (NT * H) * 4, cudaMemcpyDeviceToHost);
    size_t gather_differ = 0;
    double max_diff = 0.0;
    for (int64_t r = 0; r < NT; ++r)
        for (int64_t d = 0; d < H; ++d) {
            const float a = got[(size_t) (r * H + d)], b = ref[(size_t) (tok[(size_t) r] * H + d)];
            gather_differ += std::memcmp(&a, &b, 4) != 0;
            max_diff = (std::max)(max_diff, (double) std::fabs(a - b));
        }
    cudaFree(dt); cudaFree(dtok); cudaFree(dout);
    std::printf("q6_K embedding: %lld gathered rows, %zu values differ; max abs diff %.3g\n", (long long) NT,
                gather_differ, max_diff);
    return gather_differ ? 1 : 0;
}

// The Q8_0 token embedding at the model's geometry (2560 x 248,320) in mapped host memory with its first
// 8192 rows also in VRAM: iq_embed_rows with the hot copy against the same gather without it and
// against ggml's dequantize_row_q8_0, bit for bit, on ids across the boundary; then the per-call time of each.
int check_q8_embd_hot(cudaStream_t s) {
    constexpr int kQ80 = 8;
    const int64_t H = 2560, V = 248320, NHOT = 8192, NT = 512;
    const size_t rb = granite::kernels::iq_row_bytes(kQ80, H);
    if (rb != (size_t) (H / 32) * 34) { std::printf("q8_0 embedding: row bytes wrong\n"); return 1; }
    void* host = nullptr;
    if (cudaHostAlloc(&host, rb * V, cudaHostAllocMapped) != cudaSuccess) { std::printf("q8_0 embedding: no pinned table\n"); return 1; }
    auto* table = (uint8_t*) host;
    std::mt19937 rng(808);
    for (size_t i = 0; i < rb * V; i += 4) { const uint32_t r = rng(); std::memcpy(table + i, &r, std::min<size_t>(4, rb * V - i)); }
    for (size_t blk = 0; blk < rb * V / 34; ++blk) {   // d (the first two bytes of a block): a finite half
        const ggml_fp16_t d = ggml_fp32_to_fp16(((float) (rng() % 2000) - 1000.0f) / 8192.0f);
        std::memcpy(table + blk * 34, &d, 2);
    }
    void* mapped = nullptr;
    cudaHostGetDevicePointer(&mapped, host, 0);
    void* hot = nullptr;
    cudaMalloc(&hot, rb * NHOT);
    cudaMemcpy(hot, host, rb * NHOT, cudaMemcpyHostToDevice);
    std::vector<int32_t> tok((size_t) NT);
    const int32_t edge[] = {0, 1, (int32_t) NHOT - 1, (int32_t) NHOT, (int32_t) NHOT + 1, (int32_t) V - 1};
    for (int64_t i = 0; i < NT; ++i)
        tok[(size_t) i] = i < 6 ? edge[i] : (int32_t) (i % 2 ? rng() % NHOT : rng() % V);
    int32_t* dtok = nullptr;
    float *da = nullptr, *db = nullptr;
    cudaMalloc((void**) &dtok, tok.size() * 4);
    cudaMalloc((void**) &da, (size_t) (NT * H) * 4);
    cudaMalloc((void**) &db, (size_t) (NT * H) * 4);
    cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
    granite::kernels::iq_embed_rows(kQ80, mapped, rb, dtok, NT, H, da, s, hot, NHOT);
    granite::kernels::iq_embed_rows(kQ80, mapped, rb, dtok, NT, H, db, s);
    cudaStreamSynchronize(s);
    std::vector<float> a((size_t) (NT * H)), b(a.size()), ref((size_t) H);
    cudaMemcpy(a.data(), da, a.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), db, b.size() * 4, cudaMemcpyDeviceToHost);
    const auto* tq = ggml_get_type_traits(GGML_TYPE_Q8_0);
    size_t vs_mapped = 0, vs_ref = 0;
    for (int64_t r = 0; r < NT; ++r) {
        tq->to_float(table + (size_t) tok[(size_t) r] * rb, ref.data(), H);
        vs_mapped += std::memcmp(&a[(size_t) (r * H)], &b[(size_t) (r * H)], (size_t) H * 4) != 0;
        vs_ref += std::memcmp(&a[(size_t) (r * H)], ref.data(), (size_t) H * 4) != 0;
    }
    std::printf("q8_0 embedding, %lld hot rows: %lld gathered rows, %zu differ from the mapped-only gather, %zu from ggml\n",
                (long long) NHOT, (long long) NT, vs_mapped, vs_ref);
    // per call: fresh ids each call (a hit in L2 would hide the PCIe read), rows 1 and 3
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int iters = 400;
    for (int T : {1, 3}) {
        for (int mode = 0; mode < 3; ++mode) {   // 0 mapped only, 1 hot copy with hot ids, 2 hot copy with cold ids
            std::vector<int32_t> ids((size_t) (iters * T));
            for (auto& v : ids) v = (int32_t) (mode == 1 ? rng() % NHOT : NHOT + rng() % (V - NHOT));
            int32_t* dids = nullptr;
            cudaMalloc((void**) &dids, ids.size() * 4);
            cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
            const void* h = mode == 0 ? nullptr : hot;
            for (int it = 0; it < 20; ++it) granite::kernels::iq_embed_rows(kQ80, mapped, rb, dids + it * T, T, H, da, s, h, NHOT);
            cudaEventRecord(e0, s);
            for (int it = 0; it < iters; ++it)
                granite::kernels::iq_embed_rows(kQ80, mapped, rb, dids + it * T, T, H, da, s, h, NHOT);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            const double us = 1000.0 * ms / iters;
            std::printf("  bench: embed rows %d, %-24s %6.2f us per call, %5.2f GB/s\n", T,
                        mode == 0 ? "mapped" : mode == 1 ? "hot copy, hot ids" : "hot copy, cold ids", us,
                        (double) (T * rb) / (us * 1e3));
            cudaFree(dids);
        }
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(hot); cudaFree(dtok); cudaFree(da); cudaFree(db);
    cudaFreeHost(host);
    return vs_mapped || vs_ref ? 1 : 0;
}

// The AVX-512 Q8_K activation quantizer against ggml's reference quantizer: every byte of every block equal, on
// random vectors of the model's width (dense, sparse, tied maxima, all-zero blocks, wide dynamic range).
// One quantizer against ggml's reference: bitwise on random, sparse, tied, wide-range and all-zero-block vectors, and a
// per-vector timing line.
int check_q8k_one(const char* tag, void (*quant)(const float*, void*, int64_t)) {
    const auto* tr = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const size_t bytes = ggml_row_size(GGML_TYPE_Q8_K, H);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> pick(0, 9);
    std::vector<float> x((size_t) H);
    std::vector<uint8_t> a(bytes), b(bytes);
    int bad = 0;
    const int N = 200000;
    for (int it = 0; it < N; ++it) {
        const int kind = it % 6;
        for (int64_t i = 0; i < H; ++i) {
            float v = nd(rng);
            if (kind == 1 && pick(rng) != 0) v = 0.f;                          // sparse
            if (kind == 2) v = (float) (pick(rng) - 5);                        // ties and equal +-max
            if (kind == 3) v *= std::exp((float) pick(rng) * 2.f - 9.f);       // wide dynamic range
            if (kind == 4 && (i / 256) % 3 == 0) v = 0.f;                      // all-zero blocks
            x[(size_t) i] = v;
        }
        std::fill(a.begin(), a.end(), 0xA5);
        std::fill(b.begin(), b.end(), 0xA5);
        tr->from_float(x.data(), a.data(), H);
        quant(x.data(), b.data(), H);
        // ggml leaves the bsums of an all-zero block unwritten; they are zero there
        const size_t blk = bytes / (H / 256);
        for (int64_t k = 0; k < H / 256; ++k) {
            const auto* ya = a.data() + (size_t) k * blk;
            float d;
            std::memcpy(&d, ya, 4);
            if (d == 0.f) std::memset(a.data() + (size_t) k * blk + 4 + 256, 0, 32);
        }
        if (std::memcmp(a.data(), b.data(), bytes) != 0) ++bad;
    }
    std::vector<uint8_t> o(bytes);
    for (int i = 0; i < 1000; ++i) {
        for (int64_t j = 0; j < H; ++j) x[(size_t) j] = nd(rng);
        quant(x.data(), o.data(), H);
    }
    auto t0 = std::chrono::steady_clock::now();
    const int R = 200000;
    for (int i = 0; i < R; ++i) tr->from_float(x.data(), a.data(), H);
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < R; ++i) quant(x.data(), b.data(), H);
    auto t2 = std::chrono::steady_clock::now();
    const double ur = std::chrono::duration<double, std::micro>(t1 - t0).count() / R;
    const double uf = std::chrono::duration<double, std::micro>(t2 - t1).count() / R;
    std::printf("q8_K quantizer %s: %d of %d vectors differ from ggml's reference (bitwise)\n", tag, bad, N);
    std::printf("q8_K quantizer microbench, %lld floats: ggml reference %.3f us, %s %.3f us (%.1fx)\n", (long long) H, ur, tag, uf, ur / uf);
    return bad != 0 ? 1 : 0;
}

int check_nvfp4_scale_256(cudaStream_t s) {
    // 64 NVFP4 blocks = 256 sub-blocks = 4096 values (multiple of 256), exercising every uint8_t scale byte 0..255
    // and every 4-bit E2M1 nibble 0..15 through iq_embed_rows (nvfp4_scale_dev), 16 rows of 256, vs ggml's CPU to_float bit-for-bit.
    constexpr int kBlocks = 64;
    constexpr int64_t kN = (int64_t) kBlocks * 64;
    constexpr size_t kBlockBytes = 36;
    std::vector<uint8_t> raw((size_t) kBlocks * kBlockBytes);
    for (int b = 0; b < kBlocks; ++b) {
        uint8_t* p = raw.data() + (size_t) b * kBlockBytes;
        for (int sb = 0; sb < 4; ++sb) p[sb] = (uint8_t) (b * 4 + sb);   // all 256 scale bytes 0..255
        for (int j = 0; j < 32; ++j) {
            const uint8_t lo = (uint8_t) ((j * 2 + b) & 0x0Fu);
            const uint8_t hi = (uint8_t) ((j * 2 + 1 + b) & 0x0Fu);
            p[4 + j] = (uint8_t) (lo | (hi << 4));
        }
    }
    std::vector<float> ref((size_t) kN), got((size_t) kN);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    tr->to_float(raw.data(), ref.data(), kN);
    void* d_raw = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_raw, raw.size());
    cudaMalloc(&d_out, (size_t) kN * sizeof(float));
    cudaMemcpy(d_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice);
    constexpr int kRows = (int) (kN / 256);
    int32_t rows[kRows], *d_rows = nullptr;
    for (int r = 0; r < kRows; ++r) rows[r] = r;
    cudaMalloc(&d_rows, sizeof rows);
    cudaMemcpy(d_rows, rows, sizeof rows, cudaMemcpyHostToDevice);
    granite::kernels::iq_embed_rows(GGML_TYPE_NVFP4, d_raw, 4 * kBlockBytes, d_rows, kRows, 256, d_out, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(got.data(), d_out, (size_t) kN * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_raw);
    cudaFree(d_rows);
    cudaFree(d_out);
    int bad = 0;
    for (size_t i = 0; i < (size_t) kN; ++i) {
        if (std::memcmp(&got[i], &ref[i], 4) != 0) {
            if (bad < 8)
                std::printf("nvfp4_scale_256 mismatch at elem %zu (scale 0x%02x): got %.9g (0x%08x), ref %.9g (0x%08x)\n",
                            i, (unsigned) (i / 16), got[i],
                            *reinterpret_cast<const uint32_t*>(&got[i]), ref[i],
                            *reinterpret_cast<const uint32_t*>(&ref[i]));
            ++bad;
        }
    }
    std::printf("nvfp4_scale_256 (all 256 UE4M3 scale codes x 16 nibbles = %lld values): %d differ bitwise  %s\n",
                (long long) kN, bad, bad == 0 ? "ok" : "FAIL");
    return bad ? 1 : 0;
}

int check_q8k_quant() {
    int failures = 0;
    if (cpu::cpu_avx512_ok()) failures += check_q8k_one("AVX-512", cpu::quantize_q8_K_avx512);
    else std::printf("q8_K quantizer: no AVX-512 on this CPU, skipped\n");
    if (cpu::cpu_avx2_ok()) failures += check_q8k_one("AVX-2", cpu::quantize_q8_K_avx2);
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);   // keep the trail on a crash
    if (argc >= 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        std::fprintf(stderr, "usage: native_expert_parity   (the GPU synthetic suite ctest runs, see main)\n"
                             "       native_expert_parity <shard.gguf> [layer ...]\n"
                             "       native_expert_parity --synthetic GU/DOWN ...   (ggml type names, e.g. q4_K/q5_1)\n"
                             "       native_expert_parity --cpu-synthetic GU/DOWN ...   (CPU tier only, e.g. q6_K/q8_0)\n"
                             "       native_expert_parity --experts experts.bin|MODEL.granite [layer ...]   (NVFP4)\n"
                             "       native_expert_parity --q5_1-min\n"
                             "       native_expert_parity --q8k-quant\n"
                             "       native_expert_parity --bf16-embd\n"
                             "       native_expert_parity --q6k-embd\n"
                             "       native_expert_parity --q8-embd-hot\n");
        return 2;
    }
    int failures = 0;
    cudaStream_t s = nullptr;   // created on first use
    auto gpu = [&]() {
        if (s == nullptr) cudaStreamCreate(&s);
        return s;
    };
    // one GPU expert pair on synthetic weights drawn from `seed`
    const auto synthetic = [&](const std::string& arg, int seed) {
        const size_t slash = arg.find('/');
        const int gu = slash == std::string::npos ? -1 : type_of(arg.substr(0, slash));
        const int dn = slash == std::string::npos ? -1 : type_of(arg.substr(slash + 1));
        cpu::NativeFmt f;
        std::string err;
        if (gu == GGML_TYPE_NVFP4 && dn == GGML_TYPE_NVFP4 && cpu::native_fmt(gu, dn, H, FF, f, err)) {
            const int bad = check_nvfp4_scale_256(gpu());
            return bad + check_nvfp4_cpu(f, synthetic_nvfp4_blob(f, seed), seed, "synthetic", gpu());
        }
        if (gu < 0 || dn < 0 || !cpu::native_fmt(gu, dn, H, FF, f, err) ||
            !granite::kernels::native_expert_supported(gu, dn, H, FF)) {
            std::printf("%s: %s\n", arg.c_str(), err.empty() ? "not a pair the GPU expert kernels take" : err.c_str());
            return 1;
        }
        return check_blob(f, synthetic_blob(f, seed), seed, "synthetic", gpu());
    };
    const std::string mode = argc < 2 ? "" : argv[1];
    if (mode.empty()) {
        // no arguments: the GPU synthetic tests CMakeLists.txt registers, with their seeds there (a pair's seed is its
        // index in argv: 2 for each pair alone, 2 and 3 for native_expert_parity_nvfp4's two nvfp4/nvfp4)
        for (const char* pair : {"q4_K/q5_1", "q4_K/q8_0", "q5_K/q8_0", "q6_K/q8_0", "q8_0/q8_0", "q4_K/q5_0", "q5_0/q8_0",
                                 "q2_K/q8_0", "q3_K/q8_0", "q4_K/mxfp4", "q4_0/q4_0", "nvfp4/nvfp4"})
            failures += synthetic(pair, 2);
        failures += synthetic("nvfp4/nvfp4", 3);
    } else if (mode == "--q8k-quant") {
        failures += check_q8k_quant();
    } else if (mode == "--q5_1-min") {
        failures += check_q5_1_min(gpu());
    } else if (mode == "--bf16-embd") {
        failures += check_bf16_embd(gpu());
    } else if (mode == "--q6k-embd") {
        failures += check_q6k_embd(gpu());
    } else if (mode == "--q8-embd-hot") {
        failures += check_q8_embd_hot(gpu());
    } else if (mode == "--nvfp4-scale-256") {
        failures += check_nvfp4_scale_256(gpu());
    } else if (mode == "--cpu-synthetic") {
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            const size_t slash = arg.find('/');
            const int gu = slash == std::string::npos ? -1 : type_of(arg.substr(0, slash));
            const int dn = slash == std::string::npos ? -1 : type_of(arg.substr(slash + 1));
            if (gu < 0 || dn < 0) { std::printf("%s: not GU/DOWN type names\n", arg.c_str()); ++failures; continue; }
            failures += check_cpu_pair(gu, dn, i);
        }
    } else if (mode == "--synthetic") {
        for (int i = 2; i < argc; ++i) failures += synthetic(argv[i], i);
    } else if (mode == "--experts") {
        if (argc < 3) { std::fprintf(stderr, "--experts FILE [layer ...]\n"); return 2; }
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, H, FF, f, err)) {
            std::printf("%s\n", err.c_str());
            return 1;
        }
        std::vector<int> layers;
        for (int i = 3; i < argc; ++i) layers.push_back(std::atoi(argv[i]));
        if (layers.empty()) layers = {0, 1, 2, 3, 20, 47};
        for (int l : layers) {
            std::vector<uint8_t> blob;
            if (!read_pack_expert(argv[2], l, E, f, blob)) {
                std::printf("layer %d: cannot read expert %d from %s\n", l, E, argv[2]);
                ++failures;
                continue;
            }
            failures += check_nvfp4_cpu(f, blob, l, "layer " + std::to_string(l), gpu());
        }
    } else {
        const granite::GgufModel model(granite::gguf_split_paths(argv[1]));
        std::vector<int> layers;
        for (int i = 2; i < argc; ++i) layers.push_back(std::atoi(argv[i]));
        if (layers.empty()) layers = {0, 1, 2, 3, 20, 47};
        for (int l : layers) {
            const granite::TensorInfo* t[3] = {};
            const uint8_t* data[3] = {};
            const char* roles[3] = {"gate", "up", "down"};
            for (int r = 0; r < 3; ++r) {   // each role from the shard that holds it
                size_t at = 0;
                t[r] = model.find("blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight", &at);
                if (t[r]) data[r] = model.shard(at).tensor_data(*t[r]);
            }
            if (!t[0] || !t[1] || !t[2]) { std::printf("layer %d: no expert tensors\n", l); ++failures; continue; }
            cpu::NativeFmt f;
            std::string err;
            if (!cpu::native_fmt((int) t[0]->type, (int) t[2]->type, H, FF, f, err)) {
                std::printf("layer %d: %s\n", l, err.c_str()); ++failures; continue;
            }
            std::vector<uint8_t> blob(f.bytes);
            std::memcpy(blob.data(), data[0] + (size_t) E * f.up_off, f.up_off);
            std::memcpy(blob.data() + f.up_off, data[1] + (size_t) E * f.up_off, f.up_off);
            std::memcpy(blob.data() + f.down_off, data[2] + (size_t) E * (f.bytes - f.down_off),
                        f.bytes - f.down_off);
            failures += check_blob(f, blob, l, "layer " + std::to_string(l), gpu());
        }
    }
    std::printf("native_expert_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
