// Mixed IQ expert output projection on whole and half rows. Use the grouped path's quantized hidden
// activations so the reference checks the dot itself, independent of SwiGLU rounding.
#include "granite/ggml/ggml.h"
#include "granite/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = granite::kernels;

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template<class T> static T* shared(size_t n) {
    T* p = nullptr;
    check(cudaMallocManaged(&p, n * sizeof(T)));
    return p;
}

static bool test(int ff, ggml_type ty, ggml_type down) {
    constexpr int N = 2048, T = 8;
    const auto l = K::native_expert_layout(ty, down, N, ff);
    if (!K::native_expert_supported(ty, down, N, ff)) return false;
    auto* blob = shared<uint8_t>(l.bytes);
    std::mt19937 gen(531);
    for (size_t j = 0; j < l.bytes; ++j) blob[j] = (uint8_t) gen();
    for (size_t j = 0; j < l.bytes; j += ggml_type_size(j < l.down_off ? ty : down)) {
        const uint16_t scale = ggml_fp32_to_fp16((1 + gen() % 15) * 1e-5f);
        std::memcpy(blob + j, &scale, 2);
    }
    auto* ptr = shared<unsigned long long>(1);
    *ptr = (unsigned long long) blob;
    auto* plan = shared<int>(3 + 2 * T);
    plan[0] = 1;
    plan[1] = 0;
    int* dst = plan + 3;
    int* tok = dst + T;
    auto* x = shared<float>(T * N);
    std::normal_distribution<float> normal;
    for (int i = 0; i < T * N; ++i) x[i] = normal(gen);
    auto* xq = shared<uint8_t>(T * N / 32 * 36);
    auto* scratch = shared<uint8_t>(K::native_expert_scratch_bytes(T, ff));
    auto* out = shared<float>(T * N);
    K::quantize_q8_1_rows(x, T, N, xq, nullptr);
    check(cudaDeviceSynchronize());
    auto run = [&](int n, int first, bool old) {
        plan[2] = n;
        for (int i = 0; i < n; ++i) {
            dst[i] = i;
            tok[i] = (first + i) % T;
        }
        K::iq_set_old_kernels(old);
        K::native_expert_grouped(l, ptr, plan + 1, plan, dst, tok, 1, T, xq, scratch, out, nullptr);
        check(cudaDeviceSynchronize());
    };
    run(T, 0, false);
    std::vector<float> base(out, out + T * N), weights(ff);
    double max_abs = 0, max_rel = 0;
    bool ok = true;
    const size_t plane = (T * ff * sizeof(float) + 255) & ~size_t(255);
    // Reference the two projections directly, before the intervening nonlinearity and requantization.
    std::vector<float> row(N);
    double gu_abs = 0., gu_peak = 0.;
    for (int part = 0; part < 2; ++part) {
        const float* y = reinterpret_cast<const float*>(scratch + part * plane);
        const auto* w = blob + (part ? l.up_off : 0);
        for (int r = 0; r < ff; ++r) {
            ggml_get_type_traits(ty)->to_float(w + r * l.gu_row, row.data(), N);
            for (int t = 0; t < T; ++t) {
                double sum = 0., truncation = 0.;
                for (int j = 0; j < N; j += 32) {
                    const auto* q = xq + (t * N + j) / 32 * 36;
                    uint16_t d, dw;
                    std::memcpy(&d, q, 2);
                    std::memcpy(&dw, w + r * l.gu_row + (j / 256) * ggml_type_size(ty), 2);
                    if (ty == GGML_TYPE_IQ3_XXS)
                        truncation += .75 * std::abs(ggml_fp16_to_fp32(dw) * ggml_fp16_to_fp32(d));
                    for (int k = 0; k < 32; ++k) sum += (double) row[j + k] * ggml_fp16_to_fp32(d) * (int8_t) q[4 + k];
                }
                const double err = std::abs(sum - y[t * ff + r]);
                gu_abs = std::max(gu_abs, err);
                gu_peak = std::max(gu_peak, std::abs(sum));
                ok &= err <= truncation + 1e-6 + 1e-5 * std::abs(sum);
            }
        }
    }
    std::printf("gate/up=%d max_abs=%g relative_to_peak=%g cpu=%d\n", ty, gu_abs, gu_abs / gu_peak, ok);
    const std::vector<uint8_t> gu(scratch, scratch + 2 * plane);
    const auto* hq = scratch + 3 * plane;
    for (int r = 0; r < N; ++r) {
        ggml_get_type_traits(down)->to_float(blob + l.down_off + r * l.d_row, weights.data(), ff);
        for (int t = 0; t < T; ++t) {
            double sum = 0, truncation = 0;
            for (int j = 0; j < ff; j += 32) {
                const auto* q = hq + (t * ff + j) / 32 * 36;
                uint16_t d;
                std::memcpy(&d, q, 2);
                // GGML's integer dot truncates (lo*s0 + hi*s1 + (lo+hi)/2)/4 for IQ2_S
                // and (s*v + v/2)/2 for IQ3_XXS before multiplying by the two block scales.
                // The discarded fractions are at most 1/8 + 3/4 and 1/4 + 1/2 respectively.
                uint16_t dw;
                std::memcpy(&dw, blob + l.down_off + r * l.d_row + (j / 256) * ggml_type_size(down), 2);
                const double fraction = down == GGML_TYPE_IQ2_S ? 0.875 : down == GGML_TYPE_IQ3_XXS ? 0.75 : 0;
                truncation += fraction * std::abs(ggml_fp16_to_fp32(dw) * ggml_fp16_to_fp32(d));
                for (int k = 0; k < 32; ++k)
                    sum += (double) weights[j + k] * ggml_fp16_to_fp32(d) * (int8_t) q[4 + k];
            }
            const double err = std::abs(sum - base[t * N + r]);
            max_abs = std::max(max_abs, err);
            max_rel = std::max(max_rel, err / std::max(1e-10, std::abs(sum)));
            ok &= err <= truncation + 1e-6 + 1e-5 * std::abs(sum);
        }
    }
    run(T, 0, true);
    const bool same = !std::memcmp(out, base.data(), T * N * sizeof(float)) && !std::memcmp(gu.data(), scratch, 2 * plane);
    bool widths = true;
    for (int n = 1; n <= T; ++n) {
        run(n, T - 1, false);
        for (int i = 0; i < n; ++i)
            for (int p = 0; p < 2; ++p)
                widths &= !std::memcmp(scratch + p * plane + i * ff * 4, gu.data() + p * plane + (i + T - 1) % T * ff * 4, ff * 4);
        for (int i = 0; i < n; ++i)
            widths &= !std::memcmp(out + i * N, base.data() + (i + T - 1) % T * N, N * sizeof(float));
    }
    std::printf("down=%d ff=%d max_abs=%g max_rel=%g per_entry_equal=%d widths_equal=%d\n", down, ff, max_abs, max_rel, same, widths);
    for (void* p : std::vector<void*>{blob, ptr, plan, x, xq, scratch, out}) check(cudaFree(p));
    return ok && same && widths;
}

int main() {
    bool ok = true;
    for (auto ty : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS})
        for (auto down : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S})
            for (int ff : {256, 512}) ok &= test(ff, ty, down);
    return ok ? 0 : 1;
}
