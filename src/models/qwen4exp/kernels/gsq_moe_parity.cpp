// src/models/qwen4exp/kernels/gsq_moe_parity.cpp - the routed experts' kernels against ggml's dequantizer.
//
// Random blocks of every gate/up and down format at both widths. The gate and up values and the down rows are compared
// with double dots over ggml's dequantized weights and the same q8_1 activations (the formats whose dot truncates an
// integer are allowed that truncation); h's blocks with the SwiGLU of the kernel's gate and up values. Then bit for bit:
// a group's values for every entry count, and for a plan with more groups than block rows.
#include "granite/ggml/ggml.h"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/models/qwen4exp/kernels/gsq_moe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace qk = granite::models::qwen4exp::kernels;

namespace {

constexpr int N = 2048, T = 8, kExperts = 3, kCap = 40;
constexpr int kQ8 = 36;   // bytes of a q8_1 block: an fp16 scale, an fp16 sum, 32 codes

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template<class V> V* shared(size_t n) {
    V* p = nullptr;
    check(cudaMallocManaged(&p, n * sizeof(V)));
    return p;
}

float q8_scale(const uint8_t* block) {
    uint16_t d;
    std::memcpy(&d, block, 2);
    return ggml_fp16_to_fp32(d);
}

// the most one dot call of 32 values loses to its integer division, in units of the two block scales
double truncation(ggml_type ty) {
    return ty == GGML_TYPE_IQ3_S || ty == GGML_TYPE_IQ1_M ? 0.0 : 1.0;
}

// random codes with a small finite block scale
void fill(uint8_t* rows, size_t bytes, ggml_type ty, std::mt19937& gen) {
    const size_t block = ggml_type_size(ty);
    for (size_t j = 0; j < bytes; ++j) rows[j] = (uint8_t) gen();
    for (size_t j = 0; j < bytes; j += block) {
        const uint16_t scale = ggml_fp32_to_fp16((float) (1 + gen() % 15) * 1e-5f);
        if (ty != GGML_TYPE_IQ1_M) {
            std::memcpy(rows + j, &scale, 2);
            continue;
        }
        uint16_t sc[4];   // IQ1_M: the scale's nibbles are the top nibbles of the four scale words
        std::memcpy(sc, rows + j + block - 8, 8);
        for (int k = 0; k < 4; ++k) sc[k] = (uint16_t) ((sc[k] & 0x0fff) | (((scale >> (4 * k)) & 0xf) << 12));
        std::memcpy(rows + j + block - 8, sc, 8);
    }
}

struct Plan {
    int32_t* words;
    unsigned long long* ptr;
    int32_t* count() const { return words; }
    int32_t* start() const { return words + 1; }
    int32_t* dst() const { return words + 2 + kCap; }
    int32_t* tok() const { return words + 2 + 2 * kCap; }
};

bool test(ggml_type gu, ggml_type down, int ff, cudaStream_t s) {
    const qk::ExpertBlob l = qk::gsq_layout(gu, down, ff);
    if (!qk::gsq_supported(gu, down, ff) || l.bytes == 0) {
        std::printf("gate/up=%s down=%s ff=%d: no kernels\n", ggml_type_name(gu), ggml_type_name(down), ff);
        return false;
    }
    std::mt19937 gen(531 + 7 * (int) gu + (int) down + ff);
    auto* blobs = shared<uint8_t>(kExperts * l.bytes);
    for (int e = 0; e < kExperts; ++e) {
        fill(blobs + e * l.bytes, l.down_off, gu, gen);
        fill(blobs + e * l.bytes + l.down_off, l.bytes - l.down_off, down, gen);
    }
    Plan p{shared<int32_t>(2 + 3 * kCap), shared<unsigned long long>(kCap)};
    auto* x = shared<float>(T * N);
    std::normal_distribution<float> normal;
    for (int i = 0; i < T * N; ++i) x[i] = normal(gen);
    auto* xq = shared<uint8_t>((size_t) T * N / 32 * kQ8);
    auto* scratch = shared<uint8_t>(qk::gsq_moe_scratch_bytes(kCap, ff));
    auto* out = shared<float>((size_t) kCap * N);
    granite::kernels::native_quantize_q8_1(x, xq, N, T, s);
    check(cudaStreamSynchronize(s));
    const size_t plane = ((size_t) kCap * ff * sizeof(float) + 255) & ~size_t(255);
    const auto run = [&] {
        qk::gsq_moe(l, p.ptr, p.start(), p.count(), p.dst(), p.tok(), kCap, xq, scratch, out, s);
        check(cudaStreamSynchronize(s));
    };

    // three groups of 8, 2 and 1 entries: more than a pass, the two-entry pass and the one-entry pass
    const int sizes[kExperts] = {T, 2, 1};
    int n_ent = 0;
    for (int g = 0; g < kExperts; ++g) {
        p.ptr[g] = (unsigned long long) (blobs + g * l.bytes);
        p.start()[g] = n_ent;
        for (int i = 0; i < sizes[g]; ++i, ++n_ent) {
            p.tok()[n_ent] = (i + 3 * g) % T;
            p.dst()[n_ent] = n_ent ^ 1;
        }
    }
    p.start()[kExperts] = n_ent;
    *p.count() = kExperts;
    const int rows = n_ent + (n_ent & 1);
    std::fill(out, out + (size_t) kCap * N, 0.0f);
    run();
    const std::vector<uint8_t> gu_base(scratch, scratch + 2 * plane);
    const std::vector<float> base(out, out + (size_t) rows * N);
    const uint8_t* hq = scratch + 2 * plane;

    bool ok = true;
    double gu_err = 0, gu_peak = 0, h_err = 0, d_err = 0, d_peak = 0;
    std::vector<float> w(std::max(N, ff));
    for (int g = 0; g < kExperts; ++g) {
        const uint8_t* blob = blobs + g * l.bytes;
        for (int part = 0; part < 2; ++part) {
            const float* y = reinterpret_cast<const float*>(gu_base.data() + part * plane);
            const uint8_t* rows_at = blob + (part ? l.up_off : 0);
            for (int r = 0; r < ff; ++r) {
                ggml_get_type_traits(gu)->to_float(rows_at + r * l.gu_row, w.data(), N);
                for (int e = p.start()[g]; e < p.start()[g + 1]; ++e) {
                    const uint8_t* a = xq + (size_t) p.tok()[e] * (N / 32) * kQ8;
                    double sum = 0, slack = 0;
                    for (int j = 0; j < N; j += 32) {
                        const uint8_t* q = a + j / 32 * kQ8;
                        const double d = q8_scale(q);
                        uint16_t dw = 0;
                        if (gu != GGML_TYPE_IQ1_M) std::memcpy(&dw, rows_at + r * l.gu_row + (j / 256) * ggml_type_size(gu), 2);
                        slack += truncation(gu) * std::abs(ggml_fp16_to_fp32(dw) * d);
                        for (int k = 0; k < 32; ++k) sum += (double) w[j + k] * d * (int8_t) q[4 + k];
                    }
                    const double err = std::abs(sum - y[(size_t) e * ff + r]);
                    gu_err = std::max(gu_err, err);
                    gu_peak = std::max(gu_peak, std::abs(sum));
                    ok &= err <= slack + 1e-6 + 1e-5 * std::abs(sum);
                }
            }
        }
        // h's blocks: the SwiGLU of the kernel's gate and up, within half a step of the block's scale and what the
        // scale's rounding to fp16 moves its largest code (half an fp16 subnormal step for the smallest blocks)
        const float* gate = reinterpret_cast<const float*>(gu_base.data());
        const float* up = reinterpret_cast<const float*>(gu_base.data() + plane);
        for (int e = p.start()[g]; e < p.start()[g + 1]; ++e)
            for (int j = 0; j < ff; ++j) {
                const uint8_t* q = hq + ((size_t) e * ff + j) / 32 * kQ8;
                const double gv = gate[(size_t) e * ff + j], h = gv / (1.0 + std::exp(-gv)) * up[(size_t) e * ff + j];
                const double d = q8_scale(q), err = std::abs(d * (int8_t) q[4 + j % 32] - h);
                h_err = std::max(h_err, err / std::max(d, 1e-30));
                ok &= err <= 0.6 * d + 127 * 0x1p-25 + 1e-6 * std::abs(h);
            }
        for (int r = 0; r < N; ++r) {
            ggml_get_type_traits(down)->to_float(blob + l.down_off + r * l.d_row, w.data(), ff);
            for (int e = p.start()[g]; e < p.start()[g + 1]; ++e) {
                double sum = 0, slack = 0;
                for (int j = 0; j < ff; j += 32) {
                    const uint8_t* q = hq + ((size_t) e * ff + j) / 32 * kQ8;
                    const double d = q8_scale(q);
                    uint16_t dw;
                    std::memcpy(&dw, blob + l.down_off + r * l.d_row + (j / 256) * ggml_type_size(down), 2);
                    slack += truncation(down) * std::abs(ggml_fp16_to_fp32(dw) * d);
                    for (int k = 0; k < 32; ++k) sum += (double) w[j + k] * d * (int8_t) q[4 + k];
                }
                const double err = std::abs(sum - base[(size_t) p.dst()[e] * N + r]);
                d_err = std::max(d_err, err);
                d_peak = std::max(d_peak, std::abs(sum));
                ok &= err <= slack + 1e-6 + 1e-5 * std::abs(sum);
            }
        }
    }

    // every entry count of one group: the values of the same (expert, token) pairs, bit for bit
    bool widths = true;
    for (int n = 1; n <= T; ++n) {
        *p.count() = 1;
        p.start()[0] = 0;
        p.start()[1] = n;
        for (int i = 0; i < n; ++i) {
            p.tok()[i] = (i + T - 1) % T;
            p.dst()[i] = i;
        }
        run();
        for (int i = 0; i < n; ++i) {
            const int e = (i + T - 1) % T;   // the first run's entry of group 0 with this token
            for (int part = 0; part < 2; ++part)
                widths &= !std::memcmp(scratch + part * plane + (size_t) i * ff * 4,
                                       gu_base.data() + part * plane + (size_t) e * ff * 4, (size_t) ff * 4);
            widths &= !std::memcmp(out + (size_t) i * N, base.data() + (size_t) (e ^ 1) * N, N * sizeof(float));
        }
    }

    // more groups than block rows, one entry each: group g is expert g % 3 on token g % 8
    bool many = true;
    {
        std::vector<float> ref((size_t) kExperts * T * N);
        for (int pass = 0; pass < 2; ++pass) {
            const int ng = pass == 0 ? kExperts * T : kCap;
            *p.count() = ng;
            for (int g = 0; g < ng; ++g) {
                const int e = pass == 0 ? g / T : g % kExperts, t = pass == 0 ? g % T : g % T;
                p.ptr[g] = (unsigned long long) (blobs + e * l.bytes);
                p.start()[g] = g;
                p.tok()[g] = t;
                p.dst()[g] = g;
            }
            p.start()[ng] = ng;
            run();
            if (pass == 0) {
                std::memcpy(ref.data(), out, ref.size() * sizeof(float));
                continue;
            }
            for (int g = 0; g < ng; ++g)
                many &= !std::memcmp(out + (size_t) g * N, ref.data() + (size_t) ((g % kExperts) * T + g % T) * N,
                                     N * sizeof(float));
        }
        // the first pass's pairs are the first run's wherever that run had them
        for (int e = 0; e < T; ++e)
            many &= !std::memcmp(ref.data() + (size_t) e * N, base.data() + (size_t) (e ^ 1) * N, N * sizeof(float));
    }

    std::printf("gate/up=%-7s down=%-7s ff=%d gate/up max_abs=%.3g (peak %.3g) h max=%.3f steps down max_abs=%.3g "
                "(peak %.3g) reference=%d widths_equal=%d groups_equal=%d\n",
                ggml_type_name(gu), ggml_type_name(down), ff, gu_err, gu_peak, h_err, d_err, d_peak, ok, widths, many);
    for (void* q : std::vector<void*>{blobs, p.words, p.ptr, x, xq, scratch, out}) check(cudaFree(q));
    return ok && widths && many;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("qwen4exp_gsq_moe_parity: no CUDA device, skipped\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s));
    int failures = 0;
    for (auto gu : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M})
        for (auto down : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S})
            for (int ff : {256, 512}) failures += !test(gu, down, ff, s);
    check(cudaStreamDestroy(s));
    std::printf("qwen4exp_gsq_moe_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
