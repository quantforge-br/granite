// src/models/qwen4exp/kernels/bf16_gemm_parity.cpp - the prompt path's BF16 products (bf16_gemm.hpp) against an FP64
// reference on the model's matrices (the n-gram value, the indexer's query and key, the router, the shared expert's
// gate), over 1 to 2048 rows: each output's error stays under 2^-16 of its dot's absolute sum (x's two BF16 terms keep
// 16 bits). The decode's FP32 MMVF (bf16_gemv.hpp) is printed beside it. Then timed at 2048 rows. Exit 77 without a GPU.
#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/bf16_gemv.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/models/qwen4exp/kernels/bf16_gemm.hpp"
#include "granite/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;
namespace qm = granite::models::qwen4exp;

namespace {

constexpr int N = qm::kA3b.embd;

std::mt19937 rng(5);
int failures = 0;

void check(const char* what, bool ok) {
    std::printf("  %-52s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}
std::vector<float> randn(size_t n, float s) {
    std::normal_distribution<float> d(0.f, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 256);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

struct Matrix {
    const char* name;
    int n;
};

void compare(const Matrix& m, int T, cudaStream_t st) {
    const int K = N, ld = K + 4;   // x rows wider than K, as a buffer's rows are
    std::vector<float> x((size_t) T * ld);
    const std::vector<float> xr = randn((size_t) T * ld, 1.f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = xr[i];
    const std::vector<float> wf = randn((size_t) m.n * K, 0.02f);
    std::vector<uint16_t> w(wf.size());
    for (size_t i = 0; i < w.size(); ++i) w[i] = bk::bf16_from_f32(wf[i]);
    float* dx = dev(x);
    uint16_t* dw = dev(w);
    float *dy = nullptr, *dr = nullptr;
    cudaMalloc(&dy, (size_t) T * m.n * sizeof(float));
    cudaMalloc(&dr, (size_t) T * m.n * sizeof(float));
    qk::bf16_gemm(dx, ld, dw, m.n, K, dy, m.n, T, st);
    for (int t0 = 0; t0 < T; t0 += 8)
        bk::bf16_gemv_fp32_mmvf_multi(dx + (size_t) t0 * ld, ld, dw, dr + (size_t) t0 * m.n, m.n, K, m.n, std::min(8, T - t0), st);
    cudaStreamSynchronize(st);
    const std::vector<float> y = host(dy, (size_t) T * m.n), r = host(dr, (size_t) T * m.n);
    double eg = 0, ed = 0, rel = 0;
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < m.n; ++j) {
            double ref = 0, sabs = 1e-30;
            for (int k = 0; k < K; ++k) {
                const double p = (double) x[(size_t) t * ld + k] * (double) bk::f32_from_bf16(w[(size_t) j * K + k]);
                ref += p;
                sabs += std::fabs(p);
            }
            const double e = std::fabs(y[(size_t) t * m.n + j] - ref);
            eg = std::max(eg, e);
            ed = std::max(ed, std::fabs(r[(size_t) t * m.n + j] - ref));
            rel = std::max(rel, e / sabs);
        }
    std::printf("%s, %d rows: gemm max abs %.3e (%.2f x 2^-16 of the abs sum), decode %.3e\n", m.name, T, eg,
                rel * 65536.0, ed);
    check("under 2^-16 of each dot's absolute sum", rel <= 1.0 / 65536.0);
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
    cudaFree(dr);
}

void timing(const Matrix& m, cudaStream_t st) {
    constexpr int T = 2048, reps = 50;
    float* dx = dev(randn((size_t) T * N, 1.f));
    uint16_t* dw = dev(std::vector<uint16_t>((size_t) m.n * N, bk::bf16_from_f32(0.01f)));
    float* dy = nullptr;
    cudaMalloc(&dy, (size_t) T * m.n * sizeof(float));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    qk::bf16_gemm(dx, N, dw, m.n, N, dy, m.n, T, st);
    cudaEventRecord(e0, st);
    for (int r = 0; r < reps; ++r) qk::bf16_gemm(dx, N, dw, m.n, N, dy, m.n, T, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    const double us = 1e3 * ms / reps;
    std::printf("  %-10s %d x %d x %d: %8.1f us, %.1f TFLOP/s (two terms)\n", m.name, T, m.n, N, us,
                4.0 * T * m.n * N / (us * 1e6));
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
}

/// A pair on FP16 rows against its two single calls on the same values, bit for bit, then timed.
void pair(const Matrix& a, const Matrix& b, cudaStream_t st) {
    constexpr int T = 2048, reps = 50;
    std::vector<float> x = randn((size_t) T * N, 1.f);
    std::vector<uint16_t> h(x.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = bk::f32_from_f16(h[i] = bk::f16_from_f32(x[i]));
    float* dx = dev(x);
    uint16_t* dh = dev(h);
    uint16_t* wa = dev(std::vector<uint16_t>((size_t) a.n * N, bk::bf16_from_f32(0.01f)));
    std::vector<uint16_t> hb((size_t) b.n * N);
    const std::vector<float> fb = randn(hb.size(), 0.02f);
    for (size_t i = 0; i < hb.size(); ++i) hb[i] = bk::bf16_from_f32(fb[i]);
    uint16_t* wb = dev(hb);
    float *ya = nullptr, *yb = nullptr, *ra = nullptr, *rb = nullptr;
    for (float** p : {&ya, &ra}) cudaMalloc(p, (size_t) T * a.n * sizeof(float));
    for (float** p : {&yb, &rb}) cudaMalloc(p, (size_t) T * b.n * sizeof(float));
    qk::bf16_gemm_pair(dh, N, wa, a.n, ya, a.n, wb, b.n, yb, b.n, N, T, st);
    qk::bf16_gemm(dx, N, wa, a.n, N, ra, a.n, T, st);
    qk::bf16_gemm(dx, N, wb, b.n, N, rb, b.n, T, st);
    cudaStreamSynchronize(st);
    std::printf("%s + %s, %d rows:\n", a.name, b.name, T);
    check("the pair's outputs are their single calls' bits",
          host(ya, (size_t) T * a.n) == host(ra, (size_t) T * a.n) && host(yb, (size_t) T * b.n) == host(rb, (size_t) T * b.n));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, st);
    for (int r = 0; r < reps; ++r) qk::bf16_gemm_pair(dh, N, wa, a.n, ya, a.n, wb, b.n, yb, b.n, N, T, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("  pair: %8.1f us\n", 1e3 * ms / reps);
    for (void* p : {(void*) dx, (void*) dh, (void*) wa, (void*) wb, (void*) ya, (void*) yb, (void*) ra, (void*) rb}) cudaFree(p);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    cudaStream_t st;
    cudaStreamCreate(&st);
    const Matrix mats[] = {{"ple value", N}, {"idx q", qm::kA3b.idx_q()}, {"idx k", qm::kA3b.idx_dim},
                           {"router", qm::kExperts}, {"shared gate", 1}, {"odd 100", 100}};
    for (const Matrix& m : mats)
        for (int T : {1, 7, 64, 100, 2048})
            if (T < 2048 || m.n <= qm::kExperts) compare(m, T, st);
    for (const Matrix& m : mats) timing(m, st);
    pair(mats[3], mats[4], st);
    pair(mats[1], mats[2], st);
    std::printf("qwen4exp_bf16_gemm_parity: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
