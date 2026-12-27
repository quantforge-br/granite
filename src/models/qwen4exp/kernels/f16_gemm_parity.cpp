// src/models/qwen4exp/kernels/f16_gemm_parity.cpp - the prompt path's FP16 products (f16_gemm.hpp) against an FP64
// reference over the BF16 matrices they come from, at the model's column counts and at row counts on and off the tiles.
// The tensor cores drop bits below the running sum at each of a dot's N / 16 steps: with FP16 rows an output's error
// stays under 2^-19 of its dot's absolute sum, under N / 16 steps of 2^-20 where a value stands far over the rest of its
// row, and with FP32 rows under 2^-11. An f16_matrix holds its BF16 values whole, a row's outputs do not depend on the
// call's row count or on the row's place, and nothing is written past an output's columns. Then timed. Exit 77 without a
// GPU.
#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/models/qwen4exp/kernels/f16_gemm.hpp"
#include "granite/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;
namespace qm = granite::models::qwen4exp;

namespace {

constexpr int N = qm::kA3b.embd;
constexpr float kUntouched = 12345.0f;

std::mt19937 rng(5);
int failures = 0;

void check(const char* what, bool ok) {
    std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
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
template <class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

/// Two matrices of N columns, as the prompt path pairs them (the second may have no rows).
struct Shape {
    const char* name;
    int n0, n1;
    bool wide;   // FP32 rows
};

struct Case {
    std::vector<uint16_t> w[2];
    qk::F16Matrix m;
    void* at = nullptr;
    std::vector<uint16_t*> keep;

    Case(const Shape& s, cudaStream_t st) {
        for (int i = 0; i < 2; ++i) {
            const int n = i ? s.n1 : s.n0;
            std::vector<float> f = randn((size_t) n * N, 0.02f);
            // rows whose largest values differ by 2^40, an outlier 2^12 over the rest of its row, a row of zeros
            for (int j = 0; j < n; ++j) {
                const float up = std::ldexp(1.0f, j % 41 - 20);
                for (int k = 0; k < N; ++k) f[(size_t) j * N + k] *= j % 97 == 5 ? 0.0f : up;
                if (j % 7 == 3) f[(size_t) j * N + 11] *= 4096.0f;
            }
            w[i].resize(f.size());
            for (size_t k = 0; k < f.size(); ++k) w[i][k] = bk::bf16_from_f32(f[k]);
            keep.push_back(dev(w[i]));
        }
        cudaMalloc(&at, qk::f16_matrix_bytes(s.n0 + s.n1, N));
        m = qk::f16_matrix(keep[0], s.n0, s.n1 ? keep[1] : nullptr, s.n1, N, at, st);
        cudaStreamSynchronize(st);
    }
    ~Case() {
        for (uint16_t* p : keep) cudaFree(p);
        cudaFree(at);
    }
    float weight(int j, int k) const {
        const int n0 = (int) (w[0].size() / N);
        return bk::f32_from_bf16(j < n0 ? w[0][(size_t) j * N + k] : w[1][(size_t) (j - n0) * N + k]);
    }
};

/// The two outputs of T rows from row `first` of x, one after the other, each row with a spare column.
std::vector<float> product(const Shape& s, const Case& c, const float* x32, const uint16_t* xh, int first, int T, cudaStream_t st) {
    const size_t l0 = (size_t) s.n0 + 1, l1 = (size_t) s.n1 + 1, all = (size_t) T * (l0 + l1);
    float* y = dev(std::vector<float>(all, kUntouched));
    uint16_t* narrow = nullptr;
    float* scale = nullptr;
    if (s.wide) {
        cudaMalloc(&narrow, (size_t) T * N * 2);
        cudaMalloc(&scale, (size_t) T * 4);
        qk::f16_rows(x32 + (size_t) first * N, N, T, narrow, scale, st);
    }
    const qk::F16Out a{y, (int64_t) l0, s.n0}, b{s.n1 ? y + (size_t) T * l0 : nullptr, (int64_t) l1, s.n1};
    qk::f16_gemm(s.wide ? narrow : xh + (size_t) first * N, scale, c.m, N, a, b, T, st);
    cudaStreamSynchronize(st);
    std::vector<float> h = host(y, all);
    for (void* p : {(void*) y, (void*) narrow, (void*) scale})
        if (p) cudaFree(p);
    return h;
}

void compare(const Shape& s, const std::vector<int>& counts, cudaStream_t st) {
    std::printf("%s: %d + %d columns, %s rows\n", s.name, s.n0, s.n1, s.wide ? "FP32" : "FP16");
    const Case c(s, st);
    const int n = s.n0 + s.n1, top = *std::max_element(counts.begin(), counts.end());
    const std::vector<uint16_t> mh = host(c.m.w, (size_t) n * N);
    const std::vector<float> ms = host(c.m.scale, (size_t) n);
    bool whole = true;
    for (int j = 0; j < n; ++j)
        for (int k = 0; k < N; ++k)
            // under 2^-31 of the row's largest value (which is 1 to 2 times 2^14 scales) a value may round
            whole = whole && std::fabs(bk::f32_from_f16(mh[(size_t) j * N + k]) * (double) ms[(size_t) j] - c.weight(j, k)) <=
                                 (std::fabs(c.weight(j, k)) < std::ldexp(ms[(size_t) j], -16) ? std::ldexp((double) ms[(size_t) j], -25) : 0.0);
    check("the matrix holds its BF16 values", whole);

    std::vector<float> x = randn((size_t) top * N, 1.f);
    // a row of FP16's largest values, one of its smallest, one of zeros
    for (int t = 0; t < top; ++t)
        for (int k = 0; k < N; ++k) {
            float& v = x[(size_t) t * N + k];
            if (t % 64 == 1) v = v < 0 ? -65504.0f : 65504.0f;
            if (t % 64 == 2) v = std::ldexp(std::round(v), -24);
            if (t % 64 == 3) v = 0.0f;
        }
    std::vector<uint16_t> h(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        h[i] = bk::f16_from_f32(x[i]);
        if (!s.wide) x[i] = bk::f32_from_f16(h[i]);
    }
    float* dx = dev(x);
    uint16_t* dh = dev(h);
    const size_t l0 = (size_t) s.n0 + 1, l1 = (size_t) s.n1 + 1;
    const std::vector<float> full = product(s, c, dx, dh, 0, top, st);
    const auto at = [&](const std::vector<float>& y, int T, int t, int j) {
        return j < s.n0 ? y[(size_t) t * l0 + j] : y[(size_t) T * l0 + (size_t) t * l1 + (j - s.n0)];
    };
    // the FP64 reference over rows and columns spread over the product, the last of each among them
    double rel = 0, far = 0;   // of ordinary dots, and of those with a value far over its row
    for (int t = 0; t < top; t += t + 9 < top || t == top - 1 ? 9 : top - 1 - t)
        for (int j = 0; j < n; j += j + 13 < n || j == n - 1 ? 13 : n - 1 - j) {
            double ref = 0, sabs = 0;
            for (int k = 0; k < N; ++k) {
                const double p = (double) x[(size_t) t * N + k] * (double) c.weight(j, k);
                ref += p;
                sabs += std::fabs(p);
            }
            const double e = std::fabs(at(full, top, t, j) - ref);
            double& worst = (t % 64 >= 1 && t % 64 <= 3) || (j < s.n0 ? j : j - s.n0) % 7 == 3 ? far : rel;
            if (!(e <= sabs * 1e6)) worst = INFINITY;   // a NaN too
            else if (sabs > 0) worst = std::max(worst, e / sabs);
        }
    std::printf("  %d rows: max error %.2f x 2^-20 of the dot's absolute sum, %.2f with outliers\n", top, rel * 1048576.0, far * 1048576.0);
    check(s.wide ? "under 2^-11 of it" : "under 2^-19 of it", rel <= std::ldexp(1.0, s.wide ? -11 : -19));
    check("with outliers under the steps' bound", far <= std::ldexp(N / 16.0, -20) + (s.wide ? std::ldexp(1.0, -11) : 0.0));

    bool rows = true, spare = true;
    for (int T : counts)
        for (int first : {0, top - T}) {
            const std::vector<float> y = product(s, c, dx, dh, first, T, st);
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < n; ++j) {
                    const float a = at(y, T, t, j), b = at(full, top, first + t, j);
                    rows = rows && std::memcmp(&a, &b, 4) == 0;
                }
                spare = spare && y[(size_t) t * l0 + s.n0] == kUntouched && y[(size_t) T * l0 + (size_t) t * l1 + s.n1] == kUntouched;
            }
        }
    check("a row's outputs are the same at every row count and place", rows);
    check("nothing written past the columns", spare);
    cudaFree(dx);
    cudaFree(dh);
}

void timing(const Shape& s, int T, cudaStream_t st) {
    constexpr int reps = 50;
    const Case c(s, st);
    const std::vector<float> x = randn((size_t) T * N, 1.f);
    std::vector<uint16_t> h(x.size());
    for (size_t i = 0; i < x.size(); ++i) h[i] = bk::f16_from_f32(x[i]);
    float* dx = dev(x);
    uint16_t* dh = dev(h);
    float *y = nullptr, *scale = nullptr;
    cudaMalloc(&y, (size_t) T * (s.n0 + s.n1) * 4);
    cudaMalloc(&scale, (size_t) T * 4);
    const auto go = [&] {
        if (s.wide) qk::f16_rows(dx, N, T, dh, scale, st);
        qk::f16_gemm(dh, s.wide ? scale : nullptr, c.m, N, {y, s.n0, s.n0}, {s.n1 ? y + (size_t) T * s.n0 : nullptr, s.n1, s.n1}, T, st);
    };
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    go();
    cudaEventRecord(e0, st);
    for (int r = 0; r < reps; ++r) go();
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    const double us = 1e3 * ms / reps;
    std::printf("  %-12s %d x %d x %d: %8.1f us, %.1f TFLOP/s\n", s.name, T, s.n0 + s.n1, N, us, 2.0 * T * (s.n0 + s.n1) * N / (us * 1e6));
    for (void* p : {(void*) dx, (void*) dh, (void*) y, (void*) scale}) cudaFree(p);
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
    const Shape shapes[] = {{"router", qm::kExperts, 1, false},
                            {"indexer", qm::kA3b.idx_q(), qm::kA3b.idx_dim, false},
                            {"alpha beta", 32, 0, false},
                            {"odd", 99, 34, false},
                            {"n-gram", 4 * N, N, true}};
    for (const Shape& s : shapes) compare(s, s.wide ? std::vector<int>{1, 130, 300} : std::vector<int>{1, 7, 64, 100, 129, 1090}, st);
    for (const Shape& s : shapes)
        for (int T : {1024, 4096}) timing(s, T, st);
    std::printf("qwen4exp_f16_gemm_parity: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
