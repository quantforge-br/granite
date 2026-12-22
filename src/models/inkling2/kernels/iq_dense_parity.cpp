// src/models/inkling2/kernels/iq_dense_parity.cpp - dense_rows (iq_dense.hpp) against the rows' values times the input in
// double. The inputs are whole multiples of a power of two, which q8_1 holds exactly, so what is left is the kernel's own
// fp32 rounding; the weights are random blocks, so every code and scale is read. Exit 77 without a GPU.
//   iq_dense_parity            the checks
//   iq_dense_parity --bench    microseconds a call, beside the Q8_0 products of the same rows
#include "granite/ggml/ggml.h"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/models/inkling2/iq_dense.hpp"
#include "granite/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace granite::models::inkling2;
namespace bk = granite::kernels;

namespace {

constexpr int E = kWidth;
std::mt19937 rng(11);
cudaStream_t st;
int failures = 0;

void must(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class T> T* zeros(size_t n) {
    void* p = nullptr;
    must(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    must(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return static_cast<T*>(p);
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = zeros<T>(h.size());
    must(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    return p;
}

// `rows` random rows of `cols` values: any code and integer scale, the fp16 scales near `d`
std::vector<uint8_t> random_rows(int type, int rows, int cols) {
    std::vector<uint8_t> v((size_t) rows * (size_t) cols / 256 * (dense_row_bytes(type) / 9));
    std::uniform_int_distribution<int> byte(0, 255);
    for (uint8_t& b : v) b = (uint8_t) byte(rng);
    std::uniform_real_distribution<float> u(0.5f, 1.5f);
    const auto put = [&](size_t at, float d) {
        const unsigned short h = __half_raw(__float2half(d * u(rng))).x;
        std::memcpy(v.data() + at, &h, 2);
    };
    const size_t block = type == 8 ? 34 : dense_row_bytes(type) / 9;
    for (size_t b = 0; b < v.size(); b += block) {
        if (type == 14) put(b + 208, 2e-5f);
        else put(b, type == 8 ? 5e-4f : type == 23 ? 3e-5f : 1e-4f);
        if (type == 12 || type == 13) put(b + 2, 1e-3f);
    }
    return v;
}
std::vector<float> values(int type, const std::vector<uint8_t>& raw, int rows, int cols) {
    std::vector<float> f((size_t) rows * cols);
    ggml_get_type_traits((ggml_type) type)->to_float(raw.data(), f.data(), (int64_t) f.size());
    return f;
}
// inputs q8_1 holds exactly: integers up to 127, one of them 127 in every 32, times a power of two a block
std::vector<float> inputs(int n, int cols) {
    std::vector<float> x((size_t) n * cols);
    std::uniform_int_distribution<int> q(-127, 127), e(-9, -5), at(0, 31);
    for (size_t b = 0; b < x.size(); b += 32) {
        const float s = std::ldexp(1.0f, e(rng));
        for (int i = 0; i < 32; ++i) x[b + (size_t) i] = s * (float) q(rng);
        x[b + (size_t) at(rng)] = 127.0f * s;
    }
    return x;
}
void verdict(const std::string& what, bool ok, const std::string& detail = "") {
    std::printf("%-46s %s%s\n", what.c_str(), detail.c_str(), ok ? "ok" : "FAIL");
    failures += !ok;
}

// Every type as a part of one call, each with its own input, output and row count.
// Every second part's stride is odd, as a card's half of a head's rows is.
int stride(int rows, int p) { return (rows + 15) / 16 * 16 + 16 - (p & 1); }

void test(const std::vector<int>& rows) {
    constexpr int kTypes[] = {8, 12, 13, 14, 23}, N = 8;
    constexpr float kMark = -12345.0f;
    const int np = (int) std::size(kTypes);
    std::vector<std::vector<float>> w((size_t) np), x((size_t) np);
    std::vector<uint8_t*> tiles;
    std::vector<void*> xq;
    std::vector<float*> y;
    for (int p = 0; p < np; ++p) {
        const int r = rows[(size_t) p], up = (r + kDenseTile - 1) / kDenseTile * kDenseTile;
        std::vector<uint8_t> raw = random_rows(kTypes[p], r, E);
        w[(size_t) p] = values(kTypes[p], raw, r, E);
        raw.resize(dense_bytes(kTypes[p], r), 0);
        tiles.push_back(dev(raw));
        tile_dense(kTypes[p], tiles.back(), r, st);
        x[(size_t) p] = inputs(N, E);
        float* dx = dev(x[(size_t) p]);
        xq.push_back(zeros<uint8_t>(bk::native_q8_1_bytes(E, N)));
        bk::native_quantize_q8_1(dx, xq.back(), E, N, st);
        must(cudaStreamSynchronize(st), "quantize");
        cudaFree(dx);
        y.push_back(zeros<float>((size_t) N * (size_t) (up + 16)));
    }
    std::vector<std::vector<float>> all((size_t) np);
    const auto run = [&](int first, int n, std::vector<std::vector<float>>& out) {
        DenseCall c;
        c.n = np;
        for (int p = 0; p < np; ++p) {
            const int ld = stride(rows[(size_t) p], p);
            std::vector<float> mark((size_t) N * ld, kMark);
            must(cudaMemcpy(y[(size_t) p], mark.data(), mark.size() * 4, cudaMemcpyHostToDevice), "mark");
            c.part[p] = {kTypes[p], rows[(size_t) p], tiles[(size_t) p],
                         static_cast<const uint8_t*>(xq[(size_t) p]) + (size_t) first * bk::native_q8_1_bytes(E), y[(size_t) p], ld};
        }
        dense_rows(c, n, st);
        must(cudaStreamSynchronize(st), "dense_rows");
        for (int p = 0; p < np; ++p) {
            const int ld = c.part[p].ld;
            out[(size_t) p].resize((size_t) N * ld);
            must(cudaMemcpy(out[(size_t) p].data(), y[(size_t) p], out[(size_t) p].size() * 4, cudaMemcpyDeviceToHost), "read");
        }
    };
    run(0, N, all);
    for (int p = 0; p < np; ++p) {
        const int r = rows[(size_t) p], ld = stride(r, p);
        double worst = 0, ss = 0;
        bool edge = true;
        for (int e = 0; e < N; ++e) {
            for (int i = 0; i < r; ++i) {
                double v = 0;
                for (int c = 0; c < E; ++c)
                    v += (double) w[(size_t) p][(size_t) i * E + c] * x[(size_t) p][(size_t) e * E + c];
                const double off = std::fabs(v - all[(size_t) p][(size_t) e * ld + i]);
                worst = std::isfinite(off) ? std::max(worst, off) : INFINITY;   // a NaN must not pass
                ss += v * v;
            }
            for (int i = r; i < ld; ++i) edge = edge && all[(size_t) p][(size_t) e * ld + i] == kMark;
        }
        const double rel = worst / std::sqrt(ss / ((double) N * r));
        char d[64];
        std::snprintf(d, sizeof d, "max/rms %.2e  ", rel);
        // Q4_K, Q5_K: the offset's sum of the inputs is an fp16
        const bool mins = kTypes[p] == 12 || kTypes[p] == 13;
        verdict(std::string(ggml_type_name((ggml_type) kTypes[p])) + ", " + std::to_string(r) + " rows", rel < (mins ? 5e-3 : 2e-5) && edge, d);
    }
    bool same = true;
    for (int n = 1; n <= N; ++n)
        for (int first = 0; first + n <= N; first += n) {
            std::vector<std::vector<float>> out((size_t) np);
            run(first, n, out);
            for (int p = 0; p < np; ++p) {
                const size_t ld = out[(size_t) p].size() / N;
                for (int e = 0; e < N; ++e)
                    for (size_t i = 0; i < ld; ++i) {
                        const float want = e < n ? all[(size_t) p][(size_t) (first + e) * ld + i] : kMark;
                        same = same && std::memcmp(&out[(size_t) p][(size_t) e * ld + i], &want, 4) == 0;
                    }
            }
        }
    verdict("a token's bits in any window", same);
    for (int p = 0; p < np; ++p)
        for (void* q : {(void*) tiles[(size_t) p], xq[(size_t) p], (void*) y[(size_t) p]}) cudaFree(q);
}

double time_us(const std::vector<std::vector<uint8_t*>>& layers, const auto& call) {
    std::vector<double> t;
    for (int rep = 0; rep < 9; ++rep) {
        must(cudaStreamSynchronize(st), "bench");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 96; ++i) call(layers[(size_t) i % layers.size()]);
        must(cudaStreamSynchronize(st), "bench");
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 96);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// One card's share of a layer's projections (tensor parallelism) and its half of the head.
void bench() {
    struct Case { const char* name; std::vector<std::pair<int, int>> parts; };   // type, rows
    const std::vector<Case> cases = {
        {"projections, Q6_K", {{14, 1536}, {8, 192}, {14, 1536}, {8, 12}, {14, 512}, {14, 512}}},
        {"projections, Q5_K", {{13, 1536}, {8, 192}, {13, 1536}, {8, 12}, {13, 512}, {13, 512}}},
        {"projections, Q4_K", {{12, 1536}, {8, 192}, {12, 1536}, {8, 12}, {12, 512}, {12, 512}}},
        {"projections, IQ4_XS", {{23, 1536}, {8, 192}, {23, 1536}, {8, 12}, {23, 512}, {23, 512}}},
        {"projections, mixed", {{12, 1536}, {8, 192}, {14, 1536}, {8, 12}, {13, 512}, {8, 512}}},
        {"head half, Q5_K", {{13, 100029}}},
    };
    void* xq = zeros<uint8_t>(bk::native_q8_1_bytes(2304, 8));
    float *dx = dev(inputs(8, 2304)), *y = zeros<float>((size_t) 8 * 101000);
    std::printf("%-22s %8s | us at 1, 2, 3, 4, 6, 8 tokens: tiles | Q8_0\n", "", "MB");
    for (const Case& k : cases) {
        size_t bytes = 0, q8 = 0;
        int rows = 0;
        for (const auto& [t, r] : k.parts) bytes += (size_t) (r + 15) / 16 * 16 * dense_row_bytes(t), q8 += (size_t) r * dense_row_bytes(8), rows += r;
        const int nl = rows > 50000 ? 2 : 24;
        std::vector<std::vector<uint8_t*>> mine, whole;
        for (int l = 0; l < nl; ++l) {
            mine.emplace_back();
            for (const auto& [t, r] : k.parts) {
                std::vector<uint8_t> raw = random_rows(t, std::min(r, 512), E), big((size_t) (r + 15) / 16 * 16 * dense_row_bytes(t));
                for (size_t i = 0; i < big.size(); i += raw.size()) std::memcpy(big.data() + i, raw.data(), std::min(raw.size(), big.size() - i));
                mine.back().push_back(dev(big));
                tile_dense(t, mine.back().back(), r, st);
            }
            whole.push_back({zeros<uint8_t>(q8)});
        }
        bk::native_quantize_q8_1(dx, xq, E, 8, st);
        std::printf("%-22s %8.2f |", k.name, (double) bytes / 1e6);
        const int widths[] = {1, 2, 3, 4, 6, 8};
        for (const int n : widths)
            std::printf(" %6.1f", time_us(mine, [&](const std::vector<uint8_t*>& w) {
                DenseCall c;
                int at = 0;
                for (const auto& [t, r] : k.parts) {
                    c.part[c.n] = {t, r, w[(size_t) c.n], xq, y + at, rows};
                    ++c.n, at += r;
                }
                dense_rows(c, n, st);
            }));
        std::printf(" |");
        for (const int n : widths)
            std::printf(" %6.1f", time_us(whole, [&](const std::vector<uint8_t*>& w) {
                bk::Q80Segments g;
                int at = 0;
                for (const auto& [t, r] : k.parts) g.row0[g.n] = at, g.n_out[g.n] = r, g.ld[g.n] = rows, g.x[g.n] = xq, g.y[g.n++] = y + at, at += r;
                if (g.n > 1) bk::native_q8_0_mmvq_segments(w[0], g, E, n, st);
                else bk::native_q8_0_mmvq(w[0], xq, y, E, rows, n, st);
            }));
        std::printf("\n");
        for (const auto* v : {&mine, &whole})
            for (const auto& l : *v)
                for (uint8_t* p : l) cudaFree(p);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    must(cudaStreamCreate(&st), "stream");
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench();
        return 0;
    }
    test({12, 64, 48, 96, 16});
    test({48, 16, 33, 61, 32});
    std::printf("iq_dense_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
