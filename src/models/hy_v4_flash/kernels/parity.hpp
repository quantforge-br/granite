// src/models/hy_v4_flash/kernels/parity.hpp - what the parity tests of Hy4.1-flash's kernels share: checks, a section's memory on the card,
// matrices and rows on both sides, and FP64 references of what several kernels do.
#pragma once

#include "kernels/iq_tiles.hpp"

#include "granite/kernels/f16_bits.hpp"
#include "granite/models/hy_v4_flash/kernels.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <functional>
#include <set>
#include <string>

namespace {
using namespace granite::models::hy_v4_flash;
namespace iqt = granite::iq_tiles;
using granite::kernels::f16_from_f32;
using granite::kernels::f32_from_f16;

int g_fail = 0;
bool g_bench = true, g_small = false;
uint32_t* g_abort = nullptr;

inline void expect(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    g_fail += !ok;
}
inline void within(double err, double bound, const std::string& what) {
    char line[256];
    std::snprintf(line, sizeof line, "%s: %.2e (bound %.0e)", what.c_str(), err, bound);
    expect(err <= bound, line);
}
inline void must(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
std::vector<void*> g_memory;   // a section's
template <class T>
T* alloc(size_t n) {
    void* p = nullptr;
    must(cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16)));
    must(cudaMemset(p, 0, std::max<size_t>(n * sizeof(T), 16)));
    g_memory.push_back(p);
    return static_cast<T*>(p);
}
inline void release() {
    for (void* p : g_memory) must(cudaFree(p));
    g_memory.clear();
}
template <class T>
T* dev(const std::vector<T>& h) {
    T* p = alloc<T>(h.size());
    must(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    must(cudaDeviceSynchronize());
    std::vector<T> h(n);
    must(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
template <class T>
bool same(const std::vector<T>& a, size_t at, const std::vector<T>& b, size_t bt, size_t n) { return std::memcmp(a.data() + at, b.data() + bt, n * sizeof(T)) == 0; }
inline void bench(const std::string& name, double bytes, const std::function<void()>& f, int reps = 200) {
    if (!g_bench) return;
    f();
    must(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    must(cudaDeviceSynchronize());
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    std::printf("bench %-34s %8.2f us   %7.1f GB/s\n", name.c_str(), us, bytes / us * 1e-3);
}

using Rng = std::mt19937;
using Values = std::vector<double>;

inline float bf16_value(uint16_t b) { return std::bit_cast<float>((uint32_t) b << 16); }
inline uint16_t bf16_bits(double x) {
    const uint32_t v = std::bit_cast<uint32_t>((float) x);
    return (uint16_t) ((v + 0x7fff + ((v >> 16) & 1)) >> 16);
}
inline double bf16(double x) { return bf16_value(bf16_bits(x)); }
inline double fp16(double x) { return f32_from_f16(f16_from_f32((float) x)); }
inline double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }
inline double silu(double x) { return x * sigmoid(x); }
/// The scale of a rounded group, as units.cuh makes it.
inline float scale_of(double top) {
    const float raw = (float) top * (1.0f / 127.0f);
    return top < 1e-30 ? 0.0f : std::bit_cast<float>((std::bit_cast<uint32_t>(raw) + 3) & ~3u);
}
/// A kernel's FP32 value may fall on the other side of a tie, and a score's exponential makes much of a step. What a reference rounds
/// on its way to a value is numbered here: it notes the ones as good as ties, and takes the other side of those it is told to.
struct Ties {
    int count = 0;
    std::vector<std::pair<double, int>> close;   // the distance in steps, the number
    std::set<int> other;
    void start() { count = 0, close.clear(); }
} g_ties;
inline double rounded(double x) {
    const double r = std::nearbyint(x), far = 0.5 - std::fabs(x - r);
    const int n = g_ties.count++;
    if (far < 1e-3) g_ties.close.push_back({far, n});
    return g_ties.other.count(n) ? r + (x > r ? 1 : -1) : r;
}
/// x[0 .. n) as int8 codes under one scale, back as values.
inline void round8(double* x, int n) {
    double top = 0;
    for (int i = 0; i < n; ++i) top = std::max(top, std::fabs(x[i]));
    const double s = scale_of(top);
    for (int i = 0; i < n; ++i) x[i] = s == 0 ? 0 : s * rounded(x[i] / s);
}
inline double rounded_bf16(double x) {
    int e;
    const double m = std::frexp(x, &e);
    return std::ldexp(rounded(std::ldexp(m, 8)), e - 8);
}

// A BF16 matrix as values and as a card holds its units: what fills up a row is NaN.
struct Units {
    int rows, cols;
    std::vector<uint8_t> bytes;
    Values value;
    const uint8_t* on = nullptr;
    Units(int rows, int cols, double size, Rng& rng) : rows(rows), cols(cols), bytes((size_t) rows / 32 * unit_row(cols), 0xff), value((size_t) rows * cols) {
        std::normal_distribution<double> n(0, size);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                const uint16_t b = bf16_bits(n(rng));
                value[(size_t) r * cols + c] = bf16_value(b);
                const size_t unit = r / 32 * unit_row(cols) + (size_t) c / 16 * kUnitBytes;
                const int row = r % 16, col = c % 16, lane = 4 * (row % 8) + col / 4;
                std::memcpy(bytes.data() + unit + r % 32 / 16 * 512 + lane * 16 + 8 * (col % 4 / 2) + 4 * (row / 8) + 2 * (col % 2), &b, 2);
            }
        on = dev(bytes);
    }
    double operator()(int r, int c) const { return value[(size_t) r * cols + c]; }
};
// A matrix in tiles, read back one value at a time from the pack's order; on the card in the kernels'.
struct Matrix {
    int type, rows, cols;
    std::vector<uint8_t> bytes;
    Tiles on;
    Matrix(int type, int rows, int cols, Rng& rng) : type(type), rows(rows), cols(cols), bytes(iqt::weights(type, rows, cols, rng)) {
        on = {dev(bytes), type};
        nibble_order(on, rows, cols, nullptr);
    }
    Values row(int r) const {
        Values v((size_t) cols);
        const size_t tile = iqt::tile_size(type);
        for (int c = 0; c < cols; ++c) v[(size_t) c] = iqt::value(type, bytes.data() + ((size_t) (r / 16) * (cols / 256) + c / 256) * tile, r % 16, c % 256);
        return v;
    }
};
// Rows rounded as Act8 has them, and as BF16, on both sides.
struct Rows {
    int rows, cols;
    std::vector<int8_t> q;
    std::vector<float> s, sum;
    std::vector<uint16_t> b;
    Act8 on;
    const uint16_t* on_b = nullptr;
    /// `together` columns have one scale.
    Rows(int rows, int cols, Rng& rng, int together = kUnit) : rows(rows), cols(cols), q((size_t) rows * cols), s((size_t) rows * cols / kUnit), sum(s.size()), b(q.size()) {
        std::normal_distribution<double> n(0, 1);
        const size_t units = (size_t) together / kUnit;
        std::vector<double> v((size_t) together);
        for (size_t from = 0; from < s.size(); from += units) {
            double top = 0;
            for (size_t u = 0; u < units; ++u)
                for (int i = 0; i < kUnit; ++i) {
                    double& x = v[u * kUnit + i];
                    x = n(rng);
                    if ((from + u) % 97 == 5) x = 0;
                    top = std::max(top, std::fabs(x));
                }
            for (size_t u = 0; u < units; ++u) {
                const size_t g = from + u;
                s[g] = scale_of(top);
                int all = 0;
                for (int i = 0; i < kUnit; ++i) {
                    const double x = v[u * kUnit + i];
                    const int code = s[g] == 0 ? 0 : (int) std::nearbyint(x / s[g]);
                    q[g * kUnit + i] = (int8_t) code, b[g * kUnit + i] = bf16_bits(x), all += code;
                }
                sum[g] = s[g] * (float) all;
            }
        }
        on = {dev(q), dev(s), dev(sum)}, on_b = dev(b);
    }
    Act8 from(int r) const { return {on.q + (size_t) r * cols, on.s + (size_t) r * cols / kUnit, on.sum + (size_t) r * cols / kUnit}; }
    double code(int r, int c) const { return (double) q[(size_t) r * cols + c] * s[((size_t) r * cols + c) / kUnit]; }
    double wide(int r, int c) const { return bf16_value(b[(size_t) r * cols + c]); }
};
inline Act8 blank(int rows, int cols) { return {alloc<int8_t>((size_t) rows * cols), alloc<float>((size_t) rows * cols / kUnit), alloc<float>((size_t) rows * cols / kUnit)}; }
struct Fetched {
    std::vector<int8_t> q;
    std::vector<float> s;
    int cols;
    Fetched(const Act8& a, int rows, int cols) : q(host(a.q, (size_t) rows * cols)), s(host(a.s, (size_t) rows * cols / kUnit)), cols(cols) {}
    double operator()(int r, int c) const { return (double) q[(size_t) r * cols + c] * s[((size_t) r * cols + c) / kUnit]; }
    bool same_row(int r, const Fetched& o, int p) const { return same(q, (size_t) r * cols, o.q, (size_t) p * cols, cols) && same(s, (size_t) r * cols / kUnit, o.s, (size_t) p * cols / kUnit, cols / kUnit); }
};

/// The error of a sum against the size of its terms.
struct Sum {
    double v = 0, size = 0;
    void add(double a, double b) { v += a * b, size += std::fabs(a * b); }
    double error(double got) const { return std::fabs(got - v) / std::max(size, 1e-30); }
};
inline double larger(double worst, double e) { return std::isnan(e) ? INFINITY : std::max(worst, e); }
/// An FP16 word pair's values: v0 in the low half.
inline uint32_t pair(double a, double b) { return f16_from_f32((float) a) | (uint32_t) f16_from_f32((float) b) << 16; }
inline uint32_t filled(uint32_t w) { return w != 0xffffffffu ? ~w : 1u; }
inline bool all_zero(const std::vector<uint32_t>& w) { return std::all_of(w.begin(), w.end(), [](uint32_t x) { return x == 0; }); }

// ---- a layer's inputs ----

inline std::vector<float> floats(size_t n, double mean, double size, Rng& rng) {
    std::normal_distribution<double> d(mean, size);
    std::vector<float> v(n);
    for (float& x : v) x = (float) d(rng);
    return v;
}
struct MixOnBoth {
    std::vector<float> fn, base, scale;
    Mix on;
    MixOnBoth(int mixes, Rng& rng) : fn(floats((size_t) mixes * kStreams * kEmbd, 0, 0.05, rng)), base(floats(mixes, -1, 1, rng)), scale(floats(mixes / kStreams, 0.7, 0.1, rng)) {
        on = {dev(fn), dev(base), dev(scale)};
    }
    /// What a sublayer reads of streams h [kStreams][kEmbd], and what they take of its output.
    void read(const Values& h, const std::vector<float>& norm, Values& x, double (&post)[kStreams]) const {
        double flat = 0;
        for (double v : h) flat += v * v;
        flat = 1 / std::sqrt(flat / (kStreams * kEmbd) + (double) kNormEps);
        const int mixes = (int) base.size();
        double m[kMixes] = {};
        for (int j = 0; j < mixes; ++j) {
            for (int c = 0; c < kStreams * kEmbd; ++c) m[j] += (double) fn[(size_t) j * kStreams * kEmbd + c] * h[c] * flat;
            m[j] = sigmoid(m[j] * scale[j / kStreams] + base[j]) * (j < kStreams ? 1 : 2) + (double) kStreamEps;
        }
        x.assign(kEmbd, 0);
        double ss = 0;
        for (int c = 0; c < kEmbd; ++c) {
            for (int s = 0; s < kStreams; ++s) x[c] += m[s] * h[(size_t) s * kEmbd + c];
            ss += x[c] * x[c];
        }
        ss = 1 / std::sqrt(ss / kEmbd + (double) kNormEps);
        for (int c = 0; c < kEmbd; ++c) x[c] *= ss * norm[c];
        for (int s = 0; s < kStreams; ++s) post[s] = m[kStreams + s];
    }
};
/// h += the output u, normed and weighed, by post.
inline void add_output(Values& h, const Values& u, const std::vector<float>& norm, const float* post) {
    double ss = 0;
    for (double v : u) ss += v * v;
    ss = 1 / std::sqrt(ss / kEmbd + (double) kNormEps);
    for (int s = 0; s < kStreams; ++s)
        for (int c = 0; c < kEmbd; ++c) h[(size_t) s * kEmbd + c] += u[c] * ss * norm[c] * post[s];
}
inline double spread(const Values& v) {
    double top = 0;
    for (double x : v) top = std::max(top, std::fabs(x));
    return top;
}

struct Output {   // a sublayer's, of both cards
    std::vector<uint16_t> own;
    std::vector<uint32_t> words;
    std::vector<Values> sum;
    Output(int T, Rng& rng) : own((size_t) T * kEmbd), words(own.size() / 2), sum((size_t) T, Values(kEmbd)) {
        std::normal_distribution<double> d(0, 0.3);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < kEmbd; c += 2) {
                double a[2] = {fp16(d(rng)), fp16(d(rng))}, b[2] = {fp16(d(rng)), fp16(d(rng))};
                const size_t at = (size_t) t * kEmbd + c;
                for (int i = 0; i < 2; ++i) own[at + i] = f16_from_f32((float) a[i]), sum[t][c + i] = a[i] + b[i];
                words[at / 2] = filled(pair(b[0], b[1]));
            }
    }
};

inline void turn(double& a, double& b, int p, int i, double theta = kThetaWindow) {
    const double angle = p * std::pow(theta, -i / 32.0), c = std::cos(angle), s = std::sin(angle), x = a;
    a = x * c - b * s, b = x * s + b * c;
}
/// The release's interleaved sections, 12, 10 and 10 of the 32 pairs: h has 1, 4 .. 28, w has 2, 5 .. 29.
inline void turn(double& a, double& b, const RopePos& p, int i, double theta) {
    int of = p.t;
    for (int k = 0; k < 10; ++k) of = i == 1 + 3 * k ? p.h : i == 2 + 3 * k ? p.w : of;
    turn(a, b, of, i, theta);
}
/// The tests' positions: a window's rows stand kAhead after their cells, a prompt's and what is before a window apart on the axes.
constexpr int kAhead = 5;
inline RopePos place_of(int cell) { return {cell + kAhead, cell + kAhead + cell % 7, cell + kAhead + cell % 5 * 3}; }
inline RopePos text_at(int cell) { return {cell + kAhead, cell + kAhead, cell + kAhead}; }
inline Place place_at(int pos, uint32_t turn = 1) { return {pos, turn, kAhead, place_of(pos / kPool * kPool)}; }
inline const RopePos* places_from(int pos, int n) {
    std::vector<RopePos> v;
    for (int p = pos; p < pos + n; ++p) v.push_back(place_of(p));
    return dev(v);
}


/// x = the rows' values over their root mean square, by `norm`.
inline void norm_row(double* x, int n, const float* norm) {
    double ss = 0;
    for (int c = 0; c < n; ++c) ss += x[c] * x[c];
    ss = 1 / std::sqrt(ss / n + (double) kNormEps);
    for (int c = 0; c < n; ++c) x[c] *= ss * norm[c];
}

// The tiles of a few of the experts, at their places.
struct Pool {
    int type;
    size_t one;                                   // bytes an expert
    std::vector<int> experts;
    std::vector<std::vector<uint8_t>> bytes;
    Tiles on;
    Pool(int type, int rows, int cols, const std::vector<int>& experts, Rng& rng) : type(type), one((size_t) (rows / 16) * (cols / 256) * iqt::tile_size(type)), experts(experts) {
        uint8_t* p = nullptr;
        must(cudaMalloc(&p, one * kExperts));
        g_memory.push_back(p);
        for (int e : experts) {
            bytes.push_back(iqt::weights(type, rows, cols, rng));
            must(cudaMemcpy(p + one * e, bytes.back().data(), one, cudaMemcpyHostToDevice));
            Tiles its{p + one * e, type};
            nibble_order(its, rows, cols, nullptr);
        }
        on = {p, nibble_type(type)};
    }
    double value(int i, int cols, int r, int c) const { return iqt::value(type, bytes[(size_t) i].data() + ((size_t) (r / 16) * (cols / 256) + c / 256) * iqt::tile_size(type), r % 16, c % 256); }
};

/// A sliding layer's ring on the host.
struct Ring {
    std::vector<WindowTile> tiles;
    Ring() : tiles(kRing / kTileRows) {}
    WindowTile& tile(int p) { return tiles[(size_t) (p % kRing / kTileRows)]; }
    int8_t& code(int p, int c) { return tile(p).keys[c / 32][4 * (p % 8) + c % 32 / 8][c % 8 / 4 * 8 + p % 16 / 8 * 4 + c % 4]; }
    uint8_t& turned(int p, int c) { return tile(p).columns[c / 16][4 * (c % 8) + p % 16 / 4][c % 16 / 8 * 4 + p % 4]; }
    uint16_t& rope(int p, int c) { return tile(p).rope[c / 16][4 * (p % 8) + c % 16 / 4][c % 4 / 2 * 4 + p % 16 / 8 * 2 + c % 2]; }
    float& scale(int p, int c) { return tile(p).scale[c / kKeyGroup][p % 16]; }
};

/// The sections that the arguments name, or all: [--no-bench] [--small] [SECTION...].
inline int run_sections(int argc, char** argv, const std::vector<std::pair<const char*, void (*)()>>& sections) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::set<std::string> only;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") g_bench = false;
        else if (a == "--small") g_small = true;   // fewer heads and values, for a machine without the card
        else only.insert(a);
    }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no CUDA device\n");
        return 1;
    }
    must(cudaHostAlloc(&g_abort, 4, cudaHostAllocMapped));
    *g_abort = 0;
    for (const auto& [name, run] : sections)
        if (only.empty() || only.count(name)) run();
    expect(*g_abort == 0, "no wait was given up");
    std::printf("%s\n", g_fail ? "FAILED" : "PASSED");
    return g_fail != 0;
}

}  // namespace
