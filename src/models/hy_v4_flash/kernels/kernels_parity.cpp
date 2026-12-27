// src/models/hy_v4_flash/kernels/kernels_parity.cpp - GPU parity of Hy4.1-flash's window kernels (granite/models/hy_v4_flash/kernels.hpp)
// against FP64 host references that round where the kernels say they round, the row-independence they promise (a row's bits the same
// alone and anywhere in a window), and a microbench line for each kernel.
//   kernels_parity [--no-bench] [--small] [SECTION...]     sections: open out dense streams engram window sparse experts head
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

void expect(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    g_fail += !ok;
}
void within(double err, double bound, const std::string& what) {
    char line[256];
    std::snprintf(line, sizeof line, "%s: %.2e (bound %.0e)", what.c_str(), err, bound);
    expect(err <= bound, line);
}
void must(cudaError_t e) {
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
void release() {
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
void bench(const std::string& name, double bytes, const std::function<void()>& f, int reps = 200) {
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

float bf16_value(uint16_t b) { return std::bit_cast<float>((uint32_t) b << 16); }
uint16_t bf16_bits(double x) {
    const uint32_t v = std::bit_cast<uint32_t>((float) x);
    return (uint16_t) ((v + 0x7fff + ((v >> 16) & 1)) >> 16);
}
double bf16(double x) { return bf16_value(bf16_bits(x)); }
double fp16(double x) { return f32_from_f16(f16_from_f32((float) x)); }
double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }
/// The scale of a rounded group, as units.cuh makes it.
float scale_of(double top) {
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
double rounded(double x) {
    const double r = std::nearbyint(x), far = 0.5 - std::fabs(x - r);
    const int n = g_ties.count++;
    if (far < 1e-3) g_ties.close.push_back({far, n});
    return g_ties.other.count(n) ? r + (x > r ? 1 : -1) : r;
}
/// x[0 .. n) as int8 codes under one scale, back as values.
void round8(double* x, int n) {
    double top = 0;
    for (int i = 0; i < n; ++i) top = std::max(top, std::fabs(x[i]));
    const double s = scale_of(top);
    for (int i = 0; i < n; ++i) x[i] = s == 0 ? 0 : s * rounded(x[i] / s);
}
double rounded_bf16(double x) {
    int e;
    const double m = std::frexp(x, &e);
    return std::ldexp(rounded(std::ldexp(m, 8)), e - 8);
}

// A BF16 matrix as values and as the pack's units.
struct Units {
    int rows, cols;
    std::vector<uint8_t> bytes;
    Values value;
    const uint8_t* on = nullptr;
    Units(int rows, int cols, double size, Rng& rng) : rows(rows), cols(cols), bytes((size_t) rows * cols * 2), value((size_t) rows * cols) {
        std::normal_distribution<double> n(0, size);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                const uint16_t b = bf16_bits(n(rng));
                value[(size_t) r * cols + c] = bf16_value(b);
                const size_t unit = (size_t) (r / 32) * (cols / 16) + c / 16;
                const int row = r % 16, col = c % 16, lane = 4 * (row % 8) + col / 4;
                std::memcpy(bytes.data() + unit * 1024 + r % 32 / 16 * 512 + lane * 16 + 8 * (col % 4 / 2) + 4 * (row / 8) + 2 * (col % 2), &b, 2);
            }
        on = dev(bytes);
    }
    double operator()(int r, int c) const { return value[(size_t) r * cols + c]; }
};
// A matrix in tiles, read back one value at a time.
struct Matrix {
    int type, rows, cols;
    std::vector<uint8_t> bytes;
    Tiles on;
    Matrix(int type, int rows, int cols, Rng& rng) : type(type), rows(rows), cols(cols), bytes(iqt::weights(type, rows, cols, rng)) { on = {dev(bytes), type}; }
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
    Rows(int rows, int cols, Rng& rng) : rows(rows), cols(cols), q((size_t) rows * cols), s((size_t) rows * cols / kUnit), sum(s.size()), b(q.size()) {
        std::normal_distribution<double> n(0, 1);
        for (size_t g = 0; g < s.size(); ++g) {
            double v[kUnit], top = 0;
            for (double& x : v) x = n(rng), top = std::max(top, std::fabs(x));
            if (g % 97 == 5) std::fill(v, v + kUnit, 0.0), top = 0;
            s[g] = scale_of(top);
            int all = 0;
            for (int i = 0; i < kUnit; ++i) {
                const int code = s[g] == 0 ? 0 : (int) std::nearbyint(v[i] / s[g]);
                q[g * kUnit + i] = (int8_t) code, b[g * kUnit + i] = bf16_bits(v[i]), all += code;
            }
            sum[g] = s[g] * (float) all;
        }
        on = {dev(q), dev(s), dev(sum)}, on_b = dev(b);
    }
    Act8 from(int r) const { return {on.q + (size_t) r * cols, on.s + (size_t) r * cols / kUnit, on.sum + (size_t) r * cols / kUnit}; }
    double code(int r, int c) const { return (double) q[(size_t) r * cols + c] * s[((size_t) r * cols + c) / kUnit]; }
    double wide(int r, int c) const { return bf16_value(b[(size_t) r * cols + c]); }
};
Act8 blank(int rows, int cols) { return {alloc<int8_t>((size_t) rows * cols), alloc<float>((size_t) rows * cols / kUnit), alloc<float>((size_t) rows * cols / kUnit)}; }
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
double larger(double worst, double e) { return std::isnan(e) ? INFINITY : std::max(worst, e); }
/// An FP16 word pair's values: v0 in the low half.
uint32_t pair(double a, double b) { return f16_from_f32((float) a) | (uint32_t) f16_from_f32((float) b) << 16; }
uint32_t filled(uint32_t w) { return w != 0xffffffffu ? ~w : 1u; }
bool all_zero(const std::vector<uint32_t>& w) { return std::all_of(w.begin(), w.end(), [](uint32_t x) { return x == 0; }); }

// ---- attention_open ----
void open_section() {
    for (const int type : {iqt::IQ4_XS, iqt::Q4_K}) {
        Rng rng(1);
        const int heads = g_small ? 2 : type == iqt::Q4_K ? kHeadsSparse / 2 : kHeadsWide / 2, rows = heads * kHeadDim, T = 11;
        Units qa(kQueryRank, kEmbd, 0.02, rng), kv(kKeyRow, kEmbd, 0.02, rng), key(kIndexDim, kEmbd, 0.02, rng);
        Matrix gate(type, rows, kEmbd, rng);
        Rows x(T, kEmbd, rng);
        LatentWeights w;
        w.q_a = qa.on, w.kv_a = kv.on;
        const bool sparse = type == iqt::Q4_K;
        const auto run = [&](int first, int n) {
            Opened o{alloc<float>((size_t) n * kQueryRank), alloc<float>((size_t) n * kKeyRow), alloc<float>((size_t) n * rows), sparse ? alloc<float>((size_t) n * kIndexDim) : nullptr};
            attention_open(w, sparse ? key.on : nullptr, gate.on, heads, x.on_b + (size_t) first * kEmbd, x.from(first), n, o, nullptr);
            return o;
        };
        const Opened o = run(0, T), one = run(9, 1);
        const auto check = [&](const char* name, const Units& u, const float* got, const float* alone) {
            const auto y = host(got, (size_t) T * u.rows), z = host(alone, (size_t) u.rows);
            double worst = 0;
            for (int t : {0, 7, 10})
                for (int r = 0; r < u.rows; r += g_small ? 7 : 1) {
                    Sum s;
                    for (int c = 0; c < u.cols; ++c) s.add(u(r, c), x.wide(t, c));
                    worst = larger(worst, s.error(y[(size_t) t * u.rows + r]));
                }
            within(worst, 1e-6, std::string("open ") + name);
            expect(same(y, (size_t) 9 * u.rows, z, 0, u.rows), std::string("open ") + name + ": a row alone has the same bits");
        };
        check("q_a", qa, o.q, one.q), check("kv_a", kv, o.kv, one.kv);
        if (sparse) check("index key", key, o.key, one.key);
        const auto y = host(o.gate, (size_t) T * rows), z = host(one.gate, (size_t) rows);
        double worst = 0;
        for (int r = 0; r < rows; r += g_small ? 5 : 37) {
            const Values v = gate.row(r);
            for (int t : {0, 5, 10}) {
                Sum s;
                for (int c = 0; c < kEmbd; ++c) s.add(v[c], x.code(t, c));
                worst = larger(worst, s.error(y[(size_t) t * rows + r]));
            }
        }
        const std::string name = "open gate " + std::to_string(type);
        within(worst, 1e-6, name);
        expect(same(y, (size_t) 9 * rows, z, 0, rows), name + ": a row alone has the same bits");
        for (int n : {1, 8})
            bench("open " + std::string(sparse ? "sparse" : "wide") + " T=" + std::to_string(n), (double) (qa.bytes.size() + kv.bytes.size() + gate.bytes.size()),
                  [&] { attention_open(w, sparse ? key.on : nullptr, gate.on, heads, x.on_b, x.on, n, o, nullptr); });
        release();
    }
}

/// Checks a part of an output: FP16 values here and words for the other card; and one row's bits against its launch alone.
void check_part(const std::string& name, int T, const uint16_t* own, const uint32_t* sent, const uint16_t* alone, int row,
                const std::function<Sum(int, int)>& want, int step) {
    const auto y = host(own, (size_t) T * kEmbd), z = host(alone, (size_t) kEmbd);
    const auto w = host(sent, (size_t) T * kEmbd / 2);
    double worst = 0;
    bool words = true;
    for (int t = 0; t < T; t += 3)
        for (int r = 0; r < kEmbd; r += step) {
            const Sum s = want(t, r);
            const double v = f32_from_f16(y[(size_t) t * kEmbd + r]);
            worst = larger(worst, std::max(0.0, std::fabs(v - s.v) - std::fabs(s.v) * 0x1p-11 - 0x1p-25) / std::max(s.size, 1e-30));
        }
    for (size_t i = 0; i < w.size(); ++i) words = words && w[i] == filled(y[2 * i] | (uint32_t) y[2 * i + 1] << 16);
    within(worst, 1e-6, name);
    expect(words, name + ": the words that leave are the values that stay");
    expect(same(y, (size_t) row * kEmbd, z, 0, kEmbd), name + ": a row alone has the same bits");
}

void out_section() {
    for (const int type : {iqt::IQ4_XS, iqt::Q4_K})
        for (const int heads : {16, 32}) {
            if (g_small && (heads == 16) != (type == iqt::Q4_K)) continue;
            Rng rng(2);
            const int cols = heads * kHeadDim, T = 10;
            Matrix w(type, kEmbd, cols, rng);
            Rows x(T, cols, rng);
            uint16_t *own = alloc<uint16_t>((size_t) T * kEmbd), *alone = alloc<uint16_t>(kEmbd);
            uint32_t* sent = alloc<uint32_t>((size_t) T * kEmbd / 2);
            attention_out(w.on, heads, x.on, T, own, {sent, nullptr}, nullptr);
            attention_out(w.on, heads, x.from(9), 1, alone, {}, nullptr);
            std::vector<Values> rows((size_t) kEmbd);
            const int step = g_small ? 61 : 17;
            for (int r = 0; r < kEmbd; r += step) rows[r] = w.row(r);
            const std::string name = "out " + std::to_string(type) + ", " + std::to_string(heads) + " heads";
            check_part(name, T, own, sent, alone, 9, [&](int t, int r) {
                Sum s;
                for (int c = 0; c < cols; ++c) s.add(rows[r][c], x.code(t, c));
                return s;
            }, step);
            for (int n : {1, 8}) bench(name + " T=" + std::to_string(n), (double) w.bytes.size(), [&] { attention_out(w.on, heads, x.on, n, own, {sent, nullptr}, nullptr); });
            release();
        }
}

void dense_section() {
    Rng rng(3);
    constexpr int kHidden = kDenseFf / 2;
    const int T = 9;
    Units gate(kHidden, kEmbd, 0.02, rng), up(kHidden, kEmbd, 0.02, rng), down(kEmbd, kHidden, 0.02, rng);
    Rows x(T, kEmbd, rng);
    const DenseWeights w{gate.on, up.on, down.on};
    uint16_t *hidden = alloc<uint16_t>((size_t) T * kHidden), *lone = alloc<uint16_t>(kHidden), *own = alloc<uint16_t>((size_t) T * kEmbd), *alone = alloc<uint16_t>(kEmbd);
    uint32_t* sent = alloc<uint32_t>((size_t) T * kEmbd / 2);
    dense_in(w, x.on_b, T, hidden, nullptr);
    dense_in(w, x.on_b + (size_t) 8 * kEmbd, 1, lone, nullptr);
    dense_out(w, hidden, T, own, {sent, nullptr}, nullptr);
    dense_out(w, lone, 1, alone, {}, nullptr);
    const auto h = host(hidden, (size_t) T * kHidden);
    double worst = 0;
    for (int t : {0, 8})
        for (int r = 0; r < kHidden; r += g_small ? 53 : 3) {
            Sum g, u;
            for (int c = 0; c < kEmbd; ++c) g.add(gate(r, c), x.wide(t, c)), u.add(up(r, c), x.wide(t, c));
            const double want = silu(g.v) * u.v;
            worst = larger(worst, std::max(0.0, std::fabs(bf16_value(h[(size_t) t * kHidden + r]) - want) - std::fabs(want) * 0x1p-8) / (g.size * u.size));
        }
    within(worst, 1e-6, "dense in");
    check_part("dense out", T, own, sent, alone, 8, [&](int t, int r) {
        Sum s;
        for (int c = 0; c < kHidden; ++c) s.add(down(r, c), bf16_value(h[(size_t) t * kHidden + c]));
        return s;
    }, g_small ? 61 : 5);
    for (int n : {1, 8}) {
        bench("dense in T=" + std::to_string(n), (double) (gate.bytes.size() + up.bytes.size()), [&] { dense_in(w, x.on_b, n, hidden, nullptr); });
        bench("dense out T=" + std::to_string(n), (double) down.bytes.size(), [&] { dense_out(w, hidden, n, own, {}, nullptr); });
    }
    release();
}

// ---- the streams ----

std::vector<float> floats(size_t n, double mean, double size, Rng& rng) {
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
void add_output(Values& h, const Values& u, const std::vector<float>& norm, const float* post) {
    double ss = 0;
    for (double v : u) ss += v * v;
    ss = 1 / std::sqrt(ss / kEmbd + (double) kNormEps);
    for (int s = 0; s < kStreams; ++s)
        for (int c = 0; c < kEmbd; ++c) h[(size_t) s * kEmbd + c] += u[c] * ss * norm[c] * post[s];
}
double spread(const Values& v) {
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

void streams_section() {
    Rng rng(4);
    const int T = 5;
    MixOnBoth mix(kMixes, rng), last(kStreams, rng);
    const std::vector<float> norm = floats(kEmbd, 1, 0.2, rng), post_norm = floats(kEmbd, 0.5, 0.2, rng);
    float *sums = alloc<float>((size_t) kRows * kStreamSums), *h = alloc<float>((size_t) T * kStreams * kEmbd), *post = alloc<float>((size_t) T * kStreams);
    float *h1 = alloc<float>((size_t) kStreams * kEmbd), *post1 = alloc<float>(kStreams);
    uint32_t* arrived = alloc<uint32_t>(2 * kRows);
    // the first: embeddings, two of them the other card's
    constexpr int kTokens = 8;
    std::vector<uint16_t> embd((size_t) kTokens * kEmbd);
    std::normal_distribution<double> d(0, 0.05);
    for (uint16_t& e : embd) e = bf16_bits(d(rng));
    const int first = kVocab / 2;
    const std::vector<int32_t> tokens = {first + 3, 11, first, first + 7, 4};
    std::vector<uint32_t> words((size_t) T * kEmbd / 2);
    std::vector<Values> want((size_t) T, Values((size_t) kStreams * kEmbd));
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < kEmbd; ++c) {
            const uint16_t b = tokens[t] >= first ? embd[(size_t) (tokens[t] - first) * kEmbd + c] : bf16_bits(d(rng));
            if (tokens[t] < first) words[((size_t) t * kEmbd + c) / 2] |= (uint32_t) b << (16 * (c & 1));
            for (int s = 0; s < kStreams; ++s) want[t][(size_t) s * kEmbd + c] = bf16_value(b);
        }
    for (int t = 0; t < T; ++t)
        if (tokens[t] < first)
            for (int i = 0; i < kEmbd / 2; ++i) words[(size_t) t * kEmbd / 2 + i] = filled(words[(size_t) t * kEmbd / 2 + i]);
    uint32_t *from = dev(words), *to = alloc<uint32_t>(words.size());
    Update u;
    u.tokens = dev(tokens), u.embd = dev(embd), u.first = first, u.link = {to, from};
    const auto reads = [&](const Mix& m, int mixes, int rows) {
        Read r;
        r.mix = m, r.mixes = mixes, r.norm = dev(norm), r.b = alloc<uint16_t>((size_t) rows * kEmbd), r.q = blank(rows, kEmbd);
        return r;
    };
    std::vector<float> posts((size_t) T * kStreams);
    const auto check = [&](const std::string& name, const Read& r, const MixOnBoth& m) {
        const auto y = host(h, (size_t) T * kStreams * kEmbd);
        const auto b = host(r.b, (size_t) T * kEmbd);
        const auto p = host(post, (size_t) T * kStreams);
        const Fetched q(r.q, T, kEmbd);
        double eh = 0, eb = 0, eq = 0, ep = 0;
        for (int t = 0; t < T; ++t) {
            Values x;
            double take[kStreams];
            m.read(want[t], norm, x, take);
            const double top = spread(want[t]);
            for (int c = 0; c < kStreams * kEmbd; ++c) eh = larger(eh, std::fabs(y[(size_t) t * kStreams * kEmbd + c] - want[t][c]) / top);
            for (int c = 0; c < kEmbd; ++c) {
                eb = larger(eb, std::max(0.0, std::fabs(bf16_value(b[(size_t) t * kEmbd + c]) - x[c]) - std::fabs(x[c]) * 0x1p-8) / spread(x));
                eq = larger(eq, std::fabs(q(t, c) - x[c]) / std::max(q.s[((size_t) t * kEmbd + c) / kUnit], 1e-30f));
            }
            if (m.base.size() == kMixes)
                for (int s = 0; s < kStreams; ++s) ep = larger(ep, std::fabs(p[(size_t) t * kStreams + s] - take[s]));
        }
        posts = p;
        within(eh, 1e-6, name + ": streams"), within(eb, 1e-5, name + ": BF16 rows"), within(eq, 0.501, name + ": int8 rows, in steps"), within(ep, 1e-5, name + ": takes");
        expect(all_zero(host(arrived, 2 * kRows)) && *g_abort == 0, name + ": the counts are empty again");
    };
    const Read r0 = reads(mix.on, kMixes, T);
    streams(h, post, u, r0, T, sums, arrived, g_abort, nullptr);
    check("streams from tokens", r0, mix);
    expect(all_zero(host(from, words.size())), "streams from tokens: the words are empty again");
    const auto left = host(to, words.size());
    bool sent = true;
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < kEmbd / 2; ++i) {
            const size_t e = (size_t) (tokens[t] - first) * kEmbd + 2 * i;
            sent = sent && left[(size_t) t * kEmbd / 2 + i] == (tokens[t] < first ? 0u : filled(embd[e] | (uint32_t) embd[e + 1] << 16));
        }
    expect(sent, "streams from tokens: the other card gets the rows it has not");
    // then an update
    const Output out(T, rng);
    const auto before = host(h, (size_t) T * kStreams * kEmbd);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < kStreams * kEmbd; ++c) want[t][c] = before[(size_t) t * kStreams * kEmbd + c];
        add_output(want[t], out.sum[t], post_norm, posts.data() + (size_t) t * kStreams);
    }
    Update v;
    std::vector<uint32_t> old((size_t) T * kExpertWidth / 4, 7u);
    v.own = dev(out.own), v.link = {nullptr, dev(out.words)}, v.norm = dev(post_norm), v.done = dev(old);
    must(cudaMemcpy(h1, before.data() + (size_t) 3 * kStreams * kEmbd, sizeof(float) * kStreams * kEmbd, cudaMemcpyHostToDevice));
    must(cudaMemcpy(post1, posts.data() + 3 * kStreams, sizeof(float) * kStreams, cudaMemcpyHostToDevice));
    const std::vector<uint32_t> third(out.words.begin() + 3 * kEmbd / 2, out.words.begin() + 4 * kEmbd / 2);
    Update v1 = v;
    v1.own += (size_t) 3 * kEmbd, v1.link.from = dev(third), v1.done = nullptr;
    const Read r1 = reads(mix.on, kMixes, T), alone = reads(mix.on, kMixes, 1);
    streams(h, post, v, r1, T, sums, arrived, g_abort, nullptr);
    streams(h1, post1, v1, alone, 1, sums, arrived, g_abort, nullptr);
    check("streams and an output", r1, mix);
    expect(all_zero(host(v.link.from, out.words.size())) && all_zero(host(v.done, old.size())), "streams and an output: the words are empty again");
    const auto y = host(h, (size_t) T * kStreams * kEmbd), y1 = host(h1, (size_t) kStreams * kEmbd);
    expect(same(y, (size_t) 3 * kStreams * kEmbd, y1, 0, y1.size()) && Fetched(r1.q, T, kEmbd).same_row(3, Fetched(alone.q, 1, kEmbd), 0) &&
               same(host(r1.b, (size_t) T * kEmbd), (size_t) 3 * kEmbd, host(alone.b, kEmbd), 0, kEmbd) && same(host(post, (size_t) T * kStreams), 12, host(post1, 4), 0, 4),
           "streams: a row alone has the same bits");
    // the head's, which adds nothing
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < kStreams * kEmbd; ++c) want[t][c] = y[(size_t) t * kStreams * kEmbd + c];
    const Read r2 = reads(last.on, kStreams, T);
    streams(h, post, {}, r2, T, sums, arrived, g_abort, nullptr);
    check("streams before the head", r2, last);
    Update w = v;
    w.link = {}, w.done = nullptr;
    for (int n : {1, T}) bench("streams T=" + std::to_string(n), (double) mix.fn.size() * 4, [&] { streams(h, post, w, r1, n, sums, arrived, g_abort, nullptr); });
    release();
}

// The rows of a window from the host's memory: those of its slot, of its rows, each part once its word has the window's turn
void feed_check(Rng& rng) {
    constexpr size_t kLayer = (size_t) kRows * kEngramIn, kSlot = kEngramLayers * kLayer;
    const int T = 3, slot = 5 % kFeedSlots;
    uint16_t* rows = nullptr;
    int32_t* valid = nullptr;
    uint32_t* ready = nullptr;
    must(cudaHostAlloc(&rows, kFeedSlots * kSlot * 2, cudaHostAllocMapped));
    must(cudaHostAlloc(&valid, kFeedSlots * kRows * 4, cudaHostAllocMapped));
    must(cudaHostAlloc(&ready, kFeedSlots * 2 * 4, cudaHostAllocMapped));
    for (size_t i = 0; i < kFeedSlots * kSlot; ++i) rows[i] = (uint16_t) rng();
    for (int i = 0; i < kFeedSlots * kRows; ++i) valid[i] = i;
    for (int i = 0; i < kFeedSlots * 2; ++i) ready[i] = i / 2 == slot ? 5 : 1;
    const Place* at = dev(std::vector<Place>{{100, 5}});
    uint16_t* on = alloc<uint16_t>(kSlot);
    int32_t* on_valid = alloc<int32_t>(kRows);
    for (const bool first : {true, false}) {
        engram_fetch({rows, valid, ready}, at, first, T, on, on_valid, g_abort, nullptr);
        const auto got = host(on, kSlot);
        const auto flags = host(on_valid, kRows);
        bool same = true;
        for (int e = 0; e < kEngramLayers; ++e)
            for (int t = 0; t < kRows; ++t)
                for (int c = 0; c < kEngramIn; ++c) {
                    const size_t i = e * kLayer + (size_t) t * kEngramIn + c;
                    same = same && got[i] == (t < T && (e == 0 || !first) ? rows[slot * kSlot + (size_t) (e * T + t) * kEngramIn + c] : 0);
                }
        for (int t = 0; t < kRows; ++t) same = same && flags[t] == (t < T ? slot * kRows + t : 0);
        expect(same, first ? "engram fetch: the first layer's rows" : "engram fetch: the others'");
    }
    for (void* p : {(void*) rows, (void*) valid, (void*) ready}) must(cudaFreeHost(p));
}

void engram_section() {
    Rng rng(5);
    feed_check(rng);
    const int T = 10, picked = 9;
    constexpr int kVectors = kStreams + 1, kHalf = kEmbd / kCards;
    std::vector<uint16_t> rows((size_t) T * kEngramIn);
    std::normal_distribution<double> d(0, 0.4);
    for (uint16_t& r : rows) r = bf16_bits(d(rng));
    std::vector<int32_t> valid((size_t) T, 1);
    valid[4] = 0;
    const std::vector<float> bias = floats((size_t) kVectors * kEmbd, 0, 0.02, rng), row_norm = floats(kEngramIn, 1, 0.2, rng), gain = floats(kEmbd, 0.3, 0.1, rng),
                             gate = floats((size_t) kStreams * kEmbd, 0, 1, rng), scale = floats((size_t) kStreams * kEmbd, 0, 0.1, rng), post_norm = floats(kEmbd, 0.5, 0.2, rng);
    std::vector<uint32_t> both((size_t) T * kVectors * kEmbd / 2);
    uint32_t* kv = alloc<uint32_t>(both.size());
    const auto* on_rows = dev(rows);
    const auto* on_valid = dev(valid);
    EngramWeights w;
    w.kv_bias = dev(bias), w.row_norm = dev(row_norm), w.gate = dev(gate), w.scale = dev(scale), w.gain = dev(gain);
    double worst = 0;
    for (int card = 0; card < kCards; ++card) {
        Units m(kVectors * kHalf, kEngramIn, 0.03, rng);
        w.kv = m.on;
        uint32_t* sent = alloc<uint32_t>(both.size());
        engram_open(w, card, on_rows, on_valid, T, {sent, kv}, nullptr);
        const auto y = host(kv, both.size()), z = host(sent, both.size());
        bool words = true;
        for (int t = 0; t < T; ++t)
            for (int v = 0; v < kVectors; ++v)
                for (int i = card * kHalf / 2; i < (card + 1) * kHalf / 2; ++i) {
                    const size_t at = ((size_t) t * kVectors + v) * kEmbd / 2 + i;
                    words = words && y[at] == z[at] && y[at] != 0;
                    both[at] = y[at];
                }
        expect(words, "engram open, card " + std::to_string(card) + ": both cards have the words");
        for (int t : {0, 4, 9}) {
            Values x(kEngramIn);
            for (int e = 0; e < kEngramRows; ++e) {
                double ss = 0;
                for (int c = 0; c < kEngramWidth; ++c) ss += std::pow(bf16_value(rows[(size_t) t * kEngramIn + e * kEngramWidth + c]), 2);
                ss = valid[t] ? 1 / std::sqrt(ss / kEngramWidth + 0x1p-23) : 0;
                for (int c = 0; c < kEngramWidth; ++c) x[e * kEngramWidth + c] = bf16(bf16_value(rows[(size_t) t * kEngramIn + e * kEngramWidth + c]) * ss * row_norm[e * kEngramWidth + c]);
            }
            for (int r = 0; r < m.rows; r += g_small ? 97 : 11) {
                const int v = r / kHalf, c = card * kHalf + r % kHalf;
                Sum s;
                for (int k = 0; k < kEngramIn; ++k) s.add(m(r, k), x[k]);
                s.add(1, bias[(size_t) v * kEmbd + c]);
                const uint32_t word = ~both[((size_t) t * kVectors + v) * kEmbd / 2 + c / 2];
                const double got = f32_from_f16((uint16_t) (word >> (16 * (c & 1))));
                worst = larger(worst, std::max(0.0, std::fabs(got - s.v) - std::fabs(s.v) * 0x1p-11 - 0x1p-25) / s.size);
            }
        }
        if (card == 0)
            for (int n : {1, 8}) bench("engram open T=" + std::to_string(n), (double) m.bytes.size(), [&] { engram_open(w, card, on_rows, on_valid, n, {sent, kv}, nullptr); });
    }
    within(worst, 1e-6, "engram open");
    must(cudaMemcpy(kv, both.data(), both.size() * 4, cudaMemcpyHostToDevice));
    const std::vector<uint32_t> ninth(both.begin() + (size_t) picked * kVectors * kEmbd / 2, both.end());
    const std::vector<float> start = floats((size_t) T * kStreams * kEmbd, 0, 1, rng), post = floats((size_t) T * kStreams, 1, 0.3, rng);
    const std::vector<float> start1(start.begin() + (size_t) picked * kStreams * kEmbd, start.end()), post1(post.begin() + picked * kStreams, post.end());
    float *h = dev(start), *h1 = dev(start1), *sums = alloc<float>((size_t) kRows * kStreamSums);
    uint32_t* arrived = alloc<uint32_t>(2 * kRows);
    const Output out(T, rng);
    Update u;
    u.own = dev(out.own), u.link = {nullptr, dev(out.words)}, u.norm = dev(post_norm);
    Update u1 = u;
    u1.own += (size_t) picked * kEmbd, u1.link.from = dev(std::vector<uint32_t>(out.words.begin() + picked * kEmbd / 2, out.words.end()));
    engram_add(w, h, dev(post), u, {nullptr, kv}, on_valid, T, sums, arrived, g_abort, nullptr);
    engram_add(w, h1, dev(post1), u1, {nullptr, dev(ninth)}, on_valid + picked, 1, sums, arrived, g_abort, nullptr);
    const auto y = host(h, start.size()), y1 = host(h1, start1.size());
    worst = 0;
    for (int t = 0; t < T; ++t) {
        Values x(start.begin() + (size_t) t * kStreams * kEmbd, start.begin() + (size_t) (t + 1) * kStreams * kEmbd);
        add_output(x, out.sum[t], post_norm, post.data() + (size_t) t * kStreams);
        const auto value = [&](int v, int c) { return (double) f32_from_f16((uint16_t) (~both[((size_t) t * kVectors + v) * kEmbd / 2 + c / 2] >> (16 * (c & 1)))); };
        const auto inverse = [&](const std::function<double(int)>& f) {
            double ss = 0;
            for (int c = 0; c < kEmbd; ++c) ss += f(c) * f(c);
            return 1 / std::sqrt(ss / kEmbd + 0x1p-23);
        };
        const double nv = inverse([&](int c) { return value(kStreams, c); });
        const Values old = x;
        for (int s = 0; s < kStreams && valid[t]; ++s) {
            const double nx = inverse([&](int c) { return old[(size_t) s * kEmbd + c]; }), nk = inverse([&](int c) { return value(s, c); });
            double dot = 0;
            for (int c = 0; c < kEmbd; ++c) dot += old[(size_t) s * kEmbd + c] * nx * value(s, c) * nk * gate[(size_t) s * kEmbd + c];
            dot /= std::sqrt((double) kEmbd);
            const double open = sigmoid(std::copysign(std::sqrt(std::max(std::fabs(dot), 1e-6)), dot));
            for (int c = 0; c < kEmbd; ++c) x[(size_t) s * kEmbd + c] += value(kStreams, c) * nv * gain[c] * (open + scale[(size_t) s * kEmbd + c]);
        }
        const double top = spread(x);
        for (int c = 0; c < kStreams * kEmbd; ++c) worst = larger(worst, std::fabs(y[(size_t) t * kStreams * kEmbd + c] - x[c]) / top);
    }
    within(worst, 3e-6, "engram add");
    expect(same(y, (size_t) picked * kStreams * kEmbd, y1, 0, y1.size()), "engram add: a row alone has the same bits");
    expect(all_zero(host(kv, both.size())) && all_zero(host(arrived, 2 * kRows)) && *g_abort == 0, "engram add: the words are empty again");
    release();
}

// ---- a sliding layer's heads ----

struct Ring {   // on the host, by the same description
    std::vector<WindowTile> tiles;
    Ring() : tiles(kRing / kTileRows) {}
    WindowTile& tile(int p) { return tiles[(size_t) (p % kRing / kTileRows)]; }
    int8_t& code(int p, int c) { return tile(p).keys[c / 32][4 * (p % 8) + c % 32 / 8][c % 8 / 4 * 8 + p % 16 / 8 * 4 + c % 4]; }
    uint8_t& turned(int p, int c) { return tile(p).columns[c / 16][4 * (c % 8) + p % 16 / 4][c % 16 / 8 * 4 + p % 4]; }
    uint16_t& rope(int p, int c) { return tile(p).rope[c / 16][4 * (p % 8) + c % 16 / 4][c % 4 / 2 * 4 + p % 16 / 8 * 2 + c % 2]; }
    float& scale(int p, int c) { return tile(p).scale[c / kKeyGroup][p % 16]; }
};
void turn(double& a, double& b, int p, int i, double theta = kThetaWindow) {
    const double angle = p * std::pow(theta, -i / 32.0), c = std::cos(angle), s = std::sin(angle), x = a;
    a = x * c - b * s, b = x * s + b * c;
}

void window_section() {
    const int heads = g_small ? 2 : 32;
    Rng rng(6);
    Matrix qb(iqt::Q8_0, heads * kHeadDim, kQueryRank, rng);
    Units kb(heads * kLatent, kPlain, 0.06, rng), vb(heads * kHeadDim, kLatent, 0.05, rng);
    const std::vector<float> q_norm = floats(kQueryRank, 1, 0.2, rng), kv_norm = floats(kLatent, 1, 0.2, rng), sinks = floats(heads, 1, 1, rng);
    LatentWeights l;
    l.q_norm = dev(q_norm), l.kv_norm = dev(kv_norm);
    HeadWeights w;
    w.q_b = qb.on, w.k_b = kb.on, w.v_b = vb.on, w.sinks = dev(sinks);
    std::vector<std::vector<Values>> q_rows((size_t) heads);
    for (int h = 0; h < heads; h += heads > 2 ? 13 : 1)
        for (int r = 0; r < kHeadDim; ++r) q_rows[h].push_back(qb.row(h * kHeadDim + r));
    for (const auto& [pos, T] : std::vector<std::pair<int, int>>{{0, 3}, {13, 11}, {506, 9}, {1019, 16}, {5000, 1}}) {
        if (g_small && (pos == 506 || pos == 5000)) continue;
        // what is in the ring: rows of any codes
        Ring ring;
        std::uniform_real_distribution<float> size(0.01f, 0.03f);
        std::normal_distribution<double> d(0, 1);
        for (int p = std::max(0, pos - kRing + kRows); p < pos; ++p) {
            for (int c = 0; c < kLatent; ++c) ring.code(p, c) = (int8_t) ((int) (rng() % 255) - 127), ring.turned(p, c) = (uint8_t) (ring.code(p, c) + 128);
            for (int c = 0; c < kLatent; c += kKeyGroup) ring.scale(p, c) = size(rng);
            for (int c = 0; c < kRope; ++c) ring.rope(p, c) = bf16_bits(d(rng));
        }
        const std::vector<float> q = floats((size_t) T * kQueryRank, 0, 2, rng), kv = floats((size_t) T * kKeyRow, 0, 2, rng), gate = floats((size_t) T * heads * kHeadDim, 0, 1, rng);
        const auto run = [&](int first, int n, WindowTile* on) {
            const Opened o{dev(std::vector<float>(q.begin() + (size_t) first * kQueryRank, q.end())), dev(std::vector<float>(kv.begin() + (size_t) first * kKeyRow, kv.end())),
                           dev(std::vector<float>(gate.begin() + (size_t) first * heads * kHeadDim, gate.end())), nullptr};
            const Act8 out = blank(n, heads * kHeadDim);
            window_heads(l, w, heads, o, dev(std::vector<Place>{{pos + first}}), n, on, out, nullptr);
            return out;
        };
        WindowTile *on = dev(ring.tiles), *step = dev(ring.tiles);
        const Fetched got(run(0, T, on), T, heads * kHeadDim);
        bool alone = true;
        for (int t = 0; t < T; ++t) alone = got.same_row(t, Fetched(run(t, 1, step), 1, heads * kHeadDim), 0) && alone;
        const std::string name = "window at " + std::to_string(pos) + ", T=" + std::to_string(T);
        expect(alone, name + ": the rows one by one have the same bits");
        const Ring before = ring;
        ring.tiles = host(on, ring.tiles.size());
        const auto stepped = host(step, ring.tiles.size());
        expect(std::memcmp(ring.tiles.data(), stepped.data(), stepped.size() * sizeof(WindowTile)) == 0, name + ": and leave the same ring");
        // the rows that entered the ring
        double worst = 0, turned = 0;
        bool kept = true;
        for (int t = 0; t < T; ++t) {
            const float* const x = kv.data() + (size_t) t * kKeyRow;
            double ss = 0;
            for (int c = 0; c < kLatent; ++c) ss += (double) x[c] * x[c];
            ss = 1 / std::sqrt(ss / kLatent + (double) kNormEps);
            for (int c = 0; c < kLatent; ++c) {
                const double s = ring.scale(pos + t, c);
                worst = larger(worst, std::fabs(ring.code(pos + t, c) * s - x[c] * ss * kv_norm[c]) / s);
                kept = kept && ring.turned(pos + t, c) == ring.code(pos + t, c) + 128;
            }
            for (int i = 0; i < kRope / 2; ++i) {
                double a = x[kLatent + 2 * i], b = x[kLatent + 2 * i + 1];
                const double top = std::hypot(a, b);
                turn(a, b, pos + t, i);
                const auto beyond = [&](int c, double want) { return std::fabs(bf16_value(ring.rope(pos + t, c)) - want) - std::fabs(want) * 0x1p-8; };
                turned = larger(turned, std::max({0.0, beyond(2 * i, a), beyond(2 * i + 1, b)}) / top);
            }
        }
        within(worst, 0.501, name + ": the ring's new rows, in steps");
        within(turned, 1e-6, name + ": and their turned values");
        Ring others = before;
        for (int p = std::max(0, pos - kWindow); p < pos && kept; ++p)
            for (int c = 0; c < kLatent; ++c) kept = kept && ring.code(p, c) == others.code(p, c) && ring.scale(p, c) == others.scale(p, c);
        expect(kept, name + ": the ring's other rows stay");
        // the heads
        worst = 0;
        int turned_ties = 0;
        const auto head_error = [&](int t, int h) {   // of the values of row t and head h
            g_ties.start();
            Values x(q.begin() + (size_t) t * kQueryRank, q.begin() + (size_t) (t + 1) * kQueryRank);
            double ss = 0;
            for (double v : x) ss += v * v;
            ss = 1 / std::sqrt(ss / kQueryRank + (double) kNormEps);
            for (int c = 0; c < kQueryRank; ++c) x[c] *= ss * q_norm[c];
            for (int c = 0; c < kQueryRank; c += 32) round8(x.data() + c, 32);
            Values query(kHeadDim);
            for (int r = 0; r < kHeadDim; ++r)
                for (int c = 0; c < kQueryRank; ++c) query[r] += q_rows[h][r][c] * x[c];
            for (int i = 0; i < kRope / 2; ++i) turn(query[kPlain + 2 * i], query[kPlain + 2 * i + 1], pos + t, i);
            for (double& v : query) v = rounded_bf16(v);
            Values taken(kLatent);
            for (int r = 0; r < kLatent; ++r)
                for (int c = 0; c < kPlain; ++c) taken[r] += kb(h * kLatent + r, c) * query[c];
            for (int c = 0; c < kLatent; c += kKeyGroup) round8(taken.data() + c, kKeyGroup);
            const int row = pos + t, from = std::max(0, row - kWindow + 1);
            Values score;
            double top = sinks[h], all = 0;
            for (int p = from; p <= row; ++p) {
                double s = 0;
                for (int c = 0; c < kLatent; ++c) s += taken[c] * ring.code(p, c) * ring.scale(p, c);
                for (int c = 0; c < kRope; ++c) s += query[kPlain + c] * bf16_value(ring.rope(p, c));
                score.push_back(s / 16), top = std::max(top, s / 16);
            }
            for (double& s : score) s = std::exp(s - top), all += s;
            all += std::exp(sinks[h] - top);
            Values latent(kLatent);
            for (int p = from; p <= row; ++p)
                for (int g = 0; g < kKeyGroups; ++g) {
                    const double a = fp16(score[p - from] / all * 64 * ring.scale(p, g * kKeyGroup)) / 64;
                    for (int c = g * kKeyGroup; c < (g + 1) * kKeyGroup; ++c) latent[c] += a * ring.code(p, c);
                }
            for (double& v : latent) v = bf16(v);
            double error = 0;
            for (int r = 0; r < kHeadDim; ++r) {
                double v = 0;
                for (int c = 0; c < kLatent; ++c) v += vb(h * kHeadDim + r, c) * latent[c];
                v *= sigmoid(gate[((size_t) t * heads + h) * kHeadDim + r]);
                const size_t col = (size_t) h * kHeadDim + r;
                error = larger(error, std::fabs(got(t, (int) col) - v) / std::max(got.s[((size_t) t * heads * kHeadDim + col) / kUnit], 1e-30f));
            }
            return error;
        };
        constexpr double kBound = 0.56;   // half a step, and what the FP16 weights and the BF16 latents that are as good as ties add
        for (int t = 0; t < T; t += g_small ? 5 : 2)
            for (int h = 0; h < heads; h += heads > 2 ? 13 : 1) {
                g_ties.other.clear();
                double e = head_error(t, h);
                auto close = g_ties.close;
                std::sort(close.begin(), close.end());
                for (size_t i = 0; i < close.size() && i < 8 && e > kBound; ++i) {
                    g_ties.other.insert(close[i].second);
                    if (const double f = head_error(t, h); f < e) e = f, ++turned_ties;
                    else g_ties.other.erase(close[i].second);
                }
                g_ties.other.clear();
                worst = larger(worst, e);
            }
        within(worst, kBound, name + ": values, in steps of their rounding, " + std::to_string(turned_ties) + " ties taken the other way");
        const auto [least, most] = std::minmax_element(got.q.begin(), got.q.end());
        expect(*least < -100 && *most > 100, name + ": there is something to compare");
    }
    const std::vector<float> q = floats((size_t) 8 * kQueryRank, 0, 2, rng), kv = floats((size_t) 8 * kKeyRow, 0, 2, rng), gate = floats((size_t) 8 * heads * kHeadDim, 0, 1, rng);
    const Opened o{dev(q), dev(kv), dev(gate), nullptr};
    WindowTile* on = alloc<WindowTile>(kRing / kTileRows);
    const Place* at = dev(std::vector<Place>{{3000}});
    const Act8 out = blank(8, heads * kHeadDim);
    for (int n : {1, 8})
        bench("window " + std::to_string(heads) + " heads T=" + std::to_string(n), (double) (qb.bytes.size() + kb.bytes.size() + vb.bytes.size()),
              [&] { window_heads(l, w, heads, o, at, n, on, out, nullptr); });
    release();
}

// ---- a sparse layer ----

/// x = the rows' values over their root mean square, by `norm`.
void norm_row(double* x, int n, const float* norm) {
    double ss = 0;
    for (int c = 0; c < n; ++c) ss += x[c] * x[c];
    ss = 1 / std::sqrt(ss / n + (double) kNormEps);
    for (int c = 0; c < n; ++c) x[c] *= ss * norm[c];
}

void sparse_section() {
    constexpr int kHeads = kHeadsSparse / 2;
    Rng rng(9);
    Matrix qb(iqt::Q8_0, kHeads * kHeadDim, kQueryRank, rng);
    Units kb(kHeads * kLatent, kPlain, 0.06, rng), vb(kHeads * kHeadDim, kLatent, 0.05, rng), index_query(kIndexHeads * kIndexDim, kQueryRank, 0.03, rng);
    Units pool_value(kIndexDim, kIndexDim, 0.08, rng), pool_gate(kIndexDim, kIndexDim, 0.08, rng);
    const std::vector<float> q_norm = floats(kQueryRank, 1, 0.2, rng), kv_norm = floats(kLatent, 1, 0.2, rng), sinks = floats(kHeads, 1, 1, rng), key_norm = floats(kIndexDim, 1, 0.2, rng),
                             pool_norm = floats(kIndexDim, 1, 0.2, rng), proj = floats((size_t) kIndexHeads * kEmbd, 0.01, 0.03, rng), place = floats((size_t) kPool * kIndexDim, 0, 0.5, rng);
    LatentWeights l;
    l.q_norm = dev(q_norm), l.kv_norm = dev(kv_norm);
    HeadWeights w;
    w.q_b = qb.on, w.k_b = kb.on, w.v_b = vb.on, w.sinks = dev(sinks);
    IndexWeights x;
    x.query = index_query.on, x.value = pool_value.on, x.gate = pool_gate.on, x.key_norm = dev(key_norm), x.norm = dev(pool_norm), x.weight = dev(proj), x.place = dev(place);
    std::vector<std::vector<Values>> q_rows((size_t) kHeads);
    for (int h = 0; h < kHeads; h += 5)
        for (int r = 0; r < kHeadDim; ++r) q_rows[h].push_back(qb.row(h * kHeadDim + r));
    const int kPositions = g_small ? 4096 : 40960, kTiles = kPositions / (kPool * 16);
    const auto cache = [&] {
        SparseCache c;
        c.latent = alloc<int8_t>((size_t) kPositions * kLatent), c.scale = alloc<uint16_t>((size_t) kPositions * kKeyGroups), c.rope = alloc<uint16_t>((size_t) kPositions * kRope);
        c.pools = alloc<PoolTile>(kTiles), c.tail = alloc<float>((size_t) kTail * 2 * kIndexDim);
        return c;
    };
    const auto work = [&](int T) {
        SparseWork k;
        k.codes = alloc<int8_t>((size_t) T * kHeads * kLatent), k.scale = alloc<float>((size_t) T * kHeads * kKeyGroups), k.turned = alloc<uint16_t>((size_t) T * kHeads * kRope);
        k.index = alloc<int8_t>((size_t) T * kIndexHeads * kIndexDim), k.index_scale = alloc<float>((size_t) T * kIndexHeads * kIndexDim / 32), k.index_weight = alloc<float>((size_t) T * kIndexHeads);
        k.pools = kPositions / kPool, k.scores = alloc<float>((size_t) T * k.pools), k.picked = alloc<int32_t>((size_t) T * (kPools + 1));
        k.means = alloc<uint16_t>((size_t) T * kSparseParts * kHeads * kLatent), k.parts = alloc<float>((size_t) T * kSparseParts * kHeads * 2);
        return k;
    };
    const auto pool_code = [](const std::vector<PoolTile>& t, int n, int c) { return (double) t[(size_t) n / 16].keys[c / 32][4 * (n % 8) + c % 32 / 8][c % 8 / 4 * 8 + n % 16 / 8 * 4 + c % 4] * t[(size_t) n / 16].scale[c / 64][n % 16]; };
    // rows of any codes before the window, the same for every case
    std::vector<int8_t> latent((size_t) kPositions * kLatent);
    std::vector<uint16_t> scale((size_t) kPositions * kKeyGroups), rope((size_t) kPositions * kRope);
    std::vector<PoolTile> pools((size_t) kTiles);
    std::uniform_real_distribution<float> size(0.01f, 0.03f);
    std::normal_distribution<double> d(0, 1);
    for (int8_t& v : latent) v = (int8_t) ((int) (rng() % 255) - 127);
    for (uint16_t& v : scale) v = f16_from_f32(size(rng));
    for (uint16_t& v : rope) v = bf16_bits(d(rng));
    for (PoolTile& t : pools) {
        for (auto& a : t.keys) for (auto& b : a) for (int8_t& v : b) v = (int8_t) ((int) (rng() % 255) - 127);
        for (auto& a : t.scale) for (float& v : a) v = size(rng);
    }
    const std::vector<std::pair<int, int>> cases = g_small ? std::vector<std::pair<int, int>>{{0, 3}, {70, 11}, {2045, 9}, {3500, 5}}
                                                           : std::vector<std::pair<int, int>>{{0, 3}, {13, 16}, {2045, 9}, {2100, 5}, {9001, 8}, {40000, 16}, {33333, 1}};
    for (const auto& [pos, T] : cases) {
        const std::string name = "sparse at " + std::to_string(pos) + ", T=" + std::to_string(T);
        const std::vector<float> q = floats((size_t) T * kQueryRank, 0, 2, rng), kv = floats((size_t) T * kKeyRow, 0, 2, rng), gate = floats((size_t) T * kHeads * kHeadDim, 0, 1, rng),
                                 key = floats((size_t) T * kIndexDim, 0, 2, rng), tail = floats((size_t) kTail * 2 * kIndexDim, 0, 1, rng);
        const Rows rows(T, kEmbd, rng);
        const auto start = [&] {
            const SparseCache c = cache();
            must(cudaMemcpy(c.latent, latent.data(), latent.size(), cudaMemcpyHostToDevice)), must(cudaMemcpy(c.scale, scale.data(), scale.size() * 2, cudaMemcpyHostToDevice));
            must(cudaMemcpy(c.rope, rope.data(), rope.size() * 2, cudaMemcpyHostToDevice)), must(cudaMemcpy(c.pools, pools.data(), pools.size() * sizeof(PoolTile), cudaMemcpyHostToDevice));
            must(cudaMemcpy(c.tail, tail.data(), tail.size() * 4, cudaMemcpyHostToDevice));
            return c;
        };
        const auto run = [&](int first, int n, const SparseCache& c, const SparseWork& k) {
            const Opened o{dev(std::vector<float>(q.begin() + (size_t) first * kQueryRank, q.end())), dev(std::vector<float>(kv.begin() + (size_t) first * kKeyRow, kv.end())), nullptr,
                           dev(std::vector<float>(key.begin() + (size_t) first * kIndexDim, key.end()))};
            const Place* at = dev(std::vector<Place>{{pos + first}});
            const Act8 out = blank(n, kHeads * kHeadDim);
            sparse_open(l, w, x, kHeads, o, rows.on_b + (size_t) first * kEmbd, at, n, c, k, nullptr);
            sparse_score(at, n, c, k, nullptr);
            sparse_pick(at, n, k, nullptr);
            sparse_heads(kHeads, at, n, c, k, nullptr);
            sparse_values(w, kHeads, dev(std::vector<float>(gate.begin() + (size_t) first * kHeads * kHeadDim, gate.end())), n, k, out, nullptr);
            return out;
        };
        const size_t kept = g_memory.size();
        const SparseCache c = start(), one = start();
        const SparseWork k = work(T), k1 = work(1);
        const Fetched got(run(0, T, c, k), T, kHeads * kHeadDim);
        bool alone = true;
        for (int t = 0; t < T; ++t) alone = got.same_row(t, Fetched(run(t, 1, one, k1), 1, kHeads * kHeadDim), 0) && alone;
        expect(alone, name + ": the rows one by one have the same bits");
        const auto latents = host(c.latent, latent.size());
        const auto scales = host(c.scale, scale.size()), ropes = host(c.rope, rope.size());
        const auto keys = host(c.pools, pools.size());
        const auto tails = host(c.tail, tail.size());
        expect(latents == host(one.latent, latent.size()) && scales == host(one.scale, scale.size()) && ropes == host(one.rope, rope.size()) && tails == host(one.tail, tail.size()) &&
                   std::memcmp(keys.data(), host(one.pools, pools.size()).data(), keys.size() * sizeof(PoolTile)) == 0,
               name + ": and leave the same cache");
        // the cache's new rows, and that the others stay
        bool same_rows = std::memcmp(latents.data(), latent.data(), (size_t) pos * kLatent) == 0 && same(latents, (size_t) (pos + T) * kLatent, latent, (size_t) (pos + T) * kLatent, latent.size() - (size_t) (pos + T) * kLatent) &&
                         same(scales, 0, scale, 0, (size_t) pos * kKeyGroups) && same(ropes, 0, rope, 0, (size_t) pos * kRope);
        double worst = 0, turned = 0;
        const auto beyond = [](double have, double want) { return std::fabs(have - want) - std::fabs(want) * 0x1p-8; };
        for (int t = 0; t < T; ++t) {
            Values v(kv.begin() + (size_t) t * kKeyRow, kv.begin() + (size_t) (t + 1) * kKeyRow);
            norm_row(v.data(), kLatent, kv_norm.data());
            for (int j = 0; j < kLatent; ++j) {
                const double s = f32_from_f16(scales[(size_t) (pos + t) * kKeyGroups + j / kKeyGroup]);
                worst = larger(worst, std::fabs(latents[(size_t) (pos + t) * kLatent + j] * s - v[j]) / s);
            }
            for (int i = 0; i < kRope / 2; ++i) {
                double a = v[kLatent + 2 * i], b = v[kLatent + 2 * i + 1];
                const double top = std::hypot(a, b);
                turn(a, b, pos + t, i, kThetaSparse);
                const uint16_t* const have = ropes.data() + (size_t) (pos + t) * kRope + 2 * i;
                turned = larger(turned, std::max({0.0, beyond(bf16_value(have[0]), a), beyond(bf16_value(have[1]), b)}) / top);
            }
        }
        expect(same_rows, name + ": the cache's other rows stay");
        within(worst, 0.501, name + ": the cache's new rows, in steps"), within(turned, 1e-6, name + ": and their turned values");
        // values and gates of the rows, then the pools they complete
        std::vector<Values> own((size_t) T, Values(2 * kIndexDim));
        worst = 0;
        for (int t = 0; t < T; ++t) {
            Values v(key.begin() + (size_t) t * kIndexDim, key.begin() + (size_t) (t + 1) * kIndexDim);
            norm_row(v.data(), kIndexDim, key_norm.data());
            for (double& y : v) y = bf16(y);
            for (int r = 0; r < kIndexDim; ++r) {
                own[t][kIndexDim + r] = place[(size_t) ((pos + t) % kPool) * kIndexDim + r];
                for (int j = 0; j < kIndexDim; ++j) own[t][r] += pool_value(r, j) * v[j], own[t][kIndexDim + r] += pool_gate(r, j) * v[j];
            }
            if (t >= T - kTail)
                for (int r = 0; r < 2 * kIndexDim; ++r) worst = larger(worst, std::fabs(tails[(size_t) ((pos + t) % kTail) * 2 * kIndexDim + r] - own[t][r]));
        }
        within(worst, 1e-5, name + ": the rows' values and gates");
        double ek = 0;
        for (int n = pos / kPool; n < (pos + T) / kPool; ++n) {
            Values v((size_t) kIndexDim);
            for (int r = 0; r < kIndexDim; ++r) {
                double all = 0;
                for (int j = 0; j < kPool; ++j) {
                    const int p = n * kPool + j;
                    const auto of = [&](int half) { return p >= pos ? own[p - pos][half * kIndexDim + r] : (double) tail[(size_t) (p % kTail) * 2 * kIndexDim + half * kIndexDim + r]; };
                    all += std::exp(of(1)), v[r] += std::exp(of(1)) * of(0);
                }
                v[r] /= all;
            }
            norm_row(v.data(), kIndexDim, pool_norm.data());
            for (int i = 0; i < 32; ++i) turn(v[64 + 2 * i], v[65 + 2 * i], n * kPool, i, kThetaSparse);
            for (int j = 0; j < kIndexDim; ++j) ek = larger(ek, std::fabs(pool_code(keys, n, j) - v[j]) / keys[(size_t) n / 16].scale[j / 64][n % 16]);
        }
        within(ek, 0.501, name + ": the new pools' keys, in steps");
        // the indexer's queries, scores and picks
        const auto iq = host(k.index, (size_t) T * kIndexHeads * kIndexDim);
        const auto is = host(k.index_scale, (size_t) T * kIndexHeads * kIndexDim / 32), iw = host(k.index_weight, (size_t) T * kIndexHeads), scores = host(k.scores, (size_t) T * k.pools);
        const auto picked = host(k.picked, (size_t) T * (kPools + 1));
        double eq = 0, ew = 0, es = 0;
        bool picks = true;
        for (int t = 0; t < T; ++t) {
            Values v(q.begin() + (size_t) t * kQueryRank, q.begin() + (size_t) (t + 1) * kQueryRank);
            norm_row(v.data(), kQueryRank, q_norm.data());
            for (double& y : v) y = bf16(y);
            for (int h = 0; h < kIndexHeads; h += t % 5 ? 7 : 1) {
                Values y((size_t) kIndexDim);
                for (int r = 0; r < kIndexDim; ++r)
                    for (int j = 0; j < kQueryRank; ++j) y[r] += index_query(h * kIndexDim + r, j) * v[j];
                for (int i = 0; i < 32; ++i) turn(y[64 + 2 * i], y[65 + 2 * i], pos + t, i, kThetaSparse);
                for (int r = 0; r < kIndexDim; ++r) {
                    const double s = is[((size_t) t * kIndexHeads + h) * 4 + r / 32];
                    eq = larger(eq, std::fabs(iq[((size_t) t * kIndexHeads + h) * kIndexDim + r] * s - y[r]) / s);
                }
                Sum s;
                for (int j = 0; j < kEmbd; ++j) s.add(proj[(size_t) h * kEmbd + j] / std::sqrt(2048.0), rows.wide(t, j));
                ew = larger(ew, s.error(iw[(size_t) t * kIndexHeads + h]));
            }
            const int before = (pos + t) / kPool;
            for (int n = 0; n < before; n += g_small || before < 600 ? 1 : 37) {
                Sum s;
                for (int h = 0; h < kIndexHeads; ++h) {
                    Sum dot;
                    for (int j = 0; j < kIndexDim; ++j) dot.add(pool_code(keys, n, j), iq[((size_t) t * kIndexHeads + h) * kIndexDim + j] * (double) is[((size_t) t * kIndexHeads + h) * 4 + j / 32]);
                    const double weight = iw[(size_t) t * kIndexHeads + h];
                    s.v += weight * std::max(dot.v, 0.0), s.size += std::fabs(weight) * dot.size;
                }
                es = larger(es, s.error(scores[(size_t) t * k.pools + n]));
            }
            std::vector<int> order((size_t) before);
            for (int n = 0; n < before; ++n) order[n] = n;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[(size_t) t * k.pools + a] > scores[(size_t) t * k.pools + b]; });
            order.resize((size_t) std::min(before, kPools - 1));
            std::sort(order.begin(), order.end());
            order.push_back(before);
            const int32_t* const have = picked.data() + (size_t) t * (kPools + 1);
            picks = picks && have[0] == (int) order.size() && std::equal(order.begin(), order.end(), have + 1);
        }
        within(eq, 0.51, name + ": the indexer's queries, in steps"), within(ew, 1e-6, name + ": its weights"), within(es, 1e-6, name + ": the pools' scores");
        expect(picks, name + ": the best pools, ascending, and the row's own");
        // the values
        worst = 0;
        double squares = 0, all_squares = 0;
        int ties = 0, compared = 0;
        const auto head_error = [&](int t, int h) {
            g_ties.start();
            Values y(q.begin() + (size_t) t * kQueryRank, q.begin() + (size_t) (t + 1) * kQueryRank);
            norm_row(y.data(), kQueryRank, q_norm.data());
            for (int j = 0; j < kQueryRank; j += 32) round8(y.data() + j, 32);
            Values query(kHeadDim);
            for (int r = 0; r < kHeadDim; ++r)
                for (int j = 0; j < kQueryRank; ++j) query[r] += q_rows[h][r][j] * y[j];
            for (int i = 0; i < kRope / 2; ++i) turn(query[kPlain + 2 * i], query[kPlain + 2 * i + 1], pos + t, i, kThetaSparse);
            for (double& v : query) v = rounded_bf16(v);
            Values taken(kLatent);
            for (int r = 0; r < kLatent; ++r)
                for (int j = 0; j < kPlain; ++j) taken[r] += kb(h * kLatent + r, j) * query[j];
            for (int j = 0; j < kLatent; j += kKeyGroup) round8(taken.data() + j, kKeyGroup);
            const int32_t* const have = picked.data() + (size_t) t * (kPools + 1);
            std::vector<int> at;
            std::vector<double> score;
            double top = sinks[h], all = 0;
            for (int n = 0; n < have[0] * kPool; ++n) {
                const int p = have[1 + n / kPool] * kPool + n % kPool;
                if (p > pos + t) continue;
                double s = 0;
                for (int j = 0; j < kLatent; ++j) s += taken[j] * latents[(size_t) p * kLatent + j] * f32_from_f16(scales[(size_t) p * kKeyGroups + j / kKeyGroup]);
                for (int j = 0; j < kRope; ++j) s += query[kPlain + j] * bf16_value(ropes[(size_t) p * kRope + j]);
                at.push_back(p), score.push_back(s / 16), top = std::max(top, s / 16);
            }
            for (double& s : score) s = std::exp(s - top), all += s;
            all += std::exp(sinks[h] - top);
            Values mean(kLatent);
            for (size_t i = 0; i < at.size(); ++i)
                for (int j = 0; j < kLatent; ++j) mean[j] += score[i] / all * latents[(size_t) at[i] * kLatent + j] * f32_from_f16(scales[(size_t) at[i] * kKeyGroups + j / kKeyGroup]);
            for (double& v : mean) v = bf16(v);
            double error = 0;
            squares = 0;
            for (int r = 0; r < kHeadDim; ++r) {
                double v = 0;
                for (int j = 0; j < kLatent; ++j) v += vb(h * kHeadDim + r, j) * mean[j];
                const size_t col = (size_t) h * kHeadDim + r;
                v *= sigmoid(gate[(size_t) t * kHeads * kHeadDim + col]);
                const double e = std::fabs(got(t, (int) col) - v) / std::max(got.s[((size_t) t * kHeads * kHeadDim + col) / kUnit], 1e-30f);
                error = larger(error, e), squares += e * e;
            }
            return error;
        };
        // A part's means are FP16 and their sum BF16: some values fall on the other side of a BF16 tie, which adds a tenth of a step
        constexpr double kBound = 0.9;
        for (int t = 0; t < T; t += 4)
            for (int h = 0; h < kHeads; h += g_small ? 10 : 5) {
                g_ties.other.clear();
                double e = head_error(t, h);
                auto close = g_ties.close;
                std::sort(close.begin(), close.end());
                for (size_t i = 0; i < close.size() && i < 8 && e > kBound; ++i) {
                    g_ties.other.insert(close[i].second);
                    const double old = squares, f = head_error(t, h);
                    if (f < e) e = f, ++ties;
                    else squares = old;
                    if (f > e) g_ties.other.erase(close[i].second);
                }
                g_ties.other.clear();
                worst = larger(worst, e), all_squares += squares, compared += kHeadDim;
            }
        within(worst, kBound, name + ": values, in steps of their rounding, " + std::to_string(ties) + " ties taken the other way");
        within(std::sqrt(all_squares / compared), 0.31, name + ": their root mean square, 0.289 at the best");
        const auto [least, most] = std::minmax_element(got.q.begin(), got.q.end());
        expect(*least < -100 && *most > 100, name + ": there is something to compare");
        if (pos > 9000 && T >= 8)
            for (int n : {1, 8}) {
                const Opened o{dev(q), dev(kv), nullptr, dev(key)};
                const Place* at = dev(std::vector<Place>{{pos}});
                const Act8 out = blank(n, kHeads * kHeadDim);
                const float* g = dev(gate);
                const std::string end = " at " + std::to_string(pos) + " T=" + std::to_string(n);
                bench("sparse open" + end, (double) (qb.bytes.size() + kb.bytes.size() + index_query.bytes.size()), [&] { sparse_open(l, w, x, kHeads, o, rows.on_b, at, n, c, k, nullptr); });
                bench("sparse score" + end, pos / kPool * 136.0, [&] { sparse_score(at, n, c, k, nullptr); });
                bench("sparse pick" + end, 0, [&] { sparse_pick(at, n, k, nullptr); });
                bench("sparse heads" + end, (double) n * kPicked * (kLatent + 2 * kKeyGroups + 2 * kRope), [&] { sparse_heads(kHeads, at, n, c, k, nullptr); });
                bench("sparse values" + end, (double) vb.bytes.size(), [&] { sparse_values(w, kHeads, g, n, k, out, nullptr); });
            }
        while (g_memory.size() > kept) must(cudaFree(g_memory.back())), g_memory.pop_back();
    }
    release();
}

// ---- the experts ----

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
        }
        on = {p, type};
    }
    double value(int i, int cols, int r, int c) const { return iqt::value(type, bytes[(size_t) i].data() + ((size_t) (r / 16) * (cols / 256) + c / 256) * iqt::tile_size(type), r % 16, c % 256); }
};
struct Expert {   // work memory for T rows
    ExpertWork k;
    explicit Expert(int T) {
        const size_t words = (size_t) T * kCards * kLatentWords;
        k.scores = alloc<float>((size_t) T * kExperts);
        k.input = alloc<uint32_t>(words);
        k.input_link = {alloc<uint32_t>(words), k.input};
        k.shared = blank(T, kFfShare);
        k.plan = alloc<Plan>(1);
        k.hidden = blank(kRows * kUsed * kPass, kFfShare);
        k.sum = alloc<float>((size_t) T * kExpertWidth / 2);
        k.sum_link = {alloc<uint32_t>((size_t) T * kExpertWidth / 4), alloc<uint32_t>((size_t) T * kExpertWidth / 4)};
    }
};
constexpr int kHalf = kExpertWidth / 2, kCodes = kHalf / 4;
double input_value(const std::vector<uint32_t>& w, int t, int half, int c) {
    const size_t at = ((size_t) t * kCards + half) * kLatentWords;
    const int8_t code = (int8_t) ((w[at + c / 4] ^ 0x80808080u) >> (8 * (c % 4)));
    return (double) code * std::bit_cast<float>(w[at + kCodes + c / 32] & ~1u);
}

void experts_section() {
    Rng rng(7);
    const int T = 11, card = 1, picked = 9;
    Units router(kExperts, kEmbd, 0.02, rng), down(kHalf, kEmbd, 0.02, rng), up(kEmbd, kHalf, 0.02, rng);
    Matrix shared_in(iqt::Q8_0, 2 * kFfShare, kEmbd, rng), shared_out(iqt::Q8_0, kEmbd, kFfShare, rng);
    const std::vector<float> bias = floats(kExperts, 0, 0.05, rng);
    Rows x(T, kEmbd, rng);
    ExpertWeights w;
    w.router = router.on, w.bias = dev(bias), w.down = down.on, w.up = up.on, w.shared_in = shared_in.on, w.shared_out = shared_out.on;
    const Expert all(T), one(1);
    experts_open(w, card, x.on_b, x.on, T, all.k, nullptr);
    experts_open(w, card, x.on_b + (size_t) picked * kEmbd, x.from(picked), 1, one.k, nullptr);
    const size_t row_words = kCards * kLatentWords;
    auto input = host(all.k.input, T * row_words);
    {
        const auto scores = host(all.k.scores, (size_t) T * kExperts), scores1 = host(one.k.scores, kExperts);
        const auto sent = host(all.k.input_link.to, T * row_words), input1 = host(one.k.input, row_words);
        const Fetched shared(all.k.shared, T, kFfShare), shared1(one.k.shared, 1, kFfShare);
        double es = 0, ei = 0, eh = 0;
        for (int t : {0, 7, 10}) {
            for (int r = 0; r < kExperts; r += g_small ? 7 : 1) {
                Sum s;
                for (int c = 0; c < kEmbd; ++c) s.add(router(r, c), x.wide(t, c));
                es = larger(es, s.error(scores[(size_t) t * kExperts + r]));
            }
            for (int r = 0; r < kHalf; r += g_small ? 7 : 1) {
                Sum s;
                for (int c = 0; c < kEmbd; ++c) s.add(down(r, c), x.wide(t, c));
                const float step = std::bit_cast<float>(input[(size_t) t * row_words + card * kLatentWords + kCodes + r / 32] & ~1u);
                ei = larger(ei, std::fabs(input_value(input, t, card, r) - s.v) / step);
            }
            for (int r = 0; r < kFfShare; r += g_small ? 31 : 5) {
                const int tile = r / 16;
                const Values g = shared_in.row(2 * tile * 16 + r % 16), u = shared_in.row((2 * tile + 1) * 16 + r % 16);
                double a = 0, b = 0;
                for (int c = 0; c < kEmbd; ++c) a += g[c] * x.code(t, c), b += u[c] * x.code(t, c);
                eh = larger(eh, std::fabs(shared(t, r) - silu(a) * b) / std::max(shared.s[((size_t) t * kFfShare + r) / 32], 1e-30f));
            }
        }
        within(es, 1e-6, "experts open: scores"), within(ei, 0.501, "experts open: input, in steps"), within(eh, 0.501, "experts open: shared expert, in steps");
        bool words = true;
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < kLatentWords; ++i) {
                const size_t mine = (size_t) t * row_words + card * kLatentWords + i, theirs = (size_t) t * row_words + (1 - card) * kLatentWords + i;
                words = words && sent[mine] == input[mine] && input[mine] != 0 && sent[theirs] == 0 && input[theirs] == 0;
            }
        expect(words, "experts open: the other card gets the card's half");
        expect(same(scores, (size_t) picked * kExperts, scores1, 0, kExperts) && same(input, picked * row_words, input1, 0, row_words) && shared.same_row(picked, shared1, 0),
               "experts open: a row alone has the same bits");
    }
    // the choice, from scores with ties
    std::vector<float> scores = floats((size_t) T * kExperts, -2, 1.5, rng), even((size_t) kExperts, 0.0f);
    for (int e = 0; e < kExperts; ++e) scores[(size_t) 2 * kExperts + e] = -1.0f - (float) (e % 40 != 7);   // only 13 lead, the others tie
    const auto choose = [&](const std::vector<float>& s, const std::vector<float>& b, int rows, const Expert& on) {
        must(cudaMemcpy(on.k.scores, s.data(), (size_t) rows * kExperts * 4, cudaMemcpyHostToDevice));
        experts_choose(dev(b), rows, on.k, nullptr);
        return host(on.k.plan, 1)[0];
    };
    const auto check_plan = [&](const std::string& name, const Plan& plan, const std::vector<float>& s, const std::vector<float>& b, int rows) {
        bool ok = plan.groups > 0 && plan.groups <= rows * kUsed;
        double worst = 0;
        std::vector<std::set<int>> got((size_t) rows);
        for (int g = 0; g < plan.groups && ok; ++g) {
            ok = ok && (g == 0 || plan.expert[g] >= plan.expert[g - 1]) && plan.row[g][0] >= 0;
            for (int i = 0; i < kPass; ++i)
                if (const int t = plan.row[g][i]; t >= 0) ok = ok && t < rows && plan.entry[g][t] == i && got[t].insert(plan.expert[g]).second;
        }
        for (int t = 0; t < rows && ok; ++t) {
            std::vector<int> order((size_t) kExperts);
            for (int e = 0; e < kExperts; ++e) order[e] = e;
            const auto p = [&](int e) { return sigmoid(s[(size_t) t * kExperts + e]); };
            std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return p(i) + b[i] > p(j) + b[j]; });
            double sum = 0;
            for (int i = 0; i < kUsed; ++i) ok = ok && got[t].count(order[i]), sum += p(order[i]);
            ok = ok && got[t].size() == kUsed;
            for (int g = 0; g < plan.groups; ++g)
                if (const int i = plan.entry[g][t]; i >= 0) worst = larger(worst, std::fabs(plan.weight[g][i] - p(plan.expert[g]) / sum * kExpertScale));
        }
        expect(ok, name + ": the likeliest, in order, each row once");
        within(worst, 1e-5, name + ": weights");
    };
    const Plan ties = choose(std::vector<float>(scores.begin() + 2 * kExperts, scores.begin() + 3 * kExperts), even, 1, one);
    check_plan("experts choose, ties", ties, std::vector<float>(scores.begin() + 2 * kExperts, scores.begin() + 3 * kExperts), even, 1);
    std::copy_n(floats(kExperts, -2, 1.5, rng).begin(), kExperts, scores.begin() + 2 * kExperts);
    check_plan("experts choose", choose(scores, bias, T, all), scores, bias, T);
    // few experts, so that their groups pass kPass rows
    std::vector<int> pool = {0, 3, 31, 32, 77, 100, 101, 102, 200, 255, 256, 300, 333, 400, 401, 480, 500, 510, 511};
    std::vector<float> few = bias;
    for (int e = 0; e < kExperts; ++e)
        if (std::find(pool.begin(), pool.end(), e) == pool.end()) few[e] = -5.0f;
    const Plan plan = choose(scores, few, T, all);
    check_plan("experts choose, few of them", plan, scores, few, T);
    const Plan plan1 = choose(std::vector<float>(scores.begin() + (size_t) picked * kExperts, scores.begin() + (size_t) (picked + 1) * kExperts), few, 1, one);
    // the other card's half of the input
    std::normal_distribution<double> d(0, 1);
    for (int t = 0; t < T; ++t)
        for (int u = 0; u < kHalf / 32; ++u) {
            Values v(32);
            for (double& y : v) y = d(rng);
            const double s = scale_of(std::fabs(*std::max_element(v.begin(), v.end(), [](double a, double b) { return std::fabs(a) < std::fabs(b); })));
            const size_t at = (size_t) t * row_words + (1 - card) * kLatentWords;
            for (int i = 0; i < 32; ++i) input[at + (u * 32 + i) / 4] |= (uint32_t) ((int) std::nearbyint(v[i] / s) & 255) << (8 * (i % 4));
            for (int i = 0; i < 8; ++i) input[at + u * 8 + i] ^= 0x80808080u;
            input[at + kCodes + u] = std::bit_cast<uint32_t>((float) s) | 1u;
        }
    for (const int type : {iqt::Q1_0, iqt::IQ2_XXS, iqt::IQ2_XS, iqt::IQ2_S, iqt::IQ3_XXS}) {
        if (g_small && type != iqt::Q1_0 && type != iqt::IQ2_XXS) continue;
        const std::string name = "experts " + std::to_string(type);
        const Pool in(type, 2 * kFfShare, kExpertWidth, pool, rng), out(type, kExpertWidth, kFfShare, pool, rng);
        must(cudaMemcpy(all.k.input, input.data(), input.size() * 4, cudaMemcpyHostToDevice));
        must(cudaMemcpy(one.k.input, input.data() + picked * row_words, row_words * 4, cudaMemcpyHostToDevice));
        experts_in(in.on, T, all.k, g_abort, nullptr);
        experts_in(in.on, 1, one.k, g_abort, nullptr);
        const Fetched hidden(all.k.hidden, plan.groups * kPass, kFfShare), hidden1(one.k.hidden, plan1.groups * kPass, kFfShare);
        double worst = 0;
        bool alone = true;
        for (int g = 0; g < plan.groups; ++g) {
            const int e = (int) (std::find(pool.begin(), pool.end(), plan.expert[g]) - pool.begin());
            for (int i = 0; i < kPass; ++i) {
                const int t = plan.row[g][i];
                if (t == picked)
                    for (int o = 0; o < plan1.groups; ++o)
                        if (plan1.expert[o] == plan.expert[g]) alone = alone && hidden.same_row(g * kPass + i, hidden1, o * kPass);
                if (t < 0 || (g + i) % (g_small ? 23 : 5)) continue;
                for (int r = 0; r < kFfShare; r += g_small ? 101 : 37) {
                    double a = 0, b = 0;
                    for (int c = 0; c < kExpertWidth; ++c) {
                        const double v = input_value(input, t, c / kHalf, c % kHalf);
                        a += in.value(e, kExpertWidth, r / 16 * 32 + r % 16, c) * v, b += in.value(e, kExpertWidth, r / 16 * 32 + 16 + r % 16, c) * v;
                    }
                    const double want = std::min(silu(a), 10.0) * std::clamp(b, -10.0, 10.0);
                    worst = larger(worst, std::fabs(hidden(g * kPass + i, r) - want) / std::max(hidden.s[((size_t) (g * kPass + i) * kFfShare + r) / 32], 1e-30f));
                }
            }
        }
        within(worst, 0.501, name + " in, in steps");
        expect(alone, name + " in: a row alone has the same bits");
        experts_out(out.on, card, T, all.k, nullptr);
        experts_out(out.on, card, 1, one.k, nullptr);
        const auto sum = host(all.k.sum, (size_t) T * kHalf), sum1 = host(one.k.sum, kHalf);
        const auto sent = host(all.k.sum_link.to, (size_t) T * kHalf / 2), sent1 = host(one.k.sum_link.to, kHalf / 2);
        worst = 0;
        for (int t = 0; t < T; t += 3)
            for (int r = 0; r < kExpertWidth; r += g_small ? 211 : 41) {
                Sum s;
                for (int g = 0; g < plan.groups; ++g) {
                    const int i = plan.entry[g][t], e = (int) (std::find(pool.begin(), pool.end(), plan.expert[g]) - pool.begin());
                    if (i < 0) continue;
                    for (int c = 0; c < kFfShare; ++c) s.add(out.value(e, kFfShare, r, c) * plan.weight[g][i], hidden(g * kPass + i, c));
                }
                const int at = r % kHalf;
                const double got = r / kHalf == card ? sum[(size_t) t * kHalf + at] : f32_from_f16((uint16_t) (~sent[((size_t) t * kHalf + at) / 2] >> (16 * (at & 1))));
                worst = larger(worst, std::max(0.0, std::fabs(got - s.v) - (r / kHalf == card ? 0 : std::fabs(s.v) * 0x1p-11 + 0x1p-25)) / s.size);
            }
        within(worst, 1e-6, name + " out");
        expect(same(sum, (size_t) picked * kHalf, sum1, 0, kHalf) && same(sent, (size_t) picked * kHalf / 2, sent1, 0, kHalf / 2), name + " out: a row alone has the same bits");
        bool empty = true;
        const auto after = host(all.k.input, input.size());
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < kLatentWords; ++i) empty = empty && after[(size_t) t * row_words + (1 - card) * kLatentWords + i] == 0;
        expect(empty, name + " out: the other card's words are empty again");
        ExpertWork free = one.k;   // nothing emptied, nothing sent
        free.input_link = free.sum_link = {};
        must(cudaMemcpy(one.k.input, input.data() + picked * row_words, row_words * 4, cudaMemcpyHostToDevice));
        bench(name + " in T=1", (double) in.one * kUsed, [&] { experts_in(in.on, 1, free, g_abort, nullptr); });
        bench(name + " out T=1", (double) out.one * kUsed, [&] { experts_out(out.on, card, 1, free, nullptr); });
        for (void* p : {(void*) in.on.w, (void*) out.on.w}) must(cudaFree(p)), g_memory.erase(std::find(g_memory.begin(), g_memory.end(), p));
    }
    // the way back, with the other card's part of the half
    const auto sum = host(all.k.sum, (size_t) T * kHalf);
    const Fetched shared(all.k.shared, T, kFfShare);
    std::vector<uint32_t> part((size_t) T * kHalf / 2);
    std::vector<Values> whole((size_t) T, Values(kHalf));
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < kHalf; c += 2) {
            const double a = fp16(0.02 * d(rng)), b = fp16(0.02 * d(rng));
            part[((size_t) t * kHalf + c) / 2] = filled(pair(a, b));
            whole[t][c] = bf16((float) (sum[(size_t) t * kHalf + c] + a)), whole[t][c + 1] = bf16((float) (sum[(size_t) t * kHalf + c + 1] + b));
        }
    must(cudaMemcpy(all.k.sum_link.from, part.data(), part.size() * 4, cudaMemcpyHostToDevice));
    must(cudaMemcpy(one.k.sum_link.from, part.data() + (size_t) picked * kHalf / 2, kHalf * 2, cudaMemcpyHostToDevice));
    uint16_t *own = alloc<uint16_t>((size_t) T * kEmbd), *alone = alloc<uint16_t>(kEmbd);
    uint32_t* sent = alloc<uint32_t>((size_t) T * kEmbd / 2);
    experts_close(w, T, all.k, own, {sent, nullptr}, g_abort, nullptr);
    experts_close(w, 1, one.k, alone, {}, g_abort, nullptr);
    const int step = g_small ? 61 : 7;
    std::vector<Values> rows((size_t) kEmbd);
    for (int r = 0; r < kEmbd; r += step) rows[r] = shared_out.row(r);
    check_part("experts close", T, own, sent, alone, picked, [&](int t, int r) {
        Sum s;
        for (int c = 0; c < kHalf; ++c) s.add(up(r, c), whole[t][c]);
        for (int c = 0; c < kFfShare; ++c) s.add(rows[r][c], shared(t, c));
        return s;
    }, step);
    ExpertWork free = all.k;
    free.input_link = {nullptr, all.k.input}, free.sum_link = {};
    for (int n : {1, 8}) {
        bench("experts open T=" + std::to_string(n), (double) (router.bytes.size() + down.bytes.size() + shared_in.bytes.size()), [&] { experts_open(w, card, x.on_b, x.on, n, free, nullptr); });
        bench("experts choose T=" + std::to_string(n), 0, [&] { experts_choose(w.bias, n, free, nullptr); });
        bench("experts close T=" + std::to_string(n), (double) (up.bytes.size() + shared_out.bytes.size()), [&] { experts_close(w, n, free, own, {}, g_abort, nullptr); });
    }
    release();
}

void head_section() {
    Rng rng(8);
    const int T = 9;
    Matrix w(iqt::IQ3_S, kVocab / 2, kEmbd, rng);
    Rows x(T, kEmbd, rng);
    float *y = alloc<float>((size_t) T * kVocab / 2), *z = alloc<float>(kVocab / 2);
    head_rows(w.on, x.on, T, y, kVocab / 2, nullptr);
    head_rows(w.on, x.from(8), 1, z, kVocab / 2, nullptr);
    const auto got = host(y, (size_t) T * kVocab / 2), alone = host(z, kVocab / 2);
    double worst = 0;
    for (int r = 0; r < kVocab / 2; r += 487) {
        const Values v = w.row(r);
        for (int t : {0, 8}) {
            Sum s;
            for (int c = 0; c < kEmbd; ++c) s.add(v[c], x.code(t, c));
            worst = larger(worst, s.error(got[(size_t) t * kVocab / 2 + r]));
        }
    }
    within(worst, 1e-6, "head");
    expect(same(got, (size_t) 8 * kVocab / 2, alone, 0, kVocab / 2), "head: a row alone has the same bits");
    for (int n : {1, 8}) bench("head T=" + std::to_string(n), (double) w.bytes.size(), [&] { head_rows(w.on, x.on, n, y, kVocab / 2, nullptr); });
    release();
}

}  // namespace

int main(int argc, char** argv) {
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
    const std::pair<const char*, void (*)()> sections[] = {{"open", open_section}, {"out", out_section}, {"dense", dense_section}, {"streams", streams_section},
                                                           {"engram", engram_section}, {"window", window_section}, {"sparse", sparse_section}, {"experts", experts_section}, {"head", head_section}};
    for (const auto& [name, run] : sections)
        if (only.empty() || only.count(name)) run();
    expect(*g_abort == 0, "no wait was given up");
    std::printf("%s\n", g_fail ? "FAILED" : "PASSED");
    return g_fail != 0;
}
