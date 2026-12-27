// src/models/muse_glimmer/kernels/iq_parity.cpp - the products over GGUF blocks and the rounding that feeds them against
// double precision on the host, which reads the weights from the packed bytes (tests/kernels/iq_tiles.hpp).
#include "kernels/iq_tiles.hpp"

#include "granite/models/muse_glimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace granite::models::muse_glimmer;
using namespace granite::iq_tiles;

namespace {

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class T>
T* put(const std::vector<T>& v) {
    T* p = nullptr;
    check(cudaMalloc(&p, v.size() * sizeof(T)));
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
std::vector<T> get(const T* p, size_t n) {
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

constexpr int kTypes[] = {Q8_0, Q2_K, Q3_K, Q4_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, Q2_0, IQ3_XXS_SIGNED, IQ3_S_SIGNED};

// The columns a chunk takes apart, and their map on the card.
struct Columns {
    std::vector<int32_t> at;
    uint16_t* map = nullptr;
    Columns(int64_t K, std::mt19937& rng) {
        std::vector<int32_t> all((size_t) K);
        std::iota(all.begin(), all.end(), 0);
        std::sample(all.begin(), all.end(), std::back_inserter(at), kIqApart, rng);
        at.front() = 0;   // both ends of the input
        at.back() = (int32_t) K - 1;
        map = put(iq_apart_map(at.data(), K));
    }
    ~Columns() { cudaFree(map); }
};

struct DeviceAct {
    IqAct a;
    int64_t T, K;
    DeviceAct(int64_t T_, int64_t K_) : T(T_), K(K_) {
        check(cudaMalloc(&a.apart, iq_apart_bytes(iq_act_tokens(T))));
        check(cudaMalloc(&a.frag, iq_frag_bytes(T, K)));
        check(cudaMalloc(&a.rec, iq_rec_bytes(T, K)));
        check(cudaMalloc(&a.sums, iq_sums_bytes(T, K)));
    }
    ~DeviceAct() { cudaFree(a.frag); cudaFree(a.rec); cudaFree(a.sums); cudaFree(a.apart); }
    // the values the products read, and whether the sums are theirs; `halves`: the int8 row of products with columns apart
    std::vector<double> values(bool& sums_ok, bool halves = false) const {
        const auto frag = get(reinterpret_cast<const int8_t*>(a.frag), iq_frag_bytes(T, K));
        const auto rec = get(a.rec, iq_rec_bytes(T, K) / 4);
        const auto sums = get(a.sums, iq_sums_bytes(T, K) / 2);
        std::vector<double> v((size_t) (iq_act_tokens(T) * K));
        const int64_t G = K / kWGroup;
        for (int64_t t = 0; t < iq_act_tokens(T); ++t)
            for (int64_t g = 0; g < G; ++g) {
                const size_t at = (size_t) ((t / 8 * G + g) * 8 + t % 8);
                for (int c16 = 0; c16 < 16; ++c16) {
                    float step;
                    std::memcpy(&step, &rec[2 * at + (halves ? c16 / 8 : 0)], 4);
                    const int m = halves ? 1 : (rec[2 * at + 1] >> (4 * (c16 / 2))) & 15;
                    int sum = 0;
                    for (int c = 16 * c16; c < 16 * c16 + 16; ++c) {
                        const int64_t k = g * kWGroup + c;
                        const size_t lane = (size_t) (4 * (t % 8) + (c % 32) / 8);
                        const int q = frag[(((size_t) (t / 8 * (K / 64) + k / 64)) * 32 + lane) * 16 + 8 * ((c >> 5) & 1) + (c & 7)];
                        sum += q;
                        v[(size_t) (t * K + k)] = (double) step * m * q;
                    }
                    sums_ok = sums_ok && sums[at * 16 + c16] == sum * m;
                }
            }
        return v;
    }
    // the columns apart as the products read them: [token][kIqApart]
    std::vector<double> taken() const {
        const auto h = get(a.apart, iq_apart_bytes(iq_act_tokens(T)) / 2);
        std::vector<double> v((size_t) (iq_act_tokens(T) * kIqApart));
        for (int64_t t = 0; t < iq_act_tokens(T); ++t)
            for (int k = 0; k < kIqApart; ++k) {
                const size_t lane = (size_t) (4 * (t % 8) + (k % 8) / 2), step = (size_t) (t / 8 * (kIqApart / 32) + k / 32);
                v[(size_t) (t * kIqApart + k)] = half(h[(step * 32 + lane) * 8 + (size_t) (4 * ((k / 16) % 2) + 2 * ((k / 8) % 2) + k % 2)]);
            }
        return v;
    }
};

// the larger error; one that is no number is the largest
double larger(double worst, double err) { return std::isnan(err) ? INFINITY : std::max(worst, err); }

int failures = 0;
void report(const char* what, const char* detail, double err, double bound) {
    const bool ok = err <= bound;
    failures += !ok;
    std::printf("%-10s %-34s err %.2e (bound %.0e) %s\n", what, detail, err, bound, ok ? "ok" : "FAILED");
}

// Rows x [T][K] rounded with columns apart: those are zero, and the others within half a step of their 128's.
double rounding_apart(const std::vector<double>& got, std::vector<double> x, const Columns& columns, int64_t T, int64_t K, int64_t tokens) {
    double worst = 0;
    for (int64_t t = 0; t < tokens; ++t) {
        for (const int32_t c : columns.at) {
            worst = larger(worst, got[(size_t) (t * K + c)] == 0 ? 0 : INFINITY);
            if (t < T) x[(size_t) (t * K + c)] = 0;
        }
        for (int64_t s = 0; s < K; s += 128) {
            double top = 0;
            if (t < T) for (int c = 0; c < 128; ++c) top = std::max(top, std::fabs(x[(size_t) (t * K + s + c)]));
            const double step = std::max(top / 127.0, std::ldexp(1.0, -24));
            for (int64_t i = t * K + s; i < t * K + s + 128; ++i) worst = larger(worst, std::fabs(got[(size_t) i] - (t < T ? x[(size_t) i] : 0.0)) / step);
        }
    }
    return worst;
}
// and those columns the FP16 nearest to the row's, in their own last place
double taken_apart(const std::vector<double>& got, const std::vector<double>& x, const Columns& columns, int64_t T, int64_t K, int64_t tokens) {
    double worst = 0;
    for (int64_t t = 0; t < tokens; ++t)
        for (size_t k = 0; k < columns.at.size(); ++k) {
            const double want = t < T ? x[(size_t) (t * K + columns.at[k])] : 0.0;
            const double place = std::ldexp(1.0, std::max(std::ilogb(std::max(std::fabs(want), 1e-30)), -14) - 10);
            worst = larger(worst, std::fabs(got[(size_t) t * columns.at.size() + k] - want) / place);
        }
    return worst;
}

// Rows x [T][K] rounded in two levels: every value within half a step of its 32's, which its largest 256 and 32 set.
double rounding(const std::vector<double>& got, const std::vector<double>& x, int64_t T, int64_t K, int64_t tokens) {
    double worst = 0;
    for (int64_t t = 0; t < tokens; ++t)
        for (int64_t g = 0; g < K; g += kWGroup) {
            double top = 0;
            if (t < T) for (int c = 0; c < kWGroup; ++c) top = std::max(top, std::fabs(x[(size_t) (t * K + g + c)]));
            const double step = std::max(top / (127.0 * 15.0), std::ldexp(1.0, -24));
            for (int s = 0; s < kWGroup; s += 32) {
                double most = 0;
                if (t < T) for (int c = 0; c < 32; ++c) most = std::max(most, std::fabs(x[(size_t) (t * K + g + s + c)]));
                const double m = std::clamp(std::ceil(most / (127.0 * step) - 1e-4), 1.0, 15.0);
                for (int c = 0; c < 32; ++c) {
                    const size_t i = (size_t) (t * K + g + s + c);
                    worst = larger(worst, std::fabs(got[i] - (t < T ? x[i] : 0.0)) / (m * step));
                }
            }
        }
    return worst;
}

std::vector<float> rows_of(int64_t n, std::mt19937& rng) {
    std::normal_distribution<float> normal;
    std::vector<float> x((size_t) n);
    for (float& v : x) v = normal(rng) * std::exp(normal(rng));
    return x;
}

// One product of `types` as parts over one input, `apart` with columns apart.
void product(const std::vector<int>& types, int64_t rows, int64_t K, int64_t T, float mult, float cap, std::mt19937& rng, bool apart = false) {
    std::vector<std::vector<uint8_t>> host;
    std::vector<Iq> parts;
    for (const int ty : types) {
        if (tile_size(ty) != iq_bytes(ty, 16, kWGroup)) throw std::runtime_error("the test and the kernels have tiles of two sizes for type " + std::to_string(ty));
        host.push_back(weights(ty, rows, K, rng));
        parts.push_back({put(host.back()), ty, rows, K});
    }
    const Columns columns(K, rng);
    if (apart) {
        for (Iq& p : parts) p.apart = put(std::vector<uint16_t>(iq_apart_bytes(rows) / 2));
        // a stream like the engine's: it does not wait for what the default stream still copies
        static cudaStream_t own = nullptr;
        if (!own) check(cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking));
        check(cudaDeviceSynchronize());   // this test's own copies
        iq_apart_fill(parts.data(), (int) parts.size(), columns.at.data(), own);
    }
    const uint16_t* const map = apart ? columns.map : nullptr;
    const bool taken = apart && T > 16;   // the products read them apart
    const int64_t all = rows * (int64_t) types.size(), ld = all + 5;
    const std::vector<float> x = rows_of(T * K, rng);
    float* dx = put(x);
    DeviceAct a(T, K);
    iq_act(dx, K, T, K, a.a, nullptr, map);
    check(cudaDeviceSynchronize());
    bool sums = true;
    const std::vector<double> q = a.values(sums, taken), qa = taken ? a.taken() : std::vector<double>();
    const float guard = 12345.0f;
    float* dy = put(std::vector<float>((size_t) (T * ld), guard));
    iq_rows(parts.data(), (int) parts.size(), a.a, T, dy, ld, nullptr, mult, cap);
    check(cudaDeviceSynchronize());
    const std::vector<float> y = get(dy, (size_t) (T * ld));
    double worst = 0, worst_apart = 0;
    bool kept = true;
    std::vector<double> w((size_t) K);
    std::vector<std::vector<uint16_t>> wa;
    if (apart) for (const Iq& p : parts) wa.push_back(get(p.apart, iq_apart_bytes(rows) / 2));
    for (int64_t r = 0; r < all; ++r) {
        const size_t p = (size_t) (r / rows);
        const int64_t in = r % rows, tile = in / 16;
        const size_t block = iq_bytes(types[p], 16, kWGroup);
        for (int64_t k = 0; k < K; ++k)
            w[(size_t) k] = value(types[p], host[p].data() + (size_t) (tile * (K / kWGroup) + k / kWGroup) * block, (int) (in & 15), (int) (k % kWGroup));
        std::vector<double> own;   // the row's columns apart, as they are filled
        for (int k = 0; apart && k < kIqApart; ++k) {
            const size_t lane = (size_t) (4 * (in % 8) + (k % 8) / 2), step = (size_t) (tile * (kIqApart / 16) + k / 16);
            own.push_back(half(wa[p][(step * 32 + lane) * 8 + (size_t) (4 * ((k / 8) % 2) + 2 * (in % 16 / 8) + k % 2)]));
            const double want = w[(size_t) columns.at[(size_t) k]];
            worst_apart = larger(worst_apart, std::fabs(own.back() - want) / std::max(std::fabs(want), std::ldexp(1.0, -14)));
        }
        for (int64_t t = 0; t < T; ++t) {
            double s = 0, mass = 0;
            for (int64_t k = 0; k < K; ++k) {
                const double v = w[(size_t) k] * q[(size_t) (t * K + k)];
                s += v;
                mass += std::fabs(v);
            }
            for (int k = 0; taken && k < kIqApart; ++k) {
                const double v = own[(size_t) k] * qa[(size_t) (t * kIqApart + k)];
                s += v;
                mass += std::fabs(v);
            }
            if (cap > 0) s = cap * std::tanh(s * mult / cap), mass = std::max(mass * mult, (double) cap);
            worst = larger(worst, std::fabs(y[(size_t) (t * ld + r)] - s) / mass);
        }
    }
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = all; i < ld; ++i) kept = kept && y[(size_t) (t * ld + i)] == guard;
    // a row alone is the same row bit for bit, in a window as in a chunk (which more than 16 rows make)
    bool alone = true;
    const int64_t n = T > 16 ? 17 : 1, at = T > 16 ? 5 : 0;
    for (const int64_t t : {(int64_t) 0, T - 1}) {
        std::vector<float> x1((size_t) (n * K));
        std::copy_n(x.data() + t * K, K, x1.data() + at * K);
        float *dx1 = put(x1), *d1 = put(std::vector<float>((size_t) (n * all), guard));
        DeviceAct one(n, K);
        iq_act(dx1, K, n, K, one.a, nullptr, map);
        iq_rows(parts.data(), (int) parts.size(), one.a, n, d1, 0, nullptr, mult, cap);
        check(cudaDeviceSynchronize());
        const std::vector<float> y1 = get(d1, (size_t) (n * all));
        alone = alone && !std::memcmp(y1.data() + at * all, y.data() + t * ld, (size_t) all * 4);
        cudaFree(dx1);
        cudaFree(d1);
    }
    char d[96];
    std::snprintf(d, sizeof d, "type %d%s %lldx%lld T=%lld%s%s", types[0], types.size() > 1 ? "+" : "", (long long) all, (long long) K,
                  (long long) T, cap > 0 ? " capped" : "", apart ? " apart" : "");
    report("product", d, worst, 5e-7);
    if (apart) report("", "the weights' columns apart", worst_apart, 0x1.01p-11);
    report("", "guards, sums, a row alone", !(kept && sums && alone), 0);
    for (const Iq& p : parts) {
        cudaFree(const_cast<uint8_t*>(p.w));
        cudaFree(const_cast<uint16_t*>(p.apart));
    }
    cudaFree(dx);
    cudaFree(dy);
}

double squash(double v) { return 1.0 / (1.0 + std::exp(-v)); }

// What a step between two products leaves in `a`: `out` rounded in two levels, or with columns apart where there are some.
void rounded(const char* what, const char* detail, const DeviceAct& a, const std::vector<double>& out, const Columns* columns) {
    bool sums = true;
    const int64_t tokens = iq_act_tokens(a.T);
    const std::vector<double> got = a.values(sums, columns != nullptr);
    report(what, detail, columns ? rounding_apart(got, out, *columns, a.T, a.K, tokens) : rounding(got, out, a.T, a.K, tokens), 0.505);
    if (columns) report("", "its columns apart, in places", taken_apart(a.taken(), out, *columns, a.T, a.K, tokens), 0.51);
    report("", "sums of 16", !sums, 0);
}

void residual(int64_t T, int64_t K, bool edit, std::mt19937& rng, bool apart = false) {
    const std::vector<float> h = rows_of(T * K, rng), u = rows_of(T * K, rng), post = rows_of(K, rng), gain = rows_of(K, rng);
    std::vector<float> e = rows_of(K, rng);
    double norm = 0;
    for (const float v : e) norm += (double) v * v;
    for (float& v : e) v = (float) (v / std::sqrt(norm));
    float *dh = put(h), *du = put(u), *dp = put(post), *dg = put(gain), *de = put(e);
    const float strength = 0.7f;
    DeviceAct a(T, K);
    const Columns columns(K, rng);
    iq_residual(dh, du, dp, 1e-8f, dg, 1e-5f, T, K, a.a, nullptr, edit ? de : nullptr, strength, apart ? columns.map : nullptr);
    check(cudaDeviceSynchronize());
    std::vector<double> want((size_t) (T * K)), out((size_t) (T * K));
    double worst = 0;
    const std::vector<float> h1 = get(dh, (size_t) (T * K));
    for (int64_t t = 0; t < T; ++t) {
        std::vector<double> z((size_t) K);
        double dot = 0, su = 0, sh = 0;
        for (int64_t k = 0; k < K; ++k) dot += (double) u[(size_t) (t * K + k)] * e[(size_t) k];
        for (int64_t k = 0; k < K; ++k) {
            z[(size_t) k] = u[(size_t) (t * K + k)] - (edit ? strength * e[(size_t) k] * dot : 0.0);
            su += z[(size_t) k] * z[(size_t) k];
        }
        double most = 0;
        for (int64_t k = 0; k < K; ++k) {
            const size_t i = (size_t) (t * K + k);
            want[i] = h[i] + z[(size_t) k] / std::sqrt(su / (double) K + 1e-8) * post[(size_t) k];
            sh += want[i] * want[i];
            most = std::max(most, std::fabs(want[i]));
        }
        for (int64_t k = 0; k < K; ++k) {
            const size_t i = (size_t) (t * K + k);
            worst = larger(worst, std::fabs(h1[i] - want[i]) / most);
            out[i] = want[i] / std::sqrt(sh / (double) K + 1e-5) * gain[(size_t) k];
        }
    }
    char d[96];
    std::snprintf(d, sizeof d, "K=%lld T=%lld%s%s", (long long) K, (long long) T, edit ? " edited" : "", apart ? " apart" : "");
    report("residual", d, worst, 2e-6);
    rounded("", "its rounding, in steps", a, out, apart && T > 16 ? &columns : nullptr);
    for (float* p : {dh, du, dp, dg, de}) cudaFree(p);
}

void between(int64_t T, int64_t K, std::mt19937& rng) {
    const std::vector<float> u = rows_of(T * K, rng);
    float* du = put(u);
    DeviceAct a(T, K);
    std::vector<double> out((size_t) (T * K));
    const Columns columns(K, rng);
    char d[96];
    std::snprintf(d, sizeof d, "K=%lld T=%lld", (long long) K, (long long) T);
    const int64_t ld = 2 * K + 4;
    const std::vector<float> gu = rows_of(T * ld, rng);
    float* dgu = put(gu);
    for (const int form : {0, 1, 2}) {   // the hidden rows, the gated heads, and those with columns apart
        const bool gate = form > 0;
        if (gate) iq_gate(du, dgu, ld, T, K, a.a, nullptr, form == 2 ? columns.map : nullptr);
        else iq_swiglu(dgu, ld, T, K, a.a, nullptr);
        check(cudaDeviceSynchronize());
        for (int64_t t = 0; t < T; ++t)
            for (int64_t k = 0; k < K; ++k) {
                const double x = gu[(size_t) (t * ld + k)];
                out[(size_t) (t * K + k)] = gate ? u[(size_t) (t * K + k)] * squash(x) : x * squash(x) * gu[(size_t) (t * ld + K + k)];
            }
        rounded(form == 0 ? "swiglu" : form == 1 ? "gate" : "gate apart", d, a, out, form == 2 && T > 16 ? &columns : nullptr);
    }
    for (float* p : {du, dgu}) cudaFree(p);
}

void embedding(int64_t T, int64_t E, std::mt19937& rng) {
    constexpr int64_t kVocab = 64;
    std::vector<uint16_t> rows((size_t) (kVocab * E));
    std::vector<int32_t> tokens((size_t) T);
    for (uint16_t& b : rows) b = (uint16_t) (0x3c00 + rng() % 0x400) | (uint16_t) ((rng() & 1) << 15);
    for (int32_t& t : tokens) t = (int32_t) (rng() % kVocab);
    uint16_t* dr = put(rows);
    int32_t* dt = put(tokens);
    float* dh = put(std::vector<float>((size_t) (T * E)));
    for (const bool norm : {false, true}) {
        embed_bf16(dr, dt, T, E, 1e-5f, dh, nullptr, norm);
        check(cudaDeviceSynchronize());
        const std::vector<float> h = get(dh, (size_t) (T * E));
        double worst = 0;
        for (int64_t t = 0; t < T; ++t) {
            const auto at = [&](int64_t k) {
                const uint32_t b = (uint32_t) rows[(size_t) (tokens[(size_t) t] * E + k)] << 16;
                float v;
                std::memcpy(&v, &b, 4);
                return (double) v;
            };
            double ss = 0;
            for (int64_t k = 0; k < E; ++k) ss += at(k) * at(k);
            const double r = norm ? 1.0 / std::sqrt(ss / (double) E + 1e-5) : 1.0;
            for (int64_t k = 0; k < E; ++k) worst = larger(worst, std::fabs(h[(size_t) (t * E + k)] / (at(k) * r) - 1));
        }
        report("embedding", norm ? "normed" : "as held", worst, norm ? 1e-6 : 0);
    }
    cudaFree(dr);
    cudaFree(dt);
    cudaFree(dh);
}

}  // namespace

int main() try {
    std::mt19937 rng(20261221);
    for (const int ty : kTypes)
        for (const int64_t T : {1, 9, 75}) product({ty}, 48, 2048, T, 1.0f, 0.0f, rng);
    product({IQ3_S, IQ2_S, Q8_0, Q8_0}, 128, 6656, 16, 1.0f, 0.0f, rng);
    product({Q2_K, IQ1_M}, 8192, 512, 11, 1.0f, 0.0f, rng);   // many rows: a warp a tile, in both widths of window
    for (const int64_t T : {4, 11}) product({IQ3_S_SIGNED, IQ3_XXS_SIGNED}, 8192, 512, T, 1.0f, 0.0f, rng);
    product({IQ3_XXS_SIGNED, Q3_K, IQ3_S_SIGNED}, 144, 768, 300, 1.0f, 0.0f, rng);   // tables and operands of three sizes
    product({IQ3_XXS}, 32, 9984, 24, 1.0f, 0.0f, rng);
    product({IQ4_XS}, 64, 6656, 16, 0.196f, 20.0f, rng);
    product({IQ3_S, Q3_K, Q8_0, Q8_0}, 304, 2048, 600, 1.0f, 0.0f, rng);   // squares of a chunk's blocks, part blocks
    product({Q4_K}, 64, 6656, 40, 0.196f, 20.0f, rng);
    for (const int ty : kTypes) product({ty}, 144, 768, 75, 1.0f, 0.0f, rng, true);   // more tiles than a block has warps
    product({IQ3_S, IQ2_S, Q8_0, Q8_0}, 304, 2048, 600, 1.0f, 0.0f, rng, true);
    product({IQ3_S_SIGNED, IQ3_XXS_SIGNED}, 32, 6656, 11, 1.0f, 0.0f, rng, true);   // a window reads them in int8
    for (const int64_t K : {2048, 6656}) {
        for (const int64_t T : {1, 11, 130}) residual(T, K, T == 11, rng);
        for (const int64_t T : {11, 130}) residual(T, K, false, rng, true);
    }
    for (const int64_t K : {2048, 9984})
        for (const int64_t T : {1, 11, 130}) between(T, K, rng);
    embedding(20, 6656, rng);
    std::printf(failures ? "%d checks FAILED\n" : "all checks passed\n", failures);
    return failures != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
