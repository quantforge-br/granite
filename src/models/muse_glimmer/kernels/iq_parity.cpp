// src/models/muse_glimmer/kernels/iq_parity.cpp - the products over GGUF blocks and the rounding that feeds them against
// double precision on the host. The host reads a weight from the packed bytes one value at a time, from the layout's
// description (tools/convert/iq_frag.py) and the format's own tables, and shares nothing with the kernels' decoders.
#define GGML_COMMON_IMPL_CPP
#include "granite/ggml/ggml_common.h"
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

double half(uint32_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
    return h & 0x8000 ? -v : v;
}

enum { Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ3_S = 21, IQ2_S = 22,
       IQ4_XS = 23, IQ1_M = 29, Q2_0 = 42, IQ3_XXS_SIGNED = 82, IQ3_S_SIGNED = 85 };
constexpr int kTypes[] = {Q8_0, Q2_K, Q3_K, Q4_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, Q2_0, IQ3_XXS_SIGNED, IQ3_S_SIGNED};

// A tile of 16 rows and 256 columns as packed: a lane's words are planes of four (the last plane what is left), then come
// the words a pair of rows shares.
struct Packed {
    const uint8_t* p;
    int row, col, words;   // words: a lane's
    int g() const { return row & 7; }
    int r() const { return row >> 3; }
    int step() const { return col >> 5; }
    int t() const { return (col & 31) >> 3; }
    int c() const { return col & 7; }
    static uint32_t u32(const uint8_t* q) { uint32_t v; std::memcpy(&v, q, 4); return v; }
    uint32_t lane_word(int i, int lane_t) const {
        const int plane = i / 4, width = std::min(4, words - 4 * plane);
        return u32(p + 512 * plane + (4 * g() + lane_t) * 4 * width + 4 * (i & 3));
    }
    uint32_t lane(int i) const { return lane_word(i, t()); }
    // word i of the pair of rows' `n`, `before` words a pair after the lanes'
    uint32_t pair(int before, int n, int i) const { return u32(p + words * 128 + before * 32 + g() * n * 4 + 4 * i); }
    uint32_t half16(uint32_t w, int i) const { return (w >> (16 * i)) & 0xffff; }
    // two bits a lane: a row's nibble from the lanes 2 r and 2 r + 1
    template <class F> int split(F&& two) const { return two(2 * r()) | two(2 * r() + 1) << 2; }
    int sign7(uint32_t s) const {
        const int bit = c() < 7 ? (s >> c()) & 1 : std::popcount(s & 127) & 1;
        return bit ? -1 : 1;
    }
    // field f of the lane's, `bits` wide, one after the other from its first word's lowest bit
    uint32_t field(int f, int bits) const {
        const int at = f * bits, i = at / 32;
        const uint64_t w = lane(i) | (i + 1 < words ? (uint64_t) lane(i + 1) << 32 : 0);
        return (uint32_t) (w >> (at % 32)) & ((1u << bits) - 1);
    }
    uint32_t six24(int s) const {
        if (s < 4) return lane(s) & 0xffffff;
        if (s == 4) return lane(0) >> 24 | lane(1) >> 24 << 8 | lane(2) >> 24 << 16;
        if (s < 7) return lane(s - 1) & 0xffffff;
        return lane(4) >> 24 | lane(5) >> 24 << 8 | lane(3) >> 24 << 16;
    }
};
int words_of(int ty) {
    switch (ty) {
        case Q8_0: return 32;
        case Q4_K: case IQ4_XS: return 16;
        case IQ3_S: case IQ3_S_SIGNED: return 13;
        case Q3_K: case IQ3_XXS: case IQ3_XXS_SIGNED: return 12;
        case IQ2_S: return 9;
        case IQ1_S: case IQ1_M: return 6;
        default: return 8;
    }
}
int byte_of(uint64_t v, int i) { return (int) ((v >> (8 * i)) & 255); }
int one_bit(uint32_t i, int c) { return (int8_t) (iq1s_grid[i] >> (8 * c)); }

double value(int ty, const uint8_t* tile, int row, int col) {
    const Packed k{tile, row, col, words_of(ty)};
    const int s = k.step(), r = k.r(), c = k.c(), j = col >> 4;
    const auto fine = [&](uint32_t lo, uint32_t hi) { return (int) (((j < 8 ? lo : hi) >> (4 * (j & 7))) & 15); };
    switch (ty) {
        case IQ3_S: {
            const int q = 2 * r + (c >> 2);
            const uint32_t i = ((k.lane(s) >> (8 * q)) & 255) | ((k.lane(12) >> (4 * s + q)) & 1) << 8;
            const int neg = (k.lane(8 + s / 2) >> (16 * (s & 1) + 8 * r + c)) & 1;
            const int ls = (k.pair(0, 2, r) >> (4 * s)) & 15;
            return half(k.half16(k.pair(2, 1, 0), r)) * (2 * ls + 1) * byte_of(iq3s_grid[i], c & 3) * (neg ? -1 : 1);
        }
        case IQ3_XXS: {
            const uint32_t i = (k.lane(s) >> (8 * (2 * r + (c >> 2)))) & 255;
            const int ls = k.split([&](int t) { return (int) (k.half16(k.lane_word(8 + s / 2, t), s & 1) >> 14); });
            return half(k.half16(k.pair(0, 1, 0), r)) * 0.25 * (2 * ls + 1) * byte_of(iq3xxs_grid[i], c & 3) *
                   k.sign7(k.half16(k.lane(8 + s / 2), s & 1) >> (7 * r));
        }
        case IQ3_XXS_SIGNED: case IQ3_S_SIGNED: {
            const bool nine = ty == IQ3_S_SIGNED;
            const uint32_t f = k.field(4 * s + 2 * r + (c >> 2), nine ? 13 : 12), i = f & (nine ? 511 : 255);
            const int neg = (f >> ((nine ? 9 : 8) + (c & 3))) & 1, ls = (k.pair(0, 2, r) >> (4 * s)) & 15;
            return half(k.half16(k.pair(2, 1, 0), r)) * (nine ? 1.0 : 0.25) * (2 * ls + 1) *
                   byte_of(nine ? iq3s_grid[i] : iq3xxs_grid[i], c & 3) * (neg ? -1 : 1);
        }
        case IQ2_XXS: {
            const uint32_t w = k.half16(k.lane(s), r);
            const int ls = k.split([&](int t) { const uint32_t x = k.lane_word(s, t); return (int) ((x >> 15 & 1) | (x >> 31) << 1); });
            return half(k.half16(k.pair(0, 1, 0), r)) * 0.125 * (2 * ls + 1) * byte_of(iq2xxs_grid[w & 255], c) * k.sign7(w >> 8);
        }
        case IQ2_XS: {
            const uint32_t w = k.half16(k.lane(s), r);
            return half(k.half16(k.pair(4, 1, 0), r)) * 0.125 * (2 * fine(k.pair(0, 4, 2 * r), k.pair(0, 4, 2 * r + 1)) + 1) *
                   byte_of(iq2xs_grid[w & 511], c) * k.sign7(w >> 9);
        }
        case IQ2_S: {
            const uint32_t w = k.half16(k.lane(s), r), i = (w & 255) | ((k.lane(8) >> (4 * s + 2 * r)) & 3) << 8;
            return half(k.half16(k.pair(4, 1, 0), r)) * 0.125 * (2 * fine(k.pair(0, 4, 2 * r), k.pair(0, 4, 2 * r + 1)) + 1) *
                   byte_of(iq2s_grid[i], c) * ((w >> (8 + c)) & 1 ? -1 : 1);
        }
        case IQ1_S: {
            const uint32_t f = k.six24(s);
            Packed o = k;
            const int n = k.split([&](int t) { o.col = (col & ~31) + 8 * t; return (int) (o.six24(s) >> 22); });
            return half(k.half16(k.pair(0, 1, 0), r)) * (2 * (n & 7) + 1) * (one_bit((f >> (11 * r)) & 2047, c) + (n & 8 ? -0.125 : 0.125));
        }
        case IQ1_M: {
            const uint32_t f = (k.six24(s) >> (12 * r)) & 4095, a = k.pair(0, 4, 2 * r), b = k.pair(0, 4, 2 * r + 1);
            const uint32_t u[4] = {a & 0xffff, a >> 16, b & 0xffff, b >> 16};
            const double d = half(u[0] >> 12 | u[1] >> 12 << 4 | u[2] >> 12 << 8 | u[3] >> 12 << 12);
            return d * (2 * ((u[j >> 2] >> (3 * (j & 3))) & 7) + 1) * (one_bit(f & 2047, c) + (f >> 11 ? -0.125 : 0.125));
        }
        case Q2_0:
            return half(k.half16(k.pair(0, 4, s >> 1), r)) * ((int) ((k.lane(s) >> (8 * (c & 3) + 2 * (2 * r + (c >> 2)))) & 3) - 1);
        case Q2_K: {
            const int q = (k.lane(s) >> (8 * (c & 3) + 2 * (2 * r + (c >> 2)))) & 3;
            const uint32_t b = k.pair(4 * r, 4, j >> 2) >> (8 * (j & 3)), d = k.pair(8, 2, r);
            return half(d & 0xffff) * (b & 15) * q - half(d >> 16) * ((b >> 4) & 15);
        }
        case Q3_K: {
            int q = (k.lane(s) >> (8 * (c & 3) + 2 * (2 * r + (c >> 2)))) & 3;
            q -= 4 * (int) ((k.lane(8 + s / 2) >> (4 * (s & 1) + 8 * (c & 3) + 2 * r + (c >> 2))) & 1);
            const auto w = [&](int i) { return r ? k.pair(4, 3, i) : k.pair(0, 4, i); };
            uint32_t l = j < 15 ? (w(j / 5) >> (6 * (j % 5))) & 63 : w(0) >> 30 | w(1) >> 30 << 2 | w(2) >> 30 << 4;
            return half(k.half16(k.pair(0, 4, 3), r)) * ((int) l - (l & 32 ? 64 : 0)) * q;
        }
        case IQ4_XS: {
            const int q = (k.lane(2 * s + r) >> (4 * c)) & 15;
            const uint32_t x = k.pair(0, 4, r), y = x >> 30 | k.half16(k.pair(0, 4, 2), r) << 2;
            const uint32_t l = s < 5 ? (x >> (6 * s)) & 63 : (y >> (6 * (s - 5))) & 63;
            return half(k.half16(k.pair(0, 4, 3), r)) * ((int) l - (l & 32 ? 64 : 0)) * kvalues_iq4nl[q];
        }
        case Q4_K: {
            const int q = (k.lane(2 * s + r) >> (8 * (c & 3) + 4 * (c >> 2))) & 15, b = 8 * (s & 3);
            const uint32_t d = k.pair(4 * r, 4, 0) >> b, m = k.pair(4 * r, 4, 1) >> b, h = k.pair(4 * r, 4, 2) >> b, u = k.pair(4 * r, 4, 3);
            const int sc = s < 4 ? d & 63 : (h & 15) | ((d >> 6) & 3) << 4, mn = s < 4 ? m & 63 : ((h >> 4) & 15) | ((m >> 6) & 3) << 4;
            return half(u & 0xffff) * sc * q - half(u >> 16) * mn;
        }
        case Q8_0:
            return half(k.half16(k.pair(4 * r, 4, s >> 1), s & 1)) * (int8_t) (k.lane(4 * s + 2 * r + (c >> 2)) >> (8 * (c & 3)));
    }
    return NAN;
}

// Random bytes with scales a model could hold: what every type keeps in FP16 lands near 2^-10.
std::vector<uint8_t> weights(int ty, int64_t rows, int64_t K, std::mt19937& rng) {
    std::vector<uint8_t> w(iq_bytes(ty, rows, K));
    for (uint8_t& b : w) b = (uint8_t) rng();
    const size_t tile = iq_bytes(ty, 16, kWGroup), lanes = (size_t) words_of(ty) * 128;
    const auto fp16 = [&](uint8_t* p) { const uint16_t h = (uint16_t) (0x1400 | (rng() & 0x3ff)); std::memcpy(p, &h, 2); };
    for (size_t at = 0; at < w.size(); at += tile)
        for (int g = 0; g < 8; ++g) {
            uint8_t* s = w.data() + at + lanes;
            const auto pair = [&](int before, int n, int i) { return s + before * 32 + g * n * 4 + 4 * i; };
            switch (ty) {
                case IQ3_S: case IQ3_S_SIGNED: case IQ3_XXS_SIGNED: fp16(pair(2, 1, 0)); fp16(pair(2, 1, 0) + 2); break;
                case IQ3_XXS: case IQ2_XXS: case IQ1_S: fp16(pair(0, 1, 0)); fp16(pair(0, 1, 0) + 2); break;
                case IQ2_XS: case IQ2_S: fp16(pair(4, 1, 0)); fp16(pair(4, 1, 0) + 2); break;
                case IQ1_M:
                    for (int r = 0; r < 2; ++r) {
                        const uint16_t h = (uint16_t) (0x1400 | (rng() & 0x3ff));
                        for (int i = 0; i < 4; ++i) {
                            uint8_t* top = pair(0, 4, 2 * r) + 2 * i + 1;
                            *top = (uint8_t) ((*top & 15) | ((h >> (4 * i)) & 15) << 4);
                        }
                    }
                    break;
                case Q2_0: for (int i = 0; i < 8; ++i) fp16(pair(0, 4, 0) + 2 * i); break;
                case Q2_K: for (int i = 0; i < 4; ++i) fp16(pair(8, 2, 0) + 2 * i); break;
                case Q3_K: case IQ4_XS: fp16(pair(0, 4, 3)); fp16(pair(0, 4, 3) + 2); break;
                case Q4_K: for (int r = 0; r < 2; ++r) { fp16(pair(4 * r, 4, 3)); fp16(pair(4 * r, 4, 3) + 2); } break;
                case Q8_0: for (int r = 0; r < 2; ++r) for (int i = 0; i < 8; ++i) fp16(pair(4 * r, 4, 0) + 2 * i); break;
            }
        }
    return w;
}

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
