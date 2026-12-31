// src/models/muse_glimmer/kernels/kernels_parity.cpp - GPU parity of the Muse Glimmer kernels
// (granite/models/muse_glimmer/kernels.hpp) against host references, the row independence every kernel promises (a
// row's bits the same alone, in a window or in a chunk), and one microbench line each for the kernels a window and a
// prompt chunk spend their time in:
//   1. gate_quant's rounding against the same fp32 steps on the host (bitwise), its padding; fq4_rows against the host's integer
//      dots in the kernel's fp32 order (bitwise) and in FP64, its output stride, the head's soft cap; the part of a
//      window it sends to the other card (bitwise)
//   2. embed_rows and residual_norm_quant against FP64, the int8 values within half a step of the reference
//   3. attn_prepare: the heads' norm, scale and rotation against FP64; the ring's FP16 rows; the cells' codes within
//      half a step of the reference with the scale and offset the recipe gives
//   4. window_attn, cell_attn and block_attn against FP64 attention over the rows the caches hold, across the ring's wrap
//   5. gate_quant and swiglu_quant against FP64, their int8 rows the host's rounding of the kernel's own values
//   5a. residual_norm_quant, gate_quant and swiglu_quant: a row holds the same bits in a window's call and in a
//      longer one, whose kernels and blocks differ, at the model's width and at another; norm_rows leaves the bits of
//      residual_norm_quant and fq4_rows
//   6. cells_copy between caches of different strides
//   7. a tree window's rows (kTreeSlots) hold the bits of their rows in a window of their path, and tree_keep leaves the
//      caches as that window does
//   8. draft_rows and draft_walk against candidate_path and candidate_tree over the same candidates (bitwise)
#include "granite/models/muse_glimmer/kernels.hpp"

#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/pair_sum.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace granite::models::muse_glimmer;
namespace bk = granite::kernels;

int g_fail = 0;

void check_cuda(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16));
    cudaMemset(p, 0, std::max<size_t>(n * sizeof(T), 16));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    check_cuda(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// The largest |got - ref| / (|ref| + floor) over the values.
double rel_err(const std::vector<float>& got, const std::vector<double>& ref, double floor) {
    double m = 0;
    for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + floor));
    return m;
}

// The largest |got - ref| over the largest |ref|: for sums whose terms cancel, where a value near zero carries the
// rounding of its terms.
double scaled_err(const std::vector<float>& got, const std::vector<double>& ref) {
    double m = 0, top = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        m = std::max(m, std::fabs(got[i] - ref[i]));
        top = std::max(top, std::fabs(ref[i]));
    }
    return m / (top + 1e-30);
}

void below(double v, double bound, const char* what) {
    if (!(v < bound)) {
        std::printf("FAIL %s: %.3g, bound %.3g\n", what, v, bound);
        ++g_fail;
    }
}

float h2f(uint32_t bits) { return bk::f32_from_f16((uint16_t) bits); }
float bf16_round(float x) { return bk::f32_from_bf16(bk::bf16_from_f32(x)); }
float act_scale(float amax) { return h2f(bk::f16_from_f32(std::max(amax / 127.0f, 0x1p-24f))); }

template <class F>
double time_us(F&& f, int reps = 20) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

// ---- a projection as the checkpoint stores it, and as the pack does ---------------------------------------------------
struct Weights {
    int64_t rows = 0, K = 0;
    std::vector<uint8_t> codes;            // [rows][K / 2], the even column low
    std::vector<uint16_t> scale, offset;   // [rows][K / 256] FP16
    int code(int64_t r, int64_t k) const { return (codes[(size_t) (r * (K / 2) + k / 2)] >> (4 * (k & 1))) & 15; }
    float s(int64_t r, int64_t g) const { return h2f(scale[(size_t) (r * (K / kWGroup) + g)]); }
    float o(int64_t r, int64_t g) const { return h2f(offset[(size_t) (r * (K / kWGroup) + g)]); }
};

Weights random_weights(int64_t rows, int64_t K, unsigned seed) {
    Weights w;
    w.rows = rows;
    w.K = K;
    std::mt19937 g(seed);
    w.codes.resize((size_t) (rows * K / 2));
    for (uint8_t& b : w.codes) b = (uint8_t) g();
    const size_t n = (size_t) (rows * (K / kWGroup));
    std::uniform_real_distribution<float> ds(0.002f, 0.02f), dz(-9.0f, -6.0f);
    w.scale.resize(n);
    w.offset.resize(n);
    for (size_t i = 0; i < n; ++i) {
        w.scale[i] = bk::f16_from_f32(ds(g));
        w.offset[i] = bk::f16_from_f32(dz(g));
    }
    return w;
}

// The pack's order of a share's codes and of its scales and offsets (tools/convert/checkpoint_muse_glimmer.py).
std::vector<uint32_t> frag_codes(const Weights& w) {
    const int64_t KS = w.K / 64;
    std::vector<uint32_t> out((size_t) (w.rows / 16 * KS * 32 * 4));
    for (int64_t tile = 0; tile < w.rows / 16; ++tile)
        for (int64_t ks = 0; ks < KS; ++ks)
            for (int lane = 0; lane < 32; ++lane)
                for (int word = 0; word < 4; ++word) {
                    const int64_t r = tile * 16 + (lane >> 2) + 8 * (word & 1);
                    const int64_t c = ks * 64 + 8 * (lane & 3) + 32 * (word >> 1);
                    uint32_t v;
                    std::memcpy(&v, &w.codes[(size_t) (r * (w.K / 2) + c / 2)], 4);
                    out[(size_t) (((tile * KS + ks) * 32 + lane) * 4 + word)] = v;
                }
    return out;
}
std::vector<uint32_t> frag_scales(const Weights& w) {
    const int64_t G = w.K / kWGroup;
    std::vector<uint32_t> out((size_t) (w.rows / 16 * G * 16));
    for (int64_t tile = 0; tile < w.rows / 16; ++tile)
        for (int64_t g = 0; g < G; ++g)
            for (int gid = 0; gid < 8; ++gid)
                for (int half = 0; half < 2; ++half) {
                    const size_t at = (size_t) ((tile * 16 + gid + 8 * half) * G + g);
                    out[(size_t) (((tile * G + g) * 8 + gid) * 2 + half)] = (uint32_t) w.scale[at] | (uint32_t) w.offset[at] << 16;
                }
    return out;
}

struct DevAct {
    Act a;
    int64_t T = 0, K = 0;
    DevAct(Act view, int64_t tokens, int64_t width) : a(view), T(tokens), K(width) {}
    DevAct(int64_t tokens, int64_t width, bool wide = false) : T(tokens), K(width) {
        a.frag = zeros<uint32_t>(act_frag_bytes(T, K) / 4);
        a.sum = zeros<float>(act_sum_bytes(T, K) / 4);
        a.scale = zeros<float>((size_t) act_tokens(T));
        if (wide) a.low = zeros<uint32_t>(act_frag_bytes(T, K) / 4);
    }
    // Token t's int8 values, as the fragments hold them.
    std::vector<int> values(int64_t t) const {
        const int64_t KS = K / 64;
        const auto frag = host(a.frag, act_frag_bytes(T, K) / 4);
        const auto low = a.low ? host(a.low, act_frag_bytes(T, K) / 4) : std::vector<uint32_t>();
        std::vector<int> q((size_t) K);
        for (int64_t ks = 0; ks < KS; ++ks)
            for (int tg = 0; tg < 4; ++tg) {
                const size_t at = (size_t) ((((t >> 3) * KS + ks) * 32 + (t & 7) * 4 + tg) * 4);
                const uint32_t* w = &frag[at];
                for (int half = 0; half < 2; ++half)
                    for (int i = 0; i < 8; ++i) {
                        const int hi = (int) ((w[half] >> (4 * i)) & 15), lo = (int) ((w[2 + half] >> (4 * i)) & 15);
                        int v = 16 * (hi >= 8 ? hi - 16 : hi) + lo;
                        // a 16-bit call: the byte above is the high one
                        if (a.low) v = 256 * v + 16 * (int) ((low[at + half] >> (4 * i)) & 15) + (int) ((low[at + 2 + half] >> (4 * i)) & 15);
                        q[(size_t) (ks * 64 + 8 * tg + 32 * half + i)] = v;
                    }
            }
        return q;
    }
    float sum(const std::vector<float>& sums, int64_t t, int64_t g) const {
        return sums[(size_t) ((((t >> 3) * (K / kWGroup)) + g) * 8 + (t & 7))];
    }
};

// x's rows [T][K] rounded to int8 as a product's input: gate_quant under a gate that passes every value whole.
void quant(const float* d_x, int64_t T, int64_t K, const Act& a) {
    float* d_gate = dev(std::vector<float>((size_t) (T * K), std::numeric_limits<float>::infinity()));
    gate_quant(d_x, d_gate, K, T, K, a, nullptr);
    cudaDeviceSynchronize();
    cudaFree(d_gate);
}

// A value of a window's part as it crosses the link, and its place among the FP16 values fq4_rows sends: row tile, token
// tile, pair of tokens in it, row of the row tile's half, half, token of the pair.
uint16_t half_of(float v) { return bk::f16_from_f32(std::min(std::max(v, -65504.0f), 65504.0f)); }
size_t sent_at(int64_t t, int64_t r, int64_t T) {
    const int64_t tiles = act_tokens(T) / 8;
    return (size_t) (4 * (32 * (tiles * (r / 16) + t / 8) + 8 * (t % 8 / 2) + r % 8) + 2 * (r / 8 % 2) + t % 2);
}

// ---- 1. the int8 rounding and the products ---------------------------------------------------------------------------
// A long chunk's rows are those of its tokens in short calls, bit for bit: the wide blocks against the tiles beside them, at
// row counts that make a warp take two, three and four row tiles, whole blocks and not.
void test_long_chunks() {
    const int64_t K = 512;
    for (const int64_t rows : {48, 4352, 6656, 19968, 20000}) {
        const Weights w = random_weights(rows, K, 11);
        Fq4 m;
        m.w = dev(frag_codes(w));
        m.s = dev(frag_scales(w));
        m.rows = rows;
        m.K = K;
        for (const int64_t T : {100, 101, 256, 257, 330, 384}) {
            const int64_t ld = rows + 16;
            float* d_x = dev(rnd((size_t) (T * K), -3, 3, 40 + (unsigned) T));
            DevAct act(T, K);
            quant(d_x, T, K, act.a);
            float* d_y = zeros<float>((size_t) (T * ld));
            fq4_rows(m, act.a, T, d_y, ld, nullptr);
            const auto y = host(d_y, (size_t) (T * ld));
            bool same = true;
            for (int64_t at = 0; at < T; at += 64) {
                const int64_t n = std::min<int64_t>(64, T - at);
                DevAct part(n, K);
                quant(d_x + at * K, n, K, part.a);
                float* d_p = zeros<float>((size_t) (n * ld));
                fq4_rows(m, part.a, n, d_p, ld, nullptr);
                const auto p = host(d_p, (size_t) (n * ld));
                cudaFree(d_p);
                same = same && std::equal(p.begin(), p.end(), y.begin() + at * ld);
            }
            expect(same, "fq4_rows: a long chunk's rows are those of its tokens in short calls, bitwise");
            if (halves_rows(T)) {   // the product as a part of a sum
                uint16_t* const d_part = zeros<uint16_t>((size_t) (T * rows) + 16);
                fq4_halves(m, act.a, T, d_part, nullptr);
                const auto part = host(d_part, (size_t) (T * rows) + 16);
                bool alike = true;
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t i = 0; i < rows; ++i) alike = alike && part[(size_t) (t * rows + i)] == half_of(y[(size_t) (t * ld + i)]);
                for (int i = 0; i < 16; ++i) alike = alike && part[(size_t) (T * rows) + i] == 0;
                expect(alike, "fq4_halves: fq4_rows' values as FP16, and nothing past them");
                cudaFree(d_part);
            }
            uint32_t* const d_peak = zeros<uint32_t>((size_t) T);
            float* const d_v = zeros<float>((size_t) (T * rows / 2));
            expect(!fq4_swiglu(Fq4{m.w, m.s, 0, m.K}, act.a, T, d_v, d_peak, nullptr), "fq4_swiglu: no rows are left");
            if (rows % 512 == 0) {   // the SwiGLU in the product's last step
                DevAct two(T, rows / 2), one(T, rows / 2);
                swiglu_quant(d_y, ld, T, rows / 2, two.a, nullptr);
                expect(fq4_swiglu(m, act.a, T, d_v, d_peak, nullptr), "fq4_swiglu: the call has its kernel");
                peak_quant(d_v, T, rows / 2, d_peak, one.a, nullptr);
                const auto bits = [&](const DevAct& x) {
                    return std::tuple(host(x.a.frag, act_frag_bytes(T, rows / 2) / 4), host(x.a.sum, act_sum_bytes(T, rows / 2) / 4),
                                      host(x.a.scale, (size_t) act_tokens(T)));
                };
                expect(bits(one) == bits(two), "fq4_swiglu and peak_quant: the bits of the product, then swiglu_quant");
                expect(host(d_peak, (size_t) T) == std::vector<uint32_t>((size_t) T, 0u), "peak_quant: the peaks are zeros again");
            } else {
                expect(!fq4_swiglu(m, act.a, T, d_v, d_peak, nullptr), "fq4_swiglu: a share whose halves are not whole groups is left");
            }
            for (void* p : {(void*) d_x, (void*) d_y, (void*) d_v, (void*) d_peak}) cudaFree(p);
        }
    }
}

void test_products() {
    const int64_t rows = 48, K = 512, ld = rows + 5;
    const Weights w = random_weights(rows, K, 7);
    const std::vector<uint32_t> wf = frag_codes(w), sf = frag_scales(w);
    Fq4 m;
    m.w = dev(wf);
    m.s = dev(sf);
    m.rows = rows;
    m.K = K;
    for (const int64_t T : {1, 5, 8, 13, 16, 24, 32, 70, 128, 180, 330}) {
        std::vector<float> x = rnd((size_t) (T * K), -3, 3, 20 + (unsigned) T);
        float* d_x = dev(x);
        DevAct act(T, K);
        quant(d_x, T, K, act.a);
        const auto scales = host(act.a.scale, (size_t) act_tokens(T));
        const auto sums = host(act.a.sum, act_sum_bytes(T, K) / 4);
        std::vector<std::vector<int>> q((size_t) T);
        bool quant_ok = true, pad_ok = true;
        for (int64_t t = 0; t < T; ++t) {
            q[(size_t) t] = act.values(t);
            float mx = 0;
            for (int64_t k = 0; k < K; ++k) mx = std::max(mx, std::fabs(x[(size_t) (t * K + k)]));
            const float sc = act_scale(mx);
            quant_ok = quant_ok && scales[(size_t) t] == sc;
            for (int64_t g = 0; g < K / kWGroup; ++g) {
                int s = 0;
                for (int64_t k = g * kWGroup; k < (g + 1) * kWGroup; ++k) {
                    const int want = (int) std::min(std::max(std::rint(x[(size_t) (t * K + k)] / sc), -127.0f), 127.0f);
                    quant_ok = quant_ok && q[(size_t) t][(size_t) k] == want;
                    s += want;
                }
                quant_ok = quant_ok && act.sum(sums, t, g) == (float) s;
            }
        }
        for (int64_t t = T; t < act_tokens(T); ++t) {
            const std::vector<int> z = act.values(t);
            pad_ok = pad_ok && scales[(size_t) t] == 0.0f && std::all_of(z.begin(), z.end(), [](int v) { return v == 0; });
        }
        expect(quant_ok, "gate_quant: the int8 values, their sums and the scale are the host's");
        expect(pad_ok, "gate_quant: the tokens past the call's are zero");
        if (T == 16) {
            // values whose quotient by the scale sits at a half or a few steps of a float from one: the kernel rounds
            // most values by a product and must give the division's integer on every one of these
            std::vector<float> xt((size_t) (T * K));
            for (int64_t t = 0; t < T; ++t) {
                const float mx = 3.0f * (1.0f + (float) t / 7.0f), sc = act_scale(mx);
                for (int64_t k = 0; k < K; ++k) {
                    float v = ((float) ((k * 37 + t * 11) % 253 - 126) + 0.5f) * sc;
                    const int steps = (int) (k % 9) - 4;
                    for (int i = 0; i < std::abs(steps); ++i) v = std::nextafter(v, steps > 0 ? 1e9f : -1e9f);
                    xt[(size_t) (t * K + k)] = v;
                }
                xt[(size_t) (t * K)] = mx;
            }
            DevAct at(T, K);
            quant(dev(xt), T, K, at.a);
            const auto st = host(at.a.scale, (size_t) act_tokens(T));
            bool tie_ok = true;
            int at_half = 0;
            for (int64_t t = 0; t < T; ++t) {
                const std::vector<int> qt = at.values(t);
                for (int64_t k = 0; k < K; ++k) {
                    const float quot = xt[(size_t) (t * K + k)] / st[(size_t) t];
                    at_half += std::fabs(quot - std::trunc(quot)) == 0.5f;
                    tie_ok = tie_ok && qt[(size_t) k] == (int) std::min(std::max(std::rint(quot), -127.0f), 127.0f);
                }
            }
            expect(tie_ok, "gate_quant: values at and beside a half round as the host's division does");
            expect(at_half > 100, "gate_quant: the test's values reach exact halves");
        }

        float* d_y = zeros<float>((size_t) (T * ld));
        fq4_rows(m, act.a, T, d_y, ld, nullptr);
        const auto y = host(d_y, (size_t) (T * ld));
        bool bits = true, stride = true;
        std::vector<float> got;
        std::vector<double> ref;
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t r = 0; r < rows; ++r) {
                float f = 0.0f;
                double d = 0.0;
                for (int64_t g = 0; g < K / kWGroup; ++g) {
                    int dot = 0, s = 0;
                    for (int64_t k = g * kWGroup; k < (g + 1) * kWGroup; ++k) {
                        dot += w.code(r, k) * q[(size_t) t][(size_t) k];
                        s += q[(size_t) t][(size_t) k];
                    }
                    f = std::fmaf(w.s(r, g), std::fmaf(w.o(r, g), (float) s, (float) dot), f);
                    d += (double) w.s(r, g) * ((double) dot + (double) w.o(r, g) * s);
                }
                const float v = y[(size_t) (t * ld + r)];
                bits = bits && v == f * scales[(size_t) t];
                got.push_back(v);
                ref.push_back(d * scales[(size_t) t]);
            }
            for (int64_t r = rows; r < ld; ++r) stride = stride && y[(size_t) (t * ld + r)] == 0.0f;
        }
        expect(bits, "fq4_rows: the host's integer dots in the kernel's fp32 order, bitwise");
        below(scaled_err(got, ref), 2e-6, "fq4_rows: against FP64");
        expect(stride, "fq4_rows: nothing written past a row's outputs");

        // a window's part sent from its product, as the norm on the other card reads it
        if (T <= kRows) {
            uint16_t* d_sent = zeros<uint16_t>(window_bytes(T, rows) / 2);
            float* d_same = zeros<float>((size_t) (T * ld));
            cudaMemset(d_sent, 0xff, window_bytes(T, rows));
            fq4_rows(m, act.a, T, d_same, ld, nullptr, 1.0f, 0.0f, d_sent);
            expect(host(d_same, (size_t) (T * ld)) == y, "fq4_rows: a call that sends keeps the bits of one that does not");
            const auto sent = host(d_sent, window_bytes(T, rows) / 2);
            bool sent_ok = true;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t r = 0; r < rows; ++r) sent_ok = sent_ok && sent[sent_at(t, r, T)] == half_of(y[(size_t) (t * ld + r)]);
            expect(sent_ok, "fq4_rows: the part it sends, each value as FP16, bitwise");
            bool kept = true;
            for (int64_t t = (T + 1) / 2 * 2; t < act_tokens(T); ++t)
                for (int64_t r = 0; r < rows; ++r) kept = kept && sent[sent_at(t, r, T)] == 0xffffu;
            expect(kept, "fq4_rows: the pairs of tokens past the window's last do not cross");
            const std::vector<float> own = rnd((size_t) (kRows * rows), -40, 40, 60 + (unsigned) T);
            float* d_own = dev(own);
            add_part(d_own, rows, T, d_sent, nullptr);
            const auto sum = host(d_own, own.size());
            bool sum_ok = true;
            for (int64_t t = 0; t < kRows; ++t)
                for (int64_t r = 0; r < rows; ++r) {
                    const float mine = own[(size_t) (t * rows + r)];
                    sum_ok = sum_ok && sum[(size_t) (t * rows + r)] == (t < T ? mine + h2f(sent[sent_at(t, r, T)]) : mine);
                }
            expect(sum_ok, "add_part: the part it reads added, bitwise, the rows past the window's as they were");
        }

        // a token alone against the same token among others
        if (T > 1) {
            const int64_t t = T - 1;
            float* d_x1 = dev(std::vector<float>(x.begin() + (size_t) (t * K), x.begin() + (size_t) ((t + 1) * K)));
            DevAct one(1, K);
            quant(d_x1, 1, K, one.a);
            float* d_y1 = zeros<float>((size_t) rows);
            fq4_rows(m, one.a, 1, d_y1, 0, nullptr);
            const auto y1 = host(d_y1, (size_t) rows);
            bool same = true;
            for (int64_t r = 0; r < rows; ++r) same = same && y1[(size_t) r] == y[(size_t) (t * ld + r)];
            expect(same, "fq4_rows: a token alone holds the bits it has among others");
        }
        // the head's soft cap
        if (T == 5) {
            const float mult = 0.196f, cap = 20.0f;
            float* d_c = zeros<float>((size_t) (T * ld));
            fq4_rows(m, act.a, T, d_c, ld, nullptr, mult, cap);
            const auto yc = host(d_c, (size_t) (T * ld));
            std::vector<float> gc;
            std::vector<double> rc;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t r = 0; r < rows; ++r) {
                    gc.push_back(yc[(size_t) (t * ld + r)]);
                    rc.push_back((double) cap * std::tanh((double) y[(size_t) (t * ld + r)] * mult / cap));
                }
            below(rel_err(gc, rc, 1e-3), 1e-5, "fq4_rows: the soft cap");
        }
    }
}

// ---- 1a. the BF16 projections of a block's rows -----------------------------------------------------------------------
void test_bf16_rows() {
    const int64_t N = 48, K = 768, ld = K + 6, ld_y = N + 2;
    const std::vector<float> wv = rnd((size_t) (N * K), -1, 1, 71);
    std::vector<uint16_t> w((size_t) (N * K));
    for (size_t i = 0; i < w.size(); ++i) w[i] = bk::bf16_from_f32(wv[i]);
    uint32_t* d_w = zeros<uint32_t>((size_t) (N * K) / 2);
    bf16_pack(dev(w), N, K, d_w, nullptr);
    // the packed order: tile n / 16, step k / 16, lane (g, q), then outputs g and g + 8 at columns 2q and 2q + 8 of the step
    const std::vector<uint32_t> pk = host(d_w, (size_t) (N * K) / 2);
    bool placed = true;
    for (int64_t tile = 0; tile < N / 16; ++tile)
        for (int64_t step = 0; step < K / 16; ++step)
            for (int lane = 0; lane < 32; ++lane)
                for (int e = 0; e < 4; ++e) {
                    const int64_t n = tile * 16 + lane / 4 + 8 * (e / 2), k = step * 16 + 2 * (lane % 4) + 8 * (e % 2);
                    const uint32_t want = (uint32_t) w[(size_t) (n * K + k)] | ((uint32_t) w[(size_t) (n * K + k + 1)] << 16);
                    placed = placed && pk[(size_t) (((tile * (K / 16) + step) * 32 + lane) * 4 + e)] == want;
                }
    expect(placed, "bf16_pack: every pair at its place");
    uint32_t* d_f = zeros<uint32_t>((size_t) K * 8);
    std::vector<float> first;
    for (const int64_t T : {1, 7, 8, 9, 16}) {
        std::vector<float> x = rnd((size_t) (16 * ld), -3, 3, 80);   // the same rows whatever T
        for (int64_t t = 0; t < 16; ++t)
            for (int64_t k = 0; k < K; ++k) x[(size_t) (t * ld + k)] *= t % 3 == 1 ? 1e-3f : 20.0f;
        float* d_y = zeros<float>((size_t) (16 * ld_y));
        bf16_rows(dev(x), ld, T, K, d_w, N, d_y, ld_y, d_f, nullptr);
        const std::vector<float> y = host(d_y, (size_t) (16 * ld_y));
        std::vector<float> got;
        std::vector<double> ref;
        bool kept = true;
        for (int64_t t = 0; t < 16; ++t)
            for (int64_t n = 0; n < ld_y; ++n) {
                const float v = y[(size_t) (t * ld_y + n)];
                if (t >= T || n >= N) {   // the rows past T and the stride's tail stay
                    kept = kept && v == 0.0f;
                    continue;
                }
                double s = 0;
                for (int64_t k = 0; k < K; ++k)
                    s += (double) bf16_round(x[(size_t) (t * ld + k)]) * (double) bk::f32_from_bf16(w[(size_t) (n * K + k)]);
                got.push_back(v);
                ref.push_back(s);
            }
        expect(kept, "bf16_rows writes only its rows' outputs");
        below(scaled_err(got, ref), 2e-6, "bf16_rows against FP64 over the rounded rows");
        // a row's bits do not depend on how many rows the call holds
        if (T == 1) first = got;
        else expect(std::equal(first.begin(), first.end(), got.begin()), "bf16_rows: a row's sums whatever the other rows");
    }
}

// ---- 1b. the 16-bit rounding and its products ------------------------------------------------------------------------
void test_wide() {
    const int64_t rows = 32, K = 768, ld = K + 3, n = 512, ld_gu = 2 * n + 8;
    const Weights w = random_weights(rows, K, 9);
    const std::vector<uint32_t> wf = frag_codes(w), sf = frag_scales(w);
    Fq4 m;
    m.w = dev(wf);
    m.s = dev(sf);
    m.rows = rows;
    m.K = K;
    for (const int64_t T : {1, 5, 16, 24, 70}) {
        std::vector<float> x = rnd((size_t) (T * ld), -3, 3, 50 + (unsigned) T);
        for (int64_t t = 0; t < T; ++t)   // rows of very different sizes, and values far below a row's largest
            for (int64_t k = 0; k < K; ++k) x[(size_t) (t * ld + k)] *= (t % 3 == 1 ? 1e-3f : 40.0f) * (k % 5 ? 1.0f : 1e-3f);
        DevAct act(T, K, true);
        wide_rows(dev(x), ld, T, K, act.a, nullptr);
        const auto scales = host(act.a.scale, (size_t) act_tokens(T));
        const auto sums = host(act.a.sum, act_sum_bytes(T, K) / 4);
        std::vector<std::vector<int>> q((size_t) T);
        bool quant_ok = true, pad_ok = true;
        for (int64_t t = 0; t < T; ++t) {
            q[(size_t) t] = act.values(t);
            float mx = 0;
            for (int64_t k = 0; k < K; ++k) mx = std::max(mx, std::fabs(x[(size_t) (t * ld + k)]));
            const float sc = std::max(mx / 32767.0f, 0x1p-60f);
            quant_ok = quant_ok && scales[(size_t) t] == sc;
            for (int64_t g = 0; g < K / kWGroup; ++g) {
                int s = 0;
                for (int64_t k = g * kWGroup; k < (g + 1) * kWGroup; ++k) {
                    const int want = (int) std::min(std::max(std::rint(x[(size_t) (t * ld + k)] / sc), -32767.0f), 32767.0f);
                    quant_ok = quant_ok && q[(size_t) t][(size_t) k] == want;
                    s += want;
                }
                quant_ok = quant_ok && act.sum(sums, t, g) == (float) s;
            }
        }
        for (int64_t t = T; t < act_tokens(T); ++t) {
            const std::vector<int> z = act.values(t);
            pad_ok = pad_ok && scales[(size_t) t] == 0.0f && std::all_of(z.begin(), z.end(), [](int v) { return v == 0; });
        }
        expect(quant_ok, "wide_rows: the 16-bit values, their sums and the scale are the host's");
        expect(pad_ok, "wide_rows: the tokens past the call's are zero");

        float* d_y = zeros<float>((size_t) (T * rows));
        fq4_rows(m, act.a, T, d_y, 0, nullptr);
        const auto y = host(d_y, (size_t) (T * rows));
        bool bits = true;
        std::vector<float> got;
        std::vector<double> ref, exact;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t r = 0; r < rows; ++r) {
                float f = 0.0f;
                double d = 0.0, e = 0.0;
                for (int64_t g = 0; g < K / kWGroup; ++g) {
                    int dot = 0, s = 0;
                    for (int64_t k = g * kWGroup; k < (g + 1) * kWGroup; ++k) {
                        dot += w.code(r, k) * q[(size_t) t][(size_t) k];
                        s += q[(size_t) t][(size_t) k];
                        e += ((double) w.code(r, k) + w.o(r, g)) * w.s(r, g) * x[(size_t) (t * ld + k)];
                    }
                    f = std::fmaf(w.s(r, g), std::fmaf(w.o(r, g), (float) s, (float) dot), f);
                    d += (double) w.s(r, g) * ((double) dot + (double) w.o(r, g) * s);
                }
                bits = bits && y[(size_t) (t * rows + r)] == f * scales[(size_t) t];
                got.push_back(y[(size_t) (t * rows + r)]);
                ref.push_back(d * scales[(size_t) t]);
                exact.push_back(e);
            }
        expect(bits, "fq4_rows: a 16-bit call's integer dots in the kernel's fp32 order, bitwise");
        below(scaled_err(got, ref), 2e-6, "fq4_rows: a 16-bit call against FP64");
        below(scaled_err(got, exact), 2e-4, "fq4_rows: a 16-bit call against the product of the rows before rounding");
    }
    // the SwiGLU rounded the same way: the device's exp may move a value by one step
    {
        const int64_t T = 7;
        const std::vector<float> gu = rnd((size_t) (T * ld_gu), -4, 4, 61);
        DevAct act(T, n, true);
        swiglu_wide(dev(gu), ld_gu, T, n, act.a, nullptr);
        const auto scales = host(act.a.scale, (size_t) act_tokens(T));
        const auto sums = host(act.a.sum, act_sum_bytes(T, n) / 4);
        bool near = true, sum_ok = true, scale_ok = true;
        for (int64_t t = 0; t < T; ++t) {
            const std::vector<int> q = act.values(t);
            std::vector<double> v((size_t) n);
            double mx = 0;
            for (int64_t i = 0; i < n; ++i) {
                const double g = gu[(size_t) (t * ld_gu + i)];
                v[(size_t) i] = g / (1.0 + std::exp(-g)) * gu[(size_t) (t * ld_gu + n + i)];
                mx = std::max(mx, std::fabs(v[(size_t) i]));
            }
            const double sc = scales[(size_t) t];
            scale_ok = scale_ok && std::fabs(sc - mx / 32767.0) <= mx / 32767.0 * 1e-5;
            for (int64_t i = 0; i < n; ++i) near = near && std::fabs(q[(size_t) i] - v[(size_t) i] / sc) <= 1.0;
            for (int64_t g = 0; g < n / kWGroup; ++g) {
                int s = 0;
                for (int64_t i = g * kWGroup; i < (g + 1) * kWGroup; ++i) s += q[(size_t) i];
                sum_ok = sum_ok && act.sum(sums, t, g) == (float) s;
            }
        }
        expect(scale_ok, "swiglu_wide: a token's scale is its largest magnitude over 32767");
        expect(near, "swiglu_wide: the 16-bit values within a step of the host's");
        expect(sum_ok, "swiglu_wide: the sums are those of the values held");
    }
}

// ---- 2. the embedding rows, the residual's step ----------------------------------------------------------------------
void test_residual() {
    const int64_t E = 768, V = 40, T = 11;
    const float eps = 1e-5f, post_eps = 1e-8f;
    const Weights emb = random_weights(V, E, 31);
    std::vector<int32_t> ids((size_t) T);
    for (int64_t t = 0; t < T; ++t) ids[(size_t) t] = (int32_t) ((t * 7 + 3) % V);
    float* d_h = zeros<float>((size_t) (T * E));
    embed_rows(dev(emb.codes), dev(emb.scale), dev(emb.offset), dev(ids), T, E, eps, d_h, nullptr);
    std::vector<float> h = host(d_h, (size_t) (T * E));
    {
        std::vector<double> ref;
        for (int64_t t = 0; t < T; ++t) {
            std::vector<double> row((size_t) E);
            double ss = 0;
            for (int64_t i = 0; i < E; ++i) {
                const int64_t id = ids[(size_t) t];
                const float wv = ((float) emb.code(id, i) + emb.o(id, i / kWGroup)) * emb.s(id, i / kWGroup);
                row[(size_t) i] = bf16_round(wv);
                ss += row[(size_t) i] * row[(size_t) i];
            }
            const double r = 1.0 / std::sqrt(ss / (double) E + eps);
            for (double v : row) ref.push_back(v * r);
        }
        below(rel_err(h, ref, 1e-4), 1e-5, "embed_rows: the BF16 rows through the norm");
        float* d_raw = zeros<float>((size_t) (T * E));
        embed_rows(dev(emb.codes), dev(emb.scale), dev(emb.offset), dev(ids), T, E, eps, d_raw, nullptr, false);
        const auto raw = host(d_raw, (size_t) (T * E));
        bool held = true;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < E; ++i) {
                const int64_t id = ids[(size_t) t];
                held = held && raw[(size_t) (t * E + i)] == bf16_round(((float) emb.code(id, i) + emb.o(id, i / kWGroup)) * emb.s(id, i / kWGroup));
            }
        expect(held, "embed_rows: the rows as held, without the norm");
    }
    // the update through its norm into the residual, then the next read rounded to int8
    for (const bool with_update : {false, true}) {
        const std::vector<float> upd = rnd((size_t) (T * E), -4e-3f, 4e-3f, 41), pg = rnd((size_t) E, 0.5f, 1.5f, 42),
                                 gn = rnd((size_t) E, 0.5f, 1.5f, 43);
        float* d_r = dev(h);
        DevAct act(T, E);
        residual_norm_quant(d_r, with_update ? dev(upd) : nullptr, with_update ? dev(pg) : nullptr, post_eps, dev(gn), eps, T, E,
                            act.a, nullptr);
        const auto h2 = host(d_r, (size_t) (T * E));
        const auto scales = host(act.a.scale, (size_t) act_tokens(T));
        std::vector<double> ref_h;
        bool quant_ok = true, scale_ok = true;
        for (int64_t t = 0; t < T; ++t) {
            double su = 0, ss = 0, am = 0;
            for (int64_t i = 0; i < E; ++i) su += (double) upd[(size_t) (t * E + i)] * upd[(size_t) (t * E + i)];
            const double ru = 1.0 / std::sqrt(su / (double) E + post_eps);
            std::vector<double> row((size_t) E), x((size_t) E);
            for (int64_t i = 0; i < E; ++i) {
                row[(size_t) i] = h[(size_t) (t * E + i)] + (with_update ? upd[(size_t) (t * E + i)] * ru * pg[(size_t) i] : 0.0);
                ss += row[(size_t) i] * row[(size_t) i];
            }
            const double r = 1.0 / std::sqrt(ss / (double) E + eps);
            for (int64_t i = 0; i < E; ++i) {
                x[(size_t) i] = row[(size_t) i] * r * gn[(size_t) i];
                am = std::max(am, std::fabs(x[(size_t) i]));
                ref_h.push_back(row[(size_t) i]);
            }
            const float sc = scales[(size_t) t];
            scale_ok = scale_ok && std::fabs(sc - am / 127.0) <= am / 127.0 * 2e-3;   // an FP16 step is 2^-10 of the value
            const std::vector<int> q = act.values(t);
            for (int64_t i = 0; i < E; ++i)
                quant_ok = quant_ok && std::fabs(q[(size_t) i] * (double) sc - x[(size_t) i]) <= sc * 0.501 + 1e-5;
        }
        below(scaled_err(h2, ref_h), 2e-6, with_update ? "residual_norm_quant: the update through its norm" : "residual_norm_quant: the residual kept");
        expect(scale_ok, "residual_norm_quant: a token's scale is its largest magnitude over 127 as FP16");
        expect(quant_ok, "residual_norm_quant: the int8 values within half a step of the read");
    }
}

// ---- 3 and 4. the heads, the caches and the attention ------------------------------------------------------------------
struct CellValue {
    float v[kHeadDim];
};
CellValue cell_values(const uint8_t* codes, int bits = 4) {
    CellValue c;
    if (bits == 8) {
        float scale[kHeadDim / kKvGroup];
        std::memcpy(scale, codes + kHeadDim, sizeof scale);
        for (int d = 0; d < kHeadDim; ++d) c.v[d] = (float) (int8_t) codes[d] * scale[d / kKvGroup];
        return c;
    }
    uint32_t words[kKvWords / 4];
    std::memcpy(words, codes + kKvCodes, kKvWords);
    for (int d = 0; d < kHeadDim; ++d) {
        const int code = (codes[d / 2] >> (4 * (d & 1))) & 15;
        c.v[d] = ((float) code + h2f(words[d / kKvGroup] >> 16)) * h2f(words[d / kKvGroup] & 0xffffu);
    }
    return c;
}

// `calls`: the rows of each call in turn; rows whose index in their call is not a multiple of `every` are not compared.
void test_attention(int n_head, int window, int64_t cap, int64_t positions, const std::vector<int>& calls, int every, int bits) {
    const int64_t ld = (2 * n_head + 2) * kHeadDim + 16, stride = kv_cell(bits) + 32, part_bytes = kv_cell(bits) / 2;
    const float eps = 1e-5f, qk = 3.87f;
    float inv[kHeadDim / 2];
    for (int i = 0; i < kHeadDim / 2; ++i) inv[i] = 1.0f / std::pow(500000.0f, (float) (2 * i) / (float) kHeadDim);
    float* d_inv = dev(std::vector<float>(inv, inv + kHeadDim / 2));
    uint16_t *d_k = zeros<uint16_t>((size_t) (cap * kHeadDim)), *d_v = zeros<uint16_t>((size_t) (cap * kHeadDim));
    uint8_t* d_cells = zeros<uint8_t>((size_t) (positions * stride));
    const WindowCache ring{d_k, d_v, cap};
    const CellCache cells{d_cells, stride, bits};
    // the rows the host keeps of every position: what the ring was given, and the heads
    std::vector<std::vector<float>> all_k, all_v;
    int64_t pos = 0;
    float* d_part = zeros<float>(attn_scratch_floats());
    for (const int T : calls) {
        std::vector<float> proj = rnd((size_t) (T * ld), -2, 2, 60 + (unsigned) pos);
        if (bits == 8)   // a group of the value that is all zero has the least scale
            for (int t = 0; t < T; t += 5) std::fill_n(&proj[(size_t) (t * ld + (2 * n_head + 1) * kHeadDim + kKvGroup)], kKvGroup, 0.0f);
        float* d_proj = dev(proj);
        float *d_q = zeros<float>((size_t) (T * n_head * kHeadDim)), *d_qg = zeros<float>((size_t) (T * n_head * kHeadDim));
        attn_prepare(d_proj, ld, T, n_head, pos, eps, qk, d_inv, d_q, &ring, nullptr, nullptr);
        attn_prepare(d_proj, ld, T, n_head, pos, eps, qk, nullptr, d_qg, nullptr, &cells, nullptr);
        const auto q = host(d_q, (size_t) (T * n_head * kHeadDim)), qg = host(d_qg, (size_t) (T * n_head * kHeadDim));
        const auto rk = host(d_k, (size_t) (cap * kHeadDim)), rv = host(d_v, (size_t) (cap * kHeadDim));
        const auto cb = host(d_cells, (size_t) (positions * stride));
        // a head through its norm, and rotated at a position
        auto head = [&](int64_t t, int s, bool rotate, double scale) {
            const float* x = &proj[(size_t) (t * ld + s * kHeadDim)];
            double ss = 0;
            for (int d = 0; d < kHeadDim; ++d) ss += (double) x[d] * x[d];
            std::vector<double> y(kHeadDim);
            for (int d = 0; d < kHeadDim; ++d) y[(size_t) d] = x[d] / std::sqrt(ss / kHeadDim + eps) * scale;
            if (!rotate) return y;
            std::vector<double> z(kHeadDim);
            for (int i = 0; i < kHeadDim / 2; ++i) {
                const float ang = (float) (pos + t) * inv[i];
                const double cs = bf16_round(std::cos(ang)), sn = bf16_round(std::sin(ang));
                z[(size_t) i] = y[(size_t) i] * cs - y[(size_t) i + 64] * sn;
                z[(size_t) i + 64] = y[(size_t) i + 64] * cs + y[(size_t) i] * sn;
            }
            return z;
        };
        // the rotation's cosine and sine are rounded to BF16: a last-place difference of the host's can move one a step
        double q_err = 0, qg_err = 0, k_err = 0, v_err = 0;
        bool cell_ok = true;
        for (int64_t t = 0; t < T; ++t) {
            for (int s = 0; s < n_head; ++s) {
                const auto ref = head(t, s, true, qk), ref_g = head(t, s, false, qk);
                for (int d = 0; d < kHeadDim; ++d) {
                    const size_t at = (size_t) ((t * n_head + s) * kHeadDim + d);
                    q_err = std::max(q_err, std::fabs(q[at] - ref[(size_t) d]));
                    qg_err = std::max(qg_err, std::fabs(qg[at] - ref_g[(size_t) d]));
                }
            }
            const auto kr = head(t, 2 * n_head, true, 1.0), kg = head(t, 2 * n_head, false, 1.0);
            const float* vx = &proj[(size_t) (t * ld + (2 * n_head + 1) * kHeadDim)];
            const size_t cell = (size_t) (((pos + t) % cap) * kHeadDim);
            std::vector<float> krow(kHeadDim), vrow(kHeadDim);
            for (int d = 0; d < kHeadDim; ++d) {
                krow[(size_t) d] = h2f(rk[cell + (size_t) d]);
                vrow[(size_t) d] = h2f(rv[cell + (size_t) d]);
                k_err = std::max(k_err, std::fabs(krow[(size_t) d] - kr[(size_t) d]));
                v_err = std::max(v_err, std::fabs((double) vrow[(size_t) d] - vx[d]));
            }
            all_k.push_back(krow);
            all_v.push_back(vrow);
            // a cell's groups: the recipe's scale and offset of the group's range, each code within half a step
            const uint8_t* c = &cb[(size_t) ((pos + t) * stride)];
            for (int part = 0; part < 2; ++part) {
                const uint8_t* codes = c + part * part_bytes;
                const CellValue got = cell_values(codes, bits);
                if (bits == 8) {
                    float scale[kHeadDim / kKvGroup];
                    std::memcpy(scale, codes + kHeadDim, sizeof scale);
                    for (int gq = 0; gq < kHeadDim / kKvGroup; ++gq) {
                        double top = 0;
                        for (int d = gq * kKvGroup; d < (gq + 1) * kKvGroup; ++d) top = std::max(top, std::fabs(part ? (double) vx[d] : kg[(size_t) d]));
                        cell_ok = cell_ok && std::fabs(scale[gq] - std::max(top / 127, 0x1p-24)) <= top * 1e-7;
                        for (int d = gq * kKvGroup; d < (gq + 1) * kKvGroup; ++d)
                            cell_ok = cell_ok && std::fabs(got.v[d] - (part ? (double) vx[d] : kg[(size_t) d])) <= scale[gq] * 0.501;
                    }
                    continue;
                }
                uint32_t words[kKvWords / 4];
                std::memcpy(words, codes + kKvCodes, kKvWords);
                for (int gq = 0; gq < kHeadDim / kKvGroup; ++gq) {
                    double lo = 1e30, hi = -1e30;
                    for (int d = gq * kKvGroup; d < (gq + 1) * kKvGroup; ++d) {
                        const double x = part ? (double) vx[d] : kg[(size_t) d];
                        lo = std::min(lo, x);
                        hi = std::max(hi, x);
                    }
                    const double sc = h2f(words[gq] & 0xffffu), want = (hi - lo) / 15.0;
                    cell_ok = cell_ok && std::fabs(sc - want) <= want * 3e-3 && std::fabs(h2f(words[gq] >> 16) * sc - lo) <= sc * 0.02 + std::fabs(lo) * 3e-3;
                    for (int d = gq * kKvGroup; d < (gq + 1) * kKvGroup; ++d) {
                        const double x = part ? (double) vx[d] : kg[(size_t) d];
                        cell_ok = cell_ok && std::fabs(got.v[d] - x) <= sc * 0.52 + 1e-5;
                    }
                }
            }
        }
        expect(q_err < 0.05 && qg_err < 1e-4, "attn_prepare: the query heads' norm, scale and rotation");
        expect(k_err < 0.02 && v_err < 2e-3, "attn_prepare: the ring's key (normed, rotated) and value as FP16");
        expect(cell_ok, "attn_prepare: a cell's scale, offset and codes are the recipe's");

        // the attention over what the caches hold
        float *d_o = zeros<float>((size_t) (T * n_head * kHeadDim)), *d_og = zeros<float>((size_t) (T * n_head * kHeadDim));
        window_attn(d_q, ring, n_head, pos, T, window, d_part, d_o, nullptr);
        cell_attn(d_qg, cells, n_head, pos, T, d_part, d_og, nullptr);
        const auto o = host(d_o, (size_t) (T * n_head * kHeadDim)), og = host(d_og, (size_t) (T * n_head * kHeadDim));
        // per compared head, the largest difference over the head's largest magnitude
        double err_w = 0, err_g = 0;
        for (int64_t t = 0; t < T; ++t) {
            if (t % every != 0 && t != T - 1) continue;
            for (int s = 0; s < n_head; ++s)
                for (int mode = 0; mode < 2; ++mode) {
                    const int64_t p = pos + t, lo = mode ? 0 : std::max<int64_t>(0, p - window + 1);
                    const size_t at = (size_t) ((t * n_head + s) * kHeadDim);
                    const float* qv = &(mode ? qg : q)[at];
                    std::vector<double> sc;
                    std::vector<CellValue> vv;
                    double top = -1e300;
                    for (int64_t j = lo; j <= p; ++j) {
                        CellValue kc, vc;
                        if (mode) {
                            kc = cell_values(&cb[(size_t) (j * stride)], bits);
                            vc = cell_values(&cb[(size_t) (j * stride)] + part_bytes, bits);
                        } else {
                            std::copy(all_k[(size_t) j].begin(), all_k[(size_t) j].end(), kc.v);
                            std::copy(all_v[(size_t) j].begin(), all_v[(size_t) j].end(), vc.v);
                        }
                        double d = 0;
                        for (int i = 0; i < kHeadDim; ++i) d += (double) qv[i] * kc.v[i];
                        sc.push_back(d / std::sqrt((double) kHeadDim));
                        top = std::max(top, sc.back());
                        vv.push_back(vc);
                    }
                    double total = 0, big = 0, diff = 0;
                    std::vector<double> acc(kHeadDim, 0.0);
                    for (size_t j = 0; j < sc.size(); ++j) {
                        const double pr = std::exp(sc[j] - top);
                        total += pr;
                        for (int i = 0; i < kHeadDim; ++i) acc[(size_t) i] += pr * vv[j].v[i];
                    }
                    const float* got = &(mode ? og : o)[at];
                    for (int i = 0; i < kHeadDim; ++i) {
                        big = std::max(big, std::fabs(acc[(size_t) i] / total));
                        diff = std::max(diff, std::fabs(got[i] - acc[(size_t) i] / total));
                    }
                    (mode ? err_g : err_w) = std::max(mode ? err_g : err_w, diff / std::max(big, 1e-6));
                }
        }
        below(err_w, 1e-2, "window_attn: against FP64 over the ring's rows, across its wrap");
        below(err_g, 1e-2, "cell_attn: against FP64 over the cells");

        // a window's calls that read their position on the card hold the bits of those told it
        if (T <= kRows) {
            const size_t n = (size_t) (T * n_head * kHeadDim);
            const int32_t* now = dev(std::vector<int32_t>{(int32_t) pos});
            float *d_q2 = zeros<float>(n), *d_o2 = zeros<float>(n);
            const auto same = [&](const float* x, const float* y) { return host(x, n) == host(y, n); };
            attn_prepare(d_proj, ld, T, n_head, 0, eps, qk, d_inv, d_q2, &ring, nullptr, nullptr, nullptr, now);
            window_attn(d_q2, ring, n_head, 0, T, window, d_part, d_o2, nullptr, nullptr, now);
            expect(same(d_q, d_q2) && same(d_o, d_o2), "window_attn: the position read on the card");
            attn_prepare(d_proj, ld, T, n_head, 0, eps, qk, nullptr, d_q2, nullptr, &cells, nullptr, nullptr, now);
            cell_attn(d_q2, cells, n_head, 0, T, d_part, d_o2, nullptr, nullptr, now);
            expect(same(d_qg, d_q2) && same(d_og, d_o2), "cell_attn: the position read on the card");
        }

        // rows hold their chunk's bits in calls of any size that take its splits
        if (T > kRows) {
            const size_t row = (size_t) n_head * kHeadDim, n = (size_t) T * row;
            float *d_o2 = zeros<float>(n), *d_og2 = zeros<float>(n);
            for (int64_t t = 0, m; t < T; t += m) {
                m = std::min<int64_t>(t ? T : T / 3 + 5, T - t);
                window_attn(d_q + (size_t) t * row, ring, n_head, pos + t, m, window, d_part, d_o2 + (size_t) t * row, nullptr, nullptr, nullptr,
                            attn_splits(T, 0));
                cell_attn(d_qg + (size_t) t * row, cells, n_head, pos + t, m, d_part, d_og2 + (size_t) t * row, nullptr, nullptr, nullptr,
                          attn_splits(T, pos + T));
            }
            expect(host(d_o2, n) == o, "window_attn: a chunk's rows in two calls with its splits hold its bits");
            expect(host(d_og2, n) == og, "cell_attn: a chunk's rows in two calls with its splits hold its bits");
        }

        // a row alone holds the bits it has in its window
        if (T > 1 && T <= kRows) {
            const int64_t t = T - 1;
            float* d_o1 = zeros<float>((size_t) (n_head * kHeadDim));
            window_attn(d_q + (size_t) (t * n_head * kHeadDim), ring, n_head, pos + t, 1, window, d_part, d_o1, nullptr);
            const auto o1 = host(d_o1, (size_t) (n_head * kHeadDim));
            expect(std::equal(o1.begin(), o1.end(), o.begin() + (size_t) (t * n_head * kHeadDim)), "window_attn: a row alone holds the bits it has in its window");
            float* d_g1 = zeros<float>((size_t) (n_head * kHeadDim));
            cell_attn(d_qg + (size_t) (t * n_head * kHeadDim), cells, n_head, pos + t, 1, d_part, d_g1, nullptr);
            const auto g1 = host(d_g1, (size_t) (n_head * kHeadDim));
            expect(std::equal(g1.begin(), g1.end(), og.begin() + (size_t) (t * n_head * kHeadDim)), "cell_attn: a row alone holds the bits it has in its window");
        }
        pos += T;
    }
}

// The block drafter's: T rows of n_head heads over n_kv, each row from its own window's first position to the block's last.
void test_block_attention(int n_head, int n_kv, int T, int window, int64_t cap) {
    const auto f16 = [](const std::vector<float>& x) {
        std::vector<uint16_t> h(x.size());
        std::transform(x.begin(), x.end(), h.begin(), [](float v) { return bk::f16_from_f32(v); });
        return h;
    };
    const size_t width = (size_t) n_kv * kHeadDim;
    const auto k = f16(rnd((size_t) cap * width, -2, 2, 71)), v = f16(rnd((size_t) cap * width, -2, 2, 72));
    const auto q = rnd((size_t) (T * n_head * kHeadDim), -2, 2, 73);
    const WindowCache ring{dev(k), dev(v), cap};
    float *d_q = dev(q), *d_o = zeros<float>(q.size()), *d_part = zeros<float>(block_attn_scratch_floats(T, n_head));
    struct At { int64_t from, pos; };
    for (const auto [from, pos] : {At{0, 1}, At{0, 45}, At{0, window - 3}, At{44, 45}, At{40, 45}, At{2 * cap + 1, 2 * cap + 40},
                                   At{0, 3 * cap - 7}, At{0, 3 * cap + 5}, At{3 * cap + 4, 3 * cap + 5}}) {
        block_attn(d_q, ring, n_head, n_kv, from, pos, T, window, d_part, d_o, nullptr);
        const auto o = host(d_o, q.size());
        double err = 0;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < n_head; ++h) {
                const float* qv = &q[(size_t) (t * n_head + h) * kHeadDim];
                const int64_t lo = std::max(from, pos + t - window + 1), n = pos + T - lo;
                std::vector<double> sc((size_t) n), acc(kHeadDim, 0.0);
                const auto at = [&](int64_t j) { return (size_t) ((lo + j) % cap) * width + (size_t) (h / (n_head / n_kv)) * kHeadDim; };
                for (int64_t j = 0; j < n; ++j) {
                    for (int i = 0; i < kHeadDim; ++i) sc[(size_t) j] += (double) qv[i] * h2f(k[at(j) + (size_t) i]);
                    sc[(size_t) j] /= std::sqrt((double) kHeadDim);
                }
                const double top = *std::max_element(sc.begin(), sc.end());
                double total = 0, big = 0, diff = 0;
                for (int64_t j = 0; j < n; ++j) {
                    const double pr = std::exp(sc[(size_t) j] - top);
                    total += pr;
                    for (int i = 0; i < kHeadDim; ++i) acc[(size_t) i] += pr * h2f(v[at(j) + (size_t) i]);
                }
                for (int i = 0; i < kHeadDim; ++i) {
                    big = std::max(big, std::fabs(acc[(size_t) i] / total));
                    diff = std::max(diff, std::fabs(o[(size_t) (t * n_head + h) * kHeadDim + (size_t) i] - acc[(size_t) i] / total));
                }
                err = std::max(err, diff / std::max(big, 1e-6));
            }
        below(err, 1e-2, "block_attn: against FP64 over the ring's rows, across its wrap");
    }
}

// ---- 5. the gate and the SwiGLU ----------------------------------------------------------------------------------------
void test_glue() {
    const int64_t T = 9, n = 768, ld = 2 * n + 24;
    const std::vector<float> att = rnd((size_t) (T * n), -2, 2, 81), gate = rnd((size_t) (T * ld), -4, 4, 82);
    DevAct ao(T, n), ah(T, n);
    gate_quant(dev(att), dev(gate), ld, T, n, ao.a, nullptr);
    swiglu_quant(dev(gate), ld, T, n, ah.a, nullptr);
    std::vector<double> ref_og, ref_hh;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < n; ++i) {
            const double g = gate[(size_t) (t * ld + i)];
            ref_og.push_back(att[(size_t) (t * n + i)] / (1.0 + std::exp(-g)));
            ref_hh.push_back(g / (1.0 + std::exp(-g)) * gate[(size_t) (t * ld + n + i)]);
        }
    // the int8 rows: the values within half a step, the step their own largest magnitude's
    const auto rounded = [&](const DevAct& act, const std::vector<double>& v) {
        const auto scales = host(act.a.scale, (size_t) act_tokens(T));
        const auto sums = host(act.a.sum, act_sum_bytes(T, n) / 4);
        bool ok = true;
        for (int64_t t = 0; t < T; ++t) {
            const std::vector<int> q = act.values(t);
            double mx = 0;
            for (int64_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(v[(size_t) (t * n + i)]));
            const double sc = scales[(size_t) t];
            ok = ok && std::fabs(sc - act_scale((float) mx)) <= sc * 0x1p-10;   // an FP16 step where the maxima straddle one
            for (int64_t g = 0; g < n / kWGroup; ++g) {
                int s = 0;
                for (int64_t i = g * kWGroup; i < (g + 1) * kWGroup; ++i) {
                    ok = ok && std::fabs(q[(size_t) i] - v[(size_t) (t * n + i)] / sc) <= 0.5 + 1e-3 && std::abs(q[(size_t) i]) <= 127;
                    s += q[(size_t) i];
                }
                ok = ok && act.sum(sums, t, g) == (float) s;
            }
        }
        for (int64_t t = T; t < act_tokens(T); ++t) {
            const std::vector<int> z = act.values(t);
            ok = ok && scales[(size_t) t] == 0.0f && std::all_of(z.begin(), z.end(), [](int x) { return x == 0; });
        }
        return ok;
    };
    expect(rounded(ao, ref_og), "gate_quant: the row rounded to int8 by its own largest magnitude, zeros past the call's tokens");
    expect(rounded(ah, ref_hh), "swiglu_quant: the row rounded to int8 by its own largest magnitude, zeros past the call's tokens");
}

// ---- 5a. a row in a window's call and in a longer one -----------------------------------------------------------------
// Everything a call left for row t: the values `out` holds, the row's scale, its int8 values and its groups' sums.
struct RowBits {
    std::vector<float> out, sums;
    std::vector<int> q;
    float scale = 0.0f;
    bool operator==(const RowBits& o) const {
        return scale == o.scale && q == o.q && out.size() == o.out.size() && sums.size() == o.sums.size() &&
               std::memcmp(out.data(), o.out.data(), out.size() * 4) == 0 && std::memcmp(sums.data(), o.sums.data(), sums.size() * 4) == 0;
    }
};
RowBits row_bits(const float* d_out, const DevAct& a, int64_t t, int64_t n) {
    RowBits r;
    r.out = host(d_out + (size_t) (t * n), (size_t) n);
    r.q = a.values(t);
    r.scale = host(a.a.scale, (size_t) act_tokens(a.T))[(size_t) t];
    const auto sums = host(a.a.sum, act_sum_bytes(a.T, a.K) / 4);
    for (int64_t g = 0; g < n / kWGroup; ++g) r.sums.push_back(a.sum(sums, t, g));
    return r;
}
// `call(first, rows, out, act)` runs rows [first, first + rows) of the same T rows into out (rows x n) and act.
template <class Call>
bool calls_alike(int64_t T, int64_t n, const Call& call) {
    float* d_all = zeros<float>((size_t) (T * n));
    DevAct all(T, n);
    call(0, T, d_all, all);
    bool same = true;
    const int64_t sizes[] = {kRows, 1, 7, kRows, 3};
    int64_t t0 = 0;
    for (int k = 0; t0 < T; ++k) {
        const int64_t rows = std::min<int64_t>(sizes[k % 5], T - t0);
        float* d_part = zeros<float>((size_t) (rows * n));
        DevAct part(rows, n);
        call(t0, rows, d_part, part);
        for (int64_t t = 0; t < rows; ++t) same = same && row_bits(d_part, part, t, n) == row_bits(d_all, all, t0 + t, n);
        t0 += rows;
    }
    return same;
}
void test_row_calls() {
    const int64_t T = 2 * kRows + 11;
    const float eps = 1e-5f, post_eps = 1e-8f;
    // the residual's step, with and without an update: the model's width, whose window rows have their own kernel,
    // and another
    for (const int64_t E : {(int64_t) 6656, (int64_t) 12032}) {
        const std::vector<float> h = rnd((size_t) (T * E), -2.0f, 2.0f, 91), upd = rnd((size_t) (T * E), -4e-3f, 4e-3f, 92),
                                 pg = rnd((size_t) E, 0.5f, 1.5f, 93), gn = rnd((size_t) E, 0.5f, 1.5f, 94);
        const float *d_pg = dev(pg), *d_gn = dev(gn);
        for (const bool with_update : {false, true}) {
            const bool same = calls_alike(T, E, [&](int64_t first, int64_t rows, float* out, DevAct& act) {
                const std::vector<float> hs(h.begin() + (size_t) (first * E), h.begin() + (size_t) ((first + rows) * E)),
                    us(upd.begin() + (size_t) (first * E), upd.begin() + (size_t) ((first + rows) * E));
                float* d_h = dev(hs);
                residual_norm_quant(d_h, with_update ? dev(us) : nullptr, with_update ? d_pg : nullptr, post_eps, d_gn, eps, rows, E,
                                    act.a, nullptr);
                cudaMemcpy(out, d_h, (size_t) (rows * E) * 4, cudaMemcpyDeviceToDevice);
            });
            expect(same, with_update ? "residual_norm_quant: a row's bits in a window's call and in a longer one, with an update"
                                     : "residual_norm_quant: a row's bits in a window's call and in a longer one");
        }
        if (E == 6656) {   // the update in two parts against their sum taken first
            std::vector<float> other = rnd((size_t) (T * E), -4e-3f, 4e-3f, 97);
            other[5] = 1e6f;
            float *d_sum = dev(upd), *d_other = dev(other), *d_h0 = dev(h), *d_h1 = dev(h);
            DevAct a0(T, E), a1(T, E);
            residual_norm_quant(d_h1, d_sum, d_pg, post_eps, d_gn, eps, T, E, a1.a, nullptr, nullptr, 0.0f, d_other);
            bk::pair_sum_half_local(d_sum, d_other, T * E, nullptr);
            residual_norm_quant(d_h0, d_sum, d_pg, post_eps, d_gn, eps, T, E, a0.a, nullptr);
            bool same = true;
            for (int64_t t = 0; t < T; ++t) same = same && row_bits(d_h0, a0, t, E) == row_bits(d_h1, a1, t, E);
            expect(same, "residual_norm_quant: an update in two parts leaves the bits of their FP16 sum");
            for (const bool edit : {false, true}) {   // the parts as FP16
                std::vector<uint16_t> one((size_t) (T * E)), two((size_t) (T * E));
                for (size_t i = 0; i < one.size(); ++i) one[i] = half_of(upd[i]), two[i] = half_of(other[i]);
                const float* const d_edit = edit ? dev(rnd((size_t) E, -0.02f, 0.02f, 98)) : nullptr;
                float *d_h2 = dev(h), *d_h3 = dev(h);
                DevAct a2(T, E), a3(T, E);
                residual_norm_quant(d_h2, dev(upd), d_pg, post_eps, d_gn, eps, T, E, a2.a, nullptr, d_edit, 0.75f, d_other);
                residual_sum_quant(d_h3, dev(one), dev(two), d_pg, post_eps, d_gn, eps, T, E, a3.a, nullptr, d_edit, 0.75f);
                bool alike = true;
                for (int64_t t = 0; t < T; ++t) alike = alike && row_bits(d_h2, a2, t, E) == row_bits(d_h3, a3, t, E);
                expect(alike, edit ? "residual_sum_quant: residual_norm_quant's bits, with an edit" : "residual_sum_quant: residual_norm_quant's bits");
            }
            // the same of a part that came over the link: this card plays both, its box the one it tells
            uint32_t* words = zeros<uint32_t>(4);
            void* const d_meet = zeros<uint8_t>(meet_bytes());
            constexpr uint32_t kBase = 5;   // a count's part that the card's memory holds
            const uint32_t* const d_base = dev(std::vector<uint32_t>{kBase});
            PeerPart link;
            link.sent = words;
            link.x.sent = words;
            link.x.box = link.x.peer_box = words + 1;
            link.x.abort = words + 3;
            // norm_rows' products: a card's two shares, and both of its kinds with row tiles that do not fill the last block
            std::vector<Fq4> shares;
            for (const int64_t share : {4352, 2064, 19968, 8208}) {
                const Weights w = random_weights(share, E, 96 + (unsigned) share);
                shares.push_back({dev(frag_codes(w)), dev(frag_scales(w)), share, E});
            }
            for (const int64_t rows : {(int64_t) 1, (int64_t) 7, (int64_t) 8, (int64_t) 11, (int64_t) kRows}) {
                std::vector<uint16_t> part(window_bytes(rows, E) / 2);
                for (int64_t t = 0; t < rows; ++t)
                    for (int64_t r = 0; r < E; ++r) part[sent_at(t, r, rows)] = half_of(other[(size_t) (t * E + r)]);
                link.recv = dev(part);
                ++link.count;
                for (const auto& [box, base] : {std::pair<void*, const uint32_t*>{nullptr, nullptr}, {d_meet, nullptr}, {nullptr, d_base}, {d_meet, d_base}}) {
                    if (box || base) ++link.count;
                    PeerPart call = link;
                    if ((call.base = base)) call.count -= kBase;
                    float *d_mine = dev(upd), *d_h2 = dev(h);
                    DevAct a2(rows, E);
                    residual_norm_quant(d_h2, d_mine, d_pg, post_eps, d_gn, eps, rows, E, a2.a, nullptr, nullptr, 0.0f, nullptr, call, box);
                    same = host(words, 2) == std::vector<uint32_t>{link.count, link.count};
                    for (int64_t t = 0; t < rows; ++t) same = same && row_bits(d_h0, a0, t, E) == row_bits(d_h2, a2, t, E);
                    expect(same, box ? "residual_norm_quant: the same with its rows dealt to blocks"
                                     : "residual_norm_quant: the other card's part, off the link, leaves the bits of their FP16 sum");
                    if (!box) continue;
                    for (const Fq4& w : shares) {
                        float *d_h3 = dev(h), *d_y = zeros<float>((size_t) (rows * w.rows)), *d_y3 = zeros<float>((size_t) (rows * w.rows));
                        DevAct a3(rows, E);
                        ++link.count, ++call.count;
                        const bool ran = norm_rows(d_h3, d_mine, d_pg, post_eps, d_gn, eps, rows, E, a3.a, call, box, w, d_y3, nullptr);
                        fq4_rows(w, a2.a, rows, d_y, 0, nullptr);
                        same = ran && host(words, 2) == std::vector<uint32_t>{link.count, link.count} &&
                               host(d_y, (size_t) (rows * w.rows)) == host(d_y3, (size_t) (rows * w.rows)) &&
                               host(a2.a.frag, act_frag_bytes(rows, E) / 4) == host(a3.a.frag, act_frag_bytes(rows, E) / 4) &&
                               host(a2.a.sum, act_sum_bytes(rows, E) / 4) == host(a3.a.sum, act_sum_bytes(rows, E) / 4);
                        for (int64_t t = 0; t < rows; ++t) same = same && row_bits(d_h2, a2, t, E) == row_bits(d_h3, a3, t, E);
                        expect(same, "norm_rows: the bits of residual_norm_quant and of fq4_rows");
                        for (void* q : {(void*) d_h3, (void*) d_y, (void*) d_y3, (void*) a3.a.frag, (void*) a3.a.sum, (void*) a3.a.scale}) cudaFree(q);
                    }
                    const Fq4 few{shares[0].w, shares[0].s, 1024, E};   // fewer blocks than the norm's
                    expect(!norm_rows(d_h2, d_mine, d_pg, post_eps, d_gn, eps, rows, E, a2.a, call, box, few, d_mine, nullptr),
                           "norm_rows: a share of few rows is left to the two calls");
                }
            }
            for (const Fq4& w : shares) cudaFree(const_cast<uint32_t*>(w.w)), cudaFree(const_cast<uint32_t*>(w.s));
        }
    }
    for (const int64_t n : {(int64_t) 2048, (int64_t) 9984, (int64_t) 12032}) {
        const int64_t ld = 2 * n + 64;
        const std::vector<float> att = rnd((size_t) (T * n), -2, 2, 95), gate = rnd((size_t) (T * ld), -4, 4, 96);
        const float *d_att = dev(att), *d_gate = dev(gate);
        expect(calls_alike(T, n, [&](int64_t first, int64_t rows, float*, DevAct& act) {
                   gate_quant(d_att + (size_t) (first * n), d_gate + (size_t) (first * ld), ld, rows, n, act.a, nullptr);
               }),
               "gate_quant: a row's bits in a window's call and in a longer one");
        expect(calls_alike(T, n, [&](int64_t first, int64_t rows, float*, DevAct& act) {
                   swiglu_quant(d_gate + (size_t) (first * ld), ld, rows, n, act.a, nullptr);
               }),
               "swiglu_quant: a row's bits in a window's call and in a longer one");
        void* const d_meet = zeros<uint8_t>(meet_bytes());
        expect(calls_alike(T, n, [&](int64_t first, int64_t rows, float*, DevAct& act) {
                   gate_quant(d_att + (size_t) (first * n), d_gate + (size_t) (first * ld), ld, rows, n, act.a, nullptr, d_meet);
               }),
               "gate_quant: a row's bits dealt to blocks and in a longer call");
        expect(calls_alike(T, n, [&](int64_t first, int64_t rows, float*, DevAct& act) {
                   swiglu_quant(d_gate + (size_t) (first * ld), ld, rows, n, act.a, nullptr, d_meet);
               }),
               "swiglu_quant: a row's bits dealt to blocks and in a longer call");
    }
}

struct EditStorage {
    std::vector<void*> buffers;
    cudaStream_t side = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    EditStorage() = default;
    EditStorage(const EditStorage&) = delete;
    EditStorage& operator=(const EditStorage&) = delete;
    ~EditStorage() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        if (side) cudaStreamDestroy(side);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        for (auto* p : buffers) cudaFree(p);
    }
    template <class T>
    T* alloc(size_t n) {
        buffers.push_back(nullptr);
        check_cuda(cudaMalloc(&buffers.back(), n * sizeof(T)));
        return static_cast<T*>(buffers.back());
    }
    template <class T>
    T* copy(const std::vector<T>& v) {
        auto* p = alloc<T>(v.size());
        check_cuda(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    DevAct act(int rows, int width) {
        return {{alloc<uint32_t>(act_frag_bytes(rows, width) / 4), alloc<float>(act_sum_bytes(rows, width) / 4),
                 alloc<float>(act_tokens(rows))}, rows, width};
    }
};

// A ready peer makes the same input available to both paths. A real link is checked separately in the engine.
struct EditRows {
    static constexpr int E = 6656;
    static constexpr uint32_t base = 5;
    static constexpr float eps = 1e-5f, post_eps = 1e-8f;
    std::vector<float> h, mine, other, pg, gain, basis;
    EditStorage storage;
    float *d_pg, *d_gain, *d_basis;
    uint32_t *meet, *words;
    PeerPart link;

    EditRows(unsigned seed) : h(rnd(kRows * E, -2, 2, seed)), mine(rnd(kRows * E, -0.004f, 0.004f, seed + 1)),
                              other(rnd(kRows * E, -0.004f, 0.004f, seed + 2)), pg(rnd(E, 0.5f, 1.5f, seed + 3)),
                              gain(rnd(E, 0.5f, 1.5f, seed + 4)), basis(rnd(E, -1, 1, seed + 5)) {
        double norm = 0;
        for (float v : basis) norm += (double) v * v;
        for (float& v : basis) v = (float) (v / std::sqrt(norm));
        d_pg = storage.copy(pg), d_gain = storage.copy(gain), d_basis = storage.copy(basis);
        meet = storage.copy(std::vector<uint32_t>(meet_bytes() / 4));
        words = storage.copy(std::vector<uint32_t>{0, 0, 1u << 30, 0, base});
        link.x.sent = link.sent = words;
        link.x.peer_box = words + 1;
        link.x.box = words + 2;
        link.x.abort = words + 3;
        link.base = words + 4;
    }
    void run(float* residual, const float* update, int rows, const DevAct& a, float strength, bool split) {
        ++link.count;
        residual_norm_quant(residual, update, d_pg, post_eps, d_gain, eps, rows, E, a.a, nullptr,
                            strength ? d_basis : nullptr, strength, nullptr, link, split ? meet : nullptr);
    }

    // FP16 is the link format. All arithmetic after unpacking the parts is in double precision.
    void reference(int t, float strength, const RowBits& got, double& abs_max, double& rel_max) const {
        std::vector<double> u(E), ref(E);
        double dot = 0, su = 0, ss = 0, am = 0;
        for (int i = 0; i < E; ++i) {
            const int at = t * E + i;
            u[i] = (double) h2f(half_of(mine[at])) + h2f(half_of(other[at]));
            dot += basis[i] * u[i];
        }
        for (int i = 0; i < E; ++i) {
            u[i] -= (double) strength * basis[i] * dot;
            su += u[i] * u[i];
        }
        const double ru = 1.0 / std::sqrt(su / E + post_eps);
        for (int i = 0; i < E; ++i) {
            ref[i] = h[t * E + i] + u[i] * ru * pg[i];
            ss += ref[i] * ref[i];
            const double err = std::fabs(ref[i] - got.out[i]);
            abs_max = std::max(abs_max, err);
            rel_max = std::max(rel_max, err / std::max(std::fabs(ref[i]), 1e-30));
        }
        below(scaled_err(got.out, ref), 2e-6, "edited residual against FP64");
        const double r = 1.0 / std::sqrt(ss / E + eps);
        bool quant = true;
        for (int g = 0; g < E / kWGroup; ++g) {
            int sum = 0;
            for (int i = g * kWGroup; i < (g + 1) * kWGroup; ++i) {
                const double x = ref[i] * r * gain[i];
                am = std::max(am, std::fabs(x));
                quant &= std::isfinite(got.out[i]) && std::abs(got.q[i]) <= 127 &&
                         std::fabs(got.q[i] * (double) got.scale - x) <= 0.501 * got.scale + 1e-5;
                sum += got.q[i];
            }
            quant &= got.sums[g] == (float) sum;
        }
        expect(quant && h2f(bk::f16_from_f32(got.scale)) == got.scale && std::fabs(got.scale - am / 127) <= 2e-3 * am / 127,
               "edited FP16 scale, int8 values and sums against FP64");
    }
};

template <class T>
bool same_bits(const T* a, const T* b, size_t n) {
    return std::memcmp(host(a, n).data(), host(b, n).data(), n * sizeof(T)) == 0;
}

bool same_act(const DevAct& a, const DevAct& b) {
    return a.T == b.T && a.K == b.K && same_bits(a.a.frag, b.a.frag, act_frag_bytes(a.T, a.K) / 4) &&
           same_bits(a.a.sum, b.a.sum, act_sum_bytes(a.T, a.K) / 4) && same_bits(a.a.scale, b.a.scale, act_tokens(a.T));
}

void poison_act(const DevAct& a, cudaStream_t stream = nullptr) {
    check_cuda(cudaMemsetAsync(a.a.frag, 0xff, act_frag_bytes(a.T, a.K), stream));
    check_cuda(cudaMemsetAsync(a.a.sum, 0xff, act_sum_bytes(a.T, a.K), stream));
    check_cuda(cudaMemsetAsync(a.a.scale, 0xff, act_tokens(a.T) * sizeof(float), stream));
}

// As in a session, the graph holds an exchange offset and reads a different base on every replay.
void check_edit_replay(EditRows& x, const std::vector<float>& h, const float* update, float strength, const float* old_h,
                       const DevAct& old_a, uint32_t* rounds) {
    EditStorage batch;
    const int rows = (int) old_a.T;
    auto* residual = batch.alloc<float>(h.size());
    const auto act = batch.act(rows, x.E);
    auto* base = batch.alloc<uint32_t>(1);
    PeerPart call = x.link;
    call.base = base;
    call.count = 1;
    check_cuda(cudaStreamCreateWithFlags(&batch.side, cudaStreamNonBlocking));
    check_cuda(cudaStreamBeginCapture(batch.side, cudaStreamCaptureModeRelaxed));
    try {
        residual_norm_quant(residual, update, x.d_pg, x.post_eps, x.d_gain, x.eps, rows, x.E, act.a, batch.side,
                            x.d_basis, strength, nullptr, call, x.meet);
    } catch (...) {
        cudaStreamEndCapture(batch.side, &batch.graph);
        throw;
    }
    check_cuda(cudaStreamEndCapture(batch.side, &batch.graph));
    check_cuda(cudaGraphInstantiateWithFlags(&batch.exec, batch.graph, 0));
    for (int i = 0; i < 2; ++i) {
        const uint32_t before = x.base + x.link.count++;
        check_cuda(cudaMemcpyAsync(base, &before, sizeof(before), cudaMemcpyHostToDevice, batch.side));
        check_cuda(cudaMemcpyAsync(residual, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice, batch.side));
        poison_act(act, batch.side);
        check_cuda(cudaGraphLaunch(batch.exec, batch.side));
        check_cuda(cudaStreamSynchronize(batch.side));
        const auto words = host(x.words, 5), box = host(x.meet, meet_bytes() / 4);
        expect(words[0] == before + 1 && words[1] == words[0] && words[3] == 0, "replayed exchange count and abort");
        for (int t = 0; t < kRows; ++t) {
            if (t < rows) rounds[t] += 4;
            expect(box[t * 128] == rounds[t], "replayed row meetings");
        }
        expect(same_bits(old_h, residual, h.size()) && same_act(old_a, act), "replayed edited outputs and padding");
    }
}

void test_edit_rows(bool full, bool require_split = true) {
    constexpr int E = EditRows::E;
    EditStorage fixtures;
    std::vector<Fq4> shares;
    if (full)
        for (int rows : {4352, 2064, 19968, 8208}) {
            const auto w = random_weights(rows, E, 104 + rows);
            shares.push_back({fixtures.copy(frag_codes(w)), fixtures.copy(frag_scales(w)), rows, E});
        }
    double abs_max = 0, rel_max = 0;
    int checked = 0;
    bool skipped[2] = {};
    if (full) check_cuda(cudaStreamCreateWithFlags(&fixtures.side, cudaStreamNonBlocking));
    float* const side_y = full ? fixtures.alloc<float>(kRows * shares.front().rows) : nullptr;
    for (unsigned seed : {117u, 143u}) {
        EditRows x(seed);
        if (seed == 143) x.mine[(kRows - 1) * E + 3] = 70000, x.other[(kRows - 1) * E + 4] = -70000;
        uint32_t rounds[kRows] = {};
        for (float strength : {0.75f, 0.0f, 2.0f, 1e-24f}) {
            if (!full && strength != 0.75f && seed == 143) continue;
            std::vector<RowBits> anchor;
            // The same token moves through every position with distinct neighbours. The first call supplies every row.
            const auto widths = full ? std::vector<int>{16, 1, 9, 8, 7, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10}
                                     : std::vector<int>{16, 1, 7, 8, 9, 15};
            for (int rows : widths) {
                if (!full && strength != 0.75f && rows != 16 && rows != 1) continue;
                const int first = kRows - rows;
                std::vector<float> h(x.h.begin() + first * E, x.h.end()), mine(x.mine.begin() + first * E, x.mine.end());
                std::vector<uint16_t> part(window_bytes(rows, E) / 2);
                for (int t = 0; t < rows; ++t)
                    for (int i = 0; i < E; ++i) part[sent_at(t, i, rows)] = half_of(x.other[(first + t) * E + i]);
                EditStorage batch;
                float *old_h = batch.copy(h), *new_h = batch.copy(h), *d_mine = batch.copy(mine);
                x.link.recv = batch.copy(part);
                DevAct old_a = batch.act(rows, E), new_a = batch.act(rows, E);
                poison_act(new_a);
                x.run(old_h, d_mine, rows, old_a, strength, false);
                if (full) {
                    check_cuda(cudaDeviceSynchronize());
                    fq4_rows(shares.front(), old_a.a, rows, side_y, 0, fixtures.side);
                }
                x.run(new_h, d_mine, rows, new_a, strength, true);
                check_cuda(cudaDeviceSynchronize());
                const auto box = host(x.meet, meet_bytes() / 4);
                const bool split = box[0] != rounds[0];
                if (!split) skipped[strength != 0] = true;
                for (int t = 0; t < kRows; ++t) {
                    if (split && t < rows) rounds[t] += strength ? 4 : 3;
                    expect(box[t * 128] == rounds[t], "only live split rows met");
                }
                expect(box[kRows * 128] == 0 && box[kRows * 128 + 1] == 0, "norm_rows gate was untouched");
                const auto words = host(x.words, 5);
                expect(words[0] == x.link.count + x.base && words[1] == words[0] && words[3] == 0, "exchange count, base and abort");
                expect(same_act(old_a, new_a), "all rows including padding");
                if (split && seed == 117 && strength == 0.75f && (rows == 7 || rows == 9))
                    check_edit_replay(x, h, d_mine, strength, old_h, old_a, rounds);
                for (int t = 0; t < rows; ++t) {
                    const auto got = row_bits(new_h, new_a, t, E);
                    const auto old = row_bits(old_h, old_a, t, E);
                    if (rows == kRows) anchor.push_back(old);
                    expect(got == old && got == anchor[first + t], "edited row bits vs one block and another position");
                    x.reference(first + t, strength, got, abs_max, rel_max);
                    ++checked;
                }
                if (strength == 0.75f && (rows == 1 || rows == 7 || rows == 8 || rows == 9 || rows == 15 || rows == 16))
                    for (const Fq4& w : shares) {
                        const size_t n = rows * w.rows;
                        EditStorage product;
                        auto* a = product.alloc<float>(n);
                        auto* b = product.alloc<float>(n);
                        fq4_rows(w, old_a.a, rows, a, 0, nullptr);
                        fq4_rows(w, new_a.a, rows, b, 0, nullptr);
                        check_cuda(cudaDeviceSynchronize());
                        expect(same_bits(a, b, n) && (&w != &shares.front() || same_bits(side_y, b, n)), "edited product bits");
                    }
                if (rows == 1 && strength == 0.75f) {
                    auto shifted = x.gain;
                    shifted.insert(shifted.begin(), 0);
                    auto* const original = x.d_gain;
                    x.d_gain = batch.copy(shifted) + 1;
                    float* unaligned = batch.copy(h);
                    x.run(unaligned, d_mine, rows, new_a, strength, true);
                    check_cuda(cudaDeviceSynchronize());
                    expect(host(x.meet, 1)[0] == rounds[0] && row_bits(unaligned, new_a, 0, E) == anchor.back(),
                           "an unaligned gain uses the scalar path");
                    x.d_gain = original;
                }
            }
        }
    }
    for (int i = 0; i < 2; ++i)
        if (skipped[i]) {
            std::printf("linked edit: skipped %s split coverage on fallback\n", i ? "edited" : "unedited");
            expect(!require_split, "the requested split path must run");
        }
    std::printf("linked edit: %d rows, FP64 residual max abs %.8g rel %.8g, %d failures\n", checked, abs_max, rel_max, g_fail);
}

// Isolated loopback. Input and peer copies are outside the timed spans.
void bench_edit_rows(bool short_run) {
    constexpr int E = EditRows::E;
    EditRows x(121);
    if (!short_run) x.link.x.box = x.link.x.peer_box;
    auto& begin = x.storage.begin;
    auto& end = x.storage.end;
    check_cuda(cudaEventCreate(&begin));
    check_cuda(cudaEventCreate(&end));
    for (int rows : {1, 8, 16}) {
        std::vector<uint16_t> part(window_bytes(rows, E) / 2);
        for (int t = 0; t < rows; ++t)
            for (int i = 0; i < E; ++i) part[sent_at(t, i, rows)] = half_of(x.other[t * E + i]);
        EditStorage batch;
        x.link.recv = batch.copy(part);
        float *h = batch.copy(x.h), *input = batch.copy(x.h), *update = batch.copy(x.mine);
        DevAct a = batch.act(rows, E);
        for (int active : {104, 40}) {
            if (short_run && active != 104) continue;
            const auto before = host(x.meet, 1)[0];
            const auto call = [&](bool split, int i) {
                const float s = i * 40 % 104 < active ? 0.75f : 0.0f;
                x.run(h, update, rows, a, s, split || s == 0);
            };
            if (short_run) {
                for (bool split : {false, true}) {
                    check_cuda(cudaMemcpy(h, input, rows * E * sizeof(float), cudaMemcpyDeviceToDevice));
                    for (int i = 0; i < 20; ++i) call(split, 0);
                    check_cuda(cudaEventRecord(begin));
                    for (int i = 0; i < 50; ++i) call(split, 0);
                    check_cuda(cudaEventRecord(end));
                    check_cuda(cudaEventSynchronize(end));
                    float ms = 0;
                    check_cuda(cudaEventElapsedTime(&ms, begin, end));
                    std::printf("linked edit T=%d %s%.4f us\n", rows, split ? "split " : "", ms * 1000.0 / 50);
                }
                expect(host(x.meet, 1)[0] == before + 70 * 4, "timed edit took the split path");
                continue;
            }
            std::vector<double> samples[2];
            for (int round = -10; round < 25; ++round)
                for (bool split : {false, true, true, false}) {
                    check_cuda(cudaMemcpy(h, input, rows * E * sizeof(float), cudaMemcpyDeviceToDevice));
                    check_cuda(cudaEventRecord(begin));
                    for (int i = 0; i < 104; ++i) call(split, i);
                    check_cuda(cudaEventRecord(end));
                    check_cuda(cudaEventSynchronize(end));
                    float ms = 0;
                    check_cuda(cudaEventElapsedTime(&ms, begin, end));
                    if (round >= 0) samples[split].push_back(ms * 1000.0 / 104);
                }
            expect(host(x.meet, 1)[0] == before + 70u * (active * 4 + (104 - active) * 6), "mixed split dispatch");
            // Useful bytes once per tensor. The peer stores a word per token pair and the output includes padding.
            const double bytes = E * (8 + 4.0 * active / 104 + 12 * rows + 4 * ((rows + 1) / 2)) +
                                 act_frag_bytes(rows, E) + act_sum_bytes(rows, E) + act_tokens(rows) * 4;
            for (bool split : {false, true}) {
                auto& v = samples[split];
                std::sort(v.begin(), v.end());
                const double median = (v[24] + v[25]) / 2;
                std::printf("linked edit T=%d active=%d %s%.4f us  IQR %.4f..%.4f  %.2f effective GB/s\n", rows, active,
                            split ? "split " : "control ", median, v[12], v[37], bytes / median / 1000);
            }
        }
        check_cuda(cudaDeviceSynchronize());
        expect(host(x.words, 5)[3] == 0 && host(x.meet, 1)[0] != 0, "loopback completion and split dispatch");
    }
}

// A row's blocks meet several times a call, each at its own pace: with another stream's reads in the way, one may still
// look for a meeting that its neighbours have left for the next.
void test_meetings_beside_a_stream() {
    const int64_t E = 6656, rows = 16384;
    const float eps = 1e-5f, post_eps = 1e-6f;
    float *d_pg = dev(rnd((size_t) E, 0.5f, 1.5f, 97)), *d_gn = dev(rnd((size_t) E, 0.5f, 1.5f, 98));
    const Fq4 w{zeros<uint32_t>((size_t) (rows * E / 8)), zeros<uint32_t>((size_t) (rows * E / kWGroup)), rows, E};
    float* const d_y = zeros<float>((size_t) (kRows * rows));
    void* const d_meet = zeros<uint8_t>(meet_bytes());
    uint32_t* const words = zeros<uint32_t>(4);
    cudaStream_t side = nullptr;
    cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking);
    PeerPart link;
    link.x.sent = link.sent = words;
    link.x.box = link.x.peer_box = words + 1;
    link.x.abort = words + 3;
    for (const int64_t T : {(int64_t) 8, (int64_t) kRows}) {
        const std::vector<float> h = rnd((size_t) (T * E), -3, 3, 99);
        const float* d_upd = dev(rnd((size_t) (T * E), -2, 2, 100));
        link.recv = zeros<uint16_t>(window_bytes(T, E) / 2);
        DevAct one(T, E), many(T, E), a(T, E);
        float *d_h1 = dev(h), *d_h2 = dev(h);
        const auto norm = [&](float* to, const DevAct& act, void* meet) {
            ++link.count;
            residual_norm_quant(to, d_upd, d_pg, post_eps, d_gn, eps, T, E, act.a, nullptr, nullptr, 0.0f, nullptr, link, meet);
        };
        const int calls = 8000;
        for (int i = 0; i < calls; ++i) norm(d_h1, one, nullptr);
        cudaDeviceSynchronize();
        for (int i = 0; i < calls; ++i) {
            if (i % 8 == 0) fq4_rows(w, a.a, T, d_y, 0, side);
            norm(d_h2, many, d_meet);
        }
        cudaDeviceSynchronize();
        const auto bits = [&](const float* x, const DevAct& act) {
            return std::tuple(host(x, (size_t) (T * E)), host(act.a.frag, act_frag_bytes(T, E) / 4), host(act.a.sum, act_sum_bytes(T, E) / 4),
                              host(act.a.scale, (size_t) T));
        };
        expect(cudaGetLastError() == cudaSuccess && bits(d_h1, one) == bits(d_h2, many),
               "residual_norm_quant: rows dealt to blocks beside another stream's products");
        for (const int64_t share : {4352, 16384}) {   // the norm and the product of one launch, the same way
            const Weights sw = random_weights(share, E, 101);
            const Fq4 mine{dev(frag_codes(sw)), dev(frag_scales(sw)), share, E};
            float *d_h3 = dev(h), *d_h4 = dev(h), *d_y3 = zeros<float>((size_t) (T * share)), *d_y4 = zeros<float>((size_t) (T * share));
            DevAct three(T, E), four(T, E);
            bool ran = true;
            for (int i = 0; i < calls / 4; ++i) {
                norm(d_h3, three, nullptr);
                fq4_rows(mine, three.a, T, d_y3, 0, nullptr);
            }
            cudaDeviceSynchronize();
            for (int i = 0; i < calls / 4; ++i) {
                if (i % 8 == 0) fq4_rows(w, a.a, T, d_y, 0, side);
                ++link.count;
                ran = ran && norm_rows(d_h4, d_upd, d_pg, post_eps, d_gn, eps, T, E, four.a, link, d_meet, mine, d_y4, nullptr);
            }
            cudaDeviceSynchronize();
            expect(ran && cudaGetLastError() == cudaSuccess && bits(d_h3, three) == bits(d_h4, four) &&
                       host(d_y3, (size_t) (T * share)) == host(d_y4, (size_t) (T * share)),
                   "norm_rows: its launches beside another stream's products");
        }
    }
    cudaStreamDestroy(side);
}

// ---- 6. a range of cells from one cache into another ------------------------------------------------------------------
void test_cells_copy() {
    const int64_t n = 1000, from = 37, width = 3 * kKvCell, src_stride = 3 * kKvCell, dst_stride = 7 * kKvCell, at = 2 * kKvCell;
    std::mt19937 g(91);
    std::vector<uint8_t> src((size_t) ((from + n) * src_stride)), dst((size_t) ((from + n + 1) * dst_stride));
    for (uint8_t& b : src) b = (uint8_t) g();
    for (uint8_t& b : dst) b = (uint8_t) g();
    uint8_t *d_src = dev(src), *d_dst = dev(dst);
    cells_copy(d_src + from * src_stride, src_stride, d_dst + from * dst_stride + at, dst_stride, width, n, nullptr);
    std::vector<uint8_t> want = dst;
    for (int64_t p = from; p < from + n; ++p)
        std::copy_n(src.begin() + (size_t) (p * src_stride), (size_t) width, want.begin() + (size_t) (p * dst_stride + at));
    expect(host(d_dst, dst.size()) == want, "cells_copy: the range's layers land in their place, every other byte stays");
    // back out of the wide cache into a dense one
    uint8_t* d_back = zeros<uint8_t>(src.size());
    cells_copy(d_dst + from * dst_stride + at, dst_stride, d_back + from * src_stride, src_stride, width, n, nullptr);
    std::vector<uint8_t> back = src;
    std::fill(back.begin(), back.begin() + (size_t) (from * src_stride), (uint8_t) 0);
    expect(host(d_back, src.size()) == back, "cells_copy: and back out of the wide cache");
}

// ---- 7. a tree window's rows against windows of their paths -----------------------------------------------------------
// `before` positions are in the caches; `shape` 0: each node follows one of the three before it, 1: every node follows
// the first, 2: any earlier node.
void test_tree(int n_head, int window, int64_t cap, int64_t before, int shape, unsigned seed, int bits) {
    const int64_t ld = (2 * n_head + 2) * kHeadDim + 16, stride = kv_cell(bits) + 32;
    const float eps = 1e-5f, qk = 3.87f;
    const size_t head = (size_t) n_head * kHeadDim, ring_n = (size_t) (2 * cap * kHeadDim), cells_n = (size_t) ((before + kRows) * stride);
    float inv[kHeadDim / 2];
    for (int i = 0; i < kHeadDim / 2; ++i) inv[i] = 1.0f / std::pow(500000.0f, (float) (2 * i) / (float) kHeadDim);
    float* d_inv = dev(std::vector<float>(inv, inv + kHeadDim / 2));
    uint16_t* d_ring = zeros<uint16_t>(ring_n);
    uint8_t* d_cells = zeros<uint8_t>(cells_n);
    const WindowCache ring{d_ring, d_ring + cap * kHeadDim, cap};
    const CellCache cells{d_cells, stride, bits};
    float* d_part = zeros<float>(attn_scratch_floats());
    float *d_q = zeros<float>(40 * head), *d_qg = zeros<float>(40 * head);
    float *d_o = zeros<float>(kRows * head), *d_og = zeros<float>(kRows * head);
    float* d_proj = zeros<float>((size_t) (40 * ld));
    for (int64_t p = 0; p < before; p += 40) {
        const int64_t T = std::min<int64_t>(40, before - p);
        const std::vector<float> proj = rnd((size_t) (T * ld), -2, 2, seed * 1000 + (unsigned) p);
        cudaMemcpy(d_proj, proj.data(), proj.size() * 4, cudaMemcpyHostToDevice);
        attn_prepare(d_proj, ld, T, n_head, p, eps, qk, d_inv, d_q, &ring, nullptr, nullptr);
        attn_prepare(d_proj, ld, T, n_head, p, eps, qk, nullptr, d_qg, nullptr, &cells, nullptr);
    }
    const auto ring0 = host(d_ring, ring_n);
    const auto cells0 = host(d_cells, cells_n);
    const auto put = [&](const std::vector<uint16_t>& r, const std::vector<uint8_t>& c) {
        cudaMemcpy(d_ring, r.data(), ring_n * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_cells, c.data(), cells_n, cudaMemcpyHostToDevice);
    };
    std::mt19937 gen(seed);
    const int N = kRows;
    int parent[kRows] = {-1}, depth[kRows] = {0};
    for (int t = 1; t < N; ++t) {
        parent[t] = shape == 1 ? 0 : shape == 2 ? (int) (gen() % (unsigned) t) : std::max(0, t - 1 - (int) (gen() % 3));
        depth[t] = depth[parent[t]] + 1;
    }
    std::vector<int32_t> tab((size_t) N * kTreeSlots, 0);
    for (int t = 0; t < N; ++t) {
        tab[(size_t) t * kTreeSlots] = depth[t];
        for (int u = t; u >= 0; u = parent[u]) tab[(size_t) t * kTreeSlots + 1 + depth[u]] = u;
    }
    const int32_t* d_tab = dev(tab);
    const std::vector<float> proj = rnd((size_t) (N * ld), -2, 2, seed * 1000 + 999);
    cudaMemcpy(d_proj, proj.data(), proj.size() * 4, cudaMemcpyHostToDevice);
    attn_prepare(d_proj, ld, N, n_head, before, eps, qk, d_inv, d_q, &ring, nullptr, nullptr, d_tab);
    attn_prepare(d_proj, ld, N, n_head, before, eps, qk, nullptr, d_qg, nullptr, &cells, nullptr, d_tab);
    window_attn(d_q, ring, n_head, before, N, window, d_part, d_o, nullptr, d_tab);
    cell_attn(d_qg, cells, n_head, before, N, d_part, d_og, nullptr, d_tab);
    const auto o = host(d_o, N * head), og = host(d_og, N * head);
    const auto ring_t = host(d_ring, ring_n);
    const auto cells_t = host(d_cells, cells_n);
    bool same_w = true, same_g = true, kept_ring = true, kept_cells = true;
    for (int t = 0; t < N; ++t) {
        // the window whose rows are node t's path, over the caches as the tree's window found them
        const int L = depth[t] + 1;
        TreePath path{};
        path.len = L;
        for (int u = t; u >= 0; u = parent[u]) path.row[depth[u]] = u;
        std::vector<float> rows((size_t) (L * ld));
        for (int k = 0; k < L; ++k) std::copy_n(proj.begin() + (size_t) (path.row[k] * ld), (size_t) ld, rows.begin() + (size_t) (k * ld));
        put(ring0, cells0);
        cudaMemcpy(d_proj, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice);
        attn_prepare(d_proj, ld, L, n_head, before, eps, qk, d_inv, d_q, &ring, nullptr, nullptr);
        attn_prepare(d_proj, ld, L, n_head, before, eps, qk, nullptr, d_qg, nullptr, &cells, nullptr);
        window_attn(d_q, ring, n_head, before, L, window, d_part, d_o, nullptr);
        cell_attn(d_qg, cells, n_head, before, L, d_part, d_og, nullptr);
        const auto po = host(d_o, L * head), pog = host(d_og, L * head);
        for (int k = 0; k < L; ++k) {
            same_w = same_w && std::equal(po.begin() + (size_t) k * head, po.begin() + (size_t) (k + 1) * head, o.begin() + (size_t) path.row[k] * head);
            same_g = same_g && std::equal(pog.begin() + (size_t) k * head, pog.begin() + (size_t) (k + 1) * head, og.begin() + (size_t) path.row[k] * head);
        }
        // the tree's caches with the path kept hold what the path's window left at its rows
        const auto ring_p = host(d_ring, ring_n);
        const auto cells_p = host(d_cells, cells_n);
        put(ring_t, cells_t);
        tree_keep(d_ring, 2, cap, d_cells, stride, before, path, nullptr);
        const auto ring_k = host(d_ring, ring_n);
        const auto cells_k = host(d_cells, cells_n);
        for (int k = 0; k < L; ++k) {
            const size_t cell = (size_t) ((before + k) % cap) * kHeadDim, at = (size_t) ((before + k) * stride);
            for (const size_t plane : {(size_t) 0, (size_t) (cap * kHeadDim)})
                kept_ring = kept_ring && std::equal(ring_k.begin() + plane + cell, ring_k.begin() + plane + cell + kHeadDim, ring_p.begin() + plane + cell);
            kept_cells = kept_cells && std::equal(cells_k.begin() + at, cells_k.begin() + at + (size_t) stride, cells_p.begin() + at);
        }
    }
    expect(same_w, "window_attn: a tree's row holds the bits of its row in a window of its path");
    expect(same_g, "cell_attn: a tree's row holds the bits of its row in a window of its path");
    expect(kept_ring, "tree_keep: the ring holds the kept path's keys and values where its window leaves them");
    expect(kept_cells, "tree_keep: the cells hold the kept path's where its window leaves them");
}

// ---- the kernels a window and a chunk spend their time in --------------------------------------------------------------
void bench() {
    struct Shape {
        const char* name;
        int64_t rows, K;
    };
    for (const Shape& s : {Shape{"attn_in", 4352, 6656}, Shape{"attn_out", 6656, 2048}, Shape{"ffn_in", 19968, 6656},
                           Shape{"ffn_out", 6656, 9984}, Shape{"head", 101024, 6656}}) {
        const Weights w = random_weights(s.rows, s.K, 91);
        Fq4 m;
        m.w = dev(frag_codes(w));
        m.s = dev(frag_scales(w));
        m.rows = s.rows;
        m.K = s.K;
        for (const int64_t T : {1, 16, 2048}) {
            if (T > kRows && s.rows > 32768) continue;   // the head reads a window's rows only
            DevAct act(T, s.K);
            float* d_x = dev(rnd((size_t) (T * s.K), -1, 1, 92));
            float* d_y = zeros<float>((size_t) (T * s.rows));
            quant(d_x, T, s.K, act.a);
            const double us = time_us([&] { fq4_rows(m, act.a, T, d_y, 0, nullptr); }, T > kRows ? 5 : 50);
            std::printf("bench fq4_rows %-8s %6lld x %5lld  T=%-4lld %10.1f us  %7.1f Tops/s\n", s.name, (long long) s.rows,
                        (long long) s.K, (long long) T, us, 2.0 * (double) (T * s.rows * s.K) / us * 1e-6);
            cudaFree(d_x);
            cudaFree(d_y);
            cudaFree(act.a.frag);
            cudaFree(act.a.sum);
            cudaFree(act.a.scale);
        }
        cudaFree(const_cast<uint32_t*>(m.w));
        cudaFree(const_cast<uint32_t*>(m.s));
    }
    // the rounding between a sublayer's two products: a card's heads and its half of the MLP's hidden rows
    for (const int64_t T : {(int64_t) 1, (int64_t) kRows, (int64_t) kChunk}) {
        const int64_t qd = 2048, hf = 9984;
        float *d_att = dev(rnd((size_t) (T * qd), -1, 1, 96)), *d_gu = dev(rnd((size_t) (T * 2 * hf), -1, 1, 97));
        DevAct ao(T, qd), ah(T, hf);
        std::printf("bench gate_quant   n=%-5lld T=%-4lld %10.1f us\n", (long long) qd, (long long) T,
                    time_us([&] { gate_quant(d_att, d_gu, 2 * hf, T, qd, ao.a, nullptr); }, T > kRows ? 5 : 50));
        std::printf("bench swiglu_quant n=%-5lld T=%-4lld %10.1f us\n", (long long) hf, (long long) T,
                    time_us([&] { swiglu_quant(d_gu, 2 * hf, T, hf, ah.a, nullptr); }, T > kRows ? 5 : 50));
        void* const d_meet = zeros<uint8_t>(meet_bytes());
        if (T <= kRows) {
            std::printf("bench gate_quant   n=%-5lld T=%-4lld %10.1f us dealt to blocks\n", (long long) qd, (long long) T,
                        time_us([&] { gate_quant(d_att, d_gu, 2 * hf, T, qd, ao.a, nullptr, d_meet); }, 50));
            std::printf("bench swiglu_quant n=%-5lld T=%-4lld %10.1f us dealt to blocks\n", (long long) hf, (long long) T,
                        time_us([&] { swiglu_quant(d_gu, 2 * hf, T, hf, ah.a, nullptr, d_meet); }, 50));
        }
        {
            const int64_t E = 6656;
            float *d_h = dev(rnd((size_t) (T * E), -1, 1, 98)), *d_u = dev(rnd((size_t) (T * E), -1, 1, 99));
            float* d_gain = dev(std::vector<float>((size_t) E, 1.0f));
            DevAct ae(T, E);
            std::printf("bench residual_norm_quant E=%-5lld T=%-4lld %10.1f us\n", (long long) E, (long long) T,
                        time_us([&] { residual_norm_quant(d_h, d_u, d_gain, 1e-5f, d_gain, 1e-5f, T, E, ae.a, nullptr); },
                                T > kRows ? 5 : 50));
            // a window's, this card as both
            uint32_t* const words = zeros<uint32_t>(4);
            PeerPart link;
            link.x.sent = link.sent = words;
            link.x.box = link.x.peer_box = words + 1;
            link.x.abort = words + 3;
            uint16_t* const other = T <= kRows ? zeros<uint16_t>(window_bytes(T, E) / 2) : nullptr;   // whole tiles of 8 tokens
            link.recv = other;
            for (void* const box : {(void*) nullptr, d_meet})
                if (T <= kRows)
                    std::printf("bench residual_norm_quant E=%-5lld T=%-4lld %10.1f us with the link%s\n", (long long) E, (long long) T,
                                time_us([&] {
                                    ++link.count;
                                    residual_norm_quant(d_h, d_u, d_gain, 1e-5f, d_gain, 1e-5f, T, E, ae.a, nullptr, nullptr, 0.0f, nullptr, link, box);
                                }, 50), box ? ", dealt to blocks" : "");
            for (void* q : {(void*) d_h, (void*) d_u, (void*) other, (void*) d_gain, (void*) ae.a.frag, (void*) ae.a.sum,
                            (void*) ae.a.scale})
                cudaFree(q);
        }
        for (void* q : {(void*) d_att, (void*) d_gu, (void*) ao.a.frag, (void*) ao.a.sum,
                        (void*) ao.a.scale, (void*) ah.a.frag, (void*) ah.a.sum, (void*) ah.a.scale})
            cudaFree(q);
    }
    // a drafter's block: its 16-bit products and its BF16 projections
    for (const Shape& s : {Shape{"qkv", 4608, 6656}, Shape{"kv", 512, 6656}, Shape{"o", 6656, 4096}, Shape{"ffn_in", 39936, 6656},
                           Shape{"ffn_out", 6656, 19968}, Shape{"head", 101024, 6656}}) {
        const Weights w = random_weights(s.rows, s.K, 93);
        Fq4 m;
        m.w = dev(frag_codes(w));
        m.s = dev(frag_scales(w));
        m.rows = s.rows;
        m.K = s.K;
        const bool wide = s.rows < 65536;   // the head reads int8 rows
        DevAct act(kRows, s.K, wide);
        float* d_x = dev(rnd((size_t) (kRows * s.K), -1, 1, 94));
        float* d_y = zeros<float>((size_t) (kRows * s.rows));
        if (wide) wide_rows(d_x, s.K, kRows, s.K, act.a, nullptr);
        else quant(d_x, kRows, s.K, act.a);
        std::printf("bench fq4_rows %s %-8s %6lld x %5lld  T=%-4d %10.1f us\n", wide ? "16-bit" : "int8  ", s.name,
                    (long long) s.rows, (long long) s.K, kRows, time_us([&] { fq4_rows(m, act.a, kRows, d_y, 0, nullptr); }, 50));
        if (wide)
            std::printf("bench wide_rows K=%-5lld T=%-4d %10.1f us\n", (long long) s.K, kRows,
                        time_us([&] { wide_rows(d_x, s.K, kRows, s.K, act.a, nullptr); }, 50));
        cudaFree(d_x);
        cudaFree(d_y);
        cudaFree(const_cast<uint32_t*>(m.w));
        cudaFree(const_cast<uint32_t*>(m.s));
    }
    for (const int64_t N : {1664, 256}) {
        const int64_t K = 6656;
        const uint16_t* d_w = dev(std::vector<uint16_t>((size_t) (N * K), bk::bf16_from_f32(0.25f)));
        uint32_t *d_p = zeros<uint32_t>((size_t) (N * K) / 2), *d_f = zeros<uint32_t>((size_t) K * 8);
        bf16_pack(d_w, N, K, d_p, nullptr);
        float *d_x = dev(rnd((size_t) (kRows * K), -1, 1, 95)), *d_y = zeros<float>((size_t) (kRows * N));
        std::printf("bench bf16_rows %5lld x %5lld  T=%-4d %10.1f us\n", (long long) N, (long long) K, kRows,
                    time_us([&] { bf16_rows(d_x, K, kRows, K, d_p, N, d_y, N, d_f, nullptr); }, 50));
        cudaFree(const_cast<uint16_t*>(d_w));
        cudaFree(d_p);
        cudaFree(d_f);
        cudaFree(d_x);
        cudaFree(d_y);
    }
    // the attention of a window's rows: a full window, and every position of a long context
    const int n_head = 16, window = 2048;
    const int64_t cap = window + kChunk, positions = 98304;
    uint16_t *d_k = dev(std::vector<uint16_t>((size_t) (cap * kHeadDim), bk::f16_from_f32(0.25f)));
    uint16_t *d_v = dev(std::vector<uint16_t>((size_t) (cap * kHeadDim), bk::f16_from_f32(0.5f)));
    uint8_t* d_cells = zeros<uint8_t>((size_t) (positions * kKvCell));
    float *d_q = dev(rnd((size_t) kChunk * n_head * kHeadDim, -1, 1, 93)), *d_o = zeros<float>((size_t) kChunk * n_head * kHeadDim);
    float* d_part = zeros<float>(attn_scratch_floats());
    for (const int64_t T : {(int64_t) 1, (int64_t) kRows, (int64_t) kChunk})
        std::printf("bench window_attn T=%-4lld heads=%d window=%d %10.1f us\n", (long long) T, n_head, window,
                    time_us([&] { window_attn(d_q, {d_k, d_v, cap}, n_head, 3 * cap, T, window, d_part, d_o, nullptr); }, T > kRows ? 5 : 50));
    for (const int64_t at : {8192, 32768, 98304})
        for (const int64_t T : {(int64_t) 1, (int64_t) kRows, (int64_t) kChunk})
            std::printf("bench cell_attn   T=%-4lld heads=%d positions=%-6lld %10.1f us\n", (long long) T, n_head, (long long) at,
                        time_us([&] { cell_attn(d_q, {d_cells, kKvCell}, n_head, at - T, T, d_part, d_o, nullptr); }, T > kRows ? 3 : 20));
    {
        float *d_bq = dev(rnd((size_t) kRows * 32 * kHeadDim, -1, 1, 94)), *d_bo = zeros<float>((size_t) kRows * 32 * kHeadDim);
        float* d_bp = zeros<float>(block_attn_scratch_floats(kRows, 32));
        const int64_t bcap = window + 64;
        const WindowCache ring{zeros<uint16_t>((size_t) bcap * 8 * kHeadDim), zeros<uint16_t>((size_t) bcap * 8 * kHeadDim), bcap};
        for (const int64_t at : {(int64_t) 700, 3 * bcap})
            std::printf("bench block_attn  T=%-4d heads=32 over 8, window=%d, position %-5lld %10.1f us\n", kRows, window, (long long) at,
                        time_us([&] { block_attn(d_bq, ring, 32, 8, 0, at, kRows, window, d_bp, d_bo, nullptr); }, 50));
    }
    // a tree window: each row after the first follows one of the two rows before it
    std::vector<int32_t> tab((size_t) kRows * kTreeSlots, 0);
    for (int t = 1, depth[kRows] = {0}, up[kRows] = {-1}; t < kRows; ++t) {
        up[t] = std::max(0, t - 1 - t % 2);
        depth[t] = depth[up[t]] + 1;
        tab[(size_t) t * kTreeSlots] = depth[t];
        for (int u = t; u >= 0; u = up[u]) tab[(size_t) t * kTreeSlots + 1 + depth[u]] = u;
    }
    const int32_t* d_tab = dev(tab);
    std::printf("bench window_attn T=%-4d heads=%d window=%d, a tree %10.1f us\n", kRows, n_head, window,
                time_us([&] { window_attn(d_q, {d_k, d_v, cap}, n_head, 3 * cap, kRows, window, d_part, d_o, nullptr, d_tab); }, 50));
    for (const int64_t at : {8192, 32768, 98304})
        std::printf("bench cell_attn   T=%-4d heads=%d positions=%-6lld, a tree %10.1f us\n", kRows, n_head, (long long) at,
                    time_us([&] { cell_attn(d_q, {d_cells, kKvCell}, n_head, at - kRows, kRows, d_part, d_o, nullptr, d_tab); }, 20));
}

// ---- a layer's four products over a piece's rows, run long enough for the card to settle at its power limit -------------
void sustained(double seconds, int64_t T) {
    struct Shape {
        const char* name;
        int64_t rows, K;
    };
    const Shape shapes[] = {{"attn_in", 4352, 6656}, {"attn_out", 6656, 2048}, {"ffn_in", 19968, 6656}, {"ffn_out", 6656, 9984}};
    struct Run {
        Fq4 m;
        Act a;
        float* y;
        double ops;
    };
    std::vector<Run> runs;
    double ops = 0;
    for (const Shape& s : shapes) {
        const Weights w = random_weights(s.rows, s.K, 91);
        Run r;
        r.m.w = dev(frag_codes(w));
        r.m.s = dev(frag_scales(w));
        r.m.rows = s.rows;
        r.m.K = s.K;
        DevAct act(T, s.K);
        float* d_x = dev(rnd((size_t) (T * s.K), -1, 1, 92));
        quant(d_x, T, s.K, act.a);
        r.a = act.a;
        r.y = zeros<float>((size_t) (T * s.rows));
        r.ops = 2.0 * (double) (T * s.rows * s.K);
        ops += r.ops;
        runs.push_back(r);
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    std::vector<double> per;   // a round's seconds, by when it ended
    std::vector<double> ends;
    while (since() < seconds) {
        const double a = since();
        for (int i = 0; i < 8; ++i)
            for (const Run& r : runs) fq4_rows(r.m, r.a, T, r.y, 0, nullptr);
        cudaDeviceSynchronize();
        ends.push_back(since());
        per.push_back((ends.back() - a) / 8);
    }
    double late = 0, early = 0;
    int nl = 0, ne = 0;
    for (size_t i = 0; i < per.size(); ++i) {
        if (ends[i] > seconds / 2) late += per[i], ++nl;
        if (ends[i] < 1.0) early += per[i], ++ne;
    }
    std::printf("sustained fq4_rows, a layer's four products, T=%lld: %.1f Tops/s over the first second, %.1f Tops/s over the last %.0f s\n",
                (long long) T, ne ? ops / (early / ne) * 1e-12 : 0.0, nl ? ops / (late / nl) * 1e-12 : 0.0, seconds / 2);
}

// draft_rows and draft_walk against candidate_path and candidate_tree over the same candidates (bitwise): the path, a drawn
// path with its proposal, the tree. The lists' heads repeat values, and rows of few tokens run out of them.
void test_drafts() {
    constexpr int V = 3000, R = 256, D = 15, L = 50, kTops[2] = {20, 7};
    std::mt19937 g(31);
    const auto half = [&](size_t n, unsigned seed) {
        std::vector<uint16_t> v(n);
        const std::vector<float> f = rnd(n, -0.4f, 0.4f, seed);
        for (size_t i = 0; i < n; ++i) v[i] = bk::bf16_from_f32(f[i]);
        return v;
    };
    const std::vector<int32_t> first{1234};
    float* const h = dev(rnd((size_t) D * R, -1.0f, 1.0f, 5));
    uint16_t *const pred = dev(half((size_t) V * R, 6)), *const succ = dev(half((size_t) V * R, 7));
    int32_t* const anchor = dev(first);
    for (const int top : kTops)
        for (int round = 0; round < 6; ++round) {
            // a row's tokens dealt to its lists, each in the lists' order: the larger value, then the lower token
            std::vector<int32_t> lists((size_t) D * L * top * 2);
            std::vector<float> rows((size_t) D * bk::kLogprobStride, 0.0f);
            const int each = round == 5 ? 0 : top;   // the last round: rows of one list of 3 tokens
            for (int p = 0; p < D; ++p) {
                std::vector<int32_t> ids(V);
                for (int i = 0; i < V; ++i) ids[(size_t) i] = i;
                std::shuffle(ids.begin(), ids.end(), g);
                std::vector<std::pair<float, int32_t>> all;
                for (int l = 0; l < L; ++l) {
                    std::vector<std::pair<float, int32_t>> list;
                    for (int i = 0; i < (each ? each : l ? 0 : 3); ++i)
                        list.push_back({-(float) (g() % 64) * (round & 1 ? 0.25f : 0.1f), ids[(size_t) (l * top + i)]});
                    const auto order = [](const auto& x, const auto& y) { return x.first > y.first || (x.first == y.first && x.second < y.second); };
                    std::sort(list.begin(), list.end(), order);
                    all.insert(all.end(), list.begin(), list.end());
                    std::sort(all.begin(), all.end(), order);
                    for (int i = 0; i < top; ++i) {
                        const float v = i < (int) list.size() ? list[(size_t) i].first : -INFINITY;
                        int32_t* const at = &lists[(((size_t) p * L + l) * top + i) * 2];
                        at[0] = i < (int) list.size() ? list[(size_t) i].second : V;
                        std::memcpy(at + 1, &v, 4);
                    }
                }
                for (int i = 0; i < top; ++i) {
                    const int32_t id = i < (int) all.size() ? all[(size_t) i].second : -1;
                    std::memcpy(&rows[(size_t) p * bk::kLogprobStride + 2 + 2 * i], &id, 4);
                    rows[(size_t) p * bk::kLogprobStride + 3 + 2 * i] = id < 0 ? -INFINITY : all[(size_t) i].first;
                }
            }
            int32_t* const dl = dev(lists);
            float* const dr = dev(rows);
            DraftRow* const scored = zeros<DraftRow>(D);
            DraftPicks* const picks = zeros<DraftPicks>(1);
            int32_t *const ids = zeros<int32_t>(D), *const q0 = zeros<int32_t>((size_t) D * top), *const q1 = zeros<int32_t>((size_t) D * top);
            float *const conf = zeros<float>(D), *const p0 = zeros<float>((size_t) D * top), *const p1 = zeros<float>((size_t) D * top);
            bk::DraftTree* const tree = zeros<bk::DraftTree>(1);
            for (const int nodes : {16, 32, 0})
                for (const float temperature : {0.0f, 0.8f}) {
                    bk::CandidateDraw draw;
                    draw.temperature = temperature;
                    draw.seed = 77;
                    draw.pos0 = 1000 + 15 * round;
                    draw.q_ids = q0, draw.q_p = p0;
                    bk::candidate_path(dr, bk::kLogprobStride, top, h, pred, succ, R, anchor, D, ids, conf, draw, nullptr);
                    if (nodes) bk::candidate_tree(dr, bk::kLogprobStride, top, h, pred, succ, R, anchor, D, nodes, 0.6f, tree, nullptr);
                    draw.q_ids = q1, draw.q_p = p1;
                    draft_rows(dl, L, top, V, h, pred, succ, R, anchor, D, 0.6f, scored, nullptr);
                    draft_walk(scored, D, top, nodes, 0.6f, draw, anchor, picks, nullptr);
                    const DraftPicks got = host(picks, 1)[0];
                    const bk::DraftTree want = host(tree, 1)[0];
                    const std::string what = " of " + std::to_string(top) + " candidates, round " + std::to_string(round) + ", " + std::to_string(nodes) +
                                             " nodes, temperature " + std::to_string(temperature);
                    expect(std::memcmp(host(ids, D).data(), got.ids, D * 4) == 0, ("draft_walk: the path" + what).c_str());
                    expect(std::memcmp(host(conf, D).data(), got.conf, D * 4) == 0, ("draft_walk: the chances" + what).c_str());
                    expect(host(q0, (size_t) D * top) == host(q1, (size_t) D * top), ("draft_walk: the candidates" + what).c_str());
                    const std::vector<float> x = host(p0, (size_t) D * top), y = host(p1, (size_t) D * top);
                    expect(std::memcmp(x.data(), y.data(), x.size() * 4) == 0, ("draft_walk: the proposal" + what).c_str());
                    if (nodes) expect(std::memcmp(&want, &got.tree, sizeof want) == 0, ("draft_walk: the tree" + what).c_str());
                }
            for (void* x : {(void*) dl, (void*) dr, (void*) scored, (void*) picks, (void*) ids, (void*) q0, (void*) q1, (void*) conf, (void*) p0, (void*) p1,
                            (void*) tree})
                cudaFree(x);
        }
    for (void* x : {(void*) h, (void*) pred, (void*) succ, (void*) anchor}) cudaFree(x);
    std::printf("drafts: the path, the draw and the tree of draft_walk against candidate_path and candidate_tree\n");
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("muse_glimmer_kernels_parity: no GPU\n");
        return 1;
    }
    try {
        if (argc == 2 && (std::strcmp(argv[1], "--edit-check") == 0 || std::strcmp(argv[1], "--edit-full") == 0)) {
            test_edit_rows(std::strcmp(argv[1], "--edit-full") == 0);
            return g_fail ? 1 : 0;
        }
        if (argc == 2 && (std::strcmp(argv[1], "--edit-cost") == 0 || std::strcmp(argv[1], "--edit-bench") == 0)) {
            bench_edit_rows(std::strcmp(argv[1], "--edit-cost") == 0);
            return g_fail ? 1 : 0;
        }
        if (argc > 1 && std::strcmp(argv[1], "--sustained") == 0) {
            sustained(argc > 2 ? std::atof(argv[2]) : 20.0, argc > 3 ? std::atoll(argv[3]) : 512);
            return 0;
        }
        test_products();
        test_long_chunks();
        test_bf16_rows();
        test_wide();
        test_residual();
        for (const int bits : {4, 8}) {
            test_attention(4, 24, 64, 256, {7, 16, 16, 16, 9, 16, 16, 16, 16, 5, 40, 33}, 1, bits);
            test_attention(16, 300, 1024, 1300, {700, 500, 16, 3}, 23, bits);
            test_attention(2, 300, 2560, 10240, {2048, 2048, 2048, 2030, 1024, 384, 192, 128, 100, 16, 1}, 131, bits);   // a prompt's pieces over a far cache
            {
                // windows of 16 rows whose tiles pass the turn of the splits' count (tile 64): the launched splits wrap
                std::vector<int> calls{2000, 2000};
                calls.insert(calls.end(), 26, 16);
                test_attention(16, 300, 2304, 4500, calls, 23, bits);
            }
        }
        test_block_attention(32, 8, 16, 2048, 2112);
        test_block_attention(32, 8, 16, 100, 128);
        test_block_attention(6, 2, 7, 60, 96);
        test_glue();
        test_row_calls();
        test_edit_rows(false, false);
        test_meetings_beside_a_stream();
        test_cells_copy();
        test_drafts();
        for (const int bits : {4, 8}) {
            test_tree(4, 24, 64, 60, 0, 1, bits);       // the window's rows wrap the ring and straddle two tiles
            test_tree(4, 24, 64, 126, 2, 2, bits);
            test_tree(4, 24, 64, 5, 1, 3, bits);        // fewer positions before than a window reads
            test_tree(16, 300, 1024, 1210, 0, 4, bits);
            test_tree(16, 2048, 2304, 5000, 2, 5, bits);
            test_tree(16, 2048, 2304, 4090, 0, 6, bits);
        }
        if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) bench();
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "muse_glimmer_kernels_parity: %d failed\n" : "muse_glimmer_kernels_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
