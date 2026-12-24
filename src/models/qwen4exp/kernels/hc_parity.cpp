// src/models/qwen4exp/kernels/hc_parity.cpp - the hyper-connection read (hc_read.hpp) and write (gr.hpp) against a CPU
// reference at the model's geometry, stage by stage: the write rounded to FP16 and folded, xn (R' and its RMS norm, BF16),
// the E4M3 codes of xn from the read's own xn and segment scales (bit for bit), the injection dots, lo from the read's own
// codes, and mixed from the read's own lo (double accumulation, then FP16), then mixed's q8_1 blocks against
// native_quantize_q8_1 (up to its division on a code's edge). Then the read's claims bit for bit: a row's outputs alone
// and in windows of 1 to 11 rows, a write done by gr_write and the same write folded into the read, the experts' combine
// formed in the read and the same combine given as bo_prev, two cards' shares (bo_prev, which the read rounds and sends,
// and the other card's LL words, already in) and the sum of the rounded shares given as bo_prev, and gr_write of the
// same two shares. The write's edit (a rank-2 orthonormal basis at the model's width) the same way: R' against the CPU's
// edited write, a row alone and in windows, two cards' shares against their sum. Then timed, with and without the edit.
// Exit 77 without a GPU.
#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/models/qwen4exp/kernels/gr.hpp"
#include "granite/models/qwen4exp/kernels/hc_read.hpp"
#include "granite/models/qwen4exp/kernels/native_moe.hpp"
#include "granite/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace bk = granite::kernels;
namespace qm = granite::models::qwen4exp;

namespace {

constexpr int H = qm::kA3b.embd;
constexpr int S = qm::kHcStreams;
constexpr int D = H * S;
constexpr int LR = qm::kA3b.lr;
constexpr int SEG = 512;
constexpr int SEGS = D / SEG;
constexpr int K = 8;   // routed picks of the combine

/// The first of the read's word banks, as hc_read.cu lays it out: a window's first read leaves its rows' values there, every
/// word complemented and the codes packed for the products.
struct Bank {
    static constexpr size_t off_xn = D, off_lo = off_xn + 2 * D, off_scale = off_lo + 4 * LR + SEGS * 4 * 4,
                            row = off_scale + SEGS * 4 + 192 + 2 * H;
    std::vector<uint8_t> codes;
    std::vector<uint16_t> xn;
    std::vector<float> lo, seg_scale;

    Bank(const std::vector<uint8_t>& scratch, int T) {
        for (int t = 0; t < T; ++t) {
            append(codes, scratch, t * row, D);
            append(xn, scratch, t * row + off_xn, D);
            append(lo, scratch, t * row + off_lo, LR);
            append(seg_scale, scratch, t * row + off_scale, SEGS);
        }
        for (size_t i = 0; i < codes.size(); i += 2) {
            const unsigned h = codes[i] | codes[i + 1] << 8;
            codes[i] = (uint8_t) ((h >> 8 & 0x80) | (h >> 7 & 0x7F));
            codes[i + 1] = (uint8_t) ((h >> 7 & 0x80) | (h & 0x7F));
        }
    }
    template <class T> static void append(std::vector<T>& to, const std::vector<uint8_t>& scratch, size_t at, size_t n) {
        std::vector<uint8_t> b(scratch.begin() + at, scratch.begin() + at + n * sizeof(T));
        for (auto& x : b) x = (uint8_t) ~x;
        to.resize(to.size() + n);
        std::memcpy(to.data() + to.size() - n, b.data(), b.size());
    }
};

std::mt19937 rng(7);
int failures = 0;

void check(const char* what, bool ok) {
    std::printf("  %-44s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}
std::vector<float> randn(size_t n, float s, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> T* dev(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 64);
    cudaMemset(p, 0, n * sizeof(T) + 64);
    return p;
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = dev<T>(h.size());
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class T> bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
void same(const char* what, bool ok) { check(what, ok); }

/// max |got - want| over max(|want|, floor): the error relative to the output's own size.
void close(const char* what, const std::vector<float>& got, const std::vector<double>& want, double tol) {
    double err = 0, mag = 1e-30;
    for (size_t i = 0; i < want.size(); ++i) {
        err = std::max(err, std::fabs((double) got[i] - want[i]));
        mag = std::max(mag, std::fabs(want[i]));
    }
    std::printf("  %-44s max abs %.3e of %.3e  %s\n", what, err, mag, err <= tol * mag ? "ok" : "FAIL");
    if (err > tol * mag) ++failures;
}

std::vector<uint16_t> f16_of(const std::vector<float>& f) {
    std::vector<uint16_t> h(f.size());
    for (size_t i = 0; i < f.size(); ++i) h[i] = bk::f16_from_f32(f[i]);
    return h;
}
float f16(double x) { return bk::f32_from_f16(bk::f16_from_f32((float) x)); }

/// got is an FP16 rounding of a value within tol of want's largest.
void close_f16(const char* what, const std::vector<float>& got, const std::vector<double>& want, double tol) {
    double mag = 1e-30;
    size_t bad = 0;
    for (const double v : want) mag = std::max(mag, std::fabs(v));
    for (size_t i = 0; i < want.size(); ++i) bad += !(got[i] >= f16(want[i] - tol * mag) && got[i] <= f16(want[i] + tol * mag) && got[i] == f16(got[i]));
    std::printf("  %-44s %zu of %zu differ  %s\n", what, bad, want.size(), bad == 0 ? "ok" : "FAIL");
    failures += bad != 0;
}

/// `n` values whose sums in pairs are FP16 values: multiples of 2^-8 below 2.
std::vector<float> grid(size_t n) {
    std::vector<float> v = randn(n, 0.5f);
    for (auto& x : v) x = std::nearbyint(std::clamp(x, -1.99f, 1.99f) * 256.f) / 256.f;
    return v;
}

double e4m3_value(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (c & 0x80) ? -v : v;
}
/// hc_read.cuh's e4m3_code on the host: nearest, ties to even, clamped to +-448.
uint8_t e4m3_code(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const float a = std::fabs(v);
    uint32_t code;
    if (a < 0x1p-6f) {
        code = (uint32_t) std::nearbyint(a * 512.f);
    } else {
        uint32_t b;
        std::memcpy(&b, &a, 4);
        b += 0x7FFFFu + ((b >> 20) & 1u);
        code = std::min((((b >> 23) - 120u) << 3) | ((b >> 20) & 7u), 0x7Eu);
    }
    return (uint8_t) (sign | code);
}
std::vector<uint8_t> random_e4m3(size_t n) {
    std::uniform_int_distribution<int> d(0, 255);
    std::vector<uint8_t> v(n);
    for (auto& c : v) {
        do c = (uint8_t) d(rng);
        while ((c & 0x7F) == 0x7F);   // no NaN
    }
    return v;
}
std::vector<uint16_t> bf16_of(const std::vector<float>& f) {
    std::vector<uint16_t> h(f.size());
    for (size_t i = 0; i < f.size(); ++i) h[i] = bk::bf16_from_f32(f[i]);
    return h;
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

/// A write's edit: E [H][2] with orthonormal columns (Gram-Schmidt in double, stored as float) and its scale.
struct Edit {
    std::vector<float> E;
    float s = 1.5f;
    float* d = nullptr;
};
Edit make_edit() {
    std::vector<double> a(H), b(H);
    std::normal_distribution<double> nd;
    for (int i = 0; i < H; ++i) a[i] = nd(rng), b[i] = nd(rng);
    double na = 0, ab = 0, nb = 0;
    for (int i = 0; i < H; ++i) na += a[i] * a[i];
    for (int i = 0; i < H; ++i) a[i] /= std::sqrt(na);
    for (int i = 0; i < H; ++i) ab += a[i] * b[i];
    for (int i = 0; i < H; ++i) b[i] -= ab * a[i], nb += b[i] * b[i];
    Edit e;
    e.E.resize((size_t) H * 2);
    for (int i = 0; i < H; ++i) e.E[2 * i] = (float) a[i], e.E[2 * i + 1] = (float) (b[i] / std::sqrt(nb));
    e.d = dev(e.E);
    return e;
}
/// The write a row folds, rounded to FP16 and edited in double: b - s (b . E) E^T.
std::vector<double> edited(const float* b, const Edit* e) {
    std::vector<double> o(H);
    for (int d = 0; d < H; ++d) o[d] = f16(b[d]);
    if (!e) return o;
    double p0 = 0, p1 = 0;
    for (int d = 0; d < H; ++d) p0 += o[d] * e->E[2 * d], p1 += o[d] * e->E[2 * d + 1];
    for (int d = 0; d < H; ++d) o[d] -= e->s * (p0 * e->E[2 * d] + p1 * e->E[2 * d + 1]);
    return o;
}

struct Weights {
    std::vector<float> w_norm;
    std::vector<uint8_t> down, up;
    std::vector<uint16_t> down_s, up_s, inject;
    float* d_norm;
    uint8_t *d_down, *d_up;
    uint16_t *d_down_s, *d_up_s, *d_inject;
};

Weights make_weights() {
    Weights w;
    w.w_norm = randn(D, 0.1f, 1.f);
    w.down = random_e4m3((size_t) LR * D);
    w.up = random_e4m3((size_t) D * LR);
    // scales that put the dots in the gates' working range: the codes' values reach +-448
    w.down_s = bf16_of(randn(LR, 2e-5f, 4e-5f));
    w.up_s = bf16_of(randn(D, 2e-5f, 4e-5f));
    w.inject = bf16_of(randn((size_t) S * D, 0.02f));
    w.d_norm = dev(w.w_norm);
    w.d_down = dev(w.down);
    w.d_up = dev(w.up);
    w.d_down_s = dev(w.down_s);
    w.d_up_s = dev(w.up_s);
    w.d_inject = dev(w.inject);
    return w;
}

qm::HcReadArgs args(const Weights& w, int T, const float* R, float* R_out, float* inj_out, float* mixed, void* xq,
                    void* scratch) {
    qm::HcReadArgs a;
    a.T = T;
    a.R = R;
    a.R_out = R_out;
    a.w_norm = w.d_norm;
    a.down_codes = w.d_down;
    a.down_scales = w.d_down_s;
    a.up_codes = w.d_up;
    a.up_scales = w.d_up_s;
    a.w_inject = w.d_inject;
    a.inject_out = inj_out;
    a.mixed = mixed;
    a.xq = xq;
    a.scratch = scratch;
    return a;
}

/// The q8_1 blocks of x from the read and from native_quantize_q8_1. That one divides with fast math, so where a quotient lies
/// on the edge between two codes, which FP16 values often do, it may take the other one.
bool same_q8_1(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, const std::vector<float>& x) {
    for (size_t k = 0; k < x.size() / 32; ++k) {
        const uint8_t *p = &a[k * 36], *q = &b[k * 36];
        if (std::memcmp(p, q, 4) != 0) return false;
        double amax = 0;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs((double) x[k * 32 + j]));
        for (int j = 0; j < 32; ++j) {
            const int apart = std::abs((int8_t) p[4 + j] - (int8_t) q[4 + j]);
            const double steps = std::fabs(x[k * 32 + j] * 127.0 / amax);
            if (apart > 1 || (apart == 1 && std::fabs(steps - std::floor(steps) - 0.5) > 1e-4)) return false;
        }
    }
    return true;
}

/// One window's read checked stage by stage against the CPU from the read's own intermediates.
void stages(const Weights& w, int T, const Edit* e, cudaStream_t st) {
    std::printf("hc_read, %d rows, a write folded (bo_prev)%s:\n", T, e ? ", edited" : "");
    const std::vector<float> R = randn((size_t) T * D, 1.f), bo = randn((size_t) T * H, 0.5f), inj = randn((size_t) T * S, 2.f);
    float *dR = dev(R), *dbo = dev(bo), *dinj = dev(inj), *dRo = dev<float>((size_t) T * D), *dio = dev<float>((size_t) T * S),
          *dmx = dev<float>((size_t) T * H);
    uint8_t* dxq = dev<uint8_t>((size_t) T * H / 32 * 36);
    void* scratch = dev<uint8_t>(qm::hc_read_scratch_bytes());
    qm::HcReadArgs a = args(w, T, dR, dRo, dio, dmx, dxq, scratch);
    a.apply = true;
    a.bo_prev = dbo;
    a.inj_prev = dinj;
    if (e) {
        a.edit = e->d;
        a.edit_scale = e->s;
    }
    qm::hc_read(a, st);
    cudaStreamSynchronize(st);
    const std::vector<float> Ro = host(dRo, (size_t) T * D), io = host(dio, (size_t) T * S), mx = host(dmx, (size_t) T * H);
    const Bank bank(host(static_cast<uint8_t*>(scratch), qm::hc_read_scratch_bytes()), T);
    const auto& codes = bank.codes;
    const auto& xn = bank.xn;
    const auto &lo = bank.lo, &seg_scale = bank.seg_scale;

    std::vector<double> wR(Ro.size()), wxn((size_t) T * D), winj(io.size()), wlo((size_t) T * LR), wmx(mx.size());
    std::vector<float> gxn((size_t) T * D), glo((size_t) T * LR);
    bool codes_ok = true, scales_ok = true;
    for (int t = 0; t < T; ++t) {
        const std::vector<double> b = edited(bo.data() + (size_t) t * H, e);
        for (int c = 0; c < S; ++c) {
            const double gate = 2.0 * sigmoid(inj[t * S + c] / 4.0);
            double ss = 0;
            for (int d = 0; d < H; ++d) {
                const size_t i = (size_t) t * D + (size_t) c * H + d;
                wR[i] = R[i] + b[d] * gate;
                ss += wR[i] * wR[i];
            }
            const double inv = 1.0 / std::sqrt(ss / H + 1e-6);
            for (int d = 0; d < H; ++d) {
                const size_t i = (size_t) t * D + (size_t) c * H + d;
                wxn[i] = wR[i] * inv * w.w_norm[(size_t) c * H + d];
                gxn[i] = bk::f32_from_bf16(xn[i]);
            }
        }
        for (int j = 0; j < S; ++j) {
            double dot = 0;
            for (int i = 0; i < D; ++i) dot += (double) gxn[(size_t) t * D + i] * bk::f32_from_bf16(w.inject[(size_t) j * D + i]);
            winj[t * S + j] = dot;
        }
        // the codes from the read's own xn and scales: the same float steps, so the same bits
        for (int g = 0; g < SEGS; ++g) {
            float m = 0.f;
            for (int i = 0; i < SEG; ++i) m = std::max(m, std::fabs(gxn[(size_t) t * D + g * SEG + i]));
            const float scale = m / 448.f, inv = scale > 0.f ? 1.f / scale : 0.f;
            scales_ok &= seg_scale[t * SEGS + g] == scale;
            for (int i = 0; i < SEG; ++i)
                codes_ok &= codes[(size_t) t * D + g * SEG + i] == e4m3_code(gxn[(size_t) t * D + g * SEG + i] * inv);
        }
        // lo from the read's own codes
        for (int r = 0; r < LR; ++r) {
            double sum = 0;
            for (int g = 0; g < SEGS; ++g) {
                double part = 0;
                for (int i = 0; i < SEG; ++i)
                    part += e4m3_value(w.down[(size_t) r * D + g * SEG + i]) * e4m3_value(codes[(size_t) t * D + g * SEG + i]);
                sum += part * seg_scale[t * SEGS + g];
            }
            const double x = sum * bk::f32_from_bf16(w.down_s[r]) * .25;
            wlo[(size_t) t * LR + r] = x * sigmoid(x);
            glo[(size_t) t * LR + r] = lo[(size_t) t * LR + r];
        }
        // mixed from the read's own lo, rounded to E4M3 as the read does
        float m = 0.f;
        for (int r = 0; r < LR; ++r) m = std::max(m, std::fabs(glo[(size_t) t * LR + r]));
        const float scale = m / 448.f, inv = scale > 0.f ? 1.f / scale : 0.f;
        std::vector<uint8_t> lc(LR);
        for (int r = 0; r < LR; ++r) lc[r] = e4m3_code(glo[(size_t) t * LR + r] * inv);
        for (int d = 0; d < H; ++d) {
            double acc = 0;
            for (int c = 0; c < S; ++c) {
                const size_t row = (size_t) c * H + d;
                double dot = 0;
                for (int r = 0; r < LR; ++r) dot += e4m3_value(w.up[row * LR + r]) * e4m3_value(lc[r]);
                acc += sigmoid(dot * scale * bk::f32_from_bf16(w.up_s[row])) * gxn[(size_t) t * D + row];
            }
            wmx[(size_t) t * H + d] = acc * .25;
        }
    }
    close(e ? "R' = R + edit(f16(bo)) 2 sigmoid(inj / 4)" : "R' = R + f16(bo) 2 sigmoid(inj / 4)", Ro, wR, 1e-6);
    close("xn (BF16)", gxn, wxn, 8e-3);
    check("segment scales = amax / 448 (bits)", scales_ok);
    check("E4M3 codes of xn (bits)", codes_ok);
    close("injection dots", io, winj, 1e-5);
    close("lo from the read's codes", glo, wlo, 1e-5);
    close_f16("mixed from the read's lo, FP16", mx, wmx, 1e-5);
    uint8_t* dq = dev<uint8_t>((size_t) T * H / 32 * 36);
    bk::native_quantize_q8_1(dmx, dq, H, T, st);
    cudaStreamSynchronize(st);
    same("mixed's q8_1 = native_quantize_q8_1", same_q8_1(host(dxq, (size_t) T * H / 32 * 36), host(dq, (size_t) T * H / 32 * 36), mx));
    for (void* p : {(void*) dR, (void*) dbo, (void*) dinj, (void*) dRo, (void*) dio, (void*) dmx, (void*) dxq, scratch, (void*) dq})
        cudaFree(p);
}

struct Out {
    std::vector<float> R, inj, mixed;
    std::vector<uint8_t> xq;
};

/// The read of rows [t0, t0 + T) of the inputs, eight at a time. Each eight make a window of two to four reads, every one in
/// its own buffers, which must agree: a read's outputs do not depend on its place, nor on the window before.
Out read(const Weights& w, const std::vector<float>& R, const std::vector<float>& bo, const std::vector<float>& inj, int t0,
         int T, bool apply, void* scratch, cudaStream_t st, const Edit* e = nullptr) {
    static unsigned windows = 0;
    Out all;
    for (const int end = t0 + T; t0 < end; t0 += qm::kHcReadRows) {
        const int n = std::min(qm::kHcReadRows, end - t0), reads = 2 + (int) (windows++ % 3);
        Out first;
        for (int i = 0; i < reads; ++i) {
            float *dR = dev(std::vector<float>(R.begin() + (size_t) t0 * D, R.begin() + (size_t) (t0 + n) * D));
            float *dbo = dev(std::vector<float>(bo.begin() + (size_t) t0 * H, bo.begin() + (size_t) (t0 + n) * H));
            float *dinj = dev(std::vector<float>(inj.begin() + (size_t) t0 * S, inj.begin() + (size_t) (t0 + n) * S));
            float *dio = dev<float>((size_t) n * S), *dmx = dev<float>((size_t) n * H);
            uint8_t* dxq = dev<uint8_t>((size_t) n * H / 32 * 36);
            qm::HcReadArgs a = args(w, n, dR, dR, dio, dmx, dxq, scratch);
            a.index = i;
            a.apply = apply;
            a.bo_prev = dbo;
            a.inj_prev = dinj;
            if (e) {
                a.edit = e->d;
                a.edit_scale = e->s;
            }
            qm::hc_read(a, st);
            cudaStreamSynchronize(st);
            Out o{host(dR, (size_t) n * D), host(dio, (size_t) n * S), host(dmx, (size_t) n * H),
                  host(dxq, (size_t) n * H / 32 * 36)};
            for (void* p : {(void*) dR, (void*) dbo, (void*) dinj, (void*) dio, (void*) dmx, (void*) dxq}) cudaFree(p);
            if (i == 0) first = o;
            else if (!same_bits(o.R, first.R) || !same_bits(o.inj, first.inj) || !same_bits(o.mixed, first.mixed) ||
                     !same_bits(o.xq, first.xq))
                check("a window's reads agree", false);
        }
        const auto add = [](auto& to, const auto& from) { to.insert(to.end(), from.begin(), from.end()); };
        add(all.R, first.R);
        add(all.inj, first.inj);
        add(all.mixed, first.mixed);
        add(all.xq, first.xq);
    }
    return all;
}

/// One read without a window around it.
void read_alone(const qm::HcReadArgs& a, cudaStream_t st) {
    cudaMemsetAsync(a.scratch, 0, qm::hc_read_scratch_bytes(), st);
    qm::hc_read(a, st);
    cudaMemsetAsync(a.scratch, 0, qm::hc_read_scratch_bytes(), st);
}

template <class V> std::vector<V> rows(const std::vector<V>& v, int t0, int T, size_t per) {
    return std::vector<V>(v.begin() + (size_t) t0 * per, v.begin() + (size_t) (t0 + T) * per);
}

void frozen_rows(const Weights& w, const Edit& edit, cudaStream_t st) {
    constexpr int rows = 11;
    const auto r = randn(rows * D, 1.f), bo = randn(rows * H, 0.5f), inj = randn(rows * S, 2.f);
    void* scratch = dev<uint8_t>(qm::hc_read_scratch_bytes());
    uint64_t digest = 1469598103934665603ull;
    const auto fold = [&](const auto& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(v.data());
        for (size_t i = 0; i < v.size() * sizeof(v[0]); ++i) digest = (digest ^ p[i]) * 1099511628211ull;
    };
    for (int t : {1, 2, 3, 4, 5, 6, 7, 8, rows}) {
        for (const Edit* e : {(const Edit*) nullptr, &edit}) {
            const auto o = read(w, r, bo, inj, 0, t, true, scratch, st, e);
            fold(o.R);
            fold(o.inj);
            fold(o.mixed);
            fold(o.xq);
        }
    }
    cudaFree(scratch);
    std::printf("  hc_read outputs hash to 0x%016llx\n", (unsigned long long) digest);
    same("hc_read outputs (frozen hash)", digest == 0xd9c2887211afd198ull);
}

void invariance(const Weights& w, const Edit& edit, cudaStream_t st) {
    constexpr int MT = 11;
    const std::vector<float> R = randn((size_t) MT * D, 1.f), bo = randn((size_t) MT * H, 0.5f), inj = randn((size_t) MT * S, 2.f);
    void* scratch = dev<uint8_t>(qm::hc_read_scratch_bytes());
    char what[64];
    for (const Edit* e : {(const Edit*) nullptr, &edit}) {
        std::printf("hc_read width invariance (every output of a row)%s:\n", e ? ", edited" : "");
        std::vector<Out> one;
        for (int t = 0; t < MT; ++t) one.push_back(read(w, R, bo, inj, t, 1, true, scratch, st, e));
        bool ok = true;
        int cases = 0;
        for (int T = 2; T <= MT; ++T)
            for (int t0 = 0; t0 + T <= MT; t0 += std::max(1, T - 1)) {
                const Out o = read(w, R, bo, inj, t0, T, true, scratch, st, e);
                for (int t = 0; t < T; ++t) {
                    const Out& s = one[(size_t) t0 + t];
                    ok &= same_bits(rows(o.R, t, 1, D), s.R) && same_bits(rows(o.inj, t, 1, S), s.inj) &&
                          same_bits(rows(o.mixed, t, 1, H), s.mixed) && same_bits(rows(o.xq, t, 1, H / 32 * 36), s.xq);
                    ++cases;
                }
            }
        std::snprintf(what, sizeof what, "rows of 2..%d-row windows = alone (%d)", MT, cases);
        same(what, ok);
    }

    // the write by gr_write, then a read without the fold = the read folding it
    std::printf("hc_read fold = gr_write + read:\n");
    for (int T : {1, 5, 8}) {
        const Out folded = read(w, R, bo, inj, 0, T, true, scratch, st);
        float *dR = dev(rows(R, 0, T, D)), *dinj = dev(rows(inj, 0, T, S));
        uint16_t* dbo = dev(f16_of(rows(bo, 0, T, H)));
        float* dRw = dev<float>((size_t) T * D);
        qm::gr_write(dR, dbo, nullptr, dinj, T, dRw, st);
        cudaStreamSynchronize(st);
        const std::vector<float> Rw = host(dRw, (size_t) T * D);
        const Out plain = read(w, Rw, bo, inj, 0, T, false, scratch, st);
        std::snprintf(what, sizeof what, "%d rows: R', inject, mixed, q8_1 (bits)", T);
        same(what, same_bits(folded.R, Rw) && same_bits(folded.R, plain.R) && same_bits(folded.inj, plain.inj) &&
                       same_bits(folded.mixed, plain.mixed) && same_bits(folded.xq, plain.xq));
        for (void* p : {(void*) dR, (void*) dbo, (void*) dinj, (void*) dRw}) cudaFree(p);
    }

    // the experts' combine in the read = the same combine as bo_prev (w0 p0, fma over the other picks, then shared); with
    // the shared row's gate, native_moe.cu's combine
    std::printf("hc_read combine = bo_prev:\n");
    for (int kind : {0, 1, 2}) {
        const bool shared = kind > 0, gated = kind == 2;
        const int T = 8;
        const std::vector<float> parts = randn((size_t) T * K * H, 0.3f), cw = randn((size_t) T * K, 0.2f, 0.1f),
                                 sh = randn((size_t) T * H, 0.3f), gate = randn(T, 2.f);
        std::vector<float> b((size_t) T * H);
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < H; ++d) {
                float x = parts[((size_t) t * K) * H + d] * cw[t * K];
                for (int j = 1; j < K; ++j) x = std::fmaf(parts[((size_t) t * K + j) * H + d], cw[t * K + j], x);
                if (shared) x += sh[(size_t) t * H + d];
                b[(size_t) t * H + d] = x;
            }
        float *dp = dev(parts), *dw = dev(cw), *dsh = dev(sh), *dg = dev(gate);
        if (gated) {
            float* db = dev<float>((size_t) T * H);
            qm::kernels::CombineMore more;
            more.shared_gate = dg;
            qm::kernels::native_moe_combine_multi(dp, dw, dsh, db, H, K, T, st, more);
            cudaStreamSynchronize(st);
            b = host(db, (size_t) T * H);
            cudaFree(db);
        }
        const Out want = read(w, R, b, inj, 0, T, true, scratch, st);
        float *dR = dev(rows(R, 0, T, D)), *dinj = dev(rows(inj, 0, T, S));
        float *dio = dev<float>((size_t) T * S), *dmx = dev<float>((size_t) T * H);
        uint8_t* dxq = dev<uint8_t>((size_t) T * H / 32 * 36);
        qm::HcReadArgs a = args(w, T, dR, dR, dio, dmx, dxq, scratch);
        a.apply = true;
        a.c_parts = dp;
        a.c_w = dw;
        a.c_k = K;
        a.c_shared = shared ? dsh : nullptr;
        a.c_shared_gate = gated ? dg : nullptr;
        a.inj_prev = dinj;
        read_alone(a, st);
        cudaStreamSynchronize(st);
        same(gated ? "8 picks and the gated shared expert (bits)" : shared ? "8 picks and the shared expert (bits)" : "8 picks (bits)",
             same_bits(host(dR, (size_t) T * D), want.R) && same_bits(host(dio, (size_t) T * S), want.inj) &&
                 same_bits(host(dmx, (size_t) T * H), want.mixed) && same_bits(host(dxq, (size_t) T * H / 32 * 36), want.xq));
        for (void* p : {(void*) dR, (void*) dp, (void*) dw, (void*) dsh, (void*) dg, (void*) dinj, (void*) dio, (void*) dmx, (void*) dxq})
            cudaFree(p);
    }

    // two cards' shares added in the read = the sum of the rounded shares as bo_prev; the read sends its own share. The
    // shares lie on a grid whose sums FP16 holds; bo_prev is off it by less than what the rounding takes away.
    std::printf("hc_read bo_prev + the LL words = the sum of the rounded shares as bo_prev:\n");
    for (const Edit* e : {(const Edit*) nullptr, &edit}) {
        for (int T : {1, 5, 8}) {
            const int index = T & 1;   // it picks the buffers
            const std::vector<float> own = grid((size_t) T * H), peer = grid((size_t) T * H);
            std::vector<float> sum((size_t) T * H), raw = own;
            for (size_t i = 0; i < sum.size(); ++i) sum[i] = own[i] + peer[i], raw[i] *= i & 1 ? 1.f + 0x1p-13f : 1.f - 0x1p-13f;
            const Out want = read(w, R, sum, inj, 0, T, true, scratch, st, e);
            uint32_t* abort = dev(std::vector<uint32_t>{0u});
            const size_t words = (size_t) T * H / 2;
            const auto ll_words = [](const std::vector<float>& v) {
                std::vector<uint32_t> out(v.size() / 2);
                for (size_t i = 0; i < out.size(); ++i) out[i] = ~((uint32_t) bk::f16_from_f32(v[2 * i]) | (uint32_t) bk::f16_from_f32(v[2 * i + 1]) << 16);
                return out;
            };
            uint32_t *out[2] = {dev<uint32_t>(words), dev<uint32_t>(words)}, *in[2];
            in[index] = dev(ll_words(peer));
            in[1 - index] = dev<uint32_t>(words);
            float *dR = dev(rows(R, 0, T, D)), *dbo = dev(raw), *dinj = dev(rows(inj, 0, T, S));
            float *dio = dev<float>((size_t) T * S), *dmx = dev<float>((size_t) T * H);
            uint8_t* dxq = dev<uint8_t>((size_t) T * H / 32 * 36);
            qm::HcReadArgs a = args(w, T, dR, dR, dio, dmx, dxq, scratch);
            a.apply = true;
            a.bo_prev = dbo;
            for (int p = 0; p < 2; ++p) {
                a.peer_ll[p] = in[p];
                a.send_ll[p] = out[p];
            }
            a.index = index;
            a.abort = abort;
            a.inj_prev = dinj;
            if (e) {
                a.edit = e->d;
                a.edit_scale = e->s;
            }
            read_alone(a, st);
            cudaStreamSynchronize(st);
            const std::vector<uint32_t> none(words, 0u);
            const bool empty = host(in[index], words) == none;
            const bool as_sent = host(out[index], words) == ll_words(own) && host(out[1 - index], words) == none;
            std::snprintf(what, sizeof what, "%d rows%s (bits), sent, no abort", T, e ? ", edited" : "");
            same(what, same_bits(host(dR, (size_t) T * D), want.R) && same_bits(host(dio, (size_t) T * S), want.inj) &&
                           same_bits(host(dmx, (size_t) T * H), want.mixed) && same_bits(host(dxq, (size_t) T * H / 32 * 36), want.xq) &&
                           empty && as_sent && host(abort, 1)[0] == 0u);
            if (!e) {
                float* dRw = dev(rows(R, 0, T, D));
                uint16_t *d0 = dev(f16_of(own)), *d1 = dev(f16_of(peer));
                qm::gr_write(dRw, d0, d1, dinj, T, dRw, st);
                cudaStreamSynchronize(st);
                std::snprintf(what, sizeof what, "%d rows, gr_write of the two shares: R' (bits)", T);
                same(what, same_bits(host(dRw, (size_t) T * D), want.R));
                for (void* p : {(void*) dRw, (void*) d0, (void*) d1}) cudaFree(p);
            }
            for (void* p : {(void*) abort, (void*) out[0], (void*) out[1], (void*) in[0], (void*) in[1], (void*) dR, (void*) dbo,
                            (void*) dinj, (void*) dio, (void*) dmx, (void*) dxq})
                cudaFree(p);
        }
    }
    cudaFree(scratch);
}

void timing(const Weights& w, const Edit& edit, cudaStream_t st) {
    std::printf("hc timing:\n");
    for (int T : {1, 4, 8}) {
        float *dR = dev(randn((size_t) T * D, 1.f)), *dbo = dev(randn((size_t) T * H, 0.5f)), *dinj = dev(randn((size_t) T * S, 1.f));
        float *dio = dev<float>((size_t) T * S), *dmx = dev<float>((size_t) T * H);
        uint8_t* dxq = dev<uint8_t>((size_t) T * H / 32 * 36);
        uint16_t* dbo16 = dev<uint16_t>((size_t) T * H);
        void* scratch = dev<uint8_t>(qm::hc_read_scratch_bytes());
        qm::HcReadArgs a = args(w, T, dR, dR, dio, dmx, dxq, scratch);
        a.apply = true;
        a.bo_prev = dbo;
        a.inj_prev = dinj;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        const auto run = [&](qm::HcReadArgs& r, int n) {
            for (int i = 0; i < n; ++i, ++a.index) {
                r.index = a.index;
                qm::hc_read(r, st);
            }
        };
        run(a, 20);
        constexpr int reps = 400;
        cudaEventRecord(e0, st);
        run(a, reps);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        qm::HcReadArgs ae = a;
        ae.edit = edit.d;
        ae.edit_scale = edit.s;
        cudaEventRecord(e0, st);
        run(ae, reps);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ems = 0.f;
        cudaEventElapsedTime(&ems, e0, e1);
        cudaEventRecord(e0, st);
        for (int i = 0; i < reps; ++i) qm::gr_write(dR, dbo16, nullptr, dinj, T, dR, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float gms = 0.f;
        cudaEventElapsedTime(&gms, e0, e1);
        const double us = 1e3 * ms / reps, bytes = 2.0 * LR * D + 2.0 * T * D * 4;
        std::printf("  T=%d hc_read %7.2f us (%4.0f GB/s of matrices and rows), edited %7.2f us  gr_write %5.2f us\n", T, us,
                    bytes / us / 1e3, 1e3 * ems / reps, 1e3 * gms / reps);
        for (void* p : {(void*) dR, (void*) dbo, (void*) dinj, (void*) dio, (void*) dmx, (void*) dxq, (void*) dbo16, scratch})
            cudaFree(p);
    }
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
    const Weights w = make_weights();
    const Edit edit = make_edit();
    frozen_rows(w, edit, st);
    for (int T : {1, 3, 8}) stages(w, T, nullptr, st);
    for (int T : {1, 8}) stages(w, T, &edit, st);
    invariance(w, edit, st);
    timing(w, edit, st);
    std::printf("qwen4exp_hc_parity: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
