// src/models/qwen4exp/kernels/hc_parity.cpp - the hyper-connection read (hc_read.hpp) and write (gr.hpp) against a CPU
// reference at the model's geometry, stage by stage: the folded write and xn (R' and its RMS norm, BF16), the E4M3 codes
// of xn from the read's own xn and segment scales (bit for bit), the injection dots, lo from the read's own codes, and
// mixed from the read's own lo (double accumulation), then mixed's q8_1 blocks against native_quantize_q8_1. Then the
// read's claims bit for bit: a row's outputs alone and in windows of 1 to 11 rows, a write done by gr_write and the same
// write folded into the read, the experts' combine formed in the read and the same combine given as bo_prev, two cards'
// shares (bo_prev + the other card's LL words, already in) and their sum given as bo_prev. The write's edit (a rank-2
// orthonormal basis at the model's width) the same way: R' against the CPU's edited write, a row alone and in windows,
// two cards' shares against their sum. Then timed, with and without the edit.
// Exit 77 without a GPU.
#include "granite/kernels/peer_exchange.hpp"
#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/models/qwen4exp/kernels/gr.hpp"
#include "granite/models/qwen4exp/kernels/hc_read.hpp"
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
// the read's scratch, as hc_read.cuh lays it out: segment scales, lo, then the E4M3 codes and the BF16 xn of each row
constexpr size_t kOffSegScale = 256, kOffLo = 4096;
constexpr size_t kOffCodes = kOffLo + sizeof(float) * qm::kHcReadRows * LR;
constexpr size_t kOffXn = kOffCodes + (size_t) qm::kHcReadRows * D;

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
/// The write a row folds, edited in double: b - s (b . E) E^T.
std::vector<double> edited(const float* b, const Edit* e) {
    std::vector<double> o(b, b + H);
    if (!e) return o;
    double p0 = 0, p1 = 0;
    for (int d = 0; d < H; ++d) p0 += (double) b[d] * e->E[2 * d], p1 += (double) b[d] * e->E[2 * d + 1];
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
    const std::vector<uint8_t> sc = host(static_cast<uint8_t*>(scratch), qm::hc_read_scratch_bytes());
    const float* seg_scale = reinterpret_cast<const float*>(sc.data() + kOffSegScale);
    const float* lo = reinterpret_cast<const float*>(sc.data() + kOffLo);
    const uint8_t* codes = sc.data() + kOffCodes;
    const uint16_t* xn = reinterpret_cast<const uint16_t*>(sc.data() + kOffXn);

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
    close(e ? "R' = R + edit(bo) 2 sigmoid(inj / 4)" : "R' = R + bo 2 sigmoid(inj / 4)", Ro, wR, 1e-6);
    close("xn (BF16)", gxn, wxn, 8e-3);
    check("segment scales = amax / 448 (bits)", scales_ok);
    check("E4M3 codes of xn (bits)", codes_ok);
    close("injection dots", io, winj, 1e-5);
    close("lo from the read's codes", glo, wlo, 1e-5);
    close("mixed from the read's lo", mx, wmx, 1e-5);
    uint8_t* dq = dev<uint8_t>((size_t) T * H / 32 * 36);
    bk::native_quantize_q8_1(dmx, dq, H, T, st);
    cudaStreamSynchronize(st);
    same("mixed's q8_1 = native_quantize_q8_1 (bits)", same_bits(host(dxq, (size_t) T * H / 32 * 36), host(dq, (size_t) T * H / 32 * 36)));
    for (void* p : {(void*) dR, (void*) dbo, (void*) dinj, (void*) dRo, (void*) dio, (void*) dmx, (void*) dxq, scratch, (void*) dq})
        cudaFree(p);
}

struct Out {
    std::vector<float> R, inj, mixed;
    std::vector<uint8_t> xq;
};

/// The read of rows [t0, t0 + T) of the inputs, in its own buffers.
Out read(const Weights& w, const std::vector<float>& R, const std::vector<float>& bo, const std::vector<float>& inj, int t0,
         int T, bool apply, void* scratch, cudaStream_t st, const Edit* e = nullptr) {
    float *dR = dev(std::vector<float>(R.begin() + (size_t) t0 * D, R.begin() + (size_t) (t0 + T) * D));
    float *dbo = dev(std::vector<float>(bo.begin() + (size_t) t0 * H, bo.begin() + (size_t) (t0 + T) * H));
    float *dinj = dev(std::vector<float>(inj.begin() + (size_t) t0 * S, inj.begin() + (size_t) (t0 + T) * S));
    float *dio = dev<float>((size_t) T * S), *dmx = dev<float>((size_t) T * H);
    uint8_t* dxq = dev<uint8_t>((size_t) T * H / 32 * 36);
    qm::HcReadArgs a = args(w, T, dR, dR, dio, dmx, dxq, scratch);
    a.apply = apply;
    a.bo_prev = dbo;
    a.inj_prev = dinj;
    if (e) {
        a.edit = e->d;
        a.edit_scale = e->s;
    }
    qm::hc_read(a, st);
    cudaStreamSynchronize(st);
    Out o{host(dR, (size_t) T * D), host(dio, (size_t) T * S), host(dmx, (size_t) T * H), host(dxq, (size_t) T * H / 32 * 36)};
    for (void* p : {(void*) dR, (void*) dbo, (void*) dinj, (void*) dio, (void*) dmx, (void*) dxq}) cudaFree(p);
    return o;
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
    same("hc_read outputs (frozen hash)", digest == 0x040adc2951ac3daeull);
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
        float *dR = dev(rows(R, 0, T, D)), *dbo = dev(rows(bo, 0, T, H)), *dinj = dev(rows(inj, 0, T, S));
        float* dRw = dev<float>((size_t) T * D);
        qm::gr_write(dR, dbo, dinj, T, dRw, st);
        cudaStreamSynchronize(st);
        const std::vector<float> Rw = host(dRw, (size_t) T * D);
        const Out plain = read(w, Rw, bo, inj, 0, T, false, scratch, st);
        std::snprintf(what, sizeof what, "%d rows: R', inject, mixed, q8_1 (bits)", T);
        same(what, same_bits(folded.R, Rw) && same_bits(folded.R, plain.R) && same_bits(folded.inj, plain.inj) &&
                       same_bits(folded.mixed, plain.mixed) && same_bits(folded.xq, plain.xq));
        for (void* p : {(void*) dR, (void*) dbo, (void*) dinj, (void*) dRw}) cudaFree(p);
    }

    // the experts' combine in the read = the same combine as bo_prev (w0 p0, fma over the other picks, then shared)
    std::printf("hc_read combine = bo_prev:\n");
    for (bool shared : {false, true}) {
        const int T = 8;
        const std::vector<float> parts = randn((size_t) T * K * H, 0.3f), cw = randn((size_t) T * K, 0.2f, 0.1f),
                                 sh = randn((size_t) T * H, 0.3f);
        std::vector<float> b((size_t) T * H);
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < H; ++d) {
                float x = parts[((size_t) t * K) * H + d] * cw[t * K];
                for (int j = 1; j < K; ++j) x = std::fmaf(parts[((size_t) t * K + j) * H + d], cw[t * K + j], x);
                if (shared) x += sh[(size_t) t * H + d];
                b[(size_t) t * H + d] = x;
            }
        const Out want = read(w, R, b, inj, 0, T, true, scratch, st);
        float *dR = dev(rows(R, 0, T, D)), *dp = dev(parts), *dw = dev(cw), *dsh = dev(sh), *dinj = dev(rows(inj, 0, T, S));
        float *dio = dev<float>((size_t) T * S), *dmx = dev<float>((size_t) T * H);
        uint8_t* dxq = dev<uint8_t>((size_t) T * H / 32 * 36);
        qm::HcReadArgs a = args(w, T, dR, dR, dio, dmx, dxq, scratch);
        a.apply = true;
        a.c_parts = dp;
        a.c_w = dw;
        a.c_k = K;
        a.c_shared = shared ? dsh : nullptr;
        a.inj_prev = dinj;
        qm::hc_read(a, st);
        cudaStreamSynchronize(st);
        same(shared ? "8 picks and the shared expert (bits)" : "8 picks (bits)",
             same_bits(host(dR, (size_t) T * D), want.R) && same_bits(host(dio, (size_t) T * S), want.inj) &&
                 same_bits(host(dmx, (size_t) T * H), want.mixed) && same_bits(host(dxq, (size_t) T * H / 32 * 36), want.xq));
        for (void* p : {(void*) dR, (void*) dp, (void*) dw, (void*) dsh, (void*) dinj, (void*) dio, (void*) dmx, (void*) dxq})
            cudaFree(p);
    }

    // two cards' shares added in the read = their sum as bo_prev; the read counts the exchange
    std::printf("hc_read bo_prev + the LL words = the sum as bo_prev:\n");
    for (const Edit* e : {(const Edit*) nullptr, &edit}) {
        for (int T : {1, 8, 11}) {
            const std::vector<float> own = randn((size_t) T * H, 0.5f), peer = randn((size_t) T * H, 0.5f);
            std::vector<float> sum((size_t) T * H);
            for (size_t i = 0; i < sum.size(); ++i) sum[i] = own[i] + peer[i];
            const Out want = read(w, R, sum, inj, 0, T, true, scratch, st, e);
            uint32_t* words = dev(std::vector<uint32_t>{5u, 0u});   // the exchange count, abort
            // the other card's share in the even buffer for exchange 6
            std::vector<uint2> words_in((size_t) T * H, uint2{0, 0});
            for (size_t i = 0; i < words_in.size(); ++i) {
                uint32_t u;
                std::memcpy(&u, &peer[i], 4);
                constexpr int tile = granite::kernels::kLlTile;
                const size_t j = (i / tile) * (2 * tile) + i % tile;
                u ^= granite::kernels::kLlEscape;
                std::memcpy(reinterpret_cast<char*>(words_in.data()) + j * 4, &u, 4);
            }
            uint2 *ll0 = dev(words_in), *ll1 = dev(std::vector<uint2>((size_t) T * H, uint2{0u, 0u}));
            float *dR = dev(rows(R, 0, T, D)), *dbo = dev(own), *dinj = dev(rows(inj, 0, T, S));
            float *dio = dev<float>((size_t) T * S), *dmx = dev<float>((size_t) T * H);
            uint8_t* dxq = dev<uint8_t>((size_t) T * H / 32 * 36);
            qm::HcReadArgs a = args(w, T, dR, dR, dio, dmx, dxq, scratch);
            a.apply = true;
            a.bo_prev = dbo;
            a.peer_ll[0] = ll0;
            a.peer_ll[1] = ll1;
            a.seq = words;
            a.abort = words + 1;
            a.inj_prev = dinj;
            if (e) {
                a.edit = e->d;
                a.edit_scale = e->s;
            }
            qm::hc_read(a, st);
            cudaStreamSynchronize(st);
            const auto cleared = host(ll0, (size_t) T * H);
            const bool empty = std::all_of(cleared.begin(), cleared.end(), [](uint2 a) { return !(a.x | a.y); });
            const std::vector<uint32_t> after = host(words, 2);
            std::snprintf(what, sizeof what, "%d rows%s (bits), counted once, no abort", T, e ? ", edited" : "");
            same(what, same_bits(host(dR, (size_t) T * D), want.R) && same_bits(host(dio, (size_t) T * S), want.inj) &&
                           same_bits(host(dmx, (size_t) T * H), want.mixed) && same_bits(host(dxq, (size_t) T * H / 32 * 36), want.xq) &&
                           empty && after[0] == 6u && after[1] == 0u);
            for (void* p : {(void*) words, (void*) ll0, (void*) ll1, (void*) dR, (void*) dbo, (void*) dinj, (void*) dio, (void*) dmx,
                            (void*) dxq})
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
        void* scratch = dev<uint8_t>(qm::hc_read_scratch_bytes());
        qm::HcReadArgs a = args(w, T, dR, dR, dio, dmx, dxq, scratch);
        a.apply = true;
        a.bo_prev = dbo;
        a.inj_prev = dinj;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int i = 0; i < 20; ++i) qm::hc_read(a, st);
        constexpr int reps = 400;
        cudaEventRecord(e0, st);
        for (int i = 0; i < reps; ++i) qm::hc_read(a, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        qm::HcReadArgs ae = a;
        ae.edit = edit.d;
        ae.edit_scale = edit.s;
        cudaEventRecord(e0, st);
        for (int i = 0; i < reps; ++i) qm::hc_read(ae, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ems = 0.f;
        cudaEventElapsedTime(&ems, e0, e1);
        cudaEventRecord(e0, st);
        for (int i = 0; i < reps; ++i) qm::gr_write(dR, dbo, dinj, T, dR, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float gms = 0.f;
        cudaEventElapsedTime(&gms, e0, e1);
        const double us = 1e3 * ms / reps, bytes = 2.0 * LR * D + 2.0 * T * D * 4;
        std::printf("  T=%d hc_read %7.2f us (%4.0f GB/s of matrices and rows), edited %7.2f us  gr_write %5.2f us\n", T, us,
                    bytes / us / 1e3, 1e3 * ems / reps, 1e3 * gms / reps);
        for (void* p : {(void*) dR, (void*) dbo, (void*) dinj, (void*) dio, (void*) dmx, (void*) dxq, scratch}) cudaFree(p);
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
