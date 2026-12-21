// src/models/muse_glimmer/vision_test.cpp - the image encoder's plan and kernels (granite/models/muse_glimmer/
// vision_kernels.hpp) against host references written from the release's code:
//   1. plan_image against transformers' smart_resize, its set-order ties included (cases its Python gives)
//   2. v_to_bf16: Q4_1 and Q8_0 blocks bitwise against fp32 d * q, then + m, rounded to bf16, and within half a bf16 step
//      of FP64; F16, BF16 and F32 bitwise
//   3. v_qkv_rope against FP64 of the release's half-split rotation (rotate_half, cos/sin of cat(w, h) twice) on the
//      projector's interleaved rows
//   4. window_order against get_vision_window_index's padded windows, and v_layernorm's gather to window order and back
//   5. v_pos_embed against FP64 grid_sample (align_corners false, zeros padding) with the release's (w, h) swap
//   6. v_shuffle against the release's pixel_shuffle index (bitwise)
//   7. v_gelu_bf16, v_softmax_bf16, v_rms, v_layernorm_bf16 against FP64
#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/models/muse_glimmer/vision_kernels.hpp"
#include "models/muse_glimmer/vision.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace granite::models::muse_glimmer;
namespace bk = granite::kernels;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    if (cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16)) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    if (!h.empty()) cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

template <class T>
std::vector<T> back(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

// |got - want| <= tol * (|want| + floor) for every value; the worst ratio printed.
bool close(const std::vector<float>& got, const std::vector<double>& want, double tol, double floor, const char* what) {
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs(got[i] - want[i]) / (std::fabs(want[i]) + floor));
    std::printf("  %-34s worst %.3g of %.3g\n", what, worst, tol);
    return worst <= tol;
}

std::vector<float> widen(const std::vector<uint16_t>& b) {
    std::vector<float> f(b.size());
    for (size_t i = 0; i < b.size(); ++i) f[i] = bk::f32_from_bf16(b[i]);
    return f;
}

void test_plan() {
    // (w, h) -> the processor's target (w, h), from smart_resize(h, w, 28, 4096)
    const int cases[][4] = {{64, 48, 84, 56},       {640, 360, 644, 364},  {1000, 600, 980, 588}, {1024, 1024, 1036, 1036},
                            {3000, 2000, 2184, 1456}, {29, 29, 28, 28},     {120, 27, 112, 28},    {30, 29, 28, 28},
                            {1, 1, 28, 28},          {9000, 20, 9016, 28},  {20, 9000, 28, 9016},  {5000, 5000, 1792, 1792},
                            {4097, 3, 4116, 28}};
    for (const auto& c : cases) {
        const ImagePlan p = plan_image(c[0], c[1]);
        char what[96];
        std::snprintf(what, sizeof what, "plan %dx%d -> %dx%d (got %dx%d)", c[0], c[1], c[2], c[3], p.w(), p.h());
        expect(p.w() == c[2] && p.h() == c[3], what);
    }
}

void test_dequant() {
    std::mt19937 g(7);
    const int64_t n = 32 * 4096;
    // a block's scale and offset as FP16 of either sign and a wide range; codes uniform
    auto half = [&](float lo, float hi) { return bk::f16_from_f32(std::uniform_real_distribution<float>(lo, hi)(g) * (g() & 1 ? 1.f : -1.f)); };
    std::vector<uint8_t> q41((size_t) n / 32 * 20), q80((size_t) n / 32 * 34);
    for (int64_t b = 0; b < n / 32; ++b) {
        uint8_t* p = q41.data() + b * 20;
        const uint16_t d = half(1e-4f, 0.05f), m = half(1e-3f, 0.5f);
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &m, 2);
        for (int j = 0; j < 16; ++j) p[4 + j] = (uint8_t) g();
        uint8_t* r = q80.data() + b * 34;
        const uint16_t d8 = half(1e-5f, 0.01f);
        std::memcpy(r, &d8, 2);
        for (int j = 0; j < 32; ++j) r[2 + j] = (uint8_t) g();
    }
    std::vector<uint16_t> want_rel41(n), want_rel80(n);
    std::vector<double> exact41(n), exact80(n);
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t* p = q41.data() + (i / 32) * 20;
        const int j = (int) (i % 32), q = j < 16 ? p[4 + j] & 15 : p[4 + j - 16] >> 4;
        uint16_t dh, mh;
        std::memcpy(&dh, p, 2);
        std::memcpy(&mh, p + 2, 2);
        const float d = bk::f32_from_f16(dh), m = bk::f32_from_f16(mh);
        const volatile float dq = d * (float) q;   // the release: fp32 d * q, then + m
        want_rel41[i] = bk::bf16_from_f32(dq + m);
        exact41[i] = (double) d * q + m;
        const uint8_t* r = q80.data() + (i / 32) * 34;
        uint16_t d8;
        std::memcpy(&d8, r, 2);
        const float dd = bk::f32_from_f16(d8);
        want_rel80[i] = bk::bf16_from_f32(dd * (float) (int8_t) r[2 + j]);
        exact80[i] = (double) dd * (int8_t) r[2 + j];
    }
    uint8_t *d41 = dev(q41), *d80 = dev(q80);
    uint16_t* out = nullptr;
    cudaMalloc(&out, (size_t) n * 2);
    for (int pass = 0; pass < 2; ++pass) {
        v_to_bf16(pass ? d80 : d41, pass ? kGgmlQ8_0 : kGgmlQ4_1, n, out, nullptr);
        const std::vector<uint16_t> got = back(out, (size_t) n);
        const std::vector<uint16_t>& want = pass ? want_rel80 : want_rel41;
        const std::vector<double>& exact = pass ? exact80 : exact41;
        int64_t diff = 0, far = 0;
        for (int64_t i = 0; i < n; ++i) {
            diff += got[i] != want[i];
            // half a bf16 step of the exact value, and the fp32 rounding before it
            const double big = std::max(std::fabs(exact[i]), (double) std::fabs(bk::f32_from_bf16(got[i])));
            const double step = std::ldexp(1.0, std::ilogb(big == 0 ? 1e-30 : big) - 7);
            far += std::fabs(bk::f32_from_bf16(got[i]) - exact[i]) > 0.5 * step * (1 + 1e-3) + 1e-30;
        }
        std::printf("  %s: %lld of %lld differ from the release's formula, %lld beyond half a step of FP64\n",
                    pass ? "Q8_0" : "Q4_1", (long long) diff, (long long) n, (long long) far);
        expect(diff == 0, pass ? "Q8_0 dequant bitwise" : "Q4_1 dequant bitwise");
        expect(far == 0, pass ? "Q8_0 dequant vs FP64" : "Q4_1 dequant vs FP64");
    }
    // F32, F16, BF16
    const std::vector<float> f = rnd(4096, -3.f, 3.f, 3);
    std::vector<uint16_t> f16(f.size()), b16(f.size()), wf(f.size()), w16(f.size());
    for (size_t i = 0; i < f.size(); ++i) {
        f16[i] = bk::f16_from_f32(f[i]);
        b16[i] = bk::bf16_from_f32(f[i]);
        wf[i] = bk::bf16_from_f32(f[i]);
        w16[i] = bk::bf16_from_f32(bk::f32_from_f16(f16[i]));
    }
    float* df = dev(f);
    uint16_t *dh = dev(f16), *db = dev(b16);
    v_to_bf16(df, kGgmlF32, (int64_t) f.size(), out, nullptr);
    expect(back(out, f.size()) == wf, "F32 to bf16");
    v_to_bf16(dh, kGgmlF16, (int64_t) f.size(), out, nullptr);
    expect(back(out, f.size()) == w16, "F16 to bf16");
    v_to_bf16(db, kGgmlBf16, (int64_t) f.size(), out, nullptr);
    expect(back(out, f.size()) == b16, "BF16 copied");
    bool threw = false;
    try {
        v_to_bf16(d41, 2, 64, out, nullptr);   // Q4_0
    } catch (const std::exception&) {
        threw = true;
    }
    expect(threw, "a type the encoder does not read refused");
    for (void* p : {(void*) d41, (void*) d80, (void*) out, (void*) df, (void*) dh, (void*) db}) cudaFree(p);
}

void test_rope() {
    const int heads = 3, hd = 96, W = heads * hd, rows = 37, half = hd / 2, quarter = hd / 4;
    const std::vector<float> hf = rnd((size_t) rows * 3 * W, -2.f, 2.f, 11);   // the release's rows: q, k, v half-split
    const std::vector<float> bias_hf = rnd((size_t) 3 * W, -0.5f, 0.5f, 12);
    std::vector<int32_t> pos((size_t) 2 * rows);
    for (int r = 0; r < rows; ++r) {
        pos[(size_t) 2 * r] = 1 + (r * 7) % 40;        // w + 1
        pos[(size_t) 2 * r + 1] = 1 + (r * 3) % 29;    // h + 1
    }
    std::vector<float> inv(quarter);
    for (int i = 0; i < quarter; ++i) inv[i] = 1.0f / std::pow(10000.f, (float) (2 * i) / (float) half);
    // the projector's rows: each head's row 2j is the release's row j, 2j + 1 its row j + hd / 2 (q and k only)
    auto file_index = [&](int part, int c) {
        if (part == 2) return c;
        const int h = c / hd, i = c % hd;
        return h * hd + (i < half ? 2 * i : 2 * (i - half) + 1);
    };
    std::vector<float> qkv(hf.size()), bias(bias_hf.size());
    for (int part = 0; part < 3; ++part)
        for (int c = 0; c < W; ++c) {
            const int f = part * W + file_index(part, c);
            bias[(size_t) f] = bias_hf[(size_t) part * W + c];
            for (int r = 0; r < rows; ++r) qkv[(size_t) r * 3 * W + f] = hf[(size_t) r * 3 * W + part * W + c];
        }
    float *dq = dev(qkv), *db = dev(bias), *di = dev(inv);
    int32_t* dp = dev(pos);
    uint16_t *q = nullptr, *k = nullptr, *v = nullptr;
    cudaMalloc(&q, (size_t) rows * W * 2);
    cudaMalloc(&k, (size_t) rows * W * 2);
    cudaMalloc(&v, (size_t) rows * W * 2);
    v_qkv_rope(dq, db, dp, di, rows, heads, hd, q, k, v, nullptr);
    const std::vector<float> got[3] = {widen(back(q, (size_t) rows * W)), widen(back(k, (size_t) rows * W)),
                                       widen(back(v, (size_t) rows * W))};
    for (int part = 0; part < 3; ++part) {
        std::vector<float> g((size_t) rows * W);
        std::vector<double> want((size_t) rows * W);
        for (int r = 0; r < rows; ++r)
            for (int h = 0; h < heads; ++h)
                for (int i = 0; i < hd; ++i) {
                    auto x = [&](int j) {
                        return (double) hf[(size_t) r * 3 * W + part * W + h * hd + j] + bias_hf[(size_t) part * W + h * hd + j];
                    };
                    double y = x(i);
                    if (part < 2) {
                        const int fi = i % half;   // emb = cat(freqs, freqs), freqs = cat(w * inv, h * inv)
                        const double ang = (double) pos[(size_t) 2 * r + (fi < quarter ? 0 : 1)] * inv[fi % quarter];
                        const double rot = i < half ? -x(i + half) : x(i - half);
                        y = x(i) * std::cos(ang) + rot * std::sin(ang);
                    }
                    want[(size_t) r * W + h * hd + i] = y;
                    g[(size_t) r * W + h * hd + i] = got[part][(size_t) r * W + file_index(part, h * hd + i)];
                }
        expect(close(g, want, 1.0 / 128, 0.05, part == 0 ? "rope q (release layout)" : part == 1 ? "rope k" : "v + bias"),
               "v_qkv_rope against FP64");
    }
    for (void* p : {(void*) dq, (void*) db, (void*) di, (void*) dp, (void*) q, (void*) k, (void*) v}) cudaFree(p);
}

// get_vision_window_index for one picture, merge 1: the grid padded to whole windows, windows row by row, each's patches
// row by row, the padding dropped
void window_reference(int gx, int gy, int win, std::vector<int32_t>& order, std::vector<int>& spans) {
    const int ph = win - gy % win, pw = win - gx % win, wh = (gy + ph) / win, ww = (gx + pw) / win;
    order.clear();
    spans.clear();
    for (int a = 0; a < wh; ++a)
        for (int b = 0; b < ww; ++b) {
            int n = 0;
            for (int y = 0; y < win; ++y)
                for (int x = 0; x < win; ++x) {
                    const int yy = a * win + y, xx = b * win + x;
                    if (yy < gy && xx < gx) {
                        order.push_back(yy * gx + xx);
                        ++n;
                    }
                }
            if (n) spans.push_back(n);
        }
}

void test_windows() {
    for (const auto& [gx, gy] : std::vector<std::pair<int, int>>{{6, 4}, {46, 26}, {70, 42}, {74, 74}, {156, 104}, {64, 32}}) {
        std::vector<int32_t> o, ro;
        std::vector<int> s, rs;
        window_order(gx, gy, 32, o, s);
        window_reference(gx, gy, 32, ro, rs);
        char what[64];
        std::snprintf(what, sizeof what, "window order %dx%d", gx, gy);
        expect(o == ro && s == rs, what);
    }
    // the residual gathered to window order and back by the inverse: the rows where they were
    const int gx = 70, gy = 42, n = gx * gy, W = 64;
    std::vector<int32_t> order, inv((size_t) n);
    std::vector<int> spans;
    window_order(gx, gy, 32, order, spans);
    for (int i = 0; i < n; ++i) inv[(size_t) order[(size_t) i]] = i;
    const std::vector<float> x = rnd((size_t) n * W, -1.f, 1.f, 21), ones(W, 1.f), zeros(W, 0.f);
    float *dx = dev(x), *dw = dev(ones), *db = dev(zeros), *mid = nullptr, *out = nullptr;
    int32_t *dor = dev(order), *din = dev(inv);
    cudaMalloc(&mid, x.size() * 4);
    cudaMalloc(&out, x.size() * 4);
    v_layernorm(dx, dor, dw, db, n, W, 1e-5f, mid, nullptr);
    v_layernorm(mid, din, dw, db, n, W, 1e-5f, out, nullptr);
    const std::vector<float> m = back(mid, x.size()), y = back(out, x.size());
    std::vector<double> want_mid(x.size()), want(x.size());
    for (int r = 0; r < n; ++r) {
        const float* xr = x.data() + (size_t) r * W;
        double mean = 0, var = 0;
        for (int i = 0; i < W; ++i) mean += xr[i];
        mean /= W;
        for (int i = 0; i < W; ++i) var += (xr[i] - mean) * (xr[i] - mean);
        var /= W;
        for (int i = 0; i < W; ++i) {
            const double v = (xr[i] - mean) / std::sqrt(var + 1e-5);
            want[(size_t) r * W + i] = v;
            want_mid[(size_t) inv[(size_t) r] * W + i] = v;
        }
    }
    expect(close(m, want_mid, 1e-4, 1e-3, "layernorm gathered to windows"), "v_layernorm window gather");
    expect(close(y, want, 1e-4, 1e-3, "and back to raster order"), "v_layernorm inverse gather");
    for (void* p : {(void*) dx, (void*) dw, (void*) db, (void*) mid, (void*) out, (void*) dor, (void*) din}) cudaFree(p);
}

// _interpolation_axis_taps_weights, bilinear, align_corners false, zeros padding: the source coordinate in fp32 as torch
// computes it (an fp32 index tensor), the weights and the sum in FP64
void axis(int at, int size, int side, int tap[2], double w[2]) {
    const volatile float scaled = ((float) at + 0.5f) * (float) side;
    const volatile float src32 = scaled / (float) size - 0.5f;
    const double src = src32, f = std::floor(src);
    for (int o = 0; o < 2; ++o) {
        const int raw = (int) f + o;
        w[o] = raw >= 0 && raw < side ? std::max(0.0, 1 - std::fabs(src - f - o)) : 0.0;
        tap[o] = std::clamp(raw, 0, side - 1);
    }
}

void test_pos_embed() {
    const int side = 32, W = 48;
    const std::vector<float> table = rnd((size_t) side * side * W, -1.f, 1.f, 31);
    float* dt = dev(table);
    for (const auto& [gx, gy] : std::vector<std::pair<int, int>>{{70, 42}, {6, 4}, {32, 32}, {156, 104}}) {
        const int n = gx * gy;
        const std::vector<float> x = rnd((size_t) n * W, -1.f, 1.f, 32);
        float* dx = dev(x);
        v_pos_embed(dx, dt, side, gx, gy, W, nullptr);
        const std::vector<float> got = back(dx, x.size());
        std::vector<double> want(x.size());
        for (int r = 0; r < n; ++r) {
            // the release reads its table at (w, h): the helper's rows run over the picture's width
            int ta[2], tb[2];
            double wa[2], wb[2];
            axis(r / gy, gx, side, ta, wa);
            axis(r % gy, gy, side, tb, wb);
            for (int i = 0; i < W; ++i) {
                double s = x[(size_t) r * W + i];
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b) s += table[(size_t) (ta[a] * side + tb[b]) * W + i] * wa[a] * wb[b];
                want[(size_t) r * W + i] = s;
            }
        }
        char what[48];
        std::snprintf(what, sizeof what, "position table to %dx%d", gx, gy);
        expect(close(got, want, 1e-5, 0.1, what), "v_pos_embed against FP64");
        cudaFree(dx);
    }
    cudaFree(dt);
}

void test_shuffle() {
    const int gx = 10, gy = 6, W = 40, n = gx * gy;
    std::vector<uint16_t> x((size_t) n * W);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (uint16_t) (i * 2654435761u >> 16);
    // pixel_shuffle: index view(h/2, 2, w/2, 2).permute(0, 2, 1, 3), then view(-1, 4, dim).permute(0, 2, 1)
    std::vector<int> index;
    for (int a = 0; a < gy / 2; ++a)
        for (int b = 0; b < gx / 2; ++b)
            for (int c = 0; c < 2; ++c)
                for (int d = 0; d < 2; ++d) index.push_back((a * 2 + c) * gx + b * 2 + d);
    std::vector<uint16_t> want(x.size());
    for (int o = 0; o < n / 4; ++o)
        for (int ch = 0; ch < W; ++ch)
            for (int s = 0; s < 4; ++s) want[(size_t) o * 4 * W + ch * 4 + s] = x[(size_t) index[(size_t) (o * 4 + s)] * W + ch];
    uint16_t *dx = dev(x), *out = nullptr;
    cudaMalloc(&out, x.size() * 2);
    v_shuffle(dx, gx, gy, W, out, nullptr);
    expect(back(out, x.size()) == want, "v_shuffle against the release's index");
    cudaFree(dx);
    cudaFree(out);
}

void test_glue() {
    const int rows = 9, width = 1000;
    const std::vector<float> x = rnd((size_t) rows * width, -4.f, 4.f, 41), b = rnd(width, -1.f, 1.f, 42);
    const std::vector<float> w = rnd(width, 0.5f, 1.5f, 43), bb = rnd(width, -0.2f, 0.2f, 44);
    float *dx = dev(x), *db = dev(b), *dw = dev(w), *dbb = dev(bb), *f = nullptr;
    uint16_t* h = nullptr;
    cudaMalloc(&h, x.size() * 2);
    cudaMalloc(&f, x.size() * 4);
    std::vector<double> want(x.size());
    v_gelu_bf16(dx, db, rows, width, h, nullptr);
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = (double) x[i] + b[i % width];
        want[i] = 0.5 * v * (1 + std::erf(v / std::sqrt(2.0)));
    }
    expect(close(widen(back(h, x.size())), want, 1.0 / 256, 1e-3, "gelu (erf) + bias"), "v_gelu_bf16 against FP64");
    v_softmax_bf16(dx, rows, width, h, nullptr);
    for (int r = 0; r < rows; ++r) {
        double mx = -1e300, s = 0;
        for (int i = 0; i < width; ++i) mx = std::max(mx, (double) x[(size_t) r * width + i]);
        for (int i = 0; i < width; ++i) s += std::exp(x[(size_t) r * width + i] - mx);
        for (int i = 0; i < width; ++i) want[(size_t) r * width + i] = std::exp(x[(size_t) r * width + i] - mx) / s;
    }
    expect(close(widen(back(h, x.size())), want, 1.0 / 256, 1e-7, "softmax"), "v_softmax_bf16 against FP64");
    v_rms(dx, rows, width, 1e-5f, f, nullptr);
    v_layernorm_bf16(dx, nullptr, dw, dbb, rows, width, 1e-5f, h, nullptr);
    std::vector<double> want_ln(x.size());
    for (int r = 0; r < rows; ++r) {
        const float* xr = x.data() + (size_t) r * width;
        double ss = 0, mean = 0, var = 0;
        for (int i = 0; i < width; ++i) ss += (double) xr[i] * xr[i], mean += xr[i];
        mean /= width;
        for (int i = 0; i < width; ++i) var += (xr[i] - mean) * (xr[i] - mean);
        var /= width;
        for (int i = 0; i < width; ++i) {
            want[(size_t) r * width + i] = xr[i] / std::sqrt(ss / width + 1e-5);
            want_ln[(size_t) r * width + i] = (xr[i] - mean) / std::sqrt(var + 1e-5) * w[i] + bb[i];
        }
    }
    expect(close(back(f, x.size()), want, 1e-5, 1e-3, "rms, no gain"), "v_rms against FP64");
    expect(close(widen(back(h, x.size())), want_ln, 1.0 / 256, 1e-2, "layernorm to bf16"), "v_layernorm_bf16 against FP64");
    v_add_bias(dx, db, rows, width, nullptr);
    std::vector<double> want_b(x.size());
    for (size_t i = 0; i < x.size(); ++i) want_b[i] = (double) x[i] + b[i % width];
    expect(close(back(dx, x.size()), want_b, 1e-7, 1e-3, "bias"), "v_add_bias");
    for (void* p : {(void*) dx, (void*) db, (void*) dw, (void*) dbb, (void*) f, (void*) h}) cudaFree(p);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("muse_glimmer_vision_test: no GPU\n");
        return 1;
    }
    try {
        test_plan();
        test_dequant();
        test_rope();
        test_windows();
        test_pos_embed();
        test_shuffle();
        test_glue();
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "muse_glimmer_vision_test: %d failed\n" : "muse_glimmer_vision_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
