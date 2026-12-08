// src/models/inkling2/kernels/prompt_parity.cpp - the Inkling 2 prompt path's kernels at the model's geometry, each against
// a plain CPU reference (double accumulation) and against the decode kernel it stands in for: the prompt attention (window
// ring with a staged chunk, full cache; fp16 and E4M3), the router's scores as one product with the shared selection, the
// experts' sort by expert, the softcapped SwiGLU of the MMQ path, and the routed experts as MMQ products (NVFP4 and Q8_0)
// against native_expert_grouped, and the NVFP4 experts on the FP4 tensor cores (moe_fp4, activations as two FP4 terms)
// against a CPU reference that rounds the activations the same way. Rows are checked for not depending on the chunk's width or their place in it, and timed.
// The prompt attention's split rows (a full layer's rows far enough into the context) are checked the same way and
// against the unsplit walk they replace, beside the rows that do not split, which keep the unsplit kernel's bits.
// Exit 77 without a GPU.
#include "granite/ggml/ggml.h"
#include "granite/kernels/bf16_gemv.hpp"
#include "granite/kernels/dense_ops.hpp"
#include "granite/kernels/iq_kernels.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/kernels/router.hpp"
#include "granite/models/inkling2/kernels.hpp"
#include "granite/models/inkling2/prompt_kernels.hpp"
#include "granite/prefill/moe_mmq.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

using namespace granite::models::inkling2;
namespace bk = granite::kernels;
namespace mmq = granite::prefill::mmq;

namespace {

constexpr int E = kWidth;
std::mt19937 rng(29);
int failures = 0;
cudaStream_t S = nullptr;   // every launch's stream (a blocking one: the copies back wait for it)

std::vector<float> randn(std::mt19937& gen, size_t n, float s = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(gen);
    return v;
}
std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f) { return randn(rng, n, s, mean); }
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 16);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class T> T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 16);
    cudaMemset(p, 0, n * sizeof(T) + 16);
    return p;
}
// max |a - b| over max |b|, a and b over the same entries
void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    bool finite = true;   // std::max drops a NaN difference, so a NaN or an infinity fails on its own
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs(got[i] - ref[i]);
        finite = finite && std::isfinite(d);
        max_abs = std::max(max_abs, d);
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = finite && rel <= tol;
    std::printf("%-44s max abs %.3e  max rel %.3e  %s\n", what, max_abs, rel, ok ? "ok" : finite ? "FAIL" : "FAIL (not finite)");
    failures += !ok;
}
void report(const char* what, const std::vector<float>& got, const std::vector<float>& ref, double tol) {
    report(what, got, std::vector<double>(ref.begin(), ref.end()), tol);
}
void same_bits(const char* what, const void* a, const void* b, size_t bytes) {
    const bool ok = std::memcmp(a, b, bytes) == 0;
    std::printf("%-44s %s\n", what, ok ? "bitwise" : "FAIL");
    failures += !ok;
}
double time_us(const std::function<void()>& f, int n = 20) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
}
double h2d(uint16_t h) {
    __half_raw r;
    r.x = h;
    return (double) __half2float(__half(r));
}
uint16_t f2h(float f) { return __half_raw(__float2half(f)).x; }
uint8_t f2e4(float f) {
    const __nv_fp8_e4m3 q(f);
    return *reinterpret_cast<const uint8_t*>(&q);
}
double e42d(uint8_t c) {
    __nv_fp8_e4m3 q;
    *reinterpret_cast<uint8_t*>(&q) = c;
    return (double) (float) q;
}
double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// ---- attention -----------------------------------------------------------------------------------------------------------

// A cache of `cap` cells ([cell][kKvHeads][kHeadDim]) holding positions [lo, hi) in cell p % cap: a value per (head,
// position, dim), the same at every place a position is stored. fp16 codes, or E4M3 codes.
struct KeyBank {
    std::vector<float> k, v;   // [kKvHeads][positions][kHeadDim] for positions [0, hi)
    int64_t hi = 0;
    void make(int64_t n) { make(rng, n); }
    void make(std::mt19937& gen, int64_t n) {
        hi = n;
        k = randn(gen, (size_t) kKvHeads * n * kHeadDim, 0.6f);
        v = randn(gen, (size_t) kKvHeads * n * kHeadDim, 1.0f);
    }
    double key(bool fp8, int h, int64_t p, int d) const { return round(fp8, k[((size_t) h * hi + p) * kHeadDim + d]); }
    double val(bool fp8, int h, int64_t p, int d) const { return round(fp8, v[((size_t) h * hi + p) * kHeadDim + d]); }
    static double round(bool fp8, float x) { return fp8 ? e42d(f2e4(x)) : h2d(f2h(x)); }
    // the cache bytes of positions [lo, hi2) at p % cap
    std::vector<uint8_t> cache(bool fp8, bool keys, int64_t cap, int64_t lo, int64_t hi2) const {
        const size_t el = fp8 ? 1 : 2;
        std::vector<uint8_t> out((size_t) kKvHeads * cap * kHeadDim * el, 0);
        const std::vector<float>& src = keys ? k : v;
        for (int h = 0; h < kKvHeads; ++h)
            for (int64_t p = lo; p < hi2; ++p)
                for (int d = 0; d < kHeadDim; ++d) {
                    const float x = src[((size_t) h * hi + p) * kHeadDim + d];
                    const size_t at = ((size_t) (p % cap) * kKvHeads + h) * kHeadDim + d;
                    if (fp8) {
                        out[at] = f2e4(x);
                    } else {
                        const uint16_t hv = f2h(x);
                        std::memcpy(&out[at * 2], &hv, 2);
                    }
                }
        return out;
    }
};

void test_attention_prompt() {
    for (const bool fp8 : {false, true})
        for (const bool window : {true, false}) {
            const int R = 300;
            const int64_t pos0 = window ? 2500 : 3000;
            KeyBank kb;
            kb.make(pos0 + R);
            const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
            const std::vector<float> sink = randn((size_t) R * kHeads, 2.0f), table = randn((size_t) kRel * kExtent, 0.3f);
            // the window layer: a ring of the window and 64 cells holding the keys before the chunk (and the chunk's first 37,
            // for the second call below), the chunk's own staged at p % 512; the full layer: one cache of every position
            const int64_t ring_cap = kExtent + 64, stage_cap = 512, full_cap = 4096;
            std::vector<uint8_t> kc, vc, ks, vs;
            if (window) {
                kc = kb.cache(fp8, true, ring_cap, std::max<int64_t>(0, pos0 + 37 - ring_cap), pos0 + 37);
                vc = kb.cache(fp8, false, ring_cap, std::max<int64_t>(0, pos0 + 37 - ring_cap), pos0 + 37);
                ks = kb.cache(fp8, true, stage_cap, pos0, pos0 + R);
                vs = kb.cache(fp8, false, stage_cap, pos0, pos0 + R);
            } else {
                kc = kb.cache(fp8, true, full_cap, 0, pos0 + R);
                vc = kb.cache(fp8, false, full_cap, 0, pos0 + R);
            }
            uint8_t *dkc = dev(kc), *dvc = dev(vc), *dks = window ? dev(ks) : dkc, *dvs = window ? dev(vs) : dvc;
            float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table);
            float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
            void* scr = zeros<uint8_t>(attention_prompt_scratch(R, kKvHeads));
            AttnPromptArgs a;
            a.q = dq;
            a.r = drs;
            a.sink = dsink;
            a.rel_table = dt;
            a.pos0 = pos0;
            a.k_cache = dkc;
            a.v_cache = dvc;
            a.cap = window ? ring_cap : full_cap;
            a.k_chunk = dks;
            a.v_chunk = dvs;
            a.chunk_cap = window ? stage_cap : full_cap;
            a.fp8 = fp8;
            a.window = window ? kExtent : 0;
            attention_prompt(a, R, scr, out, S);
            const std::vector<float> got = host(out, (size_t) R * kHeads * kHeadDim);
            // the CPU reference on every 7th row
            std::vector<float> gsub;
            std::vector<double> ref;
            for (int r = 0; r < R; r += 7)
                for (int h = 0; h < kHeads; ++h) {
                    const int g = h / 3;
                    const int64_t p = pos0 + r, lo = window ? std::max<int64_t>(0, p - kExtent + 1) : 0;
                    std::vector<double> sc;
                    double m = sink[(size_t) r * kHeads + h];
                    for (int64_t key = lo; key <= p; ++key) {
                        double d = 0;
                        for (int i = 0; i < kHeadDim; ++i) d += (double) q[((size_t) r * kHeads + h) * kHeadDim + i] * kb.key(fp8, g, key, i);
                        d *= a.scale;
                        const int64_t dist = p - key;
                        if (dist < kExtent)
                            for (int i = 0; i < kRel; ++i) d += (double) rs[((size_t) r * kHeads + h) * kRel + i] * table[(size_t) i * kExtent + dist];
                        sc.push_back(d);
                        m = std::max(m, d);
                    }
                    double den = std::exp(sink[(size_t) r * kHeads + h] - m);
                    for (double& s : sc) den += (s = std::exp(s - m));
                    for (int i = 0; i < kHeadDim; ++i) {
                        double acc = 0;
                        for (int64_t key = lo; key <= p; ++key) acc += sc[(size_t) (key - lo)] * kb.val(fp8, g, key, i);
                        ref.push_back(acc / den);
                        gsub.push_back(got[((size_t) r * kHeads + h) * kHeadDim + i]);
                    }
                }
            char name[96];
            std::snprintf(name, sizeof name, "attention_prompt %s %s vs CPU", window ? "window" : "full", fp8 ? "e4m3" : "fp16");
            report(name, gsub, ref, 4e-3);
            {   // the output's hash: a change meant to keep the bits keeps it
                uint64_t h = 1469598103934665603ull;
                const uint8_t* b = reinterpret_cast<const uint8_t*>(got.data());
                for (size_t i = 0; i < got.size() * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
                std::printf("  output hash %016llx\n", (unsigned long long) h);
            }
            // the decode kernel on the same rows, over one cache that holds every position
            {
                const int64_t cap = window ? kExtent + R + 8 : full_cap;
                std::vector<uint8_t> dk = kb.cache(fp8, true, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                std::vector<uint8_t> dv = kb.cache(fp8, false, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                uint8_t *ddk = dev(dk), *ddv = dev(dv);
                std::vector<int32_t> pos(R);
                for (int r = 0; r < R; ++r) pos[r] = (int32_t) (pos0 + r);
                int32_t* dpos = dev(pos);
                AttnArgs d;
                d.q = dq;
                d.r = drs;
                d.sink = dsink;
                d.rel_table = dt;
                d.pos = dpos;
                d.k_cache = ddk;
                d.v_cache = ddv;
                d.cap = cap;
                d.fp8 = fp8;
                d.window = a.window;
                const int64_t max_keys = window ? kExtent : pos0 + R;
                void* scr = zeros<uint8_t>(attention_decode_scratch(8, max_keys));
                float* dout = zeros<float>((size_t) R * kHeads * kHeadDim);
                for (int r0 = 0; r0 < R; r0 += 8) {
                    AttnArgs w = d;
                    w.q = dq + (size_t) r0 * kHeads * kHeadDim;
                    w.r = drs + (size_t) r0 * kHeads * kRel;
                    w.sink = dsink + (size_t) r0 * kHeads;
                    w.pos = dpos + r0;
                    attention_decode(w, std::min(8, R - r0), max_keys, scr, dout + (size_t) r0 * kHeads * kHeadDim, S);
                }
                const std::vector<float> dec = host(dout, (size_t) R * kHeads * kHeadDim);
                std::snprintf(name, sizeof name, "  vs attention_decode (all %d rows)", R);
                report(name, got, dec, 4e-3);
                cudaFree(ddk);
                cudaFree(ddv);
                cudaFree(dpos);
                cudaFree(scr);
                cudaFree(dout);
            }
            // rows 37.. as their own chunk: other blocks, other key sources for positions pos0 .. pos0 + 36
            {
                AttnPromptArgs b = a;
                b.pos0 = pos0 + 37;
                b.q = dq + (size_t) 37 * kHeads * kHeadDim;
                b.r = drs + (size_t) 37 * kHeads * kRel;
                b.sink = dsink + (size_t) 37 * kHeads;
                float* out2 = zeros<float>((size_t) (R - 37) * kHeads * kHeadDim);
                attention_prompt(b, R - 37, scr, out2, S);
                const std::vector<float> g2 = host(out2, (size_t) (R - 37) * kHeads * kHeadDim);
                same_bits("  rows 37.. as a chunk of their own", g2.data(), &got[(size_t) 37 * kHeads * kHeadDim], g2.size() * 4);
                cudaFree(out2);
            }
            // TP2 sharding: halves (g0=0,ng=4 and g0=4,ng=4) match whole attention_prompt bitwise
            {
                float* out_sh = zeros<float>((size_t) R * kHeads * kHeadDim);
                AttnPromptArgs h0 = a, h1 = a;
                h0.g0 = 0; h0.ng = kKvHeads / 2;
                h1.g0 = kKvHeads / 2; h1.ng = kKvHeads / 2;
                attention_prompt(h0, R, scr, out_sh, S);
                attention_prompt(h1, R, scr, out_sh, S);
                const std::vector<float> gsh = host(out_sh, (size_t) R * kHeads * kHeadDim);
                same_bits("  TP2 halves (g0/ng) == whole", gsh.data(), got.data(), got.size() * 4);
                cudaFree(out_sh);
            }
            if (window) {
                cudaFree(dks);
                cudaFree(dvs);
            }
            cudaFree(dkc);
            cudaFree(dvc);
            cudaFree(dq);
            cudaFree(drs);
            cudaFree(dsink);
            cudaFree(dt);
            cudaFree(out);
            cudaFree(scr);
        }
    // KvInt8 g64 prompt attention parity (full with far + near tiles): bitwise vs dequantized FP16 prompt attention!
    {
        const int R = 160;
        const int64_t pos0 = 2400, cap = pos0 + R;
        const size_t n = (size_t) kKvHeads * cap * kHeadDim;
        std::vector<int8_t> k8(n), v8(n);
        std::vector<uint16_t> ks(n / 64), vs(n / 64), kd(n), vd(n);
        for (size_t g = 0; g < n / 64; ++g) {
            std::vector<float> fk = randn(64, 0.7f), fv = randn(64, 0.9f);
            float ak = 0.f, av = 0.f;
            for (int i = 0; i < 64; ++i) { ak = std::max(ak, std::fabs(fk[i])); av = std::max(av, std::fabs(fv[i])); }
            ks[g] = f2h(ak / 127.f); vs[g] = f2h(av / 127.f);
            const float sk = (float) h2d(ks[g]), sv = (float) h2d(vs[g]);
            for (int i = 0; i < 64; ++i) {
                k8[g * 64 + i] = (int8_t) std::max(-127.f, std::min(127.f, sk > 0 ? std::rint(fk[i] / sk) : 0.f));
                v8[g * 64 + i] = (int8_t) std::max(-127.f, std::min(127.f, sv > 0 ? std::rint(fv[i] / sv) : 0.f));
                kd[g * 64 + i] = f2h((float) k8[g * 64 + i] * sk);
                vd[g * 64 + i] = f2h((float) v8[g * 64 + i] * sv);
            }
        }
        int8_t *dk8 = dev(k8), *dv8 = dev(v8);
        uint16_t *dks = dev(ks), *dvs = dev(vs), *dkd = dev(kd), *dvd = dev(vd);
        float *dq = dev(randn((size_t) R * kHeads * kHeadDim, 0.8f));
        float *drs = dev(randn((size_t) R * kHeads * kRel, 1.0f));
        float *dsink = dev(randn((size_t) R * kHeads, 0.4f));
        float *dt = dev(randn((size_t) kRel * kExtent, 0.3f));
        float *o_i8 = zeros<float>((size_t) R * kHeads * kHeadDim), *o_f16 = zeros<float>((size_t) R * kHeads * kHeadDim);
        void* scr = zeros<uint8_t>(attention_prompt_scratch(R, kKvHeads));
        AttnPromptArgs a;
        a.q = dq; a.r = drs; a.sink = dsink; a.rel_table = dt; a.pos0 = pos0;
        a.k_cache = dk8; a.v_cache = dv8; a.k_scale = dks; a.v_scale = dvs; a.cap = cap;
        a.k_chunk = dk8; a.v_chunk = dv8; a.k_chunk_scale = dks; a.v_chunk_scale = dvs; a.chunk_cap = cap;
        attention_prompt(a, R, scr, o_i8, S);
        AttnPromptArgs b = a;
        b.k_cache = dkd; b.v_cache = dvd; b.k_scale = nullptr; b.v_scale = nullptr;
        b.k_chunk = dkd; b.v_chunk = dvd; b.k_chunk_scale = nullptr; b.v_chunk_scale = nullptr;
        attention_prompt(b, R, scr, o_f16, S);
        cudaStreamSynchronize(S);
        same_bits("attention_prompt KvInt8 == dequant FP16", host(o_i8, (size_t) R * kHeads * kHeadDim).data(),
                  host(o_f16, (size_t) R * kHeads * kHeadDim).data(), (size_t) R * kHeads * kHeadDim * 4);
        cudaFree(dk8); cudaFree(dv8); cudaFree(dks); cudaFree(dvs); cudaFree(dkd); cudaFree(dvd);
        cudaFree(dq); cudaFree(drs); cudaFree(dsink); cudaFree(dt); cudaFree(o_i8); cudaFree(o_f16); cudaFree(scr);
    }
    // timing: a 2,048-row chunk of a window layer, and of a full layer after 8K and 32K positions
    for (const int64_t ctx : {(int64_t) 0, (int64_t) 8192, (int64_t) 32768}) {
        const int R = 2048;
        const bool window = ctx == 0;
        const int64_t pos0 = window ? 8192 : ctx, cap = window ? kExtent + 8 : ctx + R;
        uint16_t* kc = zeros<uint16_t>((size_t) kKvHeads * cap * kHeadDim);
        uint16_t* vc = zeros<uint16_t>((size_t) kKvHeads * cap * kHeadDim);
        uint16_t* st = zeros<uint16_t>((size_t) kKvHeads * R * kHeadDim);
        uint16_t* sv = zeros<uint16_t>((size_t) kKvHeads * R * kHeadDim);
        const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
        float *dq = dev(q), *drs = dev(rs), *dsink = zeros<float>((size_t) R * kHeads), *dt = dev(randn((size_t) kRel * kExtent, 0.3f));
        float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
        void* scr = zeros<uint8_t>(attention_prompt_scratch(R, kKvHeads));
        AttnPromptArgs a;
        a.q = dq;
        a.r = drs;
        a.sink = dsink;
        a.rel_table = dt;
        a.pos0 = pos0;
        a.k_cache = kc;
        a.v_cache = vc;
        a.cap = cap;
        a.k_chunk = window ? st : kc;
        a.v_chunk = window ? sv : vc;
        a.chunk_cap = window ? R : cap;
        a.window = window ? kExtent : 0;
        const double us = time_us([&] { attention_prompt(a, R, scr, out, S); }, 10);
        double pairs = 0;   // (query, key) pairs
        for (int r = 0; r < R; ++r) pairs += window ? kExtent : (double) (pos0 + r + 1);
        const double flop = pairs * kHeads * kHeadDim * 4;
        std::printf("  attention_prompt %s, 2048 rows: %.0f us (%.1f TFLOP/s of QK and PV)\n",
                    window ? "window" : ctx == 8192 ? "full at 8K" : "full at 32K", us, flop / us / 1e6);
        cudaFree(kc);
        cudaFree(vc);
        cudaFree(st);
        cudaFree(sv);
        cudaFree(dq);
        cudaFree(drs);
        cudaFree(dsink);
        cudaFree(dt);
        cudaFree(out);
        cudaFree(scr);
    }
}

// ---- the split prompt attention -----------------------------------------------------------------------------------------

// Row r's attention at position p over keys [0, p] of the bank, in double: out[kHeads][kHeadDim]. kd/vd: the bank's
// keys and values as the cache rounds them, [kKvHeads][positions][kHeadDim].
std::vector<double> prompt_row_ref(const std::vector<float>& kd, const std::vector<float>& vd, int64_t n, const float* q,
                                   const float* rs, const float* sink, const float* table, int64_t p, double scale) {
    std::vector<double> out((size_t) kHeads * kHeadDim, 0.0), sc((size_t) p + 1);
    for (int h = 0; h < kHeads; ++h) {
        const int g = h / 3;
        double m = sink[h];
        for (int64_t key = 0; key <= p; ++key) {
            const float* kr = &kd[((size_t) g * n + key) * kHeadDim];
            double d = 0;
            for (int i = 0; i < kHeadDim; ++i) d += (double) q[(size_t) h * kHeadDim + i] * kr[i];
            d *= scale;
            const int64_t dist = p - key;
            if (dist < kExtent)
                for (int i = 0; i < kRel; ++i) d += (double) rs[(size_t) h * kRel + i] * table[(size_t) i * kExtent + dist];
            sc[(size_t) key] = d;
            m = std::max(m, d);
        }
        double den = std::exp(sink[h] - m);
        for (int64_t key = 0; key <= p; ++key) den += (sc[(size_t) key] = std::exp(sc[(size_t) key] - m));
        double* o = &out[(size_t) h * kHeadDim];
        for (int64_t key = 0; key <= p; ++key) {
            const float* vr = &vd[((size_t) g * n + key) * kHeadDim];
            for (int i = 0; i < kHeadDim; ++i) o[i] += sc[(size_t) key] * vr[i];
        }
        for (int i = 0; i < kHeadDim; ++i) o[i] /= den;
    }
    return out;
}

// A full layer's chunk of R rows at pos0 (fp16 or E4M3 cache): against the CPU on `cpu_rows` and on every 13th row,
// against attention_decode on every row, against the unsplit walk (the rows before the first split bitwise, the split
// rows within tolerance); rows [cut, R) and [0, head) as chunks of their own, and the TP2 halves, bitwise equal to the
// whole chunk. `head_label` names the [0, head) check.
void split_case(std::mt19937& gen, bool fp8, int64_t pos0, int R, int head, const char* head_label, std::vector<int> cpu_rows) {
    const int cut = 37;
    KeyBank kb;
    kb.make(gen, pos0 + R);
    const std::vector<float> q = randn(gen, (size_t) R * kHeads * kHeadDim, 0.8f), rs = randn(gen, (size_t) R * kHeads * kRel, 1.0f);
    const std::vector<float> sink = randn(gen, (size_t) R * kHeads, 2.0f), table = randn(gen, (size_t) kRel * kExtent, 0.3f);
    const int64_t cap = (pos0 + R + 4095) / 4096 * 4096;
    const std::vector<uint8_t> kc = kb.cache(fp8, true, cap, 0, pos0 + R), vc = kb.cache(fp8, false, cap, 0, pos0 + R);
    uint8_t *dkc = dev(kc), *dvc = dev(vc);
    float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table);
    const size_t O = (size_t) kHeads * kHeadDim;
    float* out = zeros<float>((size_t) R * O);
    void* scr = zeros<uint8_t>(attention_prompt_scratch(R, kKvHeads));
    AttnPromptArgs a;
    a.q = dq;
    a.r = drs;
    a.sink = dsink;
    a.rel_table = dt;
    a.pos0 = pos0;
    a.k_cache = a.k_chunk = dkc;
    a.v_cache = a.v_chunk = dvc;
    a.cap = a.chunk_cap = cap;
    a.fp8 = fp8;
    attention_prompt(a, R, scr, out, S);
    const std::vector<float> got = host(out, (size_t) R * O);
    char name[112];
    {   // the CPU reference
        std::vector<float> kd((size_t) kKvHeads * kb.hi * kHeadDim), vd(kd.size());
        for (size_t i = 0; i < kd.size(); ++i) {
            kd[i] = (float) KeyBank::round(fp8, kb.k[i]);
            vd[i] = (float) KeyBank::round(fp8, kb.v[i]);
        }
        for (int r = 0; r < R; r += 13) cpu_rows.push_back(r);
        std::sort(cpu_rows.begin(), cpu_rows.end());
        cpu_rows.erase(std::unique(cpu_rows.begin(), cpu_rows.end()), cpu_rows.end());
        std::vector<float> gsub;
        std::vector<double> ref;
        for (const int r : cpu_rows) {
            const std::vector<double> o = prompt_row_ref(kd, vd, kb.hi, &q[(size_t) r * O], &rs[(size_t) r * kHeads * kRel],
                                                         &sink[(size_t) r * kHeads], table.data(), pos0 + r, a.scale);
            ref.insert(ref.end(), o.begin(), o.end());
            gsub.insert(gsub.end(), got.begin() + (ptrdiff_t) ((size_t) r * O), got.begin() + (ptrdiff_t) ((size_t) (r + 1) * O));
        }
        std::snprintf(name, sizeof name, "attention_prompt split %s at %lld+%d vs CPU", fp8 ? "e4m3" : "fp16", (long long) pos0, R);
        report(name, gsub, ref, 4e-3);
    }
    {   // the walk the split replaces: a window wider than every distance masks nothing and never splits, so it runs
        // the unsplit kernel over each row's keys as a full layer did
        const int64_t first_split = 127 * 32;   // the first position whose keys split
        AttnPromptArgs w = a;
        w.window = (int) (pos0 + R + 1);
        float* o1 = zeros<float>((size_t) R * O);
        attention_prompt(w, R, scr, o1, S);
        const std::vector<float> whole = host(o1, (size_t) R * O);
        const int first = (int) std::clamp<int64_t>(first_split - pos0, 0, R);
        if (first > 0) {
            std::snprintf(name, sizeof name, "  rows ..%d (no split) vs the unsplit walk", first - 1);
            same_bits(name, got.data(), whole.data(), (size_t) first * O * 4);
        }
        if (first < R) {
            std::snprintf(name, sizeof name, "  split rows %d.. vs the unsplit walk", first);
            report(name, std::vector<float>(got.begin() + (ptrdiff_t) ((size_t) first * O), got.end()),
                   std::vector<float>(whole.begin() + (ptrdiff_t) ((size_t) first * O), whole.end()), 2e-3);
        }
        cudaFree(o1);
    }
    {   // the decode kernel on the same rows
        std::vector<int32_t> pos(R);
        for (int r = 0; r < R; ++r) pos[r] = (int32_t) (pos0 + r);
        int32_t* dpos = dev(pos);
        AttnArgs d;
        d.q = dq;
        d.r = drs;
        d.sink = dsink;
        d.rel_table = dt;
        d.pos = dpos;
        d.k_cache = dkc;
        d.v_cache = dvc;
        d.cap = cap;
        d.fp8 = fp8;
        const int64_t max_keys = pos0 + R;
        void* dscr = zeros<uint8_t>(attention_decode_scratch(8, max_keys));
        float* dout = zeros<float>((size_t) R * O);
        for (int r0 = 0; r0 < R; r0 += 8) {
            AttnArgs w = d;
            w.q = dq + (size_t) r0 * O;
            w.r = drs + (size_t) r0 * kHeads * kRel;
            w.sink = dsink + (size_t) r0 * kHeads;
            w.pos = dpos + r0;
            attention_decode(w, std::min(8, R - r0), max_keys, dscr, dout + (size_t) r0 * O, S);
        }
        std::snprintf(name, sizeof name, "  vs attention_decode (all %d rows)", R);
        report(name, got, host(dout, (size_t) R * O), 4e-3);
        cudaFree(dpos);
        cudaFree(dscr);
        cudaFree(dout);
    }
    // the rows as chunks of their own: [cut, R) in other blocks, [0, head) with a shorter chunk
    for (const bool tail : {true, false}) {
        const int r0 = tail ? cut : 0, n = tail ? R - cut : head;
        AttnPromptArgs b = a;
        b.pos0 = pos0 + r0;
        b.q = dq + (size_t) r0 * O;
        b.r = drs + (size_t) r0 * kHeads * kRel;
        b.sink = dsink + (size_t) r0 * kHeads;
        float* o2 = zeros<float>((size_t) n * O);
        attention_prompt(b, n, scr, o2, S);
        if (tail) std::snprintf(name, sizeof name, "  rows %d.. as a chunk of their own", cut);
        else std::snprintf(name, sizeof name, "  rows ..%d as a chunk of their own (%s)", head, head_label);
        same_bits(name, host(o2, (size_t) n * O).data(), &got[(size_t) r0 * O], (size_t) n * O * 4);
        cudaFree(o2);
    }
    {   // TP2 sharding: the halves (g0 = 0 and 4, ng = 4) match the whole bitwise
        float* out_sh = zeros<float>((size_t) R * O);
        AttnPromptArgs h0 = a, h1 = a;
        h0.g0 = 0;
        h0.ng = h1.ng = kKvHeads / 2;
        h1.g0 = kKvHeads / 2;
        attention_prompt(h0, R, scr, out_sh, S);
        attention_prompt(h1, R, scr, out_sh, S);
        same_bits("  TP2 halves (g0/ng) == whole", host(out_sh, (size_t) R * O).data(), got.data(), got.size() * 4);
        cudaFree(out_sh);
    }
    cudaFree(dkc);
    cudaFree(dvc);
    cudaFree(dq);
    cudaFree(drs);
    cudaFree(dsink);
    cudaFree(dt);
    cudaFree(out);
    cudaFree(scr);
}

void test_attention_prompt_split() {
    std::mt19937 gen(31);
    // rows 3900 .. 4299: the first to split is at 4064 (row 164), so rows ..164 alone launch no split
    for (const bool fp8 : {false, true}) split_case(gen, fp8, 3900, 400, 164, "no split launched", {162, 163, 164, 165, 399});
    // every row split, after 12K keys; rows ..200 alone: a micro-slice's chunk
    for (const bool fp8 : {false, true}) split_case(gen, fp8, 12288, 256, 200, "a shorter chunk", {0, 255});
    // KvInt8 g64 over split and unsplit rows: bitwise equal to its dequantized FP16
    {
        const int R = 160;
        const int64_t pos0 = 4000, cap = pos0 + R;
        const size_t n = (size_t) kKvHeads * cap * kHeadDim;
        std::vector<int8_t> k8(n), v8(n);
        std::vector<uint16_t> ks(n / 64), vs(n / 64), kd(n), vd(n);
        for (size_t g = 0; g < n / 64; ++g) {
            const std::vector<float> fk = randn(gen, 64, 0.7f), fv = randn(gen, 64, 0.9f);
            float ak = 0.f, av = 0.f;
            for (int i = 0; i < 64; ++i) {
                ak = std::max(ak, std::fabs(fk[i]));
                av = std::max(av, std::fabs(fv[i]));
            }
            ks[g] = f2h(ak / 127.f);
            vs[g] = f2h(av / 127.f);
            const float sk = (float) h2d(ks[g]), sv = (float) h2d(vs[g]);
            for (int i = 0; i < 64; ++i) {
                k8[g * 64 + i] = (int8_t) std::max(-127.f, std::min(127.f, sk > 0 ? std::rint(fk[i] / sk) : 0.f));
                v8[g * 64 + i] = (int8_t) std::max(-127.f, std::min(127.f, sv > 0 ? std::rint(fv[i] / sv) : 0.f));
                kd[g * 64 + i] = f2h((float) k8[g * 64 + i] * sk);
                vd[g * 64 + i] = f2h((float) v8[g * 64 + i] * sv);
            }
        }
        int8_t *dk8 = dev(k8), *dv8 = dev(v8);
        uint16_t *dks = dev(ks), *dvs = dev(vs), *dkd = dev(kd), *dvd = dev(vd);
        float* dq = dev(randn(gen, (size_t) R * kHeads * kHeadDim, 0.8f));
        float* drs = dev(randn(gen, (size_t) R * kHeads * kRel, 1.0f));
        float* dsink = dev(randn(gen, (size_t) R * kHeads, 0.4f));
        float* dt = dev(randn(gen, (size_t) kRel * kExtent, 0.3f));
        float *o_i8 = zeros<float>((size_t) R * kHeads * kHeadDim), *o_f16 = zeros<float>((size_t) R * kHeads * kHeadDim);
        void* scr = zeros<uint8_t>(attention_prompt_scratch(R, kKvHeads));
        AttnPromptArgs a;
        a.q = dq; a.r = drs; a.sink = dsink; a.rel_table = dt; a.pos0 = pos0;
        a.k_cache = dk8; a.v_cache = dv8; a.k_scale = dks; a.v_scale = dvs; a.cap = cap;
        a.k_chunk = dk8; a.v_chunk = dv8; a.k_chunk_scale = dks; a.v_chunk_scale = dvs; a.chunk_cap = cap;
        attention_prompt(a, R, scr, o_i8, S);
        AttnPromptArgs b = a;
        b.k_cache = dkd; b.v_cache = dvd; b.k_scale = nullptr; b.v_scale = nullptr;
        b.k_chunk = dkd; b.v_chunk = dvd; b.k_chunk_scale = nullptr; b.v_chunk_scale = nullptr;
        attention_prompt(b, R, scr, o_f16, S);
        cudaStreamSynchronize(S);
        same_bits("attention_prompt split KvInt8 == dequant FP16", host(o_i8, (size_t) R * kHeads * kHeadDim).data(),
                  host(o_f16, (size_t) R * kHeads * kHeadDim).data(), (size_t) R * kHeads * kHeadDim * 4);
        cudaFree(dk8); cudaFree(dv8); cudaFree(dks); cudaFree(dvs); cudaFree(dkd); cudaFree(dvd);
        cudaFree(dq); cudaFree(drs); cudaFree(dsink); cudaFree(dt); cudaFree(o_i8); cudaFree(o_f16); cudaFree(scr);
    }
    // timing: one TP2 card's share (4 groups, kv_stride 4) of a 2,048-row KvInt8 chunk after 128K keys
    {
        const int R = 2048, ng = kKvHeads / 2;
        const int64_t pos0 = 131072, cap = pos0 + R;
        int8_t* kc = zeros<int8_t>((size_t) ng * cap * kHeadDim);
        int8_t* vc = zeros<int8_t>((size_t) ng * cap * kHeadDim);
        uint16_t* ksc = zeros<uint16_t>((size_t) ng * cap * (kHeadDim / 64));
        uint16_t* vsc = zeros<uint16_t>((size_t) ng * cap * (kHeadDim / 64));
        float* dq = dev(randn(gen, (size_t) R * kHeads * kHeadDim, 0.8f));
        float* drs = dev(randn(gen, (size_t) R * kHeads * kRel, 1.0f));
        float* dsink = zeros<float>((size_t) R * kHeads);
        float* dt = dev(randn(gen, (size_t) kRel * kExtent, 0.3f));
        float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
        void* scr = zeros<uint8_t>(attention_prompt_scratch(R, ng));
        AttnPromptArgs a;
        a.q = dq; a.r = drs; a.sink = dsink; a.rel_table = dt; a.pos0 = pos0;
        a.k_cache = kc; a.v_cache = vc; a.k_scale = ksc; a.v_scale = vsc; a.cap = cap;
        a.k_chunk = kc; a.v_chunk = vc; a.k_chunk_scale = ksc; a.v_chunk_scale = vsc; a.chunk_cap = cap;
        a.g0 = 0; a.ng = ng; a.kv_stride = ng;
        const double us = time_us([&] { attention_prompt(a, R, scr, out, S); }, 10);
        double pairs = 0;
        for (int r = 0; r < R; ++r) pairs += (double) (pos0 + r + 1);
        const double flop = pairs * (3 * ng) * kHeadDim * 4;
        std::printf("  attention_prompt KvInt8, a TP2 card's share of 2048 rows after 128K: %.0f us (%.1f TFLOP/s of QK and PV)\n",
                    us, flop / us / 1e6);
        cudaFree(kc); cudaFree(vc); cudaFree(ksc); cudaFree(vsc);
        cudaFree(dq); cudaFree(drs); cudaFree(dsink); cudaFree(dt); cudaFree(out); cudaFree(scr);
    }
}

// ---- router ----------------------------------------------------------------------------------------------------------------

void test_router() {
    const int R = 512, NE = 128, K = 8;
    const std::vector<float> x = randn((size_t) R * E, 1.0f), gate = randn((size_t) NE * E, 0.02f), bias = randn(NE, 0.05f);
    float *dx = dev(x), *dg = dev(gate), *db = dev(bias);
    float *lg_a = zeros<float>((size_t) R * NE), *lg_b = zeros<float>((size_t) R * NE), *wa = zeros<float>((size_t) R * K), *wb = zeros<float>((size_t) R * K);
    int32_t *ia = zeros<int32_t>((size_t) R * K), *ib = zeros<int32_t>((size_t) R * K);
    bk::RouterArgs ra;
    ra.n_expert = NE;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = 8.f;
    ra.gate = bk::RouterGate::Sigmoid;
    bk::router(dx, dg, db, R, ra, lg_a, ia, wa, S);
    bk::f32_rows_dot(dx, dg, lg_b, R, NE, E, S);
    bk::router_select(lg_b, db, R, ra, ib, wb, S);
    cudaDeviceSynchronize();
    const std::vector<float> la = host(lg_a, (size_t) R * NE), lb = host(lg_b, (size_t) R * NE);
    std::vector<double> ref((size_t) R * NE);
    for (int r = 0; r < R; ++r)
        for (int e = 0; e < NE; ++e) {
            double s = 0;
            for (int c = 0; c < E; ++c) s += (double) x[(size_t) r * E + c] * gate[(size_t) e * E + c];
            ref[(size_t) r * NE + e] = s;
        }
    report("f32_rows_dot (router scores) vs CPU", lb, ref, 1e-5);
    report("  router's own scores vs CPU", la, ref, 1e-5);
    const std::vector<int32_t> ha = host(ia, (size_t) R * K), hb = host(ib, (size_t) R * K);
    int differ = 0;
    for (int r = 0; r < R; ++r) differ += std::memcmp(&ha[(size_t) r * K], &hb[(size_t) r * K], K * 4) != 0;
    std::printf("%-44s %d of %d rows choose other experts%s\n", "  f32_rows_dot + router_select vs router", differ, R, differ ? "" : " (none)");
    failures += differ > R / 100;
    const double us = time_us([&] { bk::f32_rows_dot(dx, dg, lg_b, R, NE, E, S); });
    std::printf("  f32_rows_dot %d x %d x %d: %.1f us (%.1f TFLOP/s)\n", R, NE, E, us, 2.0 * R * NE * E / us / 1e6);
}

// ---- the experts' sort -----------------------------------------------------------------------------------------------------

void test_sort() {
    const int R = 2048, NE = 128, K = 8, P = R * K;
    std::vector<int32_t> ids((size_t) P);
    std::vector<int> perm(NE);
    std::iota(perm.begin(), perm.end(), 0);
    for (int r = 0; r < R; ++r) {   // distinct experts a row, skewed toward the low ones
        std::shuffle(perm.begin(), perm.end(), rng);
        std::partial_sort(perm.begin(), perm.begin() + K, perm.end(), [&](int a, int b) { return (a % 37) < (b % 37); });
        for (int s = 0; s < K; ++s) ids[(size_t) r * K + s] = perm[s];
    }
    int32_t* dids = dev(ids);
    int32_t *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(P), *dst = zeros<int32_t>(P), *ex = zeros<int32_t>(P);
    void* scr = zeros<uint8_t>(mmq::sort_scratch(P, NE));
    mmq::sort(dids, R, K, NE, scr, bounds, tok, dst, ex, S);
    std::vector<int32_t> rb(NE + 1, 0), rt, rd, re;
    for (int e = 0; e < NE; ++e) {
        rb[e] = (int32_t) rt.size();
        for (int i = 0; i < P; ++i)
            if (ids[(size_t) i] == e) {
                rt.push_back(i / K);
                rd.push_back(i);
                re.push_back(e);
            }
    }
    rb[NE] = P;
    const bool ok = host(bounds, NE + 1) == rb && host(tok, P) == rt && host(dst, P) == rd && host(ex, P) == re;
    std::printf("%-44s %s\n", "mmq::sort vs CPU stable sort (2,048 rows)", ok ? "exact" : "FAIL");
    failures += !ok;
    const double us = time_us([&] { mmq::sort(dids, R, K, NE, scr, bounds, tok, dst, ex, S); });
    std::printf("  mmq::sort 2,048 rows x 8: %.1f us\n", us);
}

// ---- the softcapped SwiGLU of the MMQ path ---------------------------------------------------------------------------------

void test_swiglu() {
    const int P = 4096, F = 1152, NE = 128;
    const std::vector<float> gu = randn((size_t) P * 2 * F, 3.0f);
    std::vector<float> tails((size_t) NE * 4);
    for (int e = 0; e < NE; ++e) {
        tails[(size_t) e * 4] = 0.5f + 0.01f * e;
        tails[(size_t) e * 4 + 1] = 1.5f - 0.005f * e;
        tails[(size_t) e * 4 + 2] = 0.8f + 0.002f * e;
    }
    std::vector<int32_t> rexp((size_t) P);
    for (int i = 0; i < P; ++i) rexp[(size_t) i] = (int32_t) (rng() % NE);
    float *dgu = dev(gu), *dt = dev(tails), *h = zeros<float>((size_t) P * F);
    int32_t* dre = dev(rexp);
    mmq::SwigluForm form;
    form.gate_softcap = 4.f;
    form.up_softcap = 25.f;
    form.row_expert = dre;
    mmq::swiglu(dgu, h, P, F, false, S, dt, nullptr, 0, form);
    const std::vector<float> got = host(h, (size_t) P * F);
    std::vector<double> ref((size_t) P * F);
    for (int i = 0; i < P; ++i) {
        const float* t = &tails[(size_t) rexp[(size_t) i] * 4];
        for (int f = 0; f < F; ++f) {
            const double g = (double) gu[(size_t) i * 2 * F + f] * t[0], u = (double) gu[(size_t) i * 2 * F + F + f] * t[1];
            ref[(size_t) i * F + f] = 4.0 * std::tanh(g / 4.0) * sig(g) * 25.0 * std::tanh(u / 25.0) * t[2];
        }
    }
    report("mmq::swiglu softcapped, tail by row", got, ref, 5e-5);   // the mmq library builds with -use_fast_math
}

// ---- the routed experts ------------------------------------------------------------------------------------------------------

// n_expert blobs of `type` (NVFP4 with a random scale tail, or Q8_0) at `stride` bytes, and their dequantized weights.
struct Experts {
    bk::NativeExpertLayout L;
    size_t stride = 0;
    std::vector<uint8_t> blobs;
    std::vector<std::vector<float>> wg, wu, wd;
    std::vector<float> tail;   // [n][4]
    void make(int type, int n, int F) {
        const auto* tr = ggml_get_type_traits((ggml_type) type);
        L = bk::native_expert_layout(type, type, E, F);
        L.gate_softcap = 4.f;
        L.up_softcap = 25.f;
        const size_t unit = type == 40 ? 144 : 272;
        stride = (L.bytes + unit - 1) / unit * unit;
        blobs.assign((size_t) n * stride, 0);
        wg.resize(n);
        wu.resize(n);
        wd.resize(n);
        tail.assign((size_t) n * 4, 1.f);
        for (int e = 0; e < n; ++e) {
            uint8_t* b = blobs.data() + (size_t) e * stride;
            auto put = [&](std::vector<float>& deq, int rows, int k, size_t row_bytes, uint8_t* dst) {
                const std::vector<float> w = randn((size_t) rows * k, 0.05f);
                deq.resize((size_t) rows * k);
                for (int r = 0; r < rows; ++r) {
                    tr->from_float_ref(&w[(size_t) r * k], dst + (size_t) r * row_bytes, k);
                    tr->to_float(dst + (size_t) r * row_bytes, &deq[(size_t) r * k], k);
                }
            };
            put(wg[e], F, E, L.gu_row, b);
            put(wu[e], F, E, L.up_row, b + L.up_off);
            put(wd[e], E, F, L.d_row, b + L.down_off);
            if (type == 40) {
                float* t = &tail[(size_t) e * 4];
                t[0] = 0.7f + 0.004f * e;
                t[1] = 1.3f - 0.003f * e;
                t[2] = 0.9f + 0.001f * e;
                t[3] = 0.f;
                std::memcpy(b + L.bytes - 16, t, 16);
            }
        }
    }
};

void test_experts(int type) {
    const int NE = 128, K = 8, F = 1152, R = 256, P = R * K;
    Experts ex;
    ex.make(type, NE, F);
    std::vector<int32_t> ids((size_t) P);
    std::vector<int> perm(NE);
    std::iota(perm.begin(), perm.end(), 0);
    for (int r = 0; r < R; ++r) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s = 0; s < K; ++s) ids[(size_t) r * K + s] = perm[s];
    }
    const std::vector<float> w = randn((size_t) P, 0.5f, 1.f), x = randn((size_t) R * E, 1.0f);
    uint8_t* blobs = dev(ex.blobs);
    int32_t* dids = dev(ids);
    float *dw = dev(w), *dx = dev(x);
    // the prompt path: sort, q8_1 rows by expert, gate/up, softcapped SwiGLU, q8_1 H, down, the weighted sum
    int32_t *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(P), *dst = zeros<int32_t>(P), *rexp = zeros<int32_t>(P), *ident = zeros<int32_t>(P);
    void* scr = zeros<uint8_t>(mmq::sort_scratch(P, NE));
    void* xq = zeros<uint8_t>(mmq::q8_bytes(P, E));
    float *gu = zeros<float>((size_t) P * 2 * F), *h = zeros<float>((size_t) P * F), *y = zeros<float>((size_t) R * E);
    mmq::iota(ident, P, S);
    mmq::load(type, 2 * F);
    mmq::load(type, E);
    mmq::Context ctx;
    const auto prompt = [&](int rows, const int32_t* ids_r, const float* x_r, const float* w_r, float* y_r) {
        const int pairs = rows * K;
        mmq::sort(ids_r, rows, K, NE, scr, bounds, tok, dst, rexp, S);
        mmq::quantize(x_r, tok, xq, type, E, E, pairs, S);
        mmq::Product p;
        p.w = blobs;
        p.type = type;
        p.w_rows = 2 * F;
        p.w_cols = E;
        p.expert_bytes = ex.stride;
        p.n = NE;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = pairs;
        p.max_rows = rows;
        p.opt_rows = (pairs + NE - 1) / NE;
        p.dst = gu;
        p.ld_dst = 2 * F;
        ctx.run(p, S);
        mmq::SwigluForm form;
        form.gate_softcap = 4.f;
        form.up_softcap = 25.f;
        form.row_expert = rexp;
        form.tail_stride = ex.stride;   // the tails read in the blobs, as the engine reads them
        mmq::swiglu(gu, h, pairs, F, false, S, type == 40 ? (const float*) (blobs + ex.L.bytes - 16) : nullptr, nullptr, 0, form);
        mmq::quantize(h, nullptr, xq, type, F, F, pairs, S);
        mmq::Product d = p;
        d.w = blobs + ex.L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.ids = dst;
        d.dst = gu;
        d.ld_dst = E;
        ctx.run(d, S);
        moe_combine(gu, w_r, rows, K, y_r, S);
    };
    prompt(R, dids, dx, dw, y);
    const std::vector<float> got = host(y, (size_t) R * E);
    // the decode path, 8 rows a window: moe_plan, native_expert_grouped, moe_combine
    std::vector<float> dec;
    {
        const int W = 8, WP = W * K;
        int32_t *start = zeros<int32_t>(WP + 2), *ng = zeros<int32_t>(4), *ddst = zeros<int32_t>(WP), *dtok = zeros<int32_t>(WP);
        unsigned long long* ptr = zeros<unsigned long long>(WP);
        std::vector<unsigned long long> table((size_t) NE);
        for (int e = 0; e < NE; ++e) table[(size_t) e] = (unsigned long long) (blobs + (size_t) e * ex.stride);
        unsigned long long* dtable = dev(table);
        void* dxq = zeros<uint8_t>(bk::native_q8_1_bytes(E, W));
        void* dscr = zeros<uint8_t>(bk::native_expert_scratch_bytes(WP, F));
        float *rows = zeros<float>((size_t) WP * E), *yd = zeros<float>((size_t) R * E);
        for (int r0 = 0; r0 < R; r0 += W) {
            moe_plan(dids + (size_t) r0 * K, W, K, NE, dtable, ptr, start, ng, ddst, dtok, S);
            bk::native_quantize_q8_1(dx + (size_t) r0 * E, dxq, E, W, S);
            bk::native_expert_grouped(ex.L, ptr, start, ng, ddst, dtok, std::min(WP, NE), WP, dxq, dscr, rows, S);
            moe_combine(rows, dw + (size_t) r0 * K, W, K, yd + (size_t) r0 * E, S);
        }
        dec = host(yd, (size_t) R * E);
        cudaFree(start);
        cudaFree(ng);
        cudaFree(ddst);
        cudaFree(dtok);
        cudaFree(ptr);
        cudaFree(dtable);
        cudaFree(dxq);
        cudaFree(dscr);
        cudaFree(rows);
        cudaFree(yd);
    }
    // the CPU reference on the first 8 rows (exact weights, fp32 activations)
    std::vector<double> ref((size_t) 8 * E, 0.0);
    for (int r = 0; r < 8; ++r)
        for (int s = 0; s < K; ++s) {
            const int e = ids[(size_t) r * K + s];
            const float* t = &ex.tail[(size_t) e * 4];
            std::vector<double> hh(F);
            for (int f = 0; f < F; ++f) {
                double g = 0, u = 0;
                for (int c = 0; c < E; ++c) {
                    g += (double) ex.wg[e][(size_t) f * E + c] * x[(size_t) r * E + c];
                    u += (double) ex.wu[e][(size_t) f * E + c] * x[(size_t) r * E + c];
                }
                g *= t[0];
                u *= t[1];
                hh[f] = 4.0 * std::tanh(g / 4.0) * sig(g) * 25.0 * std::tanh(u / 25.0);
            }
            for (int c = 0; c < E; ++c) {
                double o = 0;
                for (int f = 0; f < F; ++f) o += (double) ex.wd[e][(size_t) c * F + f] * hh[f];
                ref[(size_t) r * E + c] += (double) w[(size_t) r * K + s] * o * t[2];
            }
        }
    char name[96];
    std::snprintf(name, sizeof name, "experts by MMQ (%s) vs CPU, 8 rows", type == 40 ? "NVFP4" : "Q8_0");
    report(name, std::vector<float>(got.begin(), got.begin() + 8 * E), ref, 2e-2);
    report("  vs the decode path's native_expert_grouped", got, dec, 5e-3);   // two q8_1 roundings of x and H
    std::vector<double> dref(ref);
    report("  (decode path vs CPU, 8 rows)", std::vector<float>(dec.begin(), dec.begin() + 8 * E), dref, 2e-2);
    // the first 100 rows as a chunk of their own
    float* y2 = zeros<float>((size_t) 100 * E);
    prompt(100, dids, dx, dw, y2);
    const std::vector<float> g2 = host(y2, (size_t) 100 * E);
    const bool same = std::memcmp(g2.data(), got.data(), g2.size() * 4) == 0;
    std::printf("%-44s %s\n", "  rows 0..99 as a chunk of their own", same ? "bitwise" : "differ (MMQ's split of K follows the chunk)");
    if (!same) report("    the difference", g2, std::vector<float>(got.begin(), got.begin() + 100 * E), 1e-5);
    // timing at a 2,048-row chunk's shape: 16,384 pairs over the 128 experts
    {
        const int RR = 2048, PP = RR * K;
        std::vector<int32_t> big((size_t) PP);
        for (int r = 0; r < RR; ++r) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int s = 0; s < K; ++s) big[(size_t) r * K + s] = perm[s];
        }
        int32_t *bids = dev(big), *bb = zeros<int32_t>(NE + 1), *bt = zeros<int32_t>(PP), *bd = zeros<int32_t>(PP), *be = zeros<int32_t>(PP), *bi = zeros<int32_t>(PP);
        void* bscr = zeros<uint8_t>(mmq::sort_scratch(PP, NE));
        void* bxq = zeros<uint8_t>(mmq::q8_bytes(PP, E));
        float *bgu = zeros<float>((size_t) PP * 2 * F), *bh = zeros<float>((size_t) PP * F), *bx = dev(randn((size_t) RR * E, 1.f));
        mmq::iota(bi, PP, S);
        mmq::sort(bids, RR, K, NE, bscr, bb, bt, bd, be, S);
        mmq::quantize(bx, bt, bxq, type, E, E, PP, S);
        mmq::Product p;
        p.w = blobs;
        p.type = type;
        p.w_rows = 2 * F;
        p.w_cols = E;
        p.expert_bytes = ex.stride;
        p.n = NE;
        p.xq = bxq;
        p.bounds = bb;
        p.ids = bi;
        p.total_rows = PP;
        p.max_rows = RR;
        p.opt_rows = PP / NE;
        p.dst = bgu;
        p.ld_dst = 2 * F;
        const double us_gu = time_us([&] { ctx.run(p, S); }, 10);
        mmq::Product d = p;
        d.w = blobs + ex.L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.ids = bd;
        d.dst = bgu;
        d.ld_dst = E;
        mmq::quantize(bh, nullptr, bxq, type, F, F, PP, S);
        const double us_d = time_us([&] { ctx.run(d, S); }, 10);
        const double fl = 2.0 * PP * 2 * F * E, fd = 2.0 * PP * F * E;
        std::printf("  MMQ %s experts, 2,048 rows: gate/up %.0f us (%.0f TOP/s), down %.0f us (%.0f TOP/s)\n", type == 40 ? "NVFP4" : "Q8_0",
                    us_gu, fl / us_gu / 1e6, us_d, fd / us_d / 1e6);
        cudaFree(bids);
        cudaFree(bb);
        cudaFree(bt);
        cudaFree(bd);
        cudaFree(be);
        cudaFree(bi);
        cudaFree(bscr);
        cudaFree(bxq);
        cudaFree(bgu);
        cudaFree(bh);
        cudaFree(bx);
    }
    cudaFree(blobs);
    cudaFree(dids);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(bounds);
    cudaFree(tok);
    cudaFree(dst);
    cudaFree(rexp);
    cudaFree(ident);
    cudaFree(scr);
    cudaFree(xq);
    cudaFree(gu);
    cudaFree(h);
    cudaFree(y);
    cudaFree(y2);
}

// ---- the dense products ------------------------------------------------------------------------------------------------------

// A Q8_0 matrix [n_out][cols] times a chunk's rows by MMQ (one group, the prompt path's form) against the decode path's
// native_q8_0_mmvq over 8 rows a call, and the controllers' BF16 products by bf16_rows_dot against bf16_gemv_fp32_mmvf_multi.
void test_dense() {
    const int R = 300;
    const auto* tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (const int n_out : {kProjQ, kProjKV, E}) {
        const int cols = n_out == E ? kHeads * kHeadDim : E;
        const size_t row_bytes = (size_t) cols / 32 * 34;
        std::vector<uint8_t> wq((size_t) n_out * row_bytes);
        std::vector<float> wd((size_t) n_out * cols);
        {
            const std::vector<float> w = randn((size_t) n_out * cols, 0.03f);
            for (int r = 0; r < n_out; ++r) {
                tr->from_float_ref(&w[(size_t) r * cols], wq.data() + (size_t) r * row_bytes, cols);
                tr->to_float(wq.data() + (size_t) r * row_bytes, &wd[(size_t) r * cols], cols);
            }
        }
        const std::vector<float> x = randn((size_t) R * cols, 1.0f);
        uint8_t* dw = dev(wq);
        float *dx = dev(x), *y = zeros<float>((size_t) R * n_out), *yd = zeros<float>((size_t) R * n_out);
        void* xq = zeros<uint8_t>(mmq::q8_bytes(R, cols));
        int32_t *ident = zeros<int32_t>(R), *bounds = dev(std::vector<int32_t>{0, R});
        mmq::iota(ident, R, S);
        mmq::load(8, n_out);
        mmq::Context ctx;
        mmq::quantize(dx, nullptr, xq, 8, cols, cols, R, S);
        mmq::Product p;
        p.w = dw;
        p.type = 8;
        p.w_rows = n_out;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(8, n_out, cols);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = R;
        p.max_rows = R;
        p.dst = y;
        p.ld_dst = n_out;
        ctx.run(p, S);
        void* xq8 = zeros<uint8_t>(bk::native_q8_1_bytes(cols, 8));
        for (int r0 = 0; r0 < R; r0 += 8) {
            const int n = std::min(8, R - r0);
            bk::native_quantize_q8_1(dx + (size_t) r0 * cols, xq8, cols, n, S);
            bk::native_q8_0_mmvq(dw, xq8, yd + (size_t) r0 * n_out, cols, n_out, n, S);
        }
        const std::vector<float> got = host(y, (size_t) R * n_out), dec = host(yd, (size_t) R * n_out);
        std::vector<double> ref((size_t) 4 * n_out);
        for (int r = 0; r < 4; ++r)
            for (int o = 0; o < n_out; ++o) {
                double a = 0;
                for (int c = 0; c < cols; ++c) a += (double) wd[(size_t) o * cols + c] * x[(size_t) r * cols + c];
                ref[(size_t) r * n_out + o] = a;
            }
        char name[96];
        std::snprintf(name, sizeof name, "Q8_0 product by MMQ, %d x %d, vs CPU (4 rows)", n_out, cols);
        report(name, std::vector<float>(got.begin(), got.begin() + 4 * n_out), ref, 1e-2);
        report("  vs native_q8_0_mmvq (300 rows)", got, dec, 1e-2);
        const double us = time_us([&] { ctx.run(p, S); });
        std::printf("  %.1f us at 300 rows (%.0f TOP/s)\n", us, 2.0 * R * n_out * cols / us / 1e6);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(y);
        cudaFree(yd);
        cudaFree(xq);
        cudaFree(xq8);
        cudaFree(ident);
        cudaFree(bounds);
    }
    // the controllers: [rank][2E] then [2E][rank], BF16
    {
        const int rank = 64, K2 = 2 * E;
        std::vector<uint16_t> wdn((size_t) rank * K2), wup((size_t) K2 * rank);
        const std::vector<float> a = randn(wdn.size(), 0.02f), b = randn(wup.size(), 0.1f);
        auto bf = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16); };
        for (size_t i = 0; i < wdn.size(); ++i) wdn[i] = bf(a[i]);
        for (size_t i = 0; i < wup.size(); ++i) wup[i] = bf(b[i]);
        const std::vector<float> x = randn((size_t) R * K2, 1.0f);
        uint16_t *ddn = dev(wdn), *dup = dev(wup);
        float *dx = dev(x), *h1 = zeros<float>((size_t) R * rank), *h2 = zeros<float>((size_t) R * rank);
        float *o1 = zeros<float>((size_t) R * K2), *o2 = zeros<float>((size_t) R * K2);
        bk::bf16_rows_dot(dx, ddn, h1, R, rank, K2, S);
        bk::bf16_rows_dot(h1, dup, o1, R, K2, rank, S);
        for (int r0 = 0; r0 < R; r0 += 8) {
            const int n = std::min(8, R - r0);
            bk::bf16_gemv_fp32_mmvf_multi(dx + (size_t) r0 * K2, K2, ddn, h2 + (size_t) r0 * rank, rank, K2, rank, n, S);
        }
        for (int r0 = 0; r0 < R; r0 += 8) {
            const int n = std::min(8, R - r0);
            bk::bf16_gemv_fp32_mmvf_multi(h1 + (size_t) r0 * rank, rank, dup, o2 + (size_t) r0 * K2, K2, rank, K2, n, S);
        }
        report("controller down: bf16_rows_dot vs mmvf_multi", host(h1, (size_t) R * rank), host(h2, (size_t) R * rank), 5e-5);   // x as two tf32 terms
        report("controller up: bf16_rows_dot vs mmvf_multi", host(o1, (size_t) R * K2), host(o2, (size_t) R * K2), 1e-5);
        {   // the 8-output tiles against the one-warp form: the same chain per output
            float* h3 = zeros<float>((size_t) R * rank);
            bk::bf16_rows_dot(dx, ddn, h3, R, rank, K2, S, false);
            const std::vector<float> a = host(h1, (size_t) R * rank), b = host(h3, (size_t) R * rank);
            same_bits("controller down: tiles vs one warp", a.data(), b.data(), a.size() * 4);
            const double t_tiles = time_us([&] { bk::bf16_rows_dot(dx, ddn, h1, R, rank, K2, S); });
            const double t_warp = time_us([&] { bk::bf16_rows_dot(dx, ddn, h3, R, rank, K2, S, false); });
            std::printf("  controller down at %d rows: tiles %.1f us, one warp %.1f us\n", R, t_tiles, t_warp);
            cudaFree(h3);
        }
        {   // fused rms_norm_q8_1_prompt and attn_gate_q8_1_prompt vs unfused (rms_norm/attn_gate + mmq::quantize) through Q8_0 MMQ
            const int Rq = 2048;
            const std::vector<float> hx = randn((size_t) Rq * E, 1.0f), hw = randn(E, 0.2f, 1.0f);
            const std::vector<float> ha = randn((size_t) Rq * kHeads * kHeadDim, 1.0f), hyq = randn((size_t) Rq * kProj, 1.0f);
            float *dx2 = dev(hx), *dw2 = dev(hw), *dn = zeros<float>((size_t) Rq * E);
            float *da2 = dev(ha), *dyq2 = dev(hyq), *dg2 = zeros<float>((size_t) Rq * kHeads * kHeadDim);
            void *xq_ref = zeros<uint8_t>(mmq::q8_bytes(Rq, kHeads * kHeadDim));
            void *xq_new = zeros<uint8_t>(mmq::q8_bytes(Rq, kHeads * kHeadDim));
            const int n_out = 256;
            const auto* tr2 = ggml_get_type_traits(GGML_TYPE_Q8_0);
            const auto make_q8 = [&](int cols, std::vector<float>& w_deq) {
                const size_t rb = (size_t) cols / 32 * 34;
                std::vector<uint8_t> wq((size_t) n_out * rb);
                const std::vector<float> wf = randn((size_t) n_out * cols, 0.03f);
                w_deq.resize((size_t) n_out * cols);
                for (int r = 0; r < n_out; ++r) {
                    tr2->from_float_ref(&wf[(size_t) r * cols], &wq[(size_t) r * rb], cols);
                    tr2->to_float(&wq[(size_t) r * rb], &w_deq[(size_t) r * cols], cols);
                }
                return dev(wq);
            };
            std::vector<float> wE_deq, wO_deq;
            uint8_t *wE = make_q8(E, wE_deq), *wO = make_q8(kHeads * kHeadDim, wO_deq);
            int32_t *bnds = dev(std::vector<int32_t>{0, Rq}), *id = zeros<int32_t>(Rq);
            mmq::iota(id, Rq, S);
            mmq::Context ctx2;
            float *yref = zeros<float>((size_t) Rq * n_out), *ynew = zeros<float>((size_t) Rq * n_out);
            auto run_mmq = [&](const uint8_t* wm, void* xq, int cols, float* dst) {
                mmq::Product p;
                p.w = wm; p.type = 8; p.w_rows = n_out; p.w_cols = cols; p.expert_bytes = mmq::matrix_bytes(8, n_out, cols);
                p.n = 1; p.xq = xq; p.bounds = bnds; p.ids = id; p.total_rows = Rq; p.max_rows = Rq; p.dst = dst; p.ld_dst = n_out;
                ctx2.run(p, S);
            };
            bk::rms_norm_rows(dx2, dw2, dn, Rq, E, 1e-6f, S);
            mmq::quantize(dn, nullptr, xq_ref, 8, E, E, Rq, S);
            run_mmq(wE, xq_ref, E, yref);
            rms_norm_q8_1_prompt(dx2, dw2, Rq, 1e-6f, xq_new, S);
            run_mmq(wE, xq_new, E, ynew);
            const auto yn_host = host(ynew, (size_t) Rq * n_out);
            report("rms_norm_q8_1_prompt vs unfused (via MMQ)", yn_host, host(yref, (size_t) Rq * n_out), 2e-3);
            {   // CPU double reference (8 rows) + position invariance (rows 37..100 alone)
                std::vector<double> ref_n((size_t) 8 * n_out, 0.0);
                for (int r = 0; r < 8; ++r) {
                    double ss = 0.0;
                    for (int c = 0; c < E; ++c) ss += (double) hx[(size_t) r * E + c] * hx[(size_t) r * E + c];
                    const double inv = 1.0 / std::sqrt(ss / E + 1e-6);
                    for (int o = 0; o < n_out; ++o) {
                        double acc = 0.0;
                        for (int c = 0; c < E; ++c) acc += (double) hx[(size_t) r * E + c] * inv * hw[c] * wE_deq[(size_t) o * E + c];
                        ref_n[(size_t) r * n_out + o] = acc;
                    }
                }
                report("rms_norm_q8_1_prompt vs CPU double (8 rows)", std::vector<float>(yn_host.begin(), yn_host.begin() + 8 * n_out), ref_n, 2e-2);
                const int off_r = 37, sub_r = 64, nkb = E / 128;
                void* xq_sub = zeros<uint8_t>(mmq::q8_bytes(sub_r, E));
                rms_norm_q8_1_prompt(dx2 + (size_t) off_r * E, dw2, sub_r, 1e-6f, xq_sub, S);
                const auto full_q = host(static_cast<const uint8_t*>(xq_new), (size_t) nkb * Rq * 144);
                const auto sub_q = host(static_cast<const uint8_t*>(xq_sub), (size_t) nkb * sub_r * 144);
                std::vector<uint8_t> slice_q((size_t) nkb * sub_r * 144);
                for (int kb = 0; kb < nkb; ++kb)
                    std::memcpy(slice_q.data() + (size_t) kb * sub_r * 144,
                                full_q.data() + ((size_t) kb * Rq + off_r) * 144, (size_t) sub_r * 144);
                same_bits("  rms_norm_q8_1 rows 37..100 alone", slice_q.data(), sub_q.data(), sub_q.size());
                cudaFree(xq_sub);
            }
            const double t_n_old = time_us([&] { bk::rms_norm_rows(dx2, dw2, dn, Rq, E, 1e-6f, S); mmq::quantize(dn, nullptr, xq_ref, 8, E, E, Rq, S); });
            const double t_n_new = time_us([&] { rms_norm_q8_1_prompt(dx2, dw2, Rq, 1e-6f, xq_new, S); });
            std::printf("  rms_norm_q8_1_prompt %d rows: %.1f us vs unfused %.1f us (%.2fx)\n", Rq, t_n_new, t_n_old, t_n_old / t_n_new);

            attn_gate(da2, dyq2, Rq, dg2, S, kProj);
            mmq::quantize(dg2, nullptr, xq_ref, 8, kHeads * kHeadDim, kHeads * kHeadDim, Rq, S);
            run_mmq(wO, xq_ref, kHeads * kHeadDim, yref);
            attn_gate_q8_1_prompt(da2, dyq2, kProj, Rq, xq_new, S);
            run_mmq(wO, xq_new, kHeads * kHeadDim, ynew);
            const auto yg_host = host(ynew, (size_t) Rq * n_out);
            report("attn_gate_q8_1_prompt vs unfused (via MMQ)", yg_host, host(yref, (size_t) Rq * n_out), 2e-3);
            {   // CPU double reference (8 rows) + position invariance (rows 37..100 alone)
                constexpr int OCols = kHeads * kHeadDim;
                std::vector<double> ref_g((size_t) 8 * n_out, 0.0);
                for (int r = 0; r < 8; ++r) {
                    for (int o = 0; o < n_out; ++o) {
                        double acc = 0.0;
                        for (int c = 0; c < OCols; ++c) {
                            const double gv = 1.0 / (1.0 + std::exp(-(double) hyq[(size_t) r * kProj + kOffGate + c]));
                            acc += (double) ha[(size_t) r * OCols + c] * gv * wO_deq[(size_t) o * OCols + c];
                        }
                        ref_g[(size_t) r * n_out + o] = acc;
                    }
                }
                report("attn_gate_q8_1_prompt vs CPU double (8 rows)", std::vector<float>(yg_host.begin(), yg_host.begin() + 8 * n_out), ref_g, 2e-2);
                const int off_r = 37, sub_r = 64, nkb = OCols / 128;
                void* xq_sub = zeros<uint8_t>(mmq::q8_bytes(sub_r, OCols));
                attn_gate_q8_1_prompt(da2 + (size_t) off_r * OCols, dyq2 + (size_t) off_r * kProj, kProj, sub_r, xq_sub, S);
                const auto full_q = host(static_cast<const uint8_t*>(xq_new), (size_t) nkb * Rq * 144);
                const auto sub_q = host(static_cast<const uint8_t*>(xq_sub), (size_t) nkb * sub_r * 144);
                std::vector<uint8_t> slice_q((size_t) nkb * sub_r * 144);
                for (int kb = 0; kb < nkb; ++kb)
                    std::memcpy(slice_q.data() + (size_t) kb * sub_r * 144,
                                full_q.data() + ((size_t) kb * Rq + off_r) * 144, (size_t) sub_r * 144);
                same_bits("  attn_gate_q8_1 rows 37..100 alone", slice_q.data(), sub_q.data(), sub_q.size());
                cudaFree(xq_sub);
            }
            const double t_g_old = time_us([&] { attn_gate(da2, dyq2, Rq, dg2, S, kProj); mmq::quantize(dg2, nullptr, xq_ref, 8, kHeads * kHeadDim, kHeads * kHeadDim, Rq, S); });
            const double t_g_new = time_us([&] { attn_gate_q8_1_prompt(da2, dyq2, kProj, Rq, xq_new, S); });
            std::printf("  attn_gate_q8_1_prompt %d rows: %.1f us vs unfused %.1f us (%.2fx)\n", Rq, t_g_new, t_g_old, t_g_old / t_g_new);

            for (void* q : {(void*) dx2, (void*) dw2, (void*) dn, (void*) da2, (void*) dyq2, (void*) dg2,
                            xq_ref, xq_new, (void*) wE, (void*) wO, (void*) bnds, (void*) id, (void*) yref, (void*) ynew})
                cudaFree(q);
        }
        {   // fused ctrl_down_prompt + ctrl_up_blend_prompt vs unfused (ctrl_pair_norm + bf16_rows_dot + ctrl_blend) and CPU
            const int Rc = 2048;
            const std::vector<float> hd = randn((size_t) Rc * E, 1.0f), hm = randn((size_t) Rc * E, 1.0f);
            float *d_dest = dev(hd), *d_msg = dev(hm), *d_pair = zeros<float>((size_t) Rc * K2);
            float *d_h_ref = zeros<float>((size_t) Rc * rank), *d_h_new = zeros<float>((size_t) Rc * rank);
            float *d_o_ref = zeros<float>((size_t) Rc * E), *d_o_new = zeros<float>((size_t) Rc * E);
            ctrl_pair_norm(d_dest, d_msg, Rc, d_pair, S);
            bk::bf16_rows_dot(d_pair, ddn, d_h_ref, Rc, rank, K2, S);
            bk::bf16_rows_dot(d_h_ref, dup, d_pair, Rc, K2, rank, S);
            ctrl_blend(d_dest, d_msg, d_pair, Rc, d_o_ref, S);
            ctrl_down_prompt(d_dest, d_msg, ddn, Rc, rank, d_h_new, S);
            ctrl_up_blend_prompt(d_dest, d_msg, d_h_new, dup, Rc, rank, d_o_new, S);
            report("ctrl_down_prompt vs unfused", host(d_h_new, (size_t) Rc * rank), host(d_h_ref, (size_t) Rc * rank), 5e-5);
            report("ctrl_up_blend_prompt vs unfused", host(d_o_new, (size_t) Rc * E), host(d_o_ref, (size_t) Rc * E), 5e-5);
            // Position invariance: slice rows [37..100) alone must give identical bits
            const int off_r = 37, sub_r = 64;
            float *d_h_sub = zeros<float>((size_t) sub_r * rank), *d_o_sub = zeros<float>((size_t) sub_r * E);
            ctrl_down_prompt(d_dest + (size_t) off_r * E, d_msg + (size_t) off_r * E, ddn, sub_r, rank, d_h_sub, S);
            ctrl_up_blend_prompt(d_dest + (size_t) off_r * E, d_msg + (size_t) off_r * E, d_h_sub, dup, sub_r, rank, d_o_sub, S);
            const auto full_o = host(d_o_new, (size_t) Rc * E), sub_o = host(d_o_sub, (size_t) sub_r * E);
            same_bits("ctrl_prompt rows 37..100 alone", full_o.data() + (size_t) off_r * E, sub_o.data(), sub_o.size() * 4);
            // CPU double reference on first 8 rows
            std::vector<double> ref_o((size_t) 8 * E);
            for (int r = 0; r < 8; ++r) {
                double sd = 0, sm = 0;
                for (int c = 0; c < E; ++c) { sd += (double) hd[(size_t) r * E + c] * hd[(size_t) r * E + c]; sm += (double) hm[(size_t) r * E + c] * hm[(size_t) r * E + c]; }
                const double id = 1.0 / std::sqrt(sd / E + 1e-6), im = 1.0 / std::sqrt(sm / E + 1e-6);
                std::vector<double> hrow(rank, 0.0);
                auto bf2d = [](uint16_t u) { uint32_t v = (uint32_t) u << 16; float f; std::memcpy(&f, &v, 4); return (double) f; };
                for (int o = 0; o < rank; ++o) {
                    double s = 0;
                    for (int c = 0; c < E; ++c) s += bf2d(wdn[(size_t) o * K2 + c]) * hd[(size_t) r * E + c] * id;
                    for (int c = 0; c < E; ++c) s += bf2d(wdn[(size_t) o * K2 + E + c]) * hm[(size_t) r * E + c] * im;
                    hrow[o] = s;
                }
                for (int c = 0; c < E; ++c) {
                    double sg = 0, sf = 0;
                    for (int o = 0; o < rank; ++o) {
                        sg += bf2d(wup[(size_t) c * rank + o]) * hrow[o];
                        sf += bf2d(wup[(size_t) (E + c) * rank + o]) * hrow[o];
                    }
                    ref_o[(size_t) r * E + c] = (1.0 - std::tanh(sf)) * hd[(size_t) r * E + c] + std::tanh(sg) * hm[(size_t) r * E + c];
                }
            }
            report("ctrl_prompt vs CPU double (8 rows)", host(d_o_new, (size_t) 8 * E), ref_o, 5e-5);
            const double t_old = time_us([&] {
                ctrl_pair_norm(d_dest, d_msg, Rc, d_pair, S);
                bk::bf16_rows_dot(d_pair, ddn, d_h_ref, Rc, rank, K2, S);
                bk::bf16_rows_dot(d_h_ref, dup, d_pair, Rc, K2, rank, S);
                ctrl_blend(d_dest, d_msg, d_pair, Rc, d_o_ref, S);
            });
            const double t_new = time_us([&] {
                ctrl_down_prompt(d_dest, d_msg, ddn, Rc, rank, d_h_new, S);
                ctrl_up_blend_prompt(d_dest, d_msg, d_h_new, dup, Rc, rank, d_o_new, S);
            });
            std::printf("  controller fused at %d rows: %.1f us vs unfused %.1f us (%.2fx)\n", Rc, t_new, t_old, t_old / t_new);
            cudaFree(d_dest); cudaFree(d_msg); cudaFree(d_pair);
            cudaFree(d_h_ref); cudaFree(d_h_new); cudaFree(d_o_ref); cudaFree(d_o_new);
            cudaFree(d_h_sub); cudaFree(d_o_sub);
        }
        cudaFree(ddn);
        cudaFree(dup);
        cudaFree(dx);
        cudaFree(h1);
        cudaFree(h2);
        cudaFree(o1);
        cudaFree(o2);
    }
}

// ---- the projection's ranges (tensor parallelism) -------------------------------------------------------------------------

// Each card's products of the fused projection by range (proj_ranges, in whole tiles by proj_tiles), as the prompt path
// runs them on a layer of one input (the whole [kProj] matrix) and of three (the query input's [kProjQ] rows), against
// the whole product: the card's own columns bit for bit, both cards, rows below and above a tile. Against the whole
// product in whole tiles always; against the whole product's own launch (the one-card path's) where proj_unsplit, the
// rows the path runs the ranges at (elsewhere it runs the whole product; the ranges' differences are reported). A
// range's rows read alone give the same bits.
void test_proj_ranges() {
    int device = 0, n_sm = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, device);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const size_t rb = mmq::matrix_bytes(8, 1, E);
    std::vector<uint8_t> wq((size_t) kProj * rb);
    {
        const std::vector<float> w = randn((size_t) kProj * E, 0.03f);
        for (int r = 0; r < kProj; ++r) tr->from_float_ref(&w[(size_t) r * E], wq.data() + (size_t) r * rb, E);
    }
    constexpr int kRmax = 2016, kSub0 = 37, kSubRows = 64;
    const std::vector<float> x = randn((size_t) kRmax * E, 1.0f);
    uint8_t* dw = dev(wq);
    float* dx = dev(x);
    void* xq = zeros<uint8_t>(mmq::q8_bytes(kRmax, E));
    int32_t *ident = zeros<int32_t>(kRmax + 256), *bounds = zeros<int32_t>(2);
    mmq::iota(ident, kRmax + 256, S);
    float *yw = zeros<float>((size_t) kRmax * kProj), *yr = zeros<float>((size_t) kRmax * kProj);
    mmq::Context ctx;
    const auto rows_of = [&](int off, int R) {
        const int32_t bh[2] = {0, R};
        cudaMemcpy(bounds, bh, sizeof bh, cudaMemcpyHostToDevice);
        mmq::quantize(dx + (size_t) off * E, nullptr, xq, 8, E, E, R, S);
    };
    // rows [row0, row0 + n) of the matrix for the rows rows_of quantized, at column row0 of dst; whole_tiles: proj_tiles'
    // grid, else MMQ's own launch
    const auto run = [&](int row0, int n, int R, float* dst, int ld, bool whole_tiles) {
        mmq::Product p;
        p.w = dw + (size_t) row0 * rb;
        p.type = 8;
        p.w_rows = n;
        p.w_cols = E;
        p.expert_bytes = mmq::matrix_bytes(8, n, E);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = R;
        p.max_rows = R;
        p.dst = dst + row0;
        p.ld_dst = ld;
        if (whole_tiles) {
            const ProjTiles t = proj_tiles(n, R, n_sm);
            p.max_rows = t.max_rows;
            p.opt_rows = t.j;
        }
        ctx.run(p, S);
    };
    const auto ranges = [&](int card, bool one, int R, int ld, bool whole_tiles) {
        ProjRange pr[kMaxProjRanges];
        const int n = proj_ranges(card * (kKvHeads / 2), kKvHeads / 2, one, pr);
        for (int i = 0; i < n; ++i) run(pr[i].row0, pr[i].rows, R, yr, ld, whole_tiles);
    };
    // the card's own columns (the layout, independently of proj_ranges): q, r, gate, sink, and with one input k and v
    struct Seg {
        int col0, n;
    };
    const auto own = [](int card, bool one) {
        const int g0 = card * (kKvHeads / 2), h0 = g0 * (kHeads / kKvHeads), nh = kHeads / 2;
        std::vector<Seg> s = {{kOffQ + h0 * kHeadDim, nh * kHeadDim}, {kOffR + h0 * kRel, nh * kRel},
                              {kOffGate + h0 * kHeadDim, nh * kHeadDim}, {kOffSink + h0, nh}};
        if (one) {
            s.push_back({kRowK + g0 * kHeadDim, (kKvHeads / 2) * kHeadDim});
            s.push_back({kRowV + g0 * kHeadDim, (kKvHeads / 2) * kHeadDim});
        }
        return s;
    };
    // values of the segments that differ between rows [a0, a0 + n) of a and [b0, b0 + n) of b (ld floats a row)
    const auto differ = [](const std::vector<float>& a, int a0, const std::vector<float>& b, int b0, int n, int ld,
                           const std::vector<Seg>& segs, size_t& total) {
        size_t bad = 0;
        total = 0;
        for (int r = 0; r < n; ++r)
            for (const Seg& s : segs)
                for (int k = 0; k < s.n; ++k) {
                    ++total;
                    bad += std::memcmp(&a[(size_t) (a0 + r) * ld + s.col0 + k], &b[(size_t) (b0 + r) * ld + s.col0 + k], 4) != 0;
                }
        return bad;
    };
    const auto check = [&](const char* what, size_t bad) {
        std::printf("%-64s %s\n", what, bad == 0 ? "bitwise" : "FAIL");
        failures += bad != 0;
    };
    for (const bool one : {true, false}) {
        const int w_rows = one ? kProj : kProjQ, ld = w_rows;
        mmq::load(8, w_rows);
        for (int card = 0; card < 2; ++card) {
            ProjRange pr[kMaxProjRanges];
            const int n = proj_ranges(card * (kKvHeads / 2), kKvHeads / 2, one, pr);
            for (int i = 0; i < n; ++i) mmq::load(8, pr[i].rows);
        }
        for (const int R : {40, 300, 1806, kRmax}) {
            rows_of(0, R);
            run(0, w_rows, R, yw, ld, true);
            const std::vector<float> whole_tiles = host(yw, (size_t) R * ld);
            run(0, w_rows, R, yw, ld, false);
            const std::vector<float> whole_own = host(yw, (size_t) R * ld);
            const bool own_whole = proj_unsplit(w_rows, R, n_sm);
            std::vector<std::vector<float>> got(2);
            for (int card = 0; card < 2; ++card) {
                cudaMemset(yr, 0xff, (size_t) R * ld * 4);   // NaN where a range writes nothing
                ranges(card, one, R, ld, true);
                got[card] = host(yr, (size_t) R * ld);
                const std::vector<Seg> segs = own(card, one);
                char name[128];
                size_t total = 0;
                std::snprintf(name, sizeof name, "proj ranges, %s, card %d, %d rows: vs whole, whole tiles",
                              one ? "one input" : "three inputs", card, R);
                check(name, differ(got[card], 0, whole_tiles, 0, R, ld, segs, total));
                const size_t bad = differ(got[card], 0, whole_own, 0, R, ld, segs, total);
                std::snprintf(name, sizeof name, "  vs the whole product's own launch (%s)",
                              own_whole ? "the path's ranges" : "splits K, the path's whole product");
                if (own_whole) check(name, bad);
                else std::printf("%-64s %zu of %zu values differ\n", name, bad, total);
            }
            if (R == 300) {   // rows 37..100 alone
                rows_of(kSub0, kSubRows);
                for (int card = 0; card < 2; ++card) {
                    cudaMemset(yr, 0xff, (size_t) kSubRows * ld * 4);
                    ranges(card, one, kSubRows, ld, true);
                    size_t total = 0;
                    char name[128];
                    std::snprintf(name, sizeof name, "  card %d, rows %d..%d alone", card, kSub0, kSub0 + kSubRows - 1);
                    check(name, differ(host(yr, (size_t) kSubRows * ld), 0, got[card], kSub0, kSubRows, ld, own(card, one), total));
                }
            }
            if (R == kRmax) {   // a card's ranges against the whole product, MMQ's own launch for both
                rows_of(0, R);
                const double t_whole = time_us([&] { run(0, w_rows, R, yw, ld, false); });
                double rows_c[2] = {}, t_c[2] = {}, t_split[2] = {};
                for (int card = 0; card < 2; ++card) {
                    ProjRange pr[kMaxProjRanges];
                    const int n = proj_ranges(card * (kKvHeads / 2), kKvHeads / 2, one, pr);
                    for (int i = 0; i < n; ++i) rows_c[card] += pr[i].rows;
                    t_c[card] = time_us([&] { ranges(card, one, R, ld, true); });
                    t_split[card] = time_us([&] { ranges(card, one, R, ld, false); });
                }
                std::printf("  %d rows: whole %d x %d %.1f us (%.0f TOP/s); ranges card 0 %.0f rows %.1f us, card 1 %.0f rows %.1f us"
                            " (own launches: %.1f / %.1f us)\n", R, w_rows, E, t_whole, 2.0 * R * w_rows * E / t_whole / 1e6,
                            rows_c[0], t_c[0], rows_c[1], t_c[1], t_split[0], t_split[1]);
            }
        }
    }
    for (void* p : {(void*) dw, (void*) dx, xq, (void*) ident, (void*) bounds, (void*) yw, (void*) yr}) cudaFree(p);
}
}  // namespace

void test_p2p_f16_symmetric() {
    const int R = 64, K = 8;
    std::vector<float> out0 = randn((size_t) R * K * E, 1.5f);
    std::vector<float> out1 = randn((size_t) R * K * E, 1.5f);
    std::vector<float> w0 = randn((size_t) R * K, 0.4f, 0.5f);
    std::vector<float> w1 = randn((size_t) R * K, 0.4f, 0.5f);
    // Inject overflow-scale rows (> 32768) and exact +/-0.0 edge cases
    w0[5 * K + 0] = 1.0f;
    w1[5 * K + 0] = 1.0f;
    for (int c = 0; c < E; ++c) {
        out0[(size_t) (5 * K + 0) * E + c] = (c % 2 == 0 ? 1.f : -1.f) * 1.5e5f;
        out1[(size_t) (5 * K + 0) * E + c] = (c % 2 == 0 ? -1.f : 1.f) * 9.0e4f;
        out0[(size_t) (6 * K + 0) * E + c] = 0.0f;
        out1[(size_t) (6 * K + 0) * E + c] = -0.0f;
        for (int s = 1; s < K; ++s) {
            out0[(size_t) (6 * K + s) * E + c] = 0.0f;
            out1[(size_t) (6 * K + s) * E + c] = 0.0f;
        }
    }
    float *do0 = dev(out0), *do1 = dev(out1), *dw0 = dev(w0), *dw1 = dev(w1);
    uint16_t *l0 = zeros<uint16_t>((size_t) R * E), *p0 = zeros<uint16_t>((size_t) R * E);
    uint16_t *l1 = zeros<uint16_t>((size_t) R * E), *p1 = zeros<uint16_t>((size_t) R * E);
    float *s0 = zeros<float>(R), *sp0 = zeros<float>(R), *s1 = zeros<float>(R), *sp1 = zeros<float>(R);
    float *sum01 = zeros<float>((size_t) R * E), *sum10 = zeros<float>((size_t) R * E);

    moe_combine_p2p_f16(do0, dw0, R, K, l0, s0, p0, sp0, S);
    moe_combine_p2p_f16(do1, dw1, R, K, l1, s1, p1, sp1, S);
    add_p2p_f16_scaled(l0, s0, p1, sp1, sum01, R, E, S);   // card 0 order: local0 + peer1
    add_p2p_f16_scaled(l1, s1, p0, sp0, sum10, R, E, S);   // card 1 order: local1 + peer0
    cudaStreamSynchronize(S);

    const std::vector<float> g01 = host(sum01, (size_t) R * E);
    const std::vector<float> g10 = host(sum10, (size_t) R * E);
    same_bits("moe_combine_p2p_f16 card0 == card1", g01.data(), g10.data(), g01.size() * 4);
    const std::vector<float> hs0 = host(s0, R), hs1 = host(s1, R);
    const bool scale_ok = (hs0[0] == 1.f) && (hs0[5] > 1.f) && (hs1[5] > 1.f) && std::isfinite(g01[5 * E]);
    std::printf("%-44s %s\n", "moe_combine_p2p_f16 overflow pow2 scale", scale_ok ? "ok" : "FAIL");
    failures += !scale_ok;

    // CPU FP32 reference check (normal + overflow rows)
    std::vector<double> ref((size_t) R * E, 0.0);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < E; ++c) {
            double a = 0.0, b = 0.0;
            for (int s = 0; s < K; ++s) {
                a += (double) w0[r * K + s] * (double) out0[((size_t) r * K + s) * E + c];
                b += (double) w1[r * K + s] * (double) out1[((size_t) r * K + s) * E + c];
            }
            ref[(size_t) r * E + c] = a + b;
        }
    report("moe_combine_p2p_f16 vs FP32 ref", g01, ref, 1e-3);

    // Also test pack_p2p_f16_scaled commutativity
    float* srcA = dev(g01);
    float* srcB = dev(g10);
    pack_p2p_f16_scaled(srcA, l0, s0, p0, sp0, R, E, S);
    pack_p2p_f16_scaled(srcB, l1, s1, p1, sp1, R, E, S);
    add_p2p_f16_scaled(l0, s0, p1, sp1, sum01, R, E, S);
    add_p2p_f16_scaled(l1, s1, p0, sp0, sum10, R, E, S);
    cudaStreamSynchronize(S);
    same_bits("pack_p2p_f16_scaled card0 == card1", host(sum01, (size_t) R * E).data(),
              host(sum10, (size_t) R * E).data(), (size_t) R * E * 4);

    // Also verify P1.1 sharded attn_gate_q8_1_prompt (g0=0,4; ng=4) + w.out_part == unsharded w.out.
    {
        const int Rs = 256;
        mmq::Context mmq_ctx;
        std::vector<int32_t> idv(Rs), bv = {0, Rs};
        std::iota(idv.begin(), idv.end(), 0);
        int32_t *d_id = dev(idv), *d_b = dev(bv);

        const int kOut = kHeads * kHeadDim;
        const std::vector<float> att = randn((size_t) Rs * kOut, 0.7f);
        const std::vector<float> yq = randn((size_t) Rs * kProjQ, 0.7f);
        float *d_att = dev(att), *d_yq = dev(yq);
        const size_t wout_row = (size_t) (kOut / 32) * 34, wpart_row = wout_row / 2;
        std::vector<uint8_t> wout_h((size_t) E * wout_row);
        for (size_t i = 0; i < wout_h.size(); ++i) wout_h[i] = (uint8_t) ((i * 37 + 13) & 0xFF);
        for (int r = 0; r < E; ++r)
            for (int b = 0; b < kOut / 32; ++b) {
                const uint16_t d = 0x3400u;
                std::memcpy(&wout_h[(size_t) r * wout_row + b * 34], &d, 2);
            }
        std::vector<uint8_t> wp0((size_t) E * wpart_row), wp1((size_t) E * wpart_row);
        for (int r = 0; r < E; ++r) {
            std::memcpy(&wp0[(size_t) r * wpart_row], &wout_h[(size_t) r * wout_row], wpart_row);
            std::memcpy(&wp1[(size_t) r * wpart_row], &wout_h[(size_t) r * wout_row + wpart_row], wpart_row);
        }
        uint8_t *d_wout = dev(wout_h), *d_wp0 = dev(wp0), *d_wp1 = dev(wp1);
        void *xq_all = zeros<uint8_t>(mmq::q8_bytes(Rs, kOut));
        void *xq0 = zeros<uint8_t>(mmq::q8_bytes(Rs, kOut / 2));
        void *xq1 = zeros<uint8_t>(mmq::q8_bytes(Rs, kOut / 2));
        float *o_all = zeros<float>((size_t) Rs * E), *o0 = zeros<float>((size_t) Rs * E), *o1 = zeros<float>((size_t) Rs * E);
        attn_gate_q8_1_prompt(d_att, d_yq, kProjQ, Rs, xq_all, S, 0, kKvHeads);
        attn_gate_q8_1_prompt(d_att, d_yq, kProjQ, Rs, xq0, S, 0, kKvHeads / 2);
        attn_gate_q8_1_prompt(d_att, d_yq, kProjQ, Rs, xq1, S, kKvHeads / 2, kKvHeads / 2);
        auto run_mmq = [&](const uint8_t* w, int nr, int nc, void* xq, float* dst, int ld) {
            mmq::Product p;
            p.w = w; p.type = 8; p.w_rows = nr; p.w_cols = nc;
            p.expert_bytes = mmq::matrix_bytes(8, nr, nc);
            p.n = 1; p.xq = xq; p.bounds = d_b; p.ids = d_id;
            p.total_rows = Rs; p.max_rows = Rs; p.dst = dst; p.ld_dst = ld;
            mmq_ctx.run(p, S);
        };
        run_mmq(d_wout, E, kOut, xq_all, o_all, E);
        run_mmq(d_wp0, E, kOut / 2, xq0, o0, E);
        run_mmq(d_wp1, E, kOut / 2, xq1, o1, E);
        cudaStreamSynchronize(S);
        const std::vector<float> ha = host(o_all, (size_t) Rs * E);
        const std::vector<float> h0 = host(o0, (size_t) Rs * E), h1 = host(o1, (size_t) Rs * E);
        std::vector<float> hsum(ha.size());
        for (size_t i = 0; i < ha.size(); ++i) hsum[i] = h0[i] + h1[i];
        report("P1.1 attn_gate+out_part halves vs whole", hsum, ha, 1e-5);

        cudaFree(d_id); cudaFree(d_b); cudaFree(d_att); cudaFree(d_yq);
        cudaFree(d_wout); cudaFree(d_wp0); cudaFree(d_wp1);
        cudaFree(xq_all); cudaFree(xq0); cudaFree(xq1);
        cudaFree(o_all); cudaFree(o0); cudaFree(o1);
    }

    cudaFree(do0); cudaFree(do1); cudaFree(dw0); cudaFree(dw1);
    cudaFree(l0); cudaFree(p0); cudaFree(l1); cudaFree(p1);
    cudaFree(s0); cudaFree(sp0); cudaFree(s1); cudaFree(sp1);
    cudaFree(sum01); cudaFree(sum10); cudaFree(srcA); cudaFree(srcB);
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    cudaStreamCreate(&S);
    test_p2p_f16_symmetric();
    test_dense();
    test_attention_prompt();
    test_attention_prompt_split();
    test_router();
    test_sort();
    test_swiglu();
    test_experts(40);
    test_experts(8);
    test_proj_ranges();
    std::printf("inkling2_prompt_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
