// tests/kernels/gqa_attn_parity.cpp - gqa_window_attn (granite/kernels/gqa_attn.hpp) and attn_qk_prepare (dense_ops.hpp)
// against a CPU reference in double precision: the queries and keys at 24 query heads, 4 KV heads, 256 wide, 64 rotated
// dims, interleaved M-RoPE sections 11/11/10, unscaled and under YaRN; the attention at head widths 128 and 256.
//
// Checks: each kernel's max absolute and relative error to the reference; a row's output is bitwise the same whatever the
// window's width or the row's place in it; an int8 cache gives the bits of the fp16 one that holds its values; the
// attention's bits against frozen hashes.  Exit 77 without a GPU.  Prints one line per check and a microbench line.
#include "granite/kernels/dense_ops.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/kernels/gqa_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int NH = 24, NKV = 4, HD = 256, ROT = 64;
constexpr double kPi = 3.14159265358979323846;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T> T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return (T*) p;
}

float h2f(uint16_t h) { return granite::kernels::f32_from_f16(h); }

struct Err {
    double abs = 0, rel = 0;
    void add(double got, double want) {
        abs = std::max(abs, std::fabs(got - want));
        rel = std::max(rel, std::fabs(got - want) / std::max(std::fabs(want), 1e-2));
    }
};

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;

    // ---- attn_qk_prepare: q/k norm, partial rope with M-RoPE axes, cache write; unscaled, then under YaRN x2 past the
    // trained 262,144 against transformers' YaRN (_compute_yarn_parameters: the frequency blend by pair index, cos and sin
    // times 0.1 ln(factor) + 1), the angle rounded as the kernel takes it (fp32 position times fp32 frequency); then
    // heads that are not rotated
    for (const int mode : {0, 1, 2}) {
        const bool yarn = mode == 1;
        const int rot = mode == 2 ? 0 : ROT;
        const char* tag = yarn ? " (YaRN x2)" : rot ? "" : " (not rotated)";
        const int T = 3;
        std::vector<float> qf((size_t) T * NH * 2 * HD), k((size_t) T * NKV * HD), v(k.size()), qn(HD), kn(HD);
        for (auto& x : qf) x = nd(rng);
        for (auto& x : k) x = nd(rng);
        for (auto& x : v) x = nd(rng);
        for (auto& x : qn) x = 1.0f + 0.1f * nd(rng);
        for (auto& x : kn) x = 1.0f + 0.1f * nd(rng);
        std::vector<int32_t> pos = {5, 5, 5, 6, 9, 11, 7, 7, 7};   // a text row, an image row (t, h, w), a text row
        if (yarn) pos = {300001, 300001, 300001, 400000, 400003, 400005, 524287, 524287, 524287};
        granite::kernels::RopeSpec rope;
        rope.rot = rot;
        rope.theta = 1e7f;
        for (int i = 0; i < rot / 2; ++i) rope.axis[i] = (int8_t) (i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0);
        const double factor = 2.0, orig = 262144.0, base = 1e7;
        std::vector<double> inv_freq(ROT / 2);
        double mscale = 1.0;
        for (int i = 0; i < ROT / 2; ++i) inv_freq[(size_t) i] = std::pow(base, -2.0 * i / ROT);
        if (yarn) {
            rope.scaling.type = granite::kernels::RopeScalingType::YaRN;
            rope.scaling.factor = factor;
            rope.scaling.orig_ctx = orig;
            rope.scaling.freq_base = base;
            rope.scaling.ext_factor = 1.0;
            // transformers: find_correction_range(beta_fast 32, beta_slow 1, dim, base, orig) with truncation, a linear
            // ramp over dim / 2 pairs, inv = interp (1 - extrap_factor) + extrap extrap_factor, extrap_factor = 1 - ramp
            const auto corr = [&](double rot) { return ROT * std::log(orig / (rot * 2 * kPi)) / (2 * std::log(base)); };
            const double lo = std::max(0.0, std::floor(corr(32))), hi0 = std::min((double) ROT - 1, std::ceil(corr(1)));
            const double hi = lo == hi0 ? hi0 + 0.001 : hi0;
            for (int i = 0; i < ROT / 2; ++i) {
                const double ramp = std::min(1.0, std::max(0.0, (i - lo) / (hi - lo)));
                const double ex = 1.0 - ramp, extrap = inv_freq[(size_t) i];
                inv_freq[(size_t) i] = extrap / factor * (1.0 - ex) + extrap * ex;
            }
            mscale = 0.1 * std::log(factor) + 1.0;
        }
        float *d_qf = dev<float>(qf.size()), *d_k = dev<float>(k.size()), *d_v = dev<float>(v.size()), *d_qn = dev<float>(HD),
              *d_kn = dev<float>(HD), *d_qo = dev<float>((size_t) T * NH * HD);
        int32_t* d_pos = dev<int32_t>(pos.size());
        const int64_t cell0 = 10;
        uint16_t *d_kc = dev<uint16_t>((size_t) (cell0 + T) * NKV * HD), *d_vc = dev<uint16_t>((size_t) (cell0 + T) * NKV * HD);
        ck(cudaMemcpy(d_qf, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_v, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_qn, qn.data(), HD * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_kn, kn.data(), HD * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice), "copy");
        granite::kernels::attn_qk_prepare(d_qf, d_k, d_v, d_qn, d_kn, 1e-6f, rope, d_pos, T, NH, NKV, d_qo, d_kc, d_vc, cell0, nullptr);
        std::vector<float> qo((size_t) T * NH * HD);
        std::vector<uint16_t> kc((size_t) (cell0 + T) * NKV * HD);
        ck(cudaMemcpy(qo.data(), d_qo, qo.size() * 4, cudaMemcpyDeviceToHost), "copy");
        ck(cudaMemcpy(kc.data(), d_kc, kc.size() * 2, cudaMemcpyDeviceToHost), "copy");
        {   // the same rows as parts of wider rows (in_ld): the same bits
            const size_t q_row = (size_t) NH * 2 * HD, kv_row = (size_t) NKV * HD, ld = q_row + 2 * kv_row + 7;
            std::vector<float> wide((size_t) T * ld, 1e9f);
            for (int t = 0; t < T; ++t) {
                std::copy_n(&qf[(size_t) t * q_row], q_row, &wide[(size_t) t * ld]);
                std::copy_n(&k[(size_t) t * kv_row], kv_row, &wide[(size_t) t * ld + q_row]);
                std::copy_n(&v[(size_t) t * kv_row], kv_row, &wide[(size_t) t * ld + q_row + kv_row]);
            }
            float *d_w = dev<float>(wide.size()), *d_qo2 = dev<float>(qo.size());
            uint16_t *d_kc2 = dev<uint16_t>(kc.size()), *d_vc2 = dev<uint16_t>(kc.size());
            ck(cudaMemcpy(d_w, wide.data(), wide.size() * 4, cudaMemcpyHostToDevice), "copy");
            granite::kernels::attn_qk_prepare(d_w, d_w + q_row, d_w + q_row + kv_row, d_qn, d_kn, 1e-6f, rope, d_pos, T, NH, NKV,
                                              d_qo2, d_kc2, d_vc2, cell0, nullptr, 256, true, 0, nullptr, {}, (int64_t) ld);
            std::vector<float> qo2(qo.size());
            std::vector<uint16_t> vc(kc.size()), kc2(kc.size()), vc2(kc.size());
            ck(cudaMemcpy(qo2.data(), d_qo2, qo2.size() * 4, cudaMemcpyDeviceToHost), "copy");
            ck(cudaMemcpy(vc.data(), d_vc, vc.size() * 2, cudaMemcpyDeviceToHost), "copy");
            ck(cudaMemcpy(kc2.data(), d_kc2, kc2.size() * 2, cudaMemcpyDeviceToHost), "copy");
            ck(cudaMemcpy(vc2.data(), d_vc2, vc2.size() * 2, cudaMemcpyDeviceToHost), "copy");
            const size_t c0 = (size_t) cell0 * NKV * HD, cells = (size_t) T * NKV * HD * 2;
            const bool same = std::memcmp(qo.data(), qo2.data(), qo.size() * 4) == 0 &&
                              std::memcmp(&kc[c0], &kc2[c0], cells) == 0 && std::memcmp(&vc[c0], &vc2[c0], cells) == 0;
            std::printf("attn_qk_prepare%s over parts of wider rows: %s\n", tag, same ? "the same bits" : "FAIL");
            if (!same) ++fails;
        }
        Err eq, ek;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < NH + NKV; ++j) {
                const bool isq = j < NH;
                const float* x = isq ? &qf[((size_t) t * NH + j) * 2 * HD] : &k[((size_t) t * NKV + (j - NH)) * HD];
                const float* w = isq ? qn.data() : kn.data();
                double ss = 0;
                for (int i = 0; i < HD; ++i) ss += (double) x[i] * x[i];
                const double inv = 1.0 / std::sqrt(ss / HD + 1e-6);
                std::vector<double> y(HD);
                for (int i = 0; i < HD; ++i) y[(size_t) i] = x[i] * inv * w[i];
                std::vector<double> r = y;
                for (int i = 0; i < rot / 2; ++i) {
                    const int32_t p = pos[(size_t) t * 3 + rope.axis[i]];
                    const double f = yarn ? (double) ((float) p * (float) inv_freq[(size_t) i]) : inv_freq[(size_t) i] * p;
                    const double c = std::cos(f) * mscale, sn = std::sin(f) * mscale;
                    r[(size_t) i] = y[(size_t) i] * c - y[(size_t) i + rot / 2] * sn;
                    r[(size_t) i + rot / 2] = y[(size_t) i + rot / 2] * c + y[(size_t) i] * sn;
                }
                for (int i = 0; i < HD; ++i) {
                    if (isq) eq.add(qo[((size_t) t * NH + j) * HD + i], r[(size_t) i]);
                    else ek.add(h2f(kc[(((size_t) cell0 + t) * NKV + (j - NH)) * HD + i]), r[(size_t) i]);
                }
            }
        std::printf("attn_qk_prepare%s: q max abs %.3g rel %.3g; k (fp16 cache) max abs %.3g rel %.3g\n", tag, eq.abs, eq.rel,
                    ek.abs, ek.rel);
        if (eq.abs > 1e-3 || ek.rel > 2e-3) ++fails;
    }

    // ---- the attention's bits are frozen: random fp16 and int8 caches, causal windows from cell 0, many (pos0, T); and a row's
    // bits are its own at any width and place.
    // The hashes below are the sm_86 build's (nvcc's code for 8.6 rounds differently from 12.0's, where they were first frozen);
    // a change that must not move a bit leaves them as they are.
    {
        std::mt19937 hr(99);
        std::normal_distribution<float> hn(0.f, 1.f);
        const int64_t cap = 4096;
        const size_t n = (size_t) cap * NKV * HD;
        std::vector<uint16_t> hk(n), hv(n);
        for (size_t i = 0; i < n; ++i) {
            hk[i] = granite::kernels::f16_from_f32(hn(hr));
            hv[i] = granite::kernels::f16_from_f32(hn(hr));
        }
        std::vector<int8_t> k8(n), v8(n);
        std::vector<uint16_t> ks(n / 64), vs(n / 64);
        const auto quant = [&](const std::vector<uint16_t>& src, std::vector<int8_t>& q8v, std::vector<uint16_t>& sc) {
            for (size_t g = 0; g < n / 64; ++g) {
                float amax = 0;
                for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(h2f(src[g * 64 + i])));
                sc[g] = granite::kernels::f16_from_f32(amax / 127.0f);
                const float s16 = h2f(sc[g]);
                for (int i = 0; i < 64; ++i) q8v[g * 64 + i] = (int8_t) (s16 > 0 ? std::lrint(h2f(src[g * 64 + i]) / s16) : 0);
            }
        };
        quant(hk, k8, ks);
        quant(hv, v8, vs);
        uint16_t *dk = dev<uint16_t>(n), *dv = dev<uint16_t>(n);
        ck(cudaMemcpy(dk, hk.data(), n * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(dv, hv.data(), n * 2, cudaMemcpyHostToDevice), "copy");
        granite::kernels::KvInt8 c8;
        ck(cudaMalloc(&c8.k, n), "malloc");
        ck(cudaMalloc(&c8.v, n), "malloc");
        ck(cudaMalloc(&c8.ks, ks.size() * 2), "malloc");
        ck(cudaMalloc(&c8.vs, vs.size() * 2), "malloc");
        ck(cudaMemcpy(c8.k, k8.data(), n, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(c8.v, v8.data(), n, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(c8.ks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(c8.vs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice), "copy");
        constexpr int TW2 = granite::kernels::kGqaMaxWindow;
        std::vector<float> hq((size_t) TW2 * NH * HD);
        for (auto& x : hq) x = 2.0f * hn(hr);
        float *dq = dev<float>(hq.size()), *dout = dev<float>(hq.size());
        float* dscr = dev<float>(granite::kernels::gqa_decode_scratch_floats(cap, TW2, NH));
        ck(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "copy");
        std::vector<float> got(hq.size());
        unsigned long long hash[2] = {1469598103934665603ull, 1469598103934665603ull};
        bool own_bits = true;
        const auto fold = [&](unsigned long long& h, size_t floats) {
            ck(cudaMemcpy(got.data(), dout, floats * 4, cudaMemcpyDeviceToHost), "copy");
            for (size_t i = 0; i < floats; ++i) {
                unsigned u;
                std::memcpy(&u, &got[i], 4);
                h = (h ^ u) * 1099511628211ull;
            }
        };
        const int64_t starts[] = {0, 1, 31, 32, 33, 500, 1999, 2047, 3000, 4000};
        for (int cache = 0; cache < 2; ++cache) {
            const uint16_t* kk = cache ? nullptr : dk;
            const uint16_t* vv = cache ? nullptr : dv;
            const granite::kernels::KvInt8 q8 = cache ? c8 : granite::kernels::KvInt8{};
            for (int T : {1, 2, 5, 8, 12, 16})
                for (int64_t p0 : starts) {
                    if (p0 + T > cap) continue;
                    granite::kernels::gqa_window_attn(dq, kk, vv, NH, NKV, HD, p0, T, p0 + T, cap, cap, dscr, cap, dout, nullptr, false,
                                                      q8, true);
                    fold(hash[cache], (size_t) T * NH * HD);
                }
            // the window's 16 rows, then the same rows in windows of 1, 3 and 8 that start at other rows of it
            const auto window = [&](int first, int T) {
                const int64_t p0 = 2000 + first;
                granite::kernels::gqa_window_attn(dq + (size_t) first * NH * HD, kk, vv, NH, NKV, HD, p0, T, p0 + T, cap, cap, dscr, cap, dout,
                                                  nullptr, false, q8, true);
                std::vector<float> h((size_t) T * NH * HD);
                ck(cudaMemcpy(h.data(), dout, h.size() * 4, cudaMemcpyDeviceToHost), "copy");
                return h;
            };
            const std::vector<float> whole = window(0, TW2);
            for (int T : {1, 3, 8})
                for (int first = 0; first + T <= TW2; ++first) {
                    const std::vector<float> h = window(first, T);
                    own_bits = own_bits && std::memcmp(h.data(), &whole[(size_t) first * NH * HD], h.size() * 4) == 0;
                }
        }
        const unsigned long long frozen[2] = {0xec78e5deba2e2dfbull, 0x493718b7e4c861d4ull};
        const bool frozen_ok = hash[0] == frozen[0] && hash[1] == frozen[1];
        std::printf("gqa_window_attn hashes: %016llx %016llx, against the frozen ones: %s\n", hash[0], hash[1],
                    frozen_ok ? "identical" : "DIFFERENT");
        std::printf("gqa_window_attn: a row's bits at any width and place: %s\n", own_bits ? "the same" : "DIFFERENT");
        if (!frozen_ok || !own_bits) ++fails;
        // a drafter's block: 8 rows over 2,048 cells
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "event");
        ck(cudaEventCreate(&b), "event");
        for (int cache = 0; cache < 2; ++cache) {
            const auto run = [&] {
                granite::kernels::gqa_window_attn(dq, cache ? nullptr : dk, cache ? nullptr : dv, NH, NKV, HD, 3000, 8, 3008, 2048, cap, dscr,
                                                  2048 + 8, dout, nullptr, false, cache ? c8 : granite::kernels::KvInt8{});
            };
            for (int i = 0; i < 20; ++i) run();
            ck(cudaEventRecord(a), "event");
            for (int i = 0; i < 500; ++i) run();
            ck(cudaEventRecord(b), "event");
            ck(cudaEventSynchronize(b), "event");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, a, b), "event");
            const double bytes = 2056.0 * NKV * HD * 2 * (cache ? 1 + 2.0 / 64 : 2);
            std::printf("bench: gqa_window_attn, 8 rows over 2048 %s cells: %.1f us (%.0f GB/s of the cache)\n", cache ? "int8" : "fp16",
                        ms * 2, bytes / (ms * 2e-6) / 1e9);
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        cudaFree(dk); cudaFree(dv); cudaFree(c8.k); cudaFree(c8.v); cudaFree(c8.ks); cudaFree(c8.vs);
        cudaFree(dq); cudaFree(dout); cudaFree(dscr);
    }
    // ---- gqa_window_attn (hd=128 & hd=256, block=true/false, causal, wrap-around cap, KvInt8 g64) vs dequantized FP16 reference
    for (const int WHD : {128, 256}) {
        constexpr int WNH = 24, WNKV = 8, WT = 8;
        const int64_t cap = 1024;
        std::mt19937 wr(99 + WHD);
        std::normal_distribution<float> wn(0.0f, 0.5f);
        const size_t n = (size_t) cap * WNKV * WHD;
        std::vector<uint16_t> hk(n), hv(n), kd(n), vd(n);
        for (size_t i = 0; i < n; ++i) {
            hk[i] = granite::kernels::f16_from_f32(wn(wr));
            hv[i] = granite::kernels::f16_from_f32(wn(wr));
        }
        std::vector<int8_t> k8(n), v8(n);
        std::vector<uint16_t> ks(n / 64), vs(n / 64);
        auto quant = [&](const std::vector<uint16_t>& src, std::vector<int8_t>& qv, std::vector<uint16_t>& sc,
                         std::vector<uint16_t>& deq) {
            for (size_t g = 0; g < n / 64; ++g) {
                float amax = 0.0f;
                for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(h2f(src[g * 64 + i])));
                const uint16_t h = granite::kernels::f16_from_f32(amax / 127.0f);
                const float s16 = h2f(h);
                sc[g] = h;
                for (int i = 0; i < 64; ++i) {
                    const float c = s16 > 0 ? std::rint(h2f(src[g * 64 + i]) / s16) : 0.0f;
                    qv[g * 64 + i] = (int8_t) std::max(-127.0f, std::min(127.0f, c));
                    deq[g * 64 + i] = granite::kernels::f16_from_f32((float) qv[g * 64 + i] * s16);
                }
            }
        };
        quant(hk, k8, ks, kd);
        quant(hv, v8, vs, vd);
        uint16_t *dk = dev<uint16_t>(n), *dv = dev<uint16_t>(n);
        ck(cudaMemcpy(dk, kd.data(), n * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(dv, vd.data(), n * 2, cudaMemcpyHostToDevice), "copy");
        granite::kernels::KvInt8 q8;
        ck(cudaMalloc(&q8.k, n), "malloc");
        ck(cudaMalloc(&q8.v, n), "malloc");
        ck(cudaMalloc(&q8.ks, ks.size() * 2), "malloc");
        ck(cudaMalloc(&q8.vs, vs.size() * 2), "malloc");
        ck(cudaMemcpy(q8.k, k8.data(), n, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(q8.v, v8.data(), n, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(q8.ks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(q8.vs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice), "copy");
        std::vector<float> hq((size_t) WT * WNH * WHD);
        for (auto& x : hq) x = wn(wr);
        float *dq = dev<float>(hq.size()), *out_f16 = dev<float>(hq.size()), *out_i8 = dev<float>(hq.size());
        float* dscr = dev<float>(granite::kernels::gqa_decode_scratch_floats(cap, WT, WNH, WHD));
        ck(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "copy");
        // no wrap (pos0=700), the cap crossed (pos0=1020, hi=1028), and caches that hold less than the window before the rows
        struct At { int64_t from, pos0; };
        for (const auto [from, pos0] : {At{0, 700}, At{0, 1020}, At{0, 5}, At{699, 700}, At{690, 700}, At{1010, 1020}}) {
            const int64_t hi = pos0 + WT, win = 512;
            for (const int mode : {0, 1, 2}) {   // the row's own window, the block's shared one, causal
                const bool blk = mode == 1, causal = mode == 2;
                granite::kernels::gqa_window_attn(dq, dk, dv, WNH, WNKV, WHD, pos0, WT, hi, win, cap, dscr, cap, out_f16, nullptr, blk, {},
                                                  causal, from);
                granite::kernels::gqa_window_attn(dq, nullptr, nullptr, WNH, WNKV, WHD, pos0, WT, hi, win, cap, dscr, cap, out_i8, nullptr, blk,
                                                  q8, causal, from);
                std::vector<float> hf16(hq.size()), hi8(hq.size());
                ck(cudaMemcpy(hf16.data(), out_f16, hq.size() * 4, cudaMemcpyDeviceToHost), "copy");
                ck(cudaMemcpy(hi8.data(), out_i8, hq.size() * 4, cudaMemcpyDeviceToHost), "copy");
                const bool exact = std::memcmp(hf16.data(), hi8.data(), hq.size() * 4) == 0;
                Err ew;
                for (size_t i = 0; i < hq.size(); ++i) ew.add(hi8[i], hf16[i]);
                std::printf("gqa_window_attn (hd=%d from=%lld pos0=%lld blk=%d causal=%d KvInt8 vs dequant fp16): bitwise %s, max abs %.3g\n",
                            WHD, (long long) from, (long long) pos0, (int) blk, (int) causal, exact ? "yes" : "NO", ew.abs);
                if (!exact) ++fails;
                if (pos0 != 700 || from > 0) {
                    // Explicit CPU double reference indexing absolute_position % cap directly.
                    const double scale = 1.0 / std::sqrt((double) WHD);
                    const int wg = WNH / WNKV;
                    Err ecpu;
                    for (int t = 0; t < WT; ++t) {
                        const int64_t lo_t = std::max(from, pos0 + (blk ? 0 : t) - win + 1);
                        const int64_t hi_t = causal ? pos0 + t + 1 : hi;
                        for (int h = 0; h < WNH; ++h) {
                            const int kv = h / wg;
                            std::vector<double> sc((size_t) (hi_t - lo_t));
                            double mx = -1e30;
                            for (int64_t p = lo_t; p < hi_t; ++p) {
                                const int64_t ce = p % cap;
                                double dot = 0.0;
                                for (int d = 0; d < WHD; ++d)
                                    dot += (double) hq[((size_t) t * WNH + h) * WHD + d] *
                                           (double) h2f(kd[((size_t) ce * WNKV + kv) * WHD + d]);
                                sc[(size_t) (p - lo_t)] = dot * scale;
                                mx = std::max(mx, sc[(size_t) (p - lo_t)]);
                            }
                            double den = 0.0;
                            for (double& x : sc) { x = std::exp(x - mx); den += x; }
                            for (int d = 0; d < WHD; ++d) {
                                double acc = 0.0;
                                for (int64_t p = lo_t; p < hi_t; ++p) {
                                    const int64_t ce = p % cap;
                                    acc += sc[(size_t) (p - lo_t)] * (double) h2f(vd[((size_t) ce * WNKV + kv) * WHD + d]);
                                }
                                ecpu.add(hi8[((size_t) t * WNH + h) * WHD + d], acc / den);
                            }
                        }
                    }
                    std::printf("  CPU double ref (hd=%d blk=%d causal=%d): max abs %.3g rel %.3g\n", WHD, (int) blk, (int) causal,
                                ecpu.abs, ecpu.rel);
                    if (ecpu.abs > 2e-3) ++fails;
                }
            }
        }
        cudaFree(dk); cudaFree(dv); cudaFree(q8.k); cudaFree(q8.v); cudaFree(q8.ks); cudaFree(q8.vs);
        cudaFree(dq); cudaFree(out_f16); cudaFree(out_i8); cudaFree(dscr);
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
