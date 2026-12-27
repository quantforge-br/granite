// src/models/mistral5/kernels/kernels_parity.cpp - GPU parity of the Mistral 5 kernels (granite/models/mistral5/kernels.hpp)
// against FP64 host references, the row-independence every kernel promises (a row's bits the same whether it runs alone,
// in a window or in a chunk), and one microbench line each for the kernels a prompt chunk spends its time in:
//   1. the token table in two parts; the wide residual: stream_step (write, reads, their BF16 rounding); the glue: relu2,
//      latent_sum, mtp_concat
//   2. the DeltaProduct: gdp_conv, gdp_prep and gdp_scan (one call against row by row, bitwise),
//      gdp_gate_norm
//   3. the sparse MQA: kv_store (FP8, int8) and sdsa_attend over the stored rows; idx_prepare, idx_scores, idx_topk, rows
//      and keys that are not finite among the others
//   4. the vision glue: v_qkv_rope, v_softmax_bf16, v_unfold2, v_swiglu
//      the drafter's steps: draft_conv_in, draft_conv_out, draft_swiglu, draft_attn, draft_screen, draft_pick
//   5. the MXFP8 and BF16 products against the host, and MXFP6 rows against int8 activations against the host's exact sums:
//      a column alone against the same column among others and a row range against the whole matrix (bitwise), the output
//      stride
//   6. the routed experts: their choice (router_select) against the host, a row of NaN scores among the others; their plan
//      (moe_plan) of a window and of a chunk against the host; a window's router_select, i8_rows and moe_plan in one launch
//      (route_rows) against the three, bitwise; expert_rows against the rows ggml dequantizes, in every
//      format, an entry alone against the same entry in its group (bitwise)
#include "granite/models/mistral5/kernels.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/kernels/pair_sum.hpp"
#include "granite/kernels/router.hpp"
#include "granite/kernels/row_norm.hpp"

#include "granite/ggml/ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace granite::models::mistral5;

int g_fail = 0;
bool benchmarks = true;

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
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// The largest |got - ref| / (|ref| + floor) over the values.
double rel_err(const std::vector<float>& got, const std::vector<double>& ref, double floor) {
    double m = 0;
    for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + floor));
    return m;
}

float bf16_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&x, &u, 4);
    return x;
}

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

float e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (float) (s ? -v : v);
}
float bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class F>
double time_us(F&& f, int reps = 20) {
    if (!benchmarks) return NAN;
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

I8Rows i8_room(int rows, int width) {
    return {zeros<uint32_t>((size_t) rows * width / 4), zeros<float>((size_t) rows * width / 128)};
}
bool same_i8(const I8Rows& a, const I8Rows& b, int rows, int width) {
    const size_t n = (size_t) rows * width;
    return host(a.q, n / 4) == host(b.q, n / 4) && host(a.s, n / 128) == host(b.s, n / 128);
}

// Values as the words an exchange sends: two FP16 values' bits complemented, never the empty word.
std::vector<uint32_t> ll_words(const std::vector<float>& v) {
    const auto bits = [](float f) { return (uint32_t) static_cast<__half_raw>(__float2half(f)).x; };
    std::vector<uint32_t> w(v.size() / 2);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint32_t b = bits(v[2 * i]) | bits(v[2 * i + 1]) << 16;
        w[i] = b != 0xffffffffu ? ~b : 1u;
    }
    return w;
}

std::vector<uint16_t> halves(const std::vector<float>& v) {
    std::vector<uint16_t> h(v.size());
    for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<__half_raw>(__float2half(v[i])).x;
    return h;
}

// ---- 1. the wide residual and the glue -------------------------------------------------------------------------------
void test_norm_bf16() {
    namespace bk = granite::kernels;
    constexpr float eps = 1e-5f;
    cudaStream_t st;
    cudaStreamCreate(&st);
    for (int n : {4, 768, 3072, 8192}) {
        constexpr int rows = 17;
        auto x = rnd(n * rows, -3.f, 3.f, 501);
        auto w = rnd(n + 1, 0.5f, 1.5f, 502);
        std::fill_n(x.begin(), n, 0.f);
        auto* input = dev(x);
        auto* weights = dev(w);
        auto* tmp = zeros<float>(x.size());
        auto *q = zeros<uint16_t>(x.size()), *ref = zeros<uint16_t>(x.size()), *one = zeros<uint16_t>(n);
        auto unfused = [&](int count) {
            bk::rms_norm_rows(input, weights + 1, count, n, eps, tmp, st);
            bf16_rows(tmp, ref, n * count, st);
        };
        auto fused = [&](int count) { bk::rms_norm_bf16(input, weights + 1, count, n, eps, q, st); };
        unfused(rows);
        fused(rows);
        bk::rms_norm_bf16(input + n, weights + 1, 1, n, eps, one, st);
        cudaStreamSynchronize(st);
        const auto y = host(q, x.size()), single = host(one, n);
        expect(y == host(ref, x.size()), "rms_norm_bf16 matches normalized then converted rows");
        expect(std::equal(single.begin(), single.end(), y.begin() + n), "rms_norm_bf16 row independence");
        double worst = 0, peak = 0;
        for (int r = 0; r < rows; ++r) {
            double ss = 0;
            for (int i = r * n; i < (r + 1) * n; ++i) ss += double(x[i]) * x[i];
            const double norm = 1.0 / std::sqrt(ss / n + eps);
            for (int i = r * n; i < (r + 1) * n; ++i) {
                const double z = double(x[i]) * norm * w[i % n + 1];
                worst = std::max(worst, std::abs(z - bf16(y[i])));
                peak = std::max(peak, std::abs(z));
            }
        }
        std::printf("rms_norm_bf16 n=%d: max abs %.8g, relative to peak %.8g\n", n, worst, worst / peak);
        expect(worst < 0.004 * peak, "rms_norm_bf16 against the host");
        if (benchmarks && n == 768) {
            for (int t = 0; t < 3; ++t) {
                double separate = time_us([&] { unfused(1); }, 2048);
                double together = time_us([&] { fused(1); }, 2048);
                std::printf("bench rms_norm_bf16 n=768: separate %.3f us, fused %.3f us, %.2f GB/s\n",
                            separate, together, 10.0 * n / together / 1e3);
            }
        }
        cudaFree(input);
        cudaFree(weights);
        cudaFree(tmp);
        cudaFree(q);
        cudaFree(ref);
        cudaFree(one);
    }
    cudaStreamDestroy(st);
}

// Rows of a token table in two parts, one in another memory: each token's row, on either side of the split.
void test_token_table() {
    const int W = 3072, V = 64, split = 24;
    const auto x = rnd((size_t) V * W, -2, 2, 11);
    std::vector<uint16_t> rows(x.size());
    for (size_t i = 0; i < x.size(); ++i) rows[i] = (uint16_t) (std::bit_cast<uint32_t>(x[i]) >> 16);
    TokenTable table;
    uint16_t* far = nullptr;
    cudaMallocHost(&far, (size_t) (V - split) * W * 2);
    std::copy(rows.begin() + split * W, rows.end(), far);
    table.part[0] = dev(std::vector<uint16_t>(rows.begin(), rows.begin() + split * W));
    table.part[1] = far;
    table.split = split;
    const std::vector<int32_t> tokens = {0, split - 1, split, V - 1, 5, split, 40};
    const int n = (int) tokens.size();
    int32_t* const d_tokens = dev(tokens);
    float *one = zeros<float>((size_t) n * W), *three = zeros<float>((size_t) n * kStreams * W);
    embed_rows(table, d_tokens, n, W, one, nullptr);
    embed_streams(table, d_tokens, n, W, three, nullptr);
    const auto a = host(one, (size_t) n * W), b = host(three, (size_t) n * kStreams * W);
    bool same = true;
    for (int r = 0; r < n; ++r)
        for (int i = 0; i < W; ++i) {
            const float v = bf16(rows[(size_t) tokens[r] * W + i]);
            same = same && a[(size_t) r * W + i] == v;
            for (int k = 0; k < kStreams; ++k) same = same && b[((size_t) r * kStreams + k) * W + i] == v;
        }
    expect(same, "a token table in two parts: every token's own row");
    cudaFreeHost(far);
    for (void* p : {(void*) table.part[0], (void*) d_tokens, (void*) one, (void*) three}) cudaFree(p);
}

void test_residual() {
    const int R = 5, W = 3072;
    const float eps = 1e-5f, mf = 0.1f;
    auto st = rnd((size_t) R * kStreams * W, -2, 2, 1), lg = rnd(kStreams, -2, 2, 2), w = rnd(W, 0.5f, 1.5f, 3);
    auto up = rnd((size_t) R * W, -1, 1, 4), wl = rnd(kStreams, -1, 1, 5), rl = rnd(kStreams, -1, 1, 6);
    float *d_st = dev(st), *d_lg = dev(lg), *d_w = dev(w), *d_up = dev(up), *d_wl = dev(wl), *d_rl = dev(rl);
    auto up2 = rnd((size_t) R * W, -1, 1, 11), lg2 = rnd(kStreams, -2, 2, 12), w2 = rnd(W, 0.5f, 1.5f, 13);
    float *d_up2 = dev(up2), *d_lg2 = dev(lg2), *d_w2 = dev(w2);
    float *d_out = zeros<float>((size_t) R * W), *d_out2 = zeros<float>((size_t) R * W);
    const size_t qb = (size_t) R * W;
    uint16_t *d_q = zeros<uint16_t>(qb), *d_qref = zeros<uint16_t>(qb);
    // the write of update + update2, then two reads (the second with its BF16 rounding)
    StreamRead rd[2];
    rd[0].logit = d_lg, rd[0].norm = d_w, rd[0].out = d_out;
    const I8Rows d_i = i8_room(R, W), d_iref = i8_room(R, W);
    rd[1].logit = d_lg2, rd[1].norm = d_w2, rd[1].out = d_out2, rd[1].out_b = d_q, rd[1].out_i = d_i;
    stream_step(d_st, d_up, d_up2, d_wl, d_rl, mf, rd, 2, eps, R, W, nullptr);
    std::vector<double> rs(st.size());
    for (int r = 0; r < R; ++r)
        for (int s = 0; s < kStreams; ++s)
            for (int i = 0; i < W; ++i) {
                const size_t at = ((size_t) r * kStreams + s) * W + i;
                rs[at] = st[at] * (1 - mf * sig(-rl[s])) + 2 * sig(wl[s]) * ((double) up[(size_t) r * W + i] + up2[(size_t) r * W + i]);
            }
    const auto st_got = host(d_st, rs.size());
    std::printf("stream_step write: %.2e of FP64\n", rel_err(st_got, rs, 1e-2));
    expect(rel_err(st_got, rs, 1e-2) < 3e-5, "stream_step write");   // update + update2 rounds once more
    const auto read_ref = [&](const std::vector<float>& lgv, const std::vector<float>& wv) {
        std::vector<double> ref((size_t) R * W);
        for (int r = 0; r < R; ++r) {
            double ss = 0;
            for (int i = 0; i < W; ++i) {
                double v = 0;
                for (int s = 0; s < kStreams; ++s) v += sig(lgv[s]) * rs[((size_t) r * kStreams + s) * W + i];
                ref[(size_t) r * W + i] = v;
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / W + eps);
            for (int i = 0; i < W; ++i) ref[(size_t) r * W + i] *= inv * wv[i];
        }
        return ref;
    };
    expect(rel_err(host(d_out, (size_t) R * W), read_ref(lg, w), 1e-2) < 1e-4, "stream_step read 0");
    expect(rel_err(host(d_out2, (size_t) R * W), read_ref(lg2, w2), 1e-2) < 1e-4, "stream_step read 1");
    bf16_rows(d_out2, d_qref, (int64_t) qb, nullptr);
    expect(host(d_q, qb) == host(d_qref, qb), "stream_step: a read's BF16 rounding is bf16_rows' bits");
    i8_rows(d_out2, d_iref, R, W, nullptr);
    expect(same_i8(d_i, d_iref, R, W), "stream_step: a read as int8 is i8_rows' bits");
    {   // the rounding alone: the same bits
        StreamRead only = rd[1];
        only.out = nullptr, only.out_b = d_qref, only.out_i = {};
        stream_step(d_st, nullptr, nullptr, nullptr, nullptr, mf, &only, 1, eps, R, W, nullptr);
        expect(host(d_q, qb) == host(d_qref, qb), "stream_step: a read's BF16 rounding alone");
    }
    // a read alone (no write) of one row from the written streams: the same bits as in the call
    float* d_o1 = zeros<float>(W);
    StreamRead one = rd[0];
    one.out = d_o1;
    stream_step(d_st + (size_t) 3 * kStreams * W, nullptr, nullptr, nullptr, nullptr, mf, &one, 1, eps, 1, W, nullptr);
    const auto o_all = host(d_out, (size_t) R * W), o_one = host(d_o1, W);
    expect(std::equal(o_one.begin(), o_one.end(), o_all.begin() + (size_t) 3 * W), "stream_step: a row alone is bitwise the call");
    std::printf("bench stream_step write + 2 reads + BF16, 1 row: %.1f us\n",
                time_us([&] { stream_step(d_st, d_up, d_up2, d_wl, d_rl, mf, rd, 2, eps, 1, W, nullptr); }));

    {   // the residual edit: each update less its part along three directions, times their strengths
        auto ed = rnd((size_t) 3 * W + 3, -0.03f, 0.03f, 21);
        ed[(size_t) 3 * W] = 0.75f, ed[(size_t) 3 * W + 1] = 1.0f, ed[(size_t) 3 * W + 2] = 1.15f;
        float *d_ed = dev(ed), *e_st = dev(st), *e_st2 = dev(st);
        stream_step(e_st, d_up, d_up2, d_wl, d_rl, mf, nullptr, 0, eps, R, W, nullptr, d_ed);
        std::vector<double> re(st.size());
        for (int r = 0; r < R; ++r) {
            double dot[2][3] = {};
            for (int j = 0; j < 3; ++j)
                for (int i = 0; i < W; ++i) {
                    dot[0][j] += (double) up[(size_t) r * W + i] * ed[(size_t) j * W + i];
                    dot[1][j] += (double) up2[(size_t) r * W + i] * ed[(size_t) j * W + i];
                }
            for (int i = 0; i < W; ++i) {
                double u = (double) up[(size_t) r * W + i] + up2[(size_t) r * W + i];
                for (int j = 0; j < 3; ++j) u -= ed[(size_t) j * W + i] * ed[(size_t) 3 * W + j] * (dot[0][j] + dot[1][j]);
                for (int s = 0; s < kStreams; ++s) {
                    const size_t at = ((size_t) r * kStreams + s) * W + i;
                    re[at] = st[at] * (1 - mf * sig(-rl[s])) + 2 * sig(wl[s]) * u;
                }
            }
        }
        const auto e_got = host(e_st, re.size());
        std::printf("stream_step edit: %.2e of FP64\n", rel_err(e_got, re, 1e-2));
        expect(rel_err(e_got, re, 1e-2) < 3e-5, "stream_step edit");
        bool same = true;
        for (int t = 0; t < 200 && same; ++t) {   // the same bits every time
            cudaMemcpy(e_st2, st.data(), st.size() * sizeof(float), cudaMemcpyHostToDevice);
            stream_step(e_st2, d_up, d_up2, d_wl, d_rl, mf, nullptr, 0, eps, R, W, nullptr, d_ed);
            same = host(e_st2, re.size()) == e_got;
        }
        expect(same, "stream_step edit: the same bits every time");
        cudaMemcpy(e_st2, st.data(), st.size() * sizeof(float), cudaMemcpyHostToDevice);
        stream_step(e_st2 + (size_t) 3 * kStreams * W, d_up + (size_t) 3 * W, d_up2 + (size_t) 3 * W, d_wl, d_rl, mf, nullptr, 0,
                    eps, 1, W, nullptr, d_ed);
        const auto e_one = host(e_st2 + (size_t) 3 * kStreams * W, (size_t) kStreams * W);
        expect(std::equal(e_one.begin(), e_one.end(), e_got.begin() + (size_t) 3 * kStreams * W),
               "stream_step edit: a row alone is bitwise the call");
        std::printf("bench stream_step write + 2 reads + BF16 with the edit, 1 row: %.1f us\n",
                    time_us([&] { stream_step(e_st, d_up, d_up2, d_wl, d_rl, mf, rd, 2, eps, 1, W, nullptr, d_ed); }));
        for (void* q : {(void*) d_ed, (void*) e_st, (void*) e_st2}) cudaFree(q);
    }

    {   // a prompt chunk's rows (a block a row) are bitwise the rows one launch each (a cluster a row)
        const int RB = 512, WB = 4096;
        auto sb = rnd((size_t) RB * kStreams * WB, -2, 2, 41), ub = rnd((size_t) RB * WB, -1, 1, 42), u2 = rnd((size_t) RB * WB, -1, 1, 43);
        auto nb = rnd(WB, 0.5f, 1.5f, 44), nb2 = rnd(WB, 0.5f, 1.5f, 45);
        float *sa = dev(sb), *sc = dev(sb), *dub = dev(ub), *du2 = dev(u2), *dnb = dev(nb), *dnb2 = dev(nb2);
        float *oa = zeros<float>((size_t) RB * WB), *oa2 = zeros<float>((size_t) RB * WB), *ob = zeros<float>((size_t) RB * WB),
              *ob2 = zeros<float>((size_t) RB * WB);
        const size_t qn = (size_t) RB * WB;
        uint16_t *qa = zeros<uint16_t>(qn), *qb2 = zeros<uint16_t>(qn);
        StreamRead ra[2], rb[2];
        ra[0].logit = d_lg, ra[0].norm = dnb, ra[0].out = oa;
        ra[1].logit = d_lg2, ra[1].norm = dnb2, ra[1].out = oa2, ra[1].out_b = qa;
        rb[0] = ra[0], rb[0].out = ob;
        rb[1] = ra[1], rb[1].out = ob2, rb[1].out_b = qb2;
        stream_step(sa, dub, du2, d_wl, d_rl, mf, ra, 2, eps, RB, WB, nullptr);
        for (int r = 0; r < RB; r += 128) {   // fewer rows than the block path takes
            StreamRead rr[2] = {rb[0], rb[1]};
            rr[0].out = ob + (size_t) r * WB, rr[1].out = ob2 + (size_t) r * WB;
            rr[1].out_b = qb2 + (size_t) r * WB;
            stream_step(sc + (size_t) r * kStreams * WB, dub + (size_t) r * WB, du2 + (size_t) r * WB, d_wl, d_rl, mf, rr, 2, eps, 128, WB, nullptr);
        }
        expect(host(sa, sb.size()) == host(sc, sb.size()) && host(oa, (size_t) RB * WB) == host(ob, (size_t) RB * WB) &&
                   host(oa2, (size_t) RB * WB) == host(ob2, (size_t) RB * WB) && host(qa, qn) == host(qb2, qn),
               "stream_step: a chunk's rows (a block a row) are bitwise the cluster kernel's");
        for (void* p : {(void*) sa, (void*) sc, (void*) dub, (void*) du2, (void*) dnb, (void*) dnb2, (void*) oa, (void*) oa2, (void*) ob,
                        (void*) ob2, (void*) qa, (void*) qb2})
            cudaFree(p);
    }

    {   // the exchange inside the step: the bits of pair_sum_half and a step after it
        const auto other = rnd((size_t) R * W, -1, 1, 46);
        float *sa = dev(st), *sb = dev(st), *sum = dev(up), *d_other = dev(other), *o1 = zeros<float>((size_t) R * W);
        uint32_t *in = dev(ll_words(other)), *sent = zeros<uint32_t>((size_t) R * W / 2);
        granite::kernels::pair_sum_half_local(sum, d_other, (int64_t) R * W, nullptr);
        StreamRead rs1 = rd[0], rs2 = rd[0];
        rs1.out = o1;
        stream_step(sa, sum, d_up2, d_wl, d_rl, mf, &rs2, 1, eps, R, W, nullptr);
        stream_step(sb, d_up, d_up2, d_wl, d_rl, mf, &rs1, 1, eps, R, W, nullptr, nullptr, {sent, in, nullptr});
        expect(host(sa, st.size()) == host(sb, st.size()) && host(d_out, (size_t) R * W) == host(o1, (size_t) R * W),
               "stream_step: an exchange inside has the bits of one before");
        expect(host(sent, (size_t) R * W / 2) == ll_words(up), "stream_step: the share it sends");
        expect(host(in, (size_t) R * W / 2) == std::vector<uint32_t>((size_t) R * W / 2), "stream_step: the words it took are empty");
        float *sh = dev(st), *o2 = zeros<float>((size_t) R * W);
        uint16_t *h_own = dev(halves(up)), *h_other = dev(halves(other));
        rs1.out = o2;
        stream_step(sh, nullptr, d_up2, d_wl, d_rl, mf, &rs1, 1, eps, R, W, nullptr, nullptr, {}, {h_own, h_other});
        expect(host(sa, st.size()) == host(sh, st.size()) && host(o1, (size_t) R * W) == host(o2, (size_t) R * W),
               "stream_step: the parts as FP16 have the bits of their sum");
        for (void* p : {(void*) sh, (void*) o2, (void*) h_own, (void*) h_other}) cudaFree(p);
        for (void* p : {(void*) sa, (void*) sb, (void*) sum, (void*) d_other, (void*) o1, (void*) in, (void*) sent}) cudaFree(p);
    }

    // relu2
    auto x = rnd(4096, -30, 30, 7);
    float *d_x = dev(x), *d_y = zeros<float>(x.size());
    uint16_t *d_rq = zeros<uint16_t>(x.size()), *d_rqr = zeros<uint16_t>(x.size());
    const I8Rows d_ri = i8_room(1, 4096), d_rir = i8_room(1, 4096);
    relu2(d_x, d_y, d_rq, d_ri, (int64_t) x.size(), 16.f, nullptr);
    i8_rows(d_y, d_rir, 1, 4096, nullptr);
    expect(same_i8(d_ri, d_rir, 1, 4096), "relu2: the int8 is i8_rows' bits");
    const auto squares = host(d_y, x.size());
    double off = 0;   // of the value before the square, which the kernel has to a part of the cap
    for (size_t i = 0; i < x.size(); ++i)
        off = std::max(off, std::fabs(std::sqrt((double) squares[i]) - std::max(16.0 * std::tanh(x[i] / 16.0), 0.0)) / 16.0);
    std::printf("relu2: %.2e of the cap\n", off);
    expect(off < 1e-6, "relu2");
    bf16_rows(d_y, d_rqr, (int64_t) x.size(), nullptr);
    expect(host(d_rq, x.size()) == host(d_rqr, x.size()), "relu2: the BF16 rounding is bf16_rows' bits");
    relu2(d_x, nullptr, d_rqr, {}, (int64_t) x.size(), 16.f, nullptr);
    expect(host(d_rq, x.size()) == host(d_rqr, x.size()), "relu2: the BF16 rounding alone");
    std::printf("bench relu2 to int8, 4096 values (the shared expert's window row): %.1f us\n",
                time_us([&] { relu2(d_x, nullptr, nullptr, d_ri, 4096, 16.f, nullptr); }));

    // latent_sum over k = 10 slots of 768
    const int K = 10, L = 768;
    auto e = rnd((size_t) R * K * L, -1, 1, 8), wr = rnd((size_t) R * K, 0, 1, 9);
    float *d_e = dev(e), *d_wr = dev(wr), *d_lc = zeros<float>((size_t) R * L);
    latent_sum(d_e, d_wr, R, K, L, d_lc, nullptr);
    std::vector<double> lc((size_t) R * L);
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < L; ++i) {
            double v = 0;
            for (int j = 0; j < K; ++j) v += (double) wr[(size_t) r * K + j] * e[((size_t) r * K + j) * L + i];
            lc[(size_t) r * L + i] = v;
        }
    expect(rel_err(host(d_lc, lc.size()), lc, 1e-2) < 1e-4, "latent_sum");
    {   // the sums' norm: of both cards' sums, and with the sum and the exchange inside
        const auto other = rnd((size_t) R * L, -1, 1, 47), ln = rnd(L, 0.5f, 1.5f, 48);
        float *d_other = dev(other), *d_ln = dev(ln);
        uint32_t *in = dev(ll_words(other)), *sent = zeros<uint32_t>((size_t) R * L / 2);
        const I8Rows a = i8_room(R, L), b = i8_room(R, L);
        latent_norm_window(d_e, d_wr, R, K, L, {sent, in, nullptr}, d_ln, eps, a, nullptr);
        expect(host(sent, (size_t) R * L / 2) == ll_words(host(d_lc, lc.size())), "latent_norm_window: the share it sends");
        granite::kernels::pair_sum_half_local(d_lc, d_other, (int64_t) R * L, nullptr);
        uint16_t *h_own = zeros<uint16_t>((size_t) R * L), *h_other = dev(halves(other));
        latent_sum(d_e, d_wr, R, K, L, h_own, nullptr);
        latent_norm({h_own, h_other}, d_ln, eps, R, L, b, nullptr);
        cudaFree(h_own), cudaFree(h_other);
        expect(same_i8(a, b, R, L), "latent_norm_window: the bits of the kernels one after another");
        const auto both = host(d_lc, lc.size());
        const auto words = host(b.q, lc.size() / 4);
        const auto steps = host(b.s, lc.size() / 128);
        double worst = 0;   // in steps of the int8
        for (int r = 0; r < R; ++r) {
            double ss = 0;
            for (int i = 0; i < L; ++i) ss += (double) both[(size_t) r * L + i] * both[(size_t) r * L + i];
            for (int i = 0; i < L; ++i) {
                const double want = both[(size_t) r * L + i] / std::sqrt(ss / L + eps) * ln[i];
                const size_t group = ((size_t) r * L + i) / 128;
                const int lane = i % 128 / 4, place = (lane & 16) + 4 * (lane & 3) + 2 * (lane >> 3 & 1) + (lane >> 2 & 1);
                const int got = (int8_t) (words[group * 32 + place] >> 8 * (i % 4));
                worst = std::max(worst, std::fabs(got - want / steps[group]));
            }
        }
        expect(worst < 0.501, "latent_norm");
        for (void* p : {(void*) d_other, (void*) d_ln, (void*) in, (void*) sent, (void*) a.q, (void*) a.s, (void*) b.q, (void*) b.s}) cudaFree(p);
    }

    // mtp_concat
    auto he = rnd((size_t) R * W, -1, 1, 11), hh = rnd((size_t) R * W, -3, 3, 12);
    float *d_he = dev(he), *d_hh = dev(hh), *d_cat = zeros<float>((size_t) R * 2 * W);
    mtp_concat(d_he, d_hh, d_w, d_w, eps, R, W, d_cat, nullptr);
    std::vector<double> cat((size_t) R * 2 * W);
    for (int r = 0; r < R; ++r) {
        double se = 0, sh = 0;
        for (int i = 0; i < W; ++i) {
            se += (double) he[(size_t) r * W + i] * he[(size_t) r * W + i];
            sh += (double) hh[(size_t) r * W + i] * hh[(size_t) r * W + i];
        }
        for (int i = 0; i < W; ++i) {
            cat[(size_t) r * 2 * W + i] = he[(size_t) r * W + i] / std::sqrt(se / W + eps) * w[i];
            cat[(size_t) r * 2 * W + W + i] = hh[(size_t) r * W + i] / std::sqrt(sh / W + eps) * w[i];
        }
    }
    expect(rel_err(host(d_cat, cat.size()), cat, 1e-2) < 1e-4, "mtp_concat");
    for (void* p : {(void*) d_st, (void*) d_lg, (void*) d_w, (void*) d_up, (void*) d_wl, (void*) d_rl, (void*) d_out,
                    (void*) d_x, (void*) d_y, (void*) d_e, (void*) d_wr, (void*) d_lc, (void*) d_he,
                    (void*) d_hh, (void*) d_cat, (void*) d_up2, (void*) d_lg2, (void*) d_w2, (void*) d_out2, (void*) d_q,
                    (void*) d_qref, (void*) d_o1, (void*) d_rq, (void*) d_rqr})
        cudaFree(p);
}

// ---- 2. the DeltaProduct --------------------------------------------------------------------------------------------
void test_gdp() {
    GdpShape s;
    s.heads = 4;   // the release's 24 heads are 24 of these; fewer keep the host reference short
    const int R = 37, C = s.conv_cols(), H = s.heads, N = s.n, ABW = H * (1 + N);
    const int64_t ld = C + 64;
    auto proj = rnd((size_t) R * ld, -1, 1, 21), w = rnd((size_t) C * s.conv, -0.5f, 0.5f, 22);
    auto st0 = rnd((size_t) (s.conv - 1) * C, -1, 1, 23);
    auto ab = rnd((size_t) R * ABW, -2, 2, 24), alog = rnd(H, -1, 1, 25), dtb = rnd(H, -1, 1, 26);
    auto S0 = rnd((size_t) H * kGdpV * kGdpK, -0.2f, 0.2f, 27);
    float *d_proj = dev(proj), *d_w = dev(w), *d_st0 = dev(st0), *d_ab = dev(ab), *d_al = dev(alog), *d_dt = dev(dtb);
    float* d_conv = zeros<float>((size_t) R * C);
    float* d_inc = zeros<float>((size_t) R * C);
    gdp_conv(d_proj, ld, d_w, d_st0, R, s, d_conv, d_inc, nullptr);
    {
        const auto inc = host(d_inc, (size_t) R * C);
        bool same = true;
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) same = same && inc[(size_t) r * C + c] == proj[(size_t) r * ld + c];
        expect(same, "gdp_conv: the inputs' copy");
        cudaFree(d_inc);
    }
    const auto conv = host(d_conv, (size_t) R * C);
    std::vector<double> cref((size_t) R * C);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            double a = 0;
            for (int j = 0; j < s.conv; ++j) {
                const int t = r - (s.conv - 1) + j;
                a += (double) w[(size_t) c * s.conv + j] * (t >= 0 ? proj[(size_t) t * ld + c] : st0[(size_t) (s.conv - 1 + t) * C + c]);
            }
            cref[(size_t) r * C + c] = a * sig(a);
        }
    expect(rel_err(conv, cref, 1e-2) < 1e-5, "gdp_conv");

    // the scan: FP64 reference from the GPU's conv rows
    std::vector<double> S(S0.begin(), S0.end()), oref((size_t) R * H * kGdpV);
    const int qc = H * kGdpK, kc = H * N * kGdpK;
    for (int r = 0; r < R; ++r) {
        const float* cr = conv.data() + (size_t) r * C;
        for (int h = 0; h < H; ++h) {
            const double sp = std::log1p(std::exp((double) ab[(size_t) r * ABW + h] + dtb[h]));
            const double decay = std::exp(-std::exp((double) alog[h]) * sp);
            double* Sh = S.data() + (size_t) h * kGdpV * kGdpK;
            for (int i = 0; i < kGdpV * kGdpK; ++i) Sh[i] *= decay;
            for (int j = 0; j < N; ++j) {
                const float* kr = cr + qc + ((size_t) h * N + j) * kGdpK;
                double kk = 0;
                for (int i = 0; i < kGdpK; ++i) kk += (double) kr[i] * kr[i];
                const double kinv = 1.0 / std::sqrt(kk + 1e-6);
                const double beta = sig(ab[(size_t) r * ABW + H + h * N + j]);
                for (int v = 0; v < kGdpV; ++v) {
                    double sk = 0;
                    for (int i = 0; i < kGdpK; ++i) sk += Sh[v * kGdpK + i] * kr[i] * kinv;
                    const double d = beta * (cr[qc + kc + ((size_t) h * N + j) * kGdpV + v] - sk);
                    for (int i = 0; i < kGdpK; ++i) Sh[v * kGdpK + i] += d * kr[i] * kinv;
                }
            }
            const float* qr = cr + (size_t) h * kGdpK;
            double qq = 0;
            for (int i = 0; i < kGdpK; ++i) qq += (double) qr[i] * qr[i];
            const double qinv = 1.0 / std::sqrt(qq + 1e-6);
            for (int v = 0; v < kGdpV; ++v) {
                double o = 0;
                for (int i = 0; i < kGdpK; ++i) o += Sh[v * kGdpK + i] * qr[i] * qinv;
                oref[((size_t) r * H + h) * kGdpV + v] = o / std::sqrt((double) kGdpK);
            }
        }
    }
    float* d_S = dev(S0);
    float* d_out = zeros<float>((size_t) R * H * kGdpV);
    {   // the fused window form: the bits of gdp_conv then gdp_prep
        float *f_conv = zeros<float>((size_t) R * C), *f_ab = dev(ab), *f_in = zeros<float>((size_t) R * C);
        gdp_conv_prep(d_proj, ld, d_w, d_st0, R, s, f_conv, f_in, f_ab, ABW, d_al, d_dt, nullptr);
        float *p_conv = dev(conv), *p_ab = dev(ab);
        gdp_prep(p_conv, p_ab, ABW, d_al, d_dt, R, s, nullptr);
        expect(host(f_conv, (size_t) R * C) == host(p_conv, (size_t) R * C), "gdp_conv_prep: conv and norms are bitwise");
        expect(host(f_ab, ab.size()) == host(p_ab, ab.size()), "gdp_conv_prep: decays and betas are bitwise");
        for (void* p : {(void*) f_conv, (void*) f_ab, (void*) f_in, (void*) p_conv, (void*) p_ab}) cudaFree(p);
    }
    {   // a window's one launch, a layer and two at once: the bits of the kernels one after another
        const size_t cells = S0.size(), past = st0.size(), of = (size_t) H * kGdpV;
        auto pj = rnd(2 * kRows * (size_t) ld, -1, 1, 61), ab2 = rnd(2 * kRows * (size_t) ABW, -2, 2, 62), S2 = rnd(2 * cells, -0.2f, 0.2f, 63);
        auto h2 = rnd(2 * past, -1, 1, 64), w2 = rnd(w.size(), -0.5f, 0.5f, 65);
        float *d_pj = dev(pj), *d_ab2 = dev(ab2), *d_S2 = dev(S2), *d_h2 = dev(h2), *d_w2 = dev(w2);
        float *d_So = zeros<float>(2 * cells), *d_ho = zeros<float>(2 * past), *d_go = zeros<float>(kRows * of);
        GdpWindow x;
        x.in = d_pj, x.ab = d_ab2, x.ld = ld, x.ld_ab = ABW, x.in_stride = kRows * ld, x.ab_stride = kRows * ABW;
        x.state = d_S2, x.hist = d_h2, x.state_out = d_So, x.hist_out = d_ho, x.heads = H;
        x.layer[0] = {d_w, d_al, d_dt}, x.layer[1] = {d_w2, d_dt, d_al};
        for (int rows : {1, 2, 3, 9, kRows}) {
            std::vector<float> state[2], hist[2], go;
            for (int l = 0; l < 2; ++l) {
                const GdpLayer& y = x.layer[l];
                float *cv = zeros<float>((size_t) rows * C), *o = zeros<float>(rows * of);
                float *rab = dev(std::vector<float>(ab2.begin() + l * kRows * ABW, ab2.begin() + (l + 1) * kRows * ABW));
                float *st = dev(std::vector<float>(S2.begin() + l * cells, S2.begin() + (l + 1) * cells));
                float *hs = dev(std::vector<float>(h2.begin() + l * past, h2.begin() + (l + 1) * past));
                const float* in = d_pj + l * kRows * (size_t) ld;
                gdp_conv_prep(in, ld, y.conv, hs, rows, s, cv, nullptr, rab, ABW, y.a_log, y.dt_bias, nullptr);
                gdp_conv_commit(in, ld, 0, hs, 1, rows, s, nullptr);
                gdp_scan(cv, rab, ABW, st, st, rows, s, o, nullptr);
                state[l] = host(st, cells), hist[l] = host(hs, past);
                if (!l) go = host(o, rows * of);
                for (void* q : {(void*) cv, (void*) o, (void*) rab, (void*) st, (void*) hs}) cudaFree(q);
            }
            x.rows = rows;
            for (int layers : {1, 2}) {
                cudaMemset(d_So, 0, 2 * cells * 4), cudaMemset(d_ho, 0, 2 * past * 4);
                x.out = layers == 1 ? d_go : nullptr;
                gdp_window(x, layers, s, nullptr);
                const auto So = host(d_So, 2 * cells), ho = host(d_ho, 2 * past);
                bool same = layers > 1 || host(d_go, rows * of) == go;
                for (int l = 0; l < layers; ++l)
                    same = same && std::equal(state[l].begin(), state[l].end(), So.begin() + l * cells) &&
                           std::equal(hist[l].begin(), hist[l].end(), ho.begin() + l * past);
                expect(same, "gdp_window: the bits of the kernels one after another");
            }
        }
        expect(host(d_S2, 2 * cells) == S2 && host(d_h2, 2 * past) == h2, "gdp_window: leaves what it starts from as it is");
        for (void* q : {(void*) d_pj, (void*) d_ab2, (void*) d_S2, (void*) d_h2, (void*) d_w2, (void*) d_So, (void*) d_ho, (void*) d_go}) cudaFree(q);
    }
    {   // a batch window's segments in one launch each (gdp_conv_prep_segs, gdp_scan_segs): each segment the bits of its own
        // window's calls on its own buffers
        const int row0[2] = {0, 16}, rows[2] = {16, R - 16};
        GdpSeg sg_h[2];
        std::vector<void*> own;
        float* d_abin = dev(ab);
        float* d_go = zeros<float>((size_t) R * H * kGdpV);
        float* d_go_ref = zeros<float>((size_t) R * H * kGdpV);
        bool same = true;
        std::vector<float*> refs;
        for (int k = 0; k < 2; ++k) {
            float *in = zeros<float>((size_t) rows[k] * C), *cv = zeros<float>((size_t) rows[k] * C), *abk = zeros<float>((size_t) rows[k] * ABW);
            float *st = dev(S0), *sw = zeros<float>(S0.size());
            sg_h[k] = GdpSeg{d_st0, in, cv, abk, st, sw, row0[k], rows[k]};
            // the reference: the segment's own window
            float *rin = zeros<float>((size_t) rows[k] * C), *rcv = zeros<float>((size_t) rows[k] * C);
            float* rab = dev(std::vector<float>(ab.begin() + (size_t) row0[k] * ABW, ab.begin() + (size_t) (row0[k] + rows[k]) * ABW));
            float* rsw = zeros<float>(S0.size());
            gdp_conv_prep(d_proj + (size_t) row0[k] * ld, ld, d_w, d_st0, rows[k], s, rcv, rin, rab, ABW, d_al, d_dt, nullptr);
            gdp_scan(rcv, rab, ABW, st, rsw, rows[k], s, d_go_ref + (size_t) row0[k] * H * kGdpV, nullptr);
            refs.insert(refs.end(), {rin, rcv, rab, rsw});
            own.insert(own.end(), {in, cv, abk, st, sw, rin, rcv, rab, rsw});
        }
        GdpSeg* d_sg = nullptr;
        cudaMalloc((void**) &d_sg, sizeof sg_h);
        cudaMemcpy(d_sg, sg_h, sizeof sg_h, cudaMemcpyHostToDevice);
        gdp_conv_prep_segs(d_proj, ld, d_w, R, s, d_abin, ABW, d_al, d_dt, d_sg, 2, GdpOff{}, nullptr);
        gdp_scan_segs(ABW, s, d_go, d_sg, 2, GdpOff{}, nullptr);
        for (int k = 0; k < 2; ++k) {
            same = same && host(sg_h[k].rec_in, (size_t) rows[k] * C) == host(refs[4 * k], (size_t) rows[k] * C);
            same = same && host(sg_h[k].rec_conv, (size_t) rows[k] * C) == host(refs[4 * k + 1], (size_t) rows[k] * C);
            same = same && host(sg_h[k].rec_ab, (size_t) rows[k] * ABW) == host(refs[4 * k + 2], (size_t) rows[k] * ABW);
            same = same && host(sg_h[k].state_win, S0.size()) == host(refs[4 * k + 3], S0.size());
        }
        same = same && host(d_go, (size_t) R * H * kGdpV) == host(d_go_ref, (size_t) R * H * kGdpV);
        std::printf("gdp segments in one launch: %s\n", same ? "each the bits of its own window" : "DIFFER");
        expect(same, "gdp_conv_prep_segs / gdp_scan_segs");
        own.insert(own.end(), {(void*) d_sg, (void*) d_abin, (void*) d_go, (void*) d_go_ref});
        for (void* p : own) cudaFree(p);
    }
    gdp_prep(d_conv, d_ab, ABW, d_al, d_dt, R, s, nullptr);
    gdp_scan(d_conv, d_ab, ABW, d_S, d_S, R, s, d_out, nullptr);
    const auto out = host(d_out, oref.size());
    expect(rel_err(out, oref, 1e-2) < 1e-3, "gdp_scan output");
    expect(rel_err(host(d_S, S.size()), S, 1e-2) < 1e-3, "gdp_scan state");
    {   // a prompt chunk's kernels: the scan's values up to BF16's rounding, whole blocks before a call's end or a call's start alike
        const int RC = 600, cells = H * kGdpV * kGdpK, past = 3 * C, width = H * kGdpV;
        auto pj = rnd((size_t) RC * ld, -1, 1, 51), ab2 = rnd((size_t) RC * ABW, -2, 2, 52);
        for (int h = 0; h < H; ++h) ab2[(size_t) 300 * ABW + h] = 1e4f;   // a row that forgets the state
        float *d_pj = dev(pj), *d_ab2 = dev(ab2), *d_S2 = zeros<float>(cells), *d_S3 = zeros<float>(cells), *d_h = zeros<float>(past);
        float *d_o2 = zeros<float>((size_t) RC * width), *r_ab = zeros<float>(ab2.size()), *r_conv = zeros<float>((size_t) RC * C), *r_o = zeros<float>((size_t) RC * width);
        void* scratch = zeros<uint8_t>(gdp_prompt_bytes(RC, s));
        const auto run = [&](int r0, int rows, const float* state, const float* hist) {
            GdpPrompt x;
            x.in = d_pj + (size_t) r0 * ld, x.ab = d_ab2 + (size_t) r0 * ABW, x.ld = ld, x.ld_ab = ABW;
            x.conv = d_w, x.a_log = d_al, x.dt_bias = d_dt, x.hist = hist, x.state = state, x.state_out = d_S2, x.out = d_o2 + (size_t) r0 * width;
            gdp_prompt(x, rows, s, scratch, nullptr);
        };
        const auto apart = [](const std::vector<float>& x, const std::vector<float>& y) {   // rms, relative
            double d = 0, n = 0;
            for (size_t i = 0; i < x.size(); ++i) d += ((double) x[i] - y[i]) * ((double) x[i] - y[i]), n += (double) y[i] * y[i];
            return std::sqrt(d / n);
        };
        double worst = 0;
        for (int rows : {1, 15, 16, 17, 100, RC}) {
            float* d_S0 = dev(S0);
            cudaMemcpy(r_ab, d_ab2, ab2.size() * 4, cudaMemcpyDeviceToDevice);
            gdp_conv_prep(d_pj, ld, d_w, d_st0, rows, s, r_conv, nullptr, r_ab, ABW, d_al, d_dt, nullptr);
            gdp_scan(r_conv, r_ab, ABW, d_S0, d_S3, rows, s, r_o, nullptr);
            run(0, rows, d_S0, d_st0);
            const double eo = apart(host(d_o2, (size_t) rows * width), host(r_o, (size_t) rows * width)), es = apart(host(d_S2, cells), host(d_S3, cells));
            worst = std::max({worst, eo, es});
            expect(eo < 4e-3 && es < 6e-3, "gdp_prompt: the scan's values");
            cudaFree(d_S0);
        }
        std::printf("gdp_prompt: at most %.2e from gdp_scan (rms, relative)\n", worst);
        const auto whole = host(d_o2, (size_t) RC * width), state = host(d_S2, cells);
        float* d_S0 = dev(S0);
        cudaMemcpy(d_h, d_st0, past * 4, cudaMemcpyDeviceToDevice);
        run(0, 320, d_S0, d_h);
        gdp_conv_commit(d_pj, ld, 0, d_h, 1, 320, s, nullptr);
        run(320, RC - 320, d_S2, d_h);
        expect(host(d_o2, (size_t) RC * width) == whole && host(d_S2, cells) == state, "gdp_prompt: two calls that split at a block have the bits of one");
        for (void* q : {(void*) d_pj, (void*) d_ab2, (void*) d_S2, (void*) d_S3, (void*) d_h, (void*) d_o2, (void*) r_ab, (void*) r_conv, (void*) r_o, scratch, (void*) d_S0}) cudaFree(q);
    }
    {   // eight chunks that hardly forget and hardly learn, but for four rows alike near the start that the last ones ask for
        const int RC = 2048, chunks = 8, cells = H * kGdpV * kGdpK, past = 3 * C, width = H * kGdpV;
        auto base = rnd((size_t) RC * ld, -1, 1, 53), mark = rnd((size_t) ld, -1, 1, 54);
        std::vector<float> slow((size_t) RC * ABW), flat(H, 0.f);
        for (size_t i = 0; i < slow.size(); ++i) slow[i] = (int) (i % ABW) < H ? -8.1f : -7.f;   // a decay of 0.9997, steps of 0.001
        float *d_pj = dev(base), *d_ab2 = dev(slow), *r_ab = zeros<float>(slow.size()), *r_conv = zeros<float>((size_t) RC * C), *d_flat = dev(flat);
        float *d_a = zeros<float>(cells), *d_b = zeros<float>(cells), *d_h = zeros<float>(past);
        float *d_oa = zeros<float>((size_t) RC * width), *d_ob = zeros<float>((size_t) RC * width);
        void* scratch = zeros<uint8_t>(gdp_prompt_bytes(RC, s));
        for (int c = 0; c < chunks; ++c) {
            auto pj = rnd((size_t) RC * ld, -1, 1, 60 + c);
            auto step = slow;
            const auto put = [&](int row, bool learn) {
                std::copy(mark.begin(), mark.end(), pj.begin() + (size_t) row * ld);
                if (learn) std::fill(step.begin() + (size_t) row * ABW + H, step.begin() + (size_t) (row + 1) * ABW, 6.f);
            };
            for (int i = 0; i < 4; ++i) {
                if (c == 0) put(100 + i, i == 3);
                if (c == chunks - 1) put(RC - 4 + i, false);
            }
            cudaMemcpy(d_pj, pj.data(), pj.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_ab2, step.data(), step.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(r_ab, step.data(), step.size() * 4, cudaMemcpyHostToDevice);
            gdp_conv_prep(d_pj, ld, d_w, d_h, RC, s, r_conv, nullptr, r_ab, ABW, d_flat, d_flat, nullptr);
            gdp_scan(r_conv, r_ab, ABW, d_a, d_a, RC, s, d_oa, nullptr);
            GdpPrompt x;
            x.in = d_pj, x.ab = d_ab2, x.ld = ld, x.ld_ab = ABW, x.conv = d_w, x.a_log = d_flat, x.dt_bias = d_flat;
            x.hist = d_h, x.state = d_b, x.state_out = d_b, x.out = d_ob;
            gdp_prompt(x, RC, s, scratch, nullptr);
            gdp_conv_commit(d_pj, ld, 0, d_h, 1, RC, s, nullptr);
        }
        const auto apart = [](const float* x, const float* y, size_t n) {
            double d = 0, m = 0;
            for (size_t i = 0; i < n; ++i) d += ((double) x[i] - y[i]) * ((double) x[i] - y[i]), m += (double) y[i] * y[i];
            return std::sqrt(d / m);
        };
        const auto sa = host(d_a, cells), sb = host(d_b, cells), oa = host(d_oa, (size_t) RC * width), ob = host(d_ob, (size_t) RC * width);
        const size_t last = (size_t) (RC - 1) * width;
        const double es = apart(sb.data(), sa.data(), cells), eo = apart(ob.data(), oa.data(), ob.size()), eq = apart(ob.data() + last, oa.data() + last, width);
        std::printf("gdp_prompt over %d rows of slow decay: the state %.2e, the last chunk %.2e, the row that asks %.2e from gdp_scan\n", RC * chunks, es, eo, eq);
        expect(es < 1e-2 && eo < 1e-2 && eq < 1e-2, "gdp_prompt over a long prompt");
        for (void* q : {(void*) d_pj, (void*) d_ab2, (void*) r_ab, (void*) r_conv, (void*) d_flat, (void*) d_a, (void*) d_b, (void*) d_h, (void*) d_oa, (void*) d_ob, scratch}) cudaFree(q);
    }
    // row by row from the same state: the same bits
    float* d_S1 = dev(S0);
    float* d_o1 = zeros<float>(oref.size());
    for (int r = 0; r < R; ++r)
        gdp_scan(d_conv + (size_t) r * C, d_ab + (size_t) r * ABW, ABW, d_S1, d_S1, 1, s,
                 d_o1 + (size_t) r * H * kGdpV, nullptr);
    expect(host(d_o1, oref.size()) == out, "gdp_scan row by row is bitwise the call");
    expect(host(d_S1, S.size()) == host(d_S, S.size()), "gdp_scan state row by row is bitwise the call");


    // the gated group norm
    auto gate = rnd((size_t) R * ld, -2, 2, 28), gw = rnd((size_t) H * kGdpV, 0.5f, 1.5f, 29);
    float *d_g = dev(gate), *d_gw = dev(gw), *d_y = zeros<float>(oref.size());
    const size_t gq = (size_t) R * H * kGdpV;
    uint16_t *d_gq = zeros<uint16_t>(gq), *d_gqr = zeros<uint16_t>(gq);
    const I8Rows d_gi = i8_room(R, H * kGdpV), d_gir = i8_room(R, H * kGdpV);
    gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, R, s, d_y, d_gq, d_gi, nullptr);
    i8_rows(d_y, d_gir, R, H * kGdpV, nullptr);
    expect(same_i8(d_gi, d_gir, R, H * kGdpV), "gdp_gate_norm: the int8 is i8_rows' bits");
    bf16_rows(d_y, d_gqr, (int64_t) gq, nullptr);
    expect(host(d_gq, gq) == host(d_gqr, gq), "gdp_gate_norm: the BF16 rounding is bf16_rows' bits");
    gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, R, s, nullptr, d_gqr, {}, nullptr);
    expect(host(d_gq, gq) == host(d_gqr, gq), "gdp_gate_norm: the BF16 rounding alone");
    cudaFree(d_gq);
    cudaFree(d_gqr);
    std::vector<double> yref(oref.size());
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < H; ++h) {
            double t[kGdpV], ss = 0;
            for (int v = 0; v < kGdpV; ++v) {
                const double g = gate[(size_t) r * ld + h * kGdpV + v];
                t[v] = out[((size_t) r * H + h) * kGdpV + v] * g * sig(g);
                ss += t[v] * t[v];
            }
            for (int v = 0; v < kGdpV; ++v) yref[((size_t) r * H + h) * kGdpV + v] = t[v] / std::sqrt(ss / kGdpV + 1e-5) * gw[h * kGdpV + v];
        }
    expect(rel_err(host(d_y, yref.size()), yref, 1e-2) < 1e-4, "gdp_gate_norm");

    // microbench: a 2,048-row chunk of the release's 24 heads
    GdpShape full;
    const int RB = 2048, CB = full.conv_cols(), AB = full.heads * (1 + full.n);
    float *b_conv = dev(rnd((size_t) RB * CB, -1, 1, 30)), *b_ab = dev(rnd((size_t) RB * AB, -2, 2, 31));
    float *b_al = dev(rnd(full.heads, -1, 1, 32)), *b_dt = dev(rnd(full.heads, -1, 1, 33));
    float *b_S = zeros<float>((size_t) full.heads * kGdpV * kGdpK), *b_o = zeros<float>((size_t) RB * full.heads * kGdpV);
    gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr);
    std::printf("bench gdp_prep 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr); }, 5));
    std::printf("bench gdp_scan 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_scan(b_conv, b_ab, AB, b_S, b_S, RB, full, b_o, nullptr); }, 5));
    for (void* p : {(void*) d_proj, (void*) d_w, (void*) d_st0, (void*) d_ab, (void*) d_al, (void*) d_dt, (void*) d_conv,
                    (void*) d_S, (void*) d_out, (void*) d_S1, (void*) d_o1, (void*) d_g, (void*) d_gw, (void*) d_y,
                    (void*) b_conv, (void*) b_ab, (void*) b_al, (void*) b_dt, (void*) b_S, (void*) b_o})
        cudaFree(p);
}

// ---- 3. the sparse MQA ------------------------------------------------------------------------------------------------
// The value of element i of part (0 key, 1 value) of a host copy of a cache row.
double kv_host(const uint8_t* row, int part, int i, KvFmt f) {
    float s;
    std::memcpy(&s, row + 2 * kSdsaHeadDim + 4 * (part * 2 + (i >> 7)), 4);
    const uint8_t c = row[part * 256 + i];
    return (f == KvFmt::Fp8 ? e4m3(c) : (float) (int8_t) c) * (double) s;
}

void test_sdsa(KvFmt fmt) {
    const char* tag = fmt == KvFmt::Fp8 ? "fp8" : "int8";
    const int P = 600, heads = 16, D = kSdsaHeadDim, topk = 256, R = 6;
    const int64_t ld = 2 * D + 32;
    auto kv = rnd((size_t) P * ld, -3, 3, 41);
    std::vector<int32_t> pos(P);
    std::iota(pos.begin(), pos.end(), 0);
    SdsaCache c;
    c.fmt = fmt;
    c.kv = zeros<uint8_t>((size_t) P * kv_row_bytes(fmt));
    c.idx = zeros<uint8_t>((size_t) P * kIdxRowBytes);
    float* d_kv = dev(kv);
    int32_t* d_pos = dev(pos);
    kv_store(d_kv, d_kv + D, ld, d_pos, P, c, nullptr);
    const auto rows = host(c.kv, (size_t) P * kv_row_bytes(fmt));
    double qerr = 0;
    for (int p = 0; p < P; ++p)
        for (int part = 0; part < 2; ++part)
            for (int i = 0; i < D; ++i) {
                const double ref = kv[(size_t) p * ld + part * D + i];
                qerr = std::max(qerr, std::fabs(kv_host(rows.data() + (size_t) p * kv_row_bytes(fmt), part, i, fmt) - ref));
            }
    std::printf("kv_store %s: max |stored - value| %.4f\n", tag, qerr);
    expect(qerr < (fmt == KvFmt::Fp8 ? 0.26 : 0.013), "kv_store rounding");

    // rows at the last positions, a selection of every other key for the rows past top_k
    std::vector<int32_t> qpos = {3, 127, 128, 200, 598, 599};
    auto q = rnd((size_t) R * heads * D, -1, 1, 42);
    std::vector<int32_t> sel((size_t) R * topk, 0);
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < topk; ++j) sel[(size_t) r * topk + j] = std::min(j * 2, qpos[r]);
    float* d_q = dev(q);
    int32_t *d_qp = dev(qpos), *d_sel = dev(sel);
    const float scale = 1.0f / 16.0f;
    void* scr = zeros<uint8_t>(attn_scratch_bytes(R, heads, topk, P));
    float* d_o = zeros<float>((size_t) R * heads * D);
    sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);
    const auto o = host(d_o, (size_t) R * heads * D);
    std::vector<double> oref(o.size());
    for (int r = 0; r < R; ++r) {
        std::vector<int> keys;
        if (qpos[r] + 1 > topk) keys.assign(sel.begin() + (size_t) r * topk, sel.begin() + (size_t) (r + 1) * topk);
        else for (int k = 0; k <= qpos[r]; ++k) keys.push_back(k);
        for (int h = 0; h < heads; ++h) {
            std::vector<double> sc(keys.size());
            double mx = -1e300;
            for (size_t j = 0; j < keys.size(); ++j) {
                const uint8_t* row = rows.data() + (size_t) keys[j] * kv_row_bytes(fmt);
                double d = 0;
                for (int i = 0; i < D; ++i) d += bf16_round(q[((size_t) r * heads + h) * D + i]) * kv_host(row, 0, i, fmt);
                sc[j] = d * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (double& v : sc) sum += (v = std::exp(v - mx));
            for (int i = 0; i < D; ++i) {
                double a = 0;
                for (size_t j = 0; j < keys.size(); ++j)
                    a += sc[j] * kv_host(rows.data() + (size_t) keys[j] * kv_row_bytes(fmt), 1, i, fmt);
                oref[((size_t) r * heads + h) * D + i] = a / sum;
            }
        }
    }
    // the query rounds to BF16 and each probability x value scale to BF16: a few parts in a thousand of the values' scale
    const double aerr = rel_err(o, oref, 1.0);
    std::printf("sdsa_attend %s: max rel err %.2e\n", tag, aerr);
    // each row alone: the same bits
    bool same = true;
    for (int r = 0; r < R; ++r) {
        sdsa_attend(d_q + (size_t) r * heads * D, (int64_t) heads * D, d_qp + r, d_sel + (size_t) r * topk, 1, heads, topk,
                    scale, c, P, scr, d_o, nullptr);
        const auto one = host(d_o, (size_t) heads * D);
        same = same && std::equal(one.begin(), one.end(), o.begin() + (size_t) r * heads * D);
    }
    expect(same, "sdsa_attend row alone is bitwise the window");
    // a prompt chunk's rows: one block a row over all its keys, against the same reference and the chunked kernel
    {
        float* d_o2 = zeros<float>((size_t) R * heads * D);
        sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, d_o2, nullptr);
        const auto o2 = host(d_o2, (size_t) R * heads * D);
        sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads / 2, topk, scale, c, d_o2, nullptr);   // a card's half of the heads
        const auto o2h = host(d_o2, (size_t) R * heads / 2 * D);
        cudaFree(d_o2);
        bool half_same = true;
        for (int r = 0; r < R; ++r)
            half_same = half_same && std::memcmp(o2h.data() + (size_t) r * heads / 2 * D, o2.data() + (size_t) r * heads * D, (size_t) heads / 2 * D * 4) == 0;
        expect(half_same, "sdsa_attend_rows: half of the heads have their bits among all");
        const double rerr = rel_err(o2, oref, 1.0);
        std::vector<double> ow(o.begin(), o.end());
        const double werr = rel_err(o2, ow, 1.0);
        std::printf("sdsa_attend_rows %s: max rel err %.2e, against the chunked kernel %.2e\n", tag, rerr, werr);
        expect(rerr <= aerr * 1.05 + 1e-6 && werr <= aerr, "sdsa_attend_rows");   // a probability's last BF16 bit may turn
    }

    // the indexer: keys and queries prepared, scores against FP64 over the stored codes, the top-k of those scores
    if (fmt == KvFmt::Fp8) {
        const int ih = 4, itop = 32;
        auto kw = rnd((size_t) P * (kIdxDim + ih), -2, 2, 43), kn = rnd(kIdxDim, 0.5f, 1.5f, 44), kb = rnd(kIdxDim, -0.1f, 0.1f, 45);
        auto iq = rnd((size_t) P * ih * kIdxDim, -2, 2, 46);
        float *d_kw = dev(kw), *d_kn = dev(kn), *d_kb = dev(kb), *d_iq = dev(iq);
        float *d_qf = zeros<float>((size_t) P * ih * kIdxDim), *d_qw = zeros<float>((size_t) P * ih);
        idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c, d_qf, d_qw, nullptr);
        const auto irow = host(c.idx, (size_t) P * kIdxRowBytes);
        const auto qf = host(d_qf, (size_t) P * ih * kIdxDim), qw = host(d_qw, (size_t) P * ih);
        const int64_t lds = (P + 3) / 4 * 4;
        const auto scored = [&](const float* d, int first, int rows) {   // the rows of positions first.., scratch past a row's last key as 0
            auto v = host(d, (size_t) rows * lds);
            for (int r = 0; r < rows; ++r) std::fill(v.begin() + (size_t) r * lds + first + r + 1, v.begin() + (size_t) (r + 1) * lds, 0.f);
            return v;
        };
        float* d_sc = zeros<float>((size_t) P * lds);
        idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c, P, d_sc, lds, nullptr);
        const auto sc = scored(d_sc, 0, P);
        std::vector<double> sref, sgot;
        for (int r = itop; r < P; r += 17)
            for (int k = 0; k <= r; ++k) {
                const uint8_t* row = irow.data() + (size_t) k * kIdxRowBytes;
                float ks;
                std::memcpy(&ks, row + kIdxDim, 4);
                double s = 0;
                for (int h = 0; h < ih; ++h) {
                    double d = 0;
                    for (int i = 0; i < kIdxDim; ++i) d += (double) qf[((size_t) r * ih + h) * kIdxDim + i] * e4m3(row[i]);
                    s += qw[(size_t) r * ih + h] * std::max(d, 0.0) * ks;
                }
                sref.push_back(s);
                sgot.push_back(sc[(size_t) r * lds + k]);
            }
        double score_abs = 0;
        for (size_t i = 0; i < sref.size(); ++i) score_abs = std::max(score_abs, std::abs(sgot[i] - sref[i]));
        const double score_rel = rel_err(std::vector<float>(sgot.begin(), sgot.end()), sref, 1e-1);
        std::printf("idx_scores FP64: max abs %.8g, relative with floor 0.1 %.8g\n", score_abs, score_rel);
        expect(score_rel < 1e-4, "idx_scores");
        {   // a row alone: the same bits
            float* d_one = zeros<float>((size_t) lds);
            bool same_s = true;
            for (int r = itop; r < P; r += 37) {
                idx_scores(d_qf + (size_t) r * ih * kIdxDim, d_qw + (size_t) r * ih, d_pos + r, 1, ih, itop, c, P, d_one, lds, nullptr);
                const auto one = host(d_one, (size_t) r + 1);
                same_s = same_s && std::equal(one.begin(), one.end(), sc.begin() + (size_t) r * lds);
            }
            expect(same_s, "idx_scores row alone is bitwise the window");
            cudaFree(d_one);
        }
        int32_t* d_isel = zeros<int32_t>((size_t) P * itop);
        idx_topk(d_sc, lds, d_pos, P, itop, P, d_isel, nullptr, nullptr);
        const auto isel = host(d_isel, (size_t) P * itop);
        bool ok = true;
        for (int r = itop; r < P; ++r) {   // the larger score first, the lower position on a tie, in position order
            std::vector<int> k(r + 1);
            std::iota(k.begin(), k.end(), 0);
            std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return sc[(size_t) r * lds + a] > sc[(size_t) r * lds + b]; });
            k.resize(itop);
            std::sort(k.begin(), k.end());
            ok = ok && std::equal(k.begin(), k.end(), isel.begin() + (size_t) r * itop);
        }
        expect(ok, "idx_topk");
        {   // the caches in one range, a position's cells side by side (SdsaCache::cs): the same bits as packed rows
            const int64_t kvb = ((int64_t) kv_row_bytes(fmt) + 15) / 16 * 16, cs = kvb + ((int64_t) kIdxRowBytes + 15) / 16 * 16 + 48;
            uint8_t* range = zeros<uint8_t>((size_t) P * cs);
            SdsaCache c2;
            c2.fmt = fmt, c2.kv = range, c2.idx = range + kvb, c2.cs = cs;
            kv_store(d_kv, d_kv + D, ld, d_pos, P, c2, nullptr);
            idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c2, d_qf, d_qw, nullptr);
            float *d_o3 = zeros<float>((size_t) R * heads * D), *d_o4 = zeros<float>((size_t) R * heads * D);
            float* d_sc2 = zeros<float>((size_t) P * lds);
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c2, P, scr, d_o3, nullptr);
            sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c2, d_o4, nullptr);
            idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c2, P, d_sc2, lds, nullptr);
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);   // packed again
            const auto o3 = host(d_o3, (size_t) R * heads * D), o4 = host(d_o4, (size_t) R * heads * D), op = host(d_o, (size_t) R * heads * D);
            float* d_o5 = zeros<float>((size_t) R * heads * D);
            sdsa_attend_rows(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, d_o5, nullptr);
            const auto o5 = host(d_o5, (size_t) R * heads * D), sc2 = scored(d_sc2, 0, P);
            // a launch's rows from a table of caches (as a batch's conversations): each row the same bits
            const uint8_t* tab_h[64];
            for (int r = 0; r < R; ++r) tab_h[r] = c2.kv;
            const uint8_t** tab = nullptr;
            cudaMalloc((void**) &tab, sizeof(void*) * (size_t) R);
            cudaMemcpy(tab, tab_h, sizeof(void*) * (size_t) R, cudaMemcpyHostToDevice);
            float* d_o6 = zeros<float>((size_t) R * heads * D);
            SdsaCache none = c2;
            none.kv = nullptr;
            sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, none, P, scr, d_o6, nullptr, tab);
            const bool rows_same = host(d_o6, (size_t) R * heads * D) == o3;
            std::printf("sdsa_attend with a row table: %s\n", rows_same ? "the same bits" : "DIFFER");
            expect(rows_same, "sdsa_attend row table");
            for (void* q : {(void*) tab, (void*) d_o6}) cudaFree(q);
            const bool same = o3 == op && o4 == o5 && sc2 == sc;
            std::printf("sdsa cells %lld bytes apart in one range: %s\n", (long long) cs, same ? "the same bits" : "DIFFER");
            expect(same, "sdsa caches in one range");
            for (void* q : {(void*) range, (void*) d_o3, (void*) d_o4, (void*) d_o5, (void*) d_sc2}) cudaFree(q);
        }
        // The production session keeps KV rows interleaved but stores indexer rows in a
        // contiguous per-layer table. The explicit index stride must preserve the scores.
        {
            uint8_t* idx_contig = zeros<uint8_t>((size_t) P * kIdxRowBytes);
            SdsaCache c3 = c;
            c3.idx = idx_contig;
            c3.cs = 8 * kv_row_bytes(fmt);
            c3.idx_cs = kIdxRowBytes;
            idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c3, d_qf, d_qw, nullptr);
            float* d_sc3 = zeros<float>((size_t) P * lds);
            idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c3, P, d_sc3, lds, nullptr);
            const auto sc3 = scored(d_sc3, 0, P);
            expect(sc3 == sc, "contiguous indexer cache");
            for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17}) {
                const int r = P - n;
                cudaMemset(d_sc3, 0, (size_t) n * lds * sizeof(float));
                idx_scores(d_qf + (size_t) r * ih * kIdxDim, d_qw + (size_t) r * ih, d_pos + r, n,
                           ih, itop, c3, P, d_sc3, lds, nullptr);
                const auto tail = scored(d_sc3, r, n);
                expect(std::equal(tail.begin(), tail.end(), sc.begin() + (size_t) r * lds), "index window against prompt");
            }
            cudaFree(d_sc3);
            cudaFree(idx_contig);
        }
        // microbench: 2,048 rows at the end of 16,384 keys
        const int64_t BK = 16384;
        const int BR = 2048;
        SdsaCache bc;
        bc.kv = zeros<uint8_t>((size_t) BK * kv_row_bytes(KvFmt::Fp8));
        bc.idx = zeros<uint8_t>((size_t) BK * kIdxRowBytes);
        std::vector<int32_t> bp(BR);
        for (int r = 0; r < BR; ++r) bp[r] = (int32_t) (BK - BR + r);
        int32_t* d_bp = dev(bp);
        float *b_qf = dev(rnd((size_t) BR * ih * kIdxDim, -1, 1, 47)), *b_qw = dev(rnd((size_t) BR * ih, 0, 1, 48));
        float* b_sc = zeros<float>((size_t) BR * BK);
        int32_t* b_sel = zeros<int32_t>((size_t) BR * 2048);
        void* b_top = zeros<uint8_t>(idx_topk_scratch_bytes(BR, 2048, BK));
        float *b_q = dev(rnd((size_t) BR * heads * D, -1, 1, 49)), *b_o = zeros<float>((size_t) BR * heads * D);
        void* b_scr = zeros<uint8_t>(attn_scratch_bytes(BR, heads, 2048, BK));
        uint8_t* b_idx_strided = zeros<uint8_t>((size_t) BK * 5376);
        SdsaCache b_old = bc;
        b_old.idx = b_idx_strided;
        b_old.cs = 5376;
        SdsaCache b_contig = bc;
        b_contig.idx_cs = kIdxRowBytes;
        std::printf("bench idx_scores 2048 rows x 16384 keys, old stride 5376: %.0f us, contiguous: %.0f us\n",
                    time_us([&] { idx_scores(b_qf, b_qw, d_bp, BR, ih, 2048, b_old, BK, b_sc, BK, nullptr); }, 3),
                    time_us([&] { idx_scores(b_qf, b_qw, d_bp, BR, ih, 2048, b_contig, BK, b_sc, BK, nullptr); }, 3));
        std::printf("bench idx_scores 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_scores(b_qf, b_qw, d_bp, BR, ih, 2048, bc, BK, b_sc, BK, nullptr); }, 3));
        for (const int64_t PK : {16384, 65536}) {
            const int PR = 256;
            std::vector<int32_t> pp(PR, (int32_t) (PK - 1));
            int32_t* d_pp = dev(pp);
            float* d_pqf = dev(rnd((size_t) PR * ih * kIdxDim, -1, 1, (unsigned) (60 + PK / 16384)));
            float* d_pqw = dev(rnd((size_t) PR * ih, 0, 1, (unsigned) (70 + PK / 16384)));
            float* d_ps = zeros<float>((size_t) PR * PK);
            uint8_t* d_pidx = zeros<uint8_t>((size_t) PK * kIdxRowBytes);
            SdsaCache pc;
            pc.kv = bc.kv;
            pc.idx = d_pidx;
            std::printf("bench idx_scores %d rows x %lld keys: %.0f us\n", PR, (long long) PK,
                        time_us([&] { idx_scores(d_pqf, d_pqw, d_pp, PR, ih, 2048, pc, PK, d_ps, PK, nullptr); }, 3));
            for (void* p : {(void*) d_pp, (void*) d_pqf, (void*) d_pqw, (void*) d_ps, (void*) d_pidx}) cudaFree(p);
        }
        std::printf("bench idx_topk 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_topk(b_sc, BK, d_bp, BR, 2048, BK, b_sel, b_top, nullptr); }, 3));
        for (const int64_t PK : {16384, 65536}) {
            const int PR = 256, PT = 2048;
            std::vector<int32_t> pp(PR, (int32_t) (PK - 1));
            int32_t* d_pp = dev(pp);
            float* d_ps = dev(rnd((size_t) PR * PK, -1, 1, 55));
            int32_t* d_pout = zeros<int32_t>((size_t) PR * PT);
            void* d_ptop = zeros<uint8_t>(idx_topk_scratch_bytes(PR, PT, PK));
            std::printf("bench idx_topk %d rows x %lld keys: %.0f us\n", PR, (long long) PK,
                        time_us([&] { idx_topk(d_ps, PK, d_pp, PR, PT, PK, d_pout, d_ptop, nullptr); }, 3));
            for (void* p : {(void*) d_pp, (void*) d_ps, (void*) d_pout, d_ptop}) cudaFree(p);
        }
        std::printf("bench sdsa_attend 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, BK, b_scr, b_o, nullptr); }, 3));
        for (const int dk : {1024, 2048}) {   // a decode window's row: the last position, its dk chosen keys
            std::printf("bench sdsa_attend 1 row x %d keys x 16 heads: %.1f us\n", dk,
                        time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp + BR - 1, b_sel, 1, heads, dk, scale, bc, BK, b_scr,
                                                  b_o, nullptr); }, 200));
        }
        std::printf("bench sdsa_attend_rows 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend_rows(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, b_o, nullptr); }, 3));
        for (const int64_t LK : {16354, 61925, 121991, 237471}) {   // a decode window at a long context: its rows are the last positions
            const int jh = 4;
            SdsaCache lc;
            lc.kv = zeros<uint8_t>((size_t) LK * kv_row_bytes(KvFmt::Fp8));
            lc.idx = zeros<uint8_t>((size_t) LK * kIdxRowBytes);
            for (const int LR : {1, 6, 16}) {
                std::vector<int32_t> lp(LR), ls((size_t) LR * 2048);
                for (int r = 0; r < LR; ++r) lp[r] = (int32_t) (LK - LR + r);
                for (int r = 0; r < LR; ++r)
                    for (int j = 0; j < 2048; ++j) ls[(size_t) r * 2048 + j] = (int32_t) (j * (LK / 2048));
                int32_t *d_lp = dev(lp), *d_ls = dev(ls);
                float *l_qf = dev(rnd((size_t) LR * jh * kIdxDim, -1, 1, 51)), *l_qw = dev(rnd((size_t) LR * jh, 0, 1, 52));
                const int64_t ld = (LK + 3) / 4 * 4;
                float* l_sc = dev(rnd((size_t) LR * ld, -1, 1, 53));
                int32_t* l_sel = zeros<int32_t>((size_t) LR * 2048);
                float *l_q = dev(rnd((size_t) LR * heads * D, -1, 1, 54)), *l_o = zeros<float>((size_t) LR * heads * D);
                void* l_scr = zeros<uint8_t>(attn_scratch_bytes(LR, heads, 2048, LK));
                void* l_top = zeros<uint8_t>(idx_topk_scratch_bytes(LR, 2048, LK));
                std::printf("bench decode %2d rows x %6lld keys: idx_scores %.0f us, idx_topk %.0f us, sdsa_attend %.0f us\n", LR,
                            (long long) LK,
                            time_us([&] { idx_scores(l_qf, l_qw, d_lp, LR, jh, 2048, lc, LK, l_sc, ld, nullptr); }, 10),
                            time_us([&] { idx_topk(l_sc, ld, d_lp, LR, 2048, LK, l_sel, l_top, nullptr); }, 10),
                            time_us([&] { sdsa_attend(l_q, (int64_t) heads * D, d_lp, d_ls, LR, heads, 2048, scale, lc, LK, l_scr, l_o, nullptr); }, 10));
                for (void* p : {(void*) d_lp, (void*) d_ls, (void*) l_qf, (void*) l_qw, (void*) l_sc, (void*) l_sel, (void*) l_q, (void*) l_o, l_scr, l_top})
                    cudaFree(p);
            }
            cudaFree(lc.kv);
            cudaFree(lc.idx);
        }
        for (void* p : {(void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_iq, (void*) d_qf, (void*) d_qw, (void*) d_sc,
                        (void*) d_isel, (void*) bc.kv, (void*) bc.idx, (void*) d_bp, (void*) b_qf, (void*) b_qw,
                        (void*) b_sc, (void*) b_sel, b_top, (void*) b_q, (void*) b_o, b_scr, (void*) b_idx_strided})
            cudaFree(p);
    }
    for (void* p : {(void*) c.kv, (void*) c.idx, (void*) d_kv, (void*) d_pos, (void*) d_q, (void*) d_qp, (void*) d_sel, scr,
                    (void*) d_o})
        cudaFree(p);
}

// The top-k of long rows over several blocks: the keys the reference takes, in position order, and the same keys as one block
// a row (`wide` rows fill any card, so those take the whole-row kernel).
// Rows whose FP8 codes but one a half are subnormal: the attention's outputs there are of those codes, which a tensor core's
// BF16 operands hold as normal numbers or as subnormal ones.
void test_small_codes() {
    const int P = 40, heads = 8, D = kSdsaHeadDim, half = D / 2;
    std::mt19937 gen(43);
    std::vector<float> kv((size_t) P * 2 * D), q = rnd((size_t) P * heads * D, -64, 64, 44);
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = i % half == 0 ? 448.f : (float) ((int) (gen() % 15) - 7) / 512.f;
    for (size_t i = 0; i < q.size(); i += half) q[i] = 0.f;
    std::vector<int32_t> pos(P);
    std::iota(pos.begin(), pos.end(), 0);
    SdsaCache c;
    c.fmt = KvFmt::Fp8;
    c.kv = zeros<uint8_t>((size_t) P * kv_row_bytes(c.fmt));
    float *d_kv = dev(kv), *d_q = dev(q), *d_o = zeros<float>(q.size());
    int32_t *d_pos = dev(pos), *d_sel = zeros<int32_t>((size_t) P * 64);
    kv_store(d_kv, d_kv + D, 2 * D, d_pos, P, c, nullptr);
    const auto rows = host(c.kv, (size_t) P * kv_row_bytes(c.fmt));
    std::vector<double> ref(q.size());
    for (int r = 0; r < P; ++r)
        for (int h = 0; h < heads; ++h) {
            const size_t at = ((size_t) r * heads + h) * D;
            double sum = 0;
            for (int k = 0; k <= r; ++k) {
                const uint8_t* row = rows.data() + (size_t) k * kv_row_bytes(c.fmt);
                double d = 0;
                for (int i = 0; i < D; ++i) d += bf16_round(q[at + i]) * kv_host(row, 0, i, c.fmt);
                const double p = std::exp(d);
                sum += p;
                for (int i = 0; i < D; ++i) ref[at + i] += p * kv_host(row, 1, i, c.fmt);
            }
            for (int i = 0; i < D; ++i) ref[at + i] = i % half ? ref[at + i] / sum : 0;
        }
    void* scr = zeros<uint8_t>(attn_scratch_bytes(P, heads, 64, P));
    for (const bool chunk : {false, true}) {
        if (chunk) sdsa_attend_rows(d_q, (int64_t) heads * D, d_pos, d_sel, P, heads, 64, 1.f, c, d_o, nullptr);
        else sdsa_attend(d_q, (int64_t) heads * D, d_pos, d_sel, P, heads, 64, 1.f, c, P, scr, d_o, nullptr);
        auto o = host(d_o, q.size());
        for (size_t i = 0; i < o.size(); i += half) o[i] = 0;
        double off = 0;
        for (size_t i = 0; i < o.size(); ++i) off = std::max(off, std::fabs(o[i] - ref[i]) * 512 / 7);
        std::printf("%s of subnormal FP8 codes: %.2e of their largest\n", chunk ? "sdsa_attend_rows" : "sdsa_attend", off);
        expect(off < 2e-2, "the attention of subnormal FP8 codes");
    }
    for (void* p : {(void*) c.kv, (void*) d_kv, (void*) d_q, (void*) d_o, (void*) d_pos, (void*) d_sel, scr}) cudaFree(p);
}

void test_topk_split() {
    const int top_k = 2048, few = 8, wide = 512;
    const int64_t LK = 262144;
    struct Case {
        const char* name;
        int64_t n;
        int kind;
    };
    for (const Case cs : {Case{"random", 200000, 0}, Case{"ties", 150001, 1}, Case{"ties above the rest", 66000, 2},
                          Case{"two chunks", 40000, 0}, Case{"one chunk", 15000, 0}, Case{"cut between buckets", 237471, 3},
                          Case{"one bucket", 262144, 4}, Case{"tail", 2049, 0}, Case{"4096", 4096, 1}, Case{"4097", 4097, 0}, Case{"the list full", 5120, 0},
                          Case{"5121", 5121, 1}, Case{"8192 ties", 8192, 2}, Case{"8193", 8193, 4}, Case{"16384", 16384, 0}, Case{"16385 of one score", 16385, 4},
                          Case{"16381 rising", 16381, 5}, Case{"rising", 131070, 5}, Case{"the last keys", 100003, 6}}) {
        auto v = rnd((size_t) LK, -1, 1, 70 + cs.kind);
        if (cs.kind == 1)
            for (auto& x : v) x = std::floor(x * 8.f) / 8.f;
        if (cs.kind == 2)
            for (size_t i = 0; i < v.size(); i += 13) v[i] = 2.f;
        if (cs.kind == 3)
            for (size_t i = 0; i < v.size(); ++i) v[i] = i < top_k ? 1.f : -1.f;
        if (cs.kind == 4) std::fill(v.begin(), v.end(), 1.f);
        if (cs.kind == 5)
            for (size_t i = 0; i < v.size(); ++i) v[i] = (float) i;   // every key passes the floor of those before it
        if (cs.kind == 6)
            for (int64_t i = cs.n - 5000; i < cs.n; ++i) v[(size_t) i] += 2.f;   // one block's list overflows
        float* d_s = dev(v);
        const std::vector<int32_t> pw(wide, (int32_t) (cs.n - 1));
        int32_t *d_pw = dev(pw), *d_a = zeros<int32_t>((size_t) few * top_k), *d_b = zeros<int32_t>((size_t) wide * top_k);
        void* scr = zeros<uint8_t>(idx_topk_scratch_bytes(few, top_k, LK));
        void* scr_w = zeros<uint8_t>(idx_topk_scratch_bytes(wide, top_k, LK));
        std::vector<int> k((size_t) cs.n);
        std::iota(k.begin(), k.end(), 0);
        std::stable_sort(k.begin(), k.end(), [&](int x, int y) { return v[(size_t) x] > v[(size_t) y]; });
        k.resize(top_k);
        std::sort(k.begin(), k.end());
        for (const int64_t most : {cs.n, LK})
            for (const int rows : {1, 3, few, 40, wide}) {
                int32_t* const d_sel = rows > few ? d_b : d_a;
                cudaMemset(d_sel, 0xFF, (size_t) rows * top_k * sizeof(int32_t));
                idx_topk(d_s, 0, d_pw, rows, top_k, most, d_sel, rows > few ? scr_w : scr, nullptr);
                const auto got = host(d_sel, (size_t) rows * top_k);
                bool same = true;
                for (int r = 0; r < rows; ++r) same = same && std::equal(k.begin(), k.end(), got.begin() + (size_t) r * top_k);
                expect(same, ("idx_topk of " + std::to_string(rows) + " rows, at most " + std::to_string(most) + " keys: " + cs.name).c_str());
            }
        for (void* p : {(void*) d_s, (void*) d_pw, (void*) d_a, (void*) d_b, scr, scr_w}) cudaFree(p);
    }
}

// Rows whose head weights and keys whose scales are not finite: every score is held to +-1e37, a NaN to the least, each such
// row still gets its top_k keys in order, and the rows and keys beside them keep their bits.
void test_scores_not_finite() {
    const int heads = 4, top_k = 2048;
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    for (const int n : {3000, 9000, 40000}) {   // in a block's registers, by its list, sifted
        std::mt19937 gen(90);
        std::vector<uint8_t> keys((size_t) n * kIdxRowBytes);
        const auto scale_of = [&](std::vector<uint8_t>& k, int at, float s) { std::memcpy(k.data() + (size_t) at * kIdxRowBytes + kIdxDim, &s, 4); };
        for (int k = 0; k < n; ++k) {
            for (int i = 0; i < kIdxDim; ++i) keys[(size_t) k * kIdxRowBytes + i] = (uint8_t) (gen() % 0x60 | (gen() & 1) << 7);
            scale_of(keys, k, 0.01f + (float) (gen() % 100) * 1e-3f);
        }
        auto bad = keys;
        scale_of(bad, 7, nan);
        scale_of(bad, 11, inf);
        SdsaCache c, cb;
        c.idx = dev(keys), cb.idx = dev(bad);
        const int64_t ld = (n + 15) / 16 * 16;
        for (const int rows : {1, 3, 8, 100}) {   // the window's kernels and the prompt's
            std::vector<int32_t> pos((size_t) rows);
            for (int r = 0; r < rows; ++r) pos[(size_t) r] = n - rows + r;
            const auto qw = rnd((size_t) rows * heads, 0.1f, 1, 91);
            auto qb = qw;
            for (int r = 0; r < rows; ++r)
                if (r % 5 != 1) qb[(size_t) r * heads + r % heads] = r % 5 == 0 ? nan : r % 5 == 2 ? inf : r % 5 == 3 ? -inf : 1e38f;
            int32_t *d_pos = dev(pos), *d_sel = zeros<int32_t>((size_t) rows * top_k);
            float *d_qf = dev(rnd((size_t) rows * heads * kIdxDim, -1, 1, 92)), *d_qw = dev(qw), *d_qb = dev(qb);
            float *d_s = zeros<float>((size_t) rows * ld), *d_sb = zeros<float>((size_t) rows * ld);
            void* scr = zeros<uint8_t>(idx_topk_scratch_bytes(rows, top_k, n));
            idx_scores(d_qf, d_qw, d_pos, rows, heads, top_k, c, n, d_s, ld, nullptr);
            idx_scores(d_qf, d_qb, d_pos, rows, heads, top_k, cb, n, d_sb, ld, nullptr);
            idx_topk(d_sb, ld, d_pos, rows, top_k, n, d_sel, scr, nullptr);
            const auto s = host(d_s, (size_t) rows * ld), sb = host(d_sb, (size_t) rows * ld);
            const auto sel = host(d_sel, (size_t) rows * top_k);
            bool held = true, same = true, right = true;
            for (int r = 0; r < rows; ++r) {
                const float *a = s.data() + (size_t) r * ld, *b = sb.data() + (size_t) r * ld;
                std::vector<int> k((size_t) pos[(size_t) r] + 1);
                std::iota(k.begin(), k.end(), 0);
                for (const int i : k) {
                    held = held && std::fabs(b[i]) <= 1e37f;
                    if (r % 5 == 1 && i != 7 && i != 11) same = same && std::memcmp(a + i, b + i, 4) == 0;
                }
                held = held && b[7] == -1e37f && (r % 5 != 0 || b[20] == -1e37f);
                std::stable_sort(k.begin(), k.end(), [&](int x, int y) { return b[x] > b[y]; });
                k.resize(top_k);
                std::sort(k.begin(), k.end());
                right = right && std::equal(k.begin(), k.end(), sel.begin() + (size_t) r * top_k);
            }
            const std::string of = std::to_string(rows) + " rows of " + std::to_string(n) + " keys, some not finite: ";
            expect(held, (of + "the scores are").c_str());
            expect(same, (of + "the rows beside them keep their bits").c_str());
            expect(right, (of + "every row has its top_k").c_str());
            for (void* p : {(void*) d_pos, (void*) d_sel, (void*) d_qf, (void*) d_qw, (void*) d_qb, (void*) d_s, (void*) d_sb, scr}) cudaFree(p);
        }
        cudaFree(c.idx);
        cudaFree(cb.idx);
    }
}

// ---- 4. the vision glue ---------------------------------------------------------------------------------------------
void test_vision() {
    const int gx = 6, gy = 4, rows = gx * gy, heads = 2, hd = 64;
    const float theta = 10000.f;
    auto qkv = rnd((size_t) rows * 3 * heads * hd, -2, 2, 61);
    float* d_qkv = dev(qkv);
    uint16_t *d_q = zeros<uint16_t>((size_t) rows * heads * hd), *d_k = zeros<uint16_t>((size_t) rows * heads * hd),
             *d_v = zeros<uint16_t>((size_t) rows * heads * hd);
    v_qkv_rope(d_qkv, rows, gx, heads, hd, theta, d_q, d_k, d_v, nullptr);
    const auto q = host(d_q, (size_t) rows * heads * hd), v = host(d_v, (size_t) rows * heads * hd);
    // pair i of a head: (2i, 2i + 1); the first half of the pairs turn by the row, the second by the column, frequency
    // theta^(-2m / hd) with m = 2i (first half) or 2(i - half) + 1 (second half)
    double qerr = 0, verr = 0;
    const int half = hd / 4;
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h)
            for (int i = 0; i < hd / 2; ++i) {
                const int m = i < half ? 2 * i : 2 * (i - half) + 1;
                const double f = std::pow((double) theta, -2.0 * m / hd), a = (i < half ? r / gx : r % gx) * f;
                const double x0 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i], x1 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i + 1];
                const double y0 = x0 * std::cos(a) - x1 * std::sin(a), y1 = x0 * std::sin(a) + x1 * std::cos(a);
                const size_t at = ((size_t) r * heads + h) * hd + 2 * i;
                qerr = std::max({qerr, std::fabs(bf16(q[at]) - y0), std::fabs(bf16(q[at + 1]) - y1)});
                verr = std::max(verr, (double) std::fabs(bf16(v[at]) - qkv[(size_t) r * 3 * heads * hd + 2 * heads * hd + h * hd + 2 * i]));
            }
    expect(qerr < 0.02 && verr < 0.01, "v_qkv_rope");

    auto s = rnd(5 * 77, -8, 8, 62);
    float* d_s = dev(s);
    uint16_t* d_p = zeros<uint16_t>(s.size());
    v_softmax_bf16(d_s, 5, 77, d_p, nullptr);
    const auto p = host(d_p, s.size());
    double perr = 0;
    for (int r = 0; r < 5; ++r) {
        double mx = -1e300, sum = 0;
        for (int i = 0; i < 77; ++i) mx = std::max(mx, (double) s[r * 77 + i]);
        for (int i = 0; i < 77; ++i) sum += std::exp(s[r * 77 + i] - mx);
        for (int i = 0; i < 77; ++i) perr = std::max(perr, std::fabs(bf16(p[r * 77 + i]) - std::exp(s[r * 77 + i] - mx) / sum));
    }
    expect(perr < 4e-3, "v_softmax_bf16");

    // unfold: merged row (y, x) holds, for each channel c, the patches (2y + dy, 2x + dx) at c * 4 + dy * 2 + dx
    const int w = 8;
    std::vector<uint16_t> xin((size_t) rows * w);
    for (size_t i = 0; i < xin.size(); ++i) xin[i] = (uint16_t) i;
    uint16_t* d_x = dev(xin);
    uint16_t* d_u = zeros<uint16_t>(xin.size());
    v_unfold2(d_x, gx, gy, w, d_u, nullptr);
    const auto u = host(d_u, xin.size());
    bool ok = true;
    for (int y = 0; y < gy / 2; ++y)
        for (int x = 0; x < gx / 2; ++x)
            for (int c = 0; c < w; ++c)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        ok = ok && u[((size_t) y * (gx / 2) + x) * 4 * w + c * 4 + dy * 2 + dx] ==
                                       xin[((size_t) (2 * y + dy) * gx + 2 * x + dx) * w + c];
    expect(ok, "v_unfold2");

    auto gu = rnd(3 * 2 * 40, -4, 4, 63);
    float* d_gu = dev(gu);
    uint16_t* d_h = zeros<uint16_t>(3 * 40);
    v_swiglu(d_gu, 3, 40, d_h, nullptr);
    const auto hh = host(d_h, 3 * 40);
    double herr = 0;
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < 40; ++i) {
            const double g = gu[r * 80 + i], ref = g * sig(g) * gu[r * 80 + 40 + i];
            herr = std::max(herr, std::fabs(bf16(hh[r * 40 + i]) - ref) / (std::fabs(ref) + 1e-2));
        }
    expect(herr < 8e-3, "v_swiglu");
    for (void* x : {(void*) d_qkv, (void*) d_q, (void*) d_k, (void*) d_v, (void*) d_s, (void*) d_p, (void*) d_x, (void*) d_u,
                    (void*) d_gu, (void*) d_h})
        cudaFree(x);
}

// ---- the drafter's steps between its products ------------------------------------------------------------------------
/// Both cards' halves of a step on this one card, a stream each, which exchange what they make.
struct TwoCards {
    int rows, width;
    bool ints;
    cudaStream_t s[2];
    uint32_t *words[2][2], *abort = zeros<uint32_t>(1);   // by card and turn
    int turn = 0;
    DraftRows out[2];
    TwoCards(int rows, int width, bool ints) : rows(rows), width(width), ints(ints) {
        for (int c : {0, 1}) {
            cudaStreamCreate(&s[c]);
            for (uint32_t*& w : words[c]) w = zeros<uint32_t>((size_t) rows * draft_share_words(width));
            out[c].width = width, out[c].card = c;
            if (ints) out[c].ints = i8_room(rows, width);
            else out[c].half = zeros<uint16_t>((size_t) rows * width);
        }
    }
    ~TwoCards() {
        for (int c : {0, 1}) {
            cudaStreamDestroy(s[c]);
            for (void* p : {(void*) words[c][0], (void*) words[c][1], (void*) out[c].half, (void*) out[c].ints.q, (void*) out[c].ints.s}) cudaFree(p);
        }
        cudaFree(abort);
    }
    template <class Fn>
    void run(Fn&& step) {
        for (int c : {0, 1}) out[c].share = {words[1 - c][turn], words[c][turn], abort};
        for (int c : {1, 0}) step(c, out[c], s[c]);
        turn ^= 1;
    }
    void wait() {
        for (int c : {0, 1}) cudaStreamSynchronize(s[c]);
    }
    template <class Fn>
    double time(Fn&& step) {
        const auto from = std::chrono::steady_clock::now();
        for (int n = 0; n < 200; ++n) run(step);
        wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count() / 200;
    }
    /// step(card, its rows, its stream) on both; the largest error of the rows both cards hold against `ref`: of BF16 values over
    /// their size, of int8 ones in steps of their group.
    template <class Fn>
    double error(const std::vector<double>& ref, double least, Fn&& step) {
        run(step);
        wait();
        bool empty = host(abort, 1)[0] == 0;
        for (int c : {0, 1})
            for (const uint32_t* const at : words[c])
                for (const uint32_t w : host(at, (size_t) rows * draft_share_words(width))) empty = empty && w == 0;
        expect(empty, "a drafter step takes every word and leaves it empty");
        double e = 0;
        if (!ints) {
            const auto h = host(out[0].half, ref.size());
            expect(h == host(out[1].half, ref.size()), "both cards hold a drafter step's rows");
            for (size_t i = 0; i < ref.size(); ++i) e = std::max(e, std::fabs(bf16(h[i]) - ref[i]) / (std::fabs(ref[i]) + least));
            return e;
        }
        const auto w = host(out[0].ints.q, ref.size() / 4);
        const auto sc = host(out[0].ints.s, ref.size() / 128);
        expect(w == host(out[1].ints.q, w.size()) && sc == host(out[1].ints.s, sc.size()), "both cards hold a drafter step's rows");
        for (size_t i = 0; i < ref.size(); ++i) {
            const int l = i % 128 / 4;
            const uint32_t word = w[i / 128 * 32 + (l & 16) + 4 * (l & 3) + 2 * ((l >> 3) & 1) + ((l >> 2) & 1)];
            e = std::max(e, std::fabs((int8_t) (word >> (8 * (i % 4))) - ref[i] / sc[i / 128]));
        }
        return e;
    }
};
void test_draft_attn() {
    const int H = 16, KV = 2, D = 128;
    struct Case {
        int rows, cells, window, pos, floor;
        bool causal;
    };
    // a context that does not fill the window, one that does, rings that have come round, a floor inside the window, a long ring
    for (const Case c : {Case{8, 2176, 2048, 5, 0, true}, {8, 2176, 2048, 2100, 0, true}, {8, 2176, 2048, 70001, 0, true}, {8, 2176, 2048, 6000, 5990, true},
                         {1, 2176, 2048, 1, 0, true}, {16, 2176, 2048, 9000, 0, false}, {5, 128, 100, 777, 700, false}, {16, 16512, 16384, 40000, 0, true}}) {
        const auto q = rnd((size_t) c.rows * H * D, -1.5f, 1.5f, 90), kf = rnd((size_t) c.cells * KV * D, -1.5f, 1.5f, 91),
                   vf = rnd((size_t) c.cells * KV * D, -3, 3, 92);
        const auto halves = [](const std::vector<float>& x) {
            std::vector<uint16_t> h(x.size());
            std::transform(x.begin(), x.end(), h.begin(), granite::kernels::f16_from_f32);
            return h;
        };
        const auto k = halves(kf), v = halves(vf);
        std::vector<double> ref((size_t) c.rows * H * D);
        const int last = c.pos + c.rows - 1;
        for (int row = 0; row < c.rows; ++row) {
            const int from = std::max({0, c.floor, c.pos + row - c.window + 1}), to = c.causal ? c.pos + row : last;
            for (int h = 0; h < H; ++h) {
                std::vector<double> s(to - from + 1);
                double most = -1e30, sum = 0;
                double* const o = &ref[((size_t) row * H + h) * D];
                const auto at = [&](int p) { return ((size_t) (p % c.cells) * KV + h / (H / KV)) * D; };
                for (int p = from; p <= to; ++p) {
                    double t = 0;
                    for (int d = 0; d < D; ++d) t += (double) q[((size_t) row * H + h) * D + d] * granite::kernels::f32_from_f16(k[at(p) + d]);
                    most = std::max(most, s[p - from] = t / std::sqrt((double) D));
                }
                for (int p = from; p <= to; ++p) {
                    const double w = std::exp(s[p - from] - most);
                    sum += w;
                    for (int d = 0; d < D; ++d) o[d] += w * granite::kernels::f32_from_f16(v[at(p) + d]);
                }
                for (int d = 0; d < D; ++d) o[d] /= sum;
            }
        }
        const auto heads = [&](const auto& x, size_t rows, int n, int card) {   // a card's of n heads a row
            std::decay_t<decltype(x)> o;
            for (size_t row = 0; row < rows; ++row) o.insert(o.end(), x.begin() + (2 * row + card) * n / 2 * D, x.begin() + (2 * row + card + 1) * n / 2 * D);
            return o;
        };
        DraftAttn a[2];
        void* scratch[2];
        for (int card : {0, 1}) {
            DraftAttn& x = a[card];
            x.q = dev(heads(q, c.rows, H, card));
            x.k = dev(heads(k, c.cells, KV, card));
            x.v = dev(heads(v, c.cells, KV, card));
            x.pos = dev(std::vector<int32_t>{c.pos});
            x.floor = dev(std::vector<int32_t>{c.floor});
            x.rows = c.rows, x.heads = H / 2, x.kv_heads = KV / 2, x.cells = c.cells, x.window = c.window, x.causal = c.causal;
            scratch[card] = zeros<uint8_t>(draft_attn_scratch_bytes(c.rows, H / 2, KV / 2, c.cells));
        }
        const auto step = [&](int card, const DraftRows& out, cudaStream_t s) {
            a[card].out = out;
            draft_attn(a[card], scratch[card], s);
        };
        double peak = 0;
        for (const double x : ref) peak = std::max(peak, std::fabs(x));
        TwoCards halves_of(c.rows, H * D, false), ints_of(c.rows, H * D, true);
        const double worst = halves_of.error(ref, peak, step), steps = ints_of.error(ref, 0, step);
        std::printf("draft_attn %2d rows, %5d cells, position %5d: BF16 %.2g of the peak, int8 %.2f steps\n", c.rows, c.cells, c.pos, worst, steps);
        expect(worst < 5e-3 && steps < 0.6, "draft_attn against the host");
        for (int card : {0, 1})
            for (const void* x : {(const void*) a[card].q, (const void*) a[card].k, (const void*) a[card].v, (const void*) a[card].pos,
                                  (const void*) a[card].floor, (const void*) scratch[card]})
                cudaFree(const_cast<void*>(x));
    }
}

void test_draft() {
    const int T = 8, W = 3072, G = 16, groups = W / G, C = 2 * 4 * groups;
    const double eps = 1e-6;
    const auto x = rnd((size_t) T * W, -2, 2, 70), dyn = rnd((size_t) T * C, -0.5f, 0.5f, 72), base = rnd((size_t) 4 * W, -1, 1, 73),
               norm = rnd(W, 0.5f, 1.5f, 74), res = rnd((size_t) T * W, -3, 3, 75);
    float *d_x = dev(x), *d_base = dev(base), *d_norm = dev(norm), *d_res = dev(res), *d_y = zeros<float>(x.size());
    float* d_dyn[2];
    for (int card : {0, 1}) {   // a side's rows of its half's groups
        std::vector<float> half((size_t) T * C / 2);
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < 8; ++k)
                std::copy_n(&dyn[(size_t) t * C + k * groups + card * groups / 2], groups / 2, &half[(size_t) t * C / 2 + k * groups / 2]);
        d_dyn[card] = dev(half);
    }
    const auto conv = [&](int card) { return DraftConv{d_base, d_dyn[card], C / 2, G}; };
    std::vector<double> in(x.size());
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < W; ++i)
            for (int k = 0; k < 4 && k <= t; ++k)
                in[(size_t) t * W + i] += ((double) base[(size_t) k * W + i] + dyn[(size_t) t * C + k * groups + i / G]) * x[(size_t) (t - k) * W + i];
    TwoCards halves(T, W, false), ints(T, W, true);
    const auto conv_in = [&](int card, const DraftRows& out, cudaStream_t s) { draft_conv_in(conv(card), d_x, out, T, s); };
    expect(halves.error(in, 1e-2, conv_in) < 5e-3 && ints.error(in, 0, conv_in) < 0.501, "draft_conv_in");

    auto sum = in, out = in;
    for (int t = 0; t < T; ++t) {
        double ss = 0;
        for (int i = 0; i < W; ++i) sum[(size_t) t * W + i] += res[(size_t) t * W + i], ss += sum[(size_t) t * W + i] * sum[(size_t) t * W + i];
        for (int i = 0; i < W; ++i) out[(size_t) t * W + i] = sum[(size_t) t * W + i] / std::sqrt(ss / W + eps) * norm[i];
    }
    // the cards' halves of the residual and of the normed rows lie side by side
    expect(halves.error(out, 1e-2, [&](int card, const DraftRows& to, cudaStream_t s) { draft_conv_out(conv(card), d_x, d_res, d_norm, (float) eps, d_y, to, T, s); }) < 5e-3,
           "draft_conv_out: the rows");
    expect(rel_err(host(d_res, sum.size()), sum, 1e-1) < 1e-5, "draft_conv_out: the residual");
    expect(rel_err(host(d_y, out.size()), out, 1e-1) < 1e-5, "draft_conv_out: the normed rows");
    uint16_t* const d_href = zeros<uint16_t>(x.size());
    bf16_rows(d_y, d_href, (int64_t) out.size(), nullptr);
    expect(host(halves.out[0].half, out.size()) == host(d_href, out.size()), "draft_conv_out: the BF16 rounding is bf16_rows' bits");
    expect(ints.error(out, 0, [&](int, const DraftRows& to, cudaStream_t s) { draft_conv_out({}, nullptr, d_res, d_norm, (float) eps, nullptr, to, T, s); }) < 0.501,
           "draft_conv_out: the norm alone");

    std::vector<double> act((size_t) T * W);   // each card [gates, ups] of its half
    std::vector<float> gu[2];
    for (int card : {0, 1}) gu[card] = rnd((size_t) T * W, -2, 2, 76 + card);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < W; ++i) {
            const float* const own = &gu[i / (W / 2)][(size_t) t * W + i % (W / 2)];
            act[(size_t) t * W + i] = own[0] * sig(own[0]) * own[W / 2];
        }
    float* const d_gu[2] = {dev(gu[0]), dev(gu[1])};
    const auto swiglu = [&](int card, const DraftRows& to, cudaStream_t s) { draft_swiglu(d_gu[card], to, T, s); };
    expect(halves.error(act, 1e-2, swiglu) < 5e-3 && ints.error(act, 0, swiglu) < 0.501, "draft_swiglu");
    std::printf("bench a drafter's steps, both halves on this card: conv_in %.1f us, conv_out %.1f, swiglu %.1f\n",
                ints.time(conv_in), halves.time([&](int card, const DraftRows& to, cudaStream_t s) { draft_conv_out(conv(card), d_x, d_res, d_norm, (float) eps, d_y, to, T, s); }),
                ints.time(swiglu));
    for (int n = 0; n < 4000; ++n) ints.run(conv_in), halves.run([&](int, const DraftRows& to, cudaStream_t s) { draft_conv_out({}, nullptr, d_res, d_norm, (float) eps, nullptr, to, T, s); });
    expect(ints.error(in, 0, conv_in) < 0.501, "draft_conv_in after 4,000 exchanges without a wait");
    for (void* p : {(void*) d_x, (void*) d_dyn[0], (void*) d_dyn[1], (void*) d_base, (void*) d_norm, (void*) d_res, (void*) d_y, (void*) d_href, (void*) d_gu[0], (void*) d_gu[1]})
        cudaFree(p);
}

// ---- 5. the MXFP8, MXFP6 and BF16 products --------------------------------------------------------------------------

// An MXFP8 matrix [rows][k] of normal values as a converter leaves them: a block of 128 values is 4 UE8M0 scales (each a
// power of two that puts its 32 values' largest under E4M3's 448), then the values' nearest E4M3 codes.
std::vector<uint8_t> mx_matrix(int rows, int k, unsigned seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.f, 0.02f);
    std::vector<uint8_t> w((size_t) rows * (k / 128) * 132);
    float v[32];
    for (size_t b = 0; b < w.size() / 132; ++b) {
        uint8_t* p = w.data() + b * 132;
        for (int u = 0; u < 4; ++u) {
            float top = 0.f;
            for (float& x : v) top = std::max(top, std::fabs(x = d(g)));
            const int e = (int) std::ceil(std::log2(top / 448.f));
            p[u] = (uint8_t) (127 + e);
            for (int i = 0; i < 32; ++i) {
                const float a = std::ldexp(std::fabs(v[i]), -e);
                int ex = std::max(-6, std::min(8, (int) std::floor(std::log2(std::max(a, 1e-30f)))));
                int m = (int) std::lround(a * std::ldexp(8.f, -ex)) - (a < std::ldexp(1.f, -6) ? 0 : 8);
                if (m > 7) { m = 0; ++ex; }
                const int code = a < std::ldexp(1.f, -6) ? std::min(m, 7) : std::min((ex + 7) << 3 | m, 0x7E);
                p[4 + 32 * u + i] = (uint8_t) (code | (v[i] < 0 ? 0x80 : 0));
            }
        }
    }
    return w;
}

// A group of 32 E2M3 codes as MXFP6 stores it: four words, then four halves; word t and half t hold, from the low bits,
// the codes of values 4 t to 4 t + 3 and 16 + 4 t to 19 + 4 t.
void pack_e2m3(const uint8_t* codes, uint8_t* group) {
    for (int t = 0; t < 4; ++t) {
        uint64_t bits = 0;
        for (int j = 0; j < 8; ++j) bits |= (uint64_t) (codes[(j < 4 ? 4 * t : 12 + 4 * t) + j] & 63) << (6 * j);
        const uint32_t lo = (uint32_t) bits;
        const uint16_t hi = (uint16_t) (bits >> 32);
        std::memcpy(group + 4 * t, &lo, 4);
        std::memcpy(group + 16 + 2 * t, &hi, 2);
    }
}
uint8_t e2m3_at(const uint8_t* group, int i) {
    const int t = i % 16 / 4, j = (i < 16 ? 0 : 4) + i % 4;
    uint32_t lo;
    uint16_t hi;
    std::memcpy(&lo, group + 4 * t, 4);
    std::memcpy(&hi, group + 16 + 2 * t, 2);
    return (uint8_t) ((((uint64_t) hi << 32 | lo) >> (6 * j)) & 63);
}
// An MXFP6 matrix [rows][k] as a converter leaves it: a block of 128 values is 4 UE8M0 scales, each a power of two that puts
// its 32 values' largest under E2M3's 7.5, then a group of the values' nearest codes.
std::vector<uint8_t> mx6_matrix(int rows, int k, unsigned seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.f, 0.02f);
    std::vector<uint8_t> w((size_t) rows * (k / 128) * 100);
    float v[32];
    uint8_t codes[32];
    for (size_t b = 0; b < w.size() / 100; ++b) {
        uint8_t* p = w.data() + b * 100;
        for (int u = 0; u < 4; ++u) {
            float top = 0.f;
            for (float& x : v) top = std::max(top, std::fabs(x = d(g)));
            const int e = (int) std::ceil(std::log2(top / 7.5f));
            p[u] = (uint8_t) (127 + e);
            for (int i = 0; i < 32; ++i) {
                const float a = std::min(7.5f, std::ldexp(std::fabs(v[i]), -e));
                const int step = a < 2.f ? 0 : a < 4.f ? 1 : 2;   // eighths, quarters, halves
                const int q = (int) std::lround(std::ldexp(a, 3 - step));
                codes[i] = (uint8_t) ((step == 0 ? q : 8 * (step + 1) + q - 8) | (v[i] < 0 ? 32 : 0));
            }
            pack_e2m3(codes, p + 4 + 24 * u);
        }
    }
    return w;
}

void test_products(int K) {
    namespace bk = granite::kernels;
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    constexpr int R = 64, C = 70;   // weight rows and activation columns
    const auto w = mx_matrix(R, K, 21);
    const auto x = rnd((size_t) C * K, -3, 3, 22);
    uint8_t* d_w = dev(w);
    float* d_x = dev(x);
    uint16_t* d_q = zeros<uint16_t>((size_t) C * K);
    float *d_y = zeros<float>((size_t) C * R), *d_one = zeros<float>(R), *d_part = zeros<float>((size_t) C * R);
    float* d_wide = zeros<float>((size_t) C * 2 * R);
    bf16_rows(d_x, d_q, (int64_t) C * K, st);
    mxfp8_mmvq(d_w, d_q, d_y, K, R, C, st);
    cudaStreamSynchronize(st);
    const auto q = host(d_q, (size_t) C * K);
    const auto y = host(d_y, (size_t) C * R);
    // the activations are their nearest BF16; the host's product of the values the card read
    bool nearest = true;
    for (size_t i = 0; i < q.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, &x[i], 4);
        nearest = nearest && q[i] == (uint16_t) ((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    }
    expect(nearest, "bf16_rows rounds to nearest even");
    std::vector<double> ref((size_t) C * R);
    for (int c = 0; c < C; ++c)
        for (int r = 0; r < R; ++r) {
            double acc = 0;
            for (int u = 0; u < K / 32; ++u) {
                const uint8_t* blk = w.data() + ((size_t) r * (K / 128) + u / 4) * 132;
                double dot = 0;
                for (int i = 0; i < 32; ++i) {
                    const uint32_t bits = (uint32_t) q[(size_t) c * K + 32 * u + i] << 16;
                    float v;
                    std::memcpy(&v, &bits, 4);
                    dot += (double) e4m3(blk[4 + 32 * (u & 3) + i]) * v;
                }
                acc += dot * std::ldexp(1.0, blk[u & 3] - 127);
            }
            ref[(size_t) c * R + r] = acc;
        }
    double worst = 0, scale = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        worst = std::max(worst, std::fabs(y[i] - ref[i]));
        scale = std::max(scale, std::fabs(ref[i]));
    }
    expect(worst < 1e-5 * scale, "mxfp8_mmvq against the host");
    {
        uint16_t* hy = zeros<uint16_t>(y.size());
        mxfp8_mmvq(d_w, d_q, hy, K, R, C, st);
        cudaStreamSynchronize(st);
        expect(host(hy, y.size()) == halves(y), "mxfp8_mmvq: the rows as FP16");
        cudaFree(hy);
    }
    // a column alone, a row range alone and a wider output stride: the bits of the whole call
    bool alone = true, ranged = true, strided = true;
    for (int c : {0, 7, 8, 15, 33, C - 1}) {
        mxfp8_mmvq(d_w, d_q + (size_t) c * K, d_one, K, R, 1, st);
        cudaStreamSynchronize(st);
        const auto one = host(d_one, R);
        alone = alone && std::memcmp(one.data(), y.data() + (size_t) c * R, R * 4) == 0;
    }
    mxfp8_mmvq(d_w + (size_t) 16 * (K / 128) * 132, d_q, d_part, K, 32, C, st);
    mxfp8_mmvq(d_w, d_q, d_wide, K, R, C, st, 2 * R);
    cudaStreamSynchronize(st);
    const auto part = host(d_part, (size_t) C * 32), wide = host(d_wide, (size_t) C * 2 * R);
    for (int c = 0; c < C; ++c) {
        ranged = ranged && std::memcmp(part.data() + (size_t) c * 32, y.data() + (size_t) c * R + 16, 32 * 4) == 0;
        strided = strided && std::memcmp(wide.data() + (size_t) c * 2 * R, y.data() + (size_t) c * R, R * 4) == 0;
    }
    mxfp8_mmvq(d_w, d_q, d_part, K, R, 12, st);
    cudaStreamSynchronize(st);
    const bool few = std::memcmp(host(d_part, (size_t) 12 * R).data(), y.data(), (size_t) 12 * R * 4) == 0;
    expect(few, "mxfp8_mmvq: a few columns have their bits among the others");
    // every finite code under a few scales, alone in its row against ones: the weight itself
    std::vector<uint8_t> codes((size_t) 256 * 132, 0);
    for (int r = 0; r < 256; ++r) {
        uint8_t* blk = codes.data() + (size_t) r * 132;
        for (int u = 0; u < 4; ++u) blk[u] = (uint8_t) (110 + 5 * (r % 7));
        blk[4 + r % 128] = (r & 0x7F) == 0x7F ? 0 : (uint8_t) r;
    }
    uint8_t* d_codes = dev(codes);
    float* d_ones = dev(std::vector<float>(128, 1.f));
    bf16_rows(d_ones, d_q, 128, st);
    mxfp8_mmvq(d_codes, d_q, d_wide, 128, 256, 1, st);
    cudaStreamSynchronize(st);
    const auto each = host(d_wide, 256);
    bool exact = true;
    for (int r = 0; r < 256; ++r)
        exact = exact && each[r] == ((r & 0x7F) == 0x7F ? 0.f : std::ldexp(e4m3((uint8_t) r), 5 * (r % 7) - 17));
    expect(exact, "mxfp8_mmvq: every code times its scale is exact");
    cudaFree(d_codes);
    // Check both row tilings, partial groups and the output stride against independent narrow calls.
    auto prompt_tiles = [&](auto product, const char* label) {
        constexpr int ld = R + 7;
        for (int c = 0; c < C; c += 8)
            product(d_q + (size_t) c * K, d_y + (size_t) c * R, R, std::min(8, C - c), R);
        cudaStreamSynchronize(st);
        const auto narrow = host(d_y, (size_t) C * R);
        for (int rows : {48, R}) {
            for (int cols : {17, 31, 32, 33, 63, 64, 65, C}) {
                cudaMemsetAsync(d_wide, 0xff, (size_t) C * ld * sizeof(float), st);
                product(d_q, d_wide, rows, cols, ld);
                cudaStreamSynchronize(st);
                const auto out = host(d_wide, (size_t) C * ld);
                bool same = true;
                for (int c = 0; c < C; ++c) {
                    const float* row = out.data() + (size_t) c * ld;
                    if (c < cols) same &= std::memcmp(row, narrow.data() + (size_t) c * R, rows * sizeof(float)) == 0;
                    for (int j = c < cols ? rows : 0; j < ld; ++j) same &= std::isnan(row[j]);
                }
                expect(same, label);
            }
        }
    };
    bf16_rows(d_x, d_q, (int64_t) C * K, st);
    prompt_tiles([&](const uint16_t* a, float* b, int n, int c, int ld) {
        mxfp8_mmvq(d_w, a, b, K, n, c, st, ld);
    }, "mxfp8_mmvq: prompt tails and stride");
    // BF16 rows: the host's product of the values, and the bits of a column alone and of a few
    const auto wb = rnd((size_t) R * K, -0.05f, 0.05f, 25);
    uint16_t* d_wb = zeros<uint16_t>((size_t) R * K);
    float* d_b = dev(wb);
    bf16_rows(d_b, d_wb, (int64_t) R * K, st);
    cudaStreamSynchronize(st);
    const auto hw = host(d_wb, (size_t) R * K);
    bf16_order(d_wb, K, R, d_b, st);
    bf16_mmv(d_wb, d_q, d_wide, K, R, C, st);
    bf16_mmv(d_wb, d_q + (size_t) 33 * K, d_one, K, R, 1, st);
    bf16_mmv(d_wb, d_q, d_part, K, R, 12, st);
    cudaStreamSynchronize(st);
    const auto yb = host(d_wide, (size_t) C * R);
    double bworst = 0, bscale = 0;
    for (int c = 0; c < C; ++c)
        for (int r = 0; r < R; ++r) {
            double acc = 0;
            for (int i = 0; i < K; ++i) acc += (double) bf16(hw[(size_t) r * K + i]) * bf16(q[(size_t) c * K + i]);
            bworst = std::max(bworst, std::fabs(yb[(size_t) c * R + r] - acc));
            bscale = std::max(bscale, std::fabs(acc));
        }
    expect(bworst < 1e-5 * bscale, "bf16_mmv against the host");
    expect(std::memcmp(host(d_one, R).data(), yb.data() + (size_t) 33 * R, R * 4) == 0 &&
               std::memcmp(host(d_part, (size_t) 12 * R).data(), yb.data(), (size_t) 12 * R * 4) == 0,
           "bf16_mmv: a column alone and a few have their bits among the others");
    for (int cols : {1, 5, 8, 12, 16, 17, C - 1}) {   // several matrices in one launch, one of them empty
        float *y0 = zeros<float>((size_t) cols * R), *y1 = zeros<float>((size_t) cols * 48), *ref = zeros<float>((size_t) cols * 48);
        bf16_mmv_parts({{d_wb, d_q, y0, R}, {d_wb + 16 * (size_t) K, d_q + K, y1, 48}}, K, cols, st);
        bf16_mmv(d_wb + 16 * (size_t) K, d_q + K, ref, K, 48, cols, st);
        const auto wide = host(d_wide, (size_t) cols * R);
        expect(host(y0, wide.size()) == wide && host(y1, (size_t) cols * 48) == host(ref, (size_t) cols * 48),
               "bf16_mmv_parts: each part the bits of its own launch");
        for (float* p : {y0, y1, ref}) cudaFree(p);
    }
    prompt_tiles([&](const uint16_t* a, float* b, int n, int c, int ld) {
        bf16_mmv(d_wb, a, b, K, n, c, st, ld);
    }, "bf16_mmv: prompt tails and stride");
    cudaFree(d_b);
    cudaFree(d_wb);
    std::printf("row products K=%d vs FP64 (abs, relative to peak): MXFP8 %.8g %.8g, BF16 %.8g %.8g\n", K, worst,
                worst / scale, bworst, bworst / bscale);
    cudaFree(d_ones);
    expect(alone, "mxfp8_mmvq: a column alone has its bits among the others");
    expect(ranged, "mxfp8_mmvq: a row range has the whole matrix's bits");
    expect(strided, "mxfp8_mmvq: the output stride");
    for (void* p : {(void*) d_w, (void*) d_x, (void*) d_q, (void*) d_y, (void*) d_one, (void*) d_part, (void*) d_wide}) cudaFree(p);

    if (!benchmarks || K != 3072) { cudaStreamDestroy(st); return; }
    // a card's projections at a window's row and a prompt chunk's rows
    enum { kBf16, kMxfp8 };
    struct Shape {
        const char* what;
        int rows, k, type;
    };
    for (const Shape& s : {Shape{"DeltaProduct in", 9216, 3072, kMxfp8}, Shape{"head", 131072, 3072, kMxfp8}, Shape{"router", 512, 3072, kBf16},
                           Shape{"latent down", 768, 3072, kBf16}, Shape{"latent up", 3072, 768, kBf16}}) {
        const auto bw = s.type == kMxfp8 ? mx_matrix(s.rows, s.k, 23) : std::vector<uint8_t>((size_t) s.rows * s.k * 2, 0x3C);
        uint8_t* b_w = dev(bw);
        for (int cols : {1, 16, 64, 256, 1024, 2048}) {
            if (s.rows > 65536 && cols > 16) continue;
            float* b_x = dev(rnd((size_t) cols * s.k, -3, 3, 24));
            uint16_t* b_q = zeros<uint16_t>((size_t) cols * s.k);
            float* b_y = zeros<float>((size_t) cols * s.rows);
            bf16_rows(b_x, b_q, (int64_t) cols * s.k, st);
            const double us = time_us([&] {
                if (s.type == kMxfp8) mxfp8_mmvq(b_w, b_q, b_y, s.k, s.rows, cols, st);
                else bf16_mmv((const uint16_t*) b_w, b_q, b_y, s.k, s.rows, cols, st);
            }, 10);
            std::printf("bench %s %-18s [%6d][%4d] x %3d columns: %8.1f us, %6.1f GiB/s of weights, %6.2f TFLOP/s\n",
                        s.type == kMxfp8 ? "mxfp8_mmvq" : "bf16_mmv  ", s.what, s.rows, s.k, cols, us,
                        bw.size() / us * 1e6 / (1 << 30), 2.0 * s.rows * s.k * cols / us * 1e-6);
            for (void* p : {(void*) b_x, (void*) b_q, (void*) b_y}) cudaFree(p);
        }
        cudaFree(b_w);
    }
    cudaStreamDestroy(st);
}

// ---- 5b. MXFP6 rows against int8 activations ---------------------------------------------------------------------------
int e2m3_eighths(uint8_t c) {
    const int a = c & 31, n = a < 16 ? a : ((a & 7) | 8) << ((a >> 3) - 1);
    return c & 32 ? -n : n;
}
// x in groups of 128 values, each over its scale rounded to an int8: the values i8_rows leaves, and their parts.
std::vector<float> i8_values(const std::vector<float>& x, std::vector<int>* q = nullptr, std::vector<double>* scales = nullptr) {
    std::vector<float> y(x.size());
    for (size_t b = 0; b < x.size() / 128; ++b) {
        float m = 0.f;
        for (int i = 0; i < 128; ++i) m = std::max(m, std::fabs(x[b * 128 + i]));
        const float over = m * (1.0f / 127.0f);
        uint32_t bits;
        std::memcpy(&bits, &over, 4);
        bits = (bits + 0x1FFu) & ~0xFFu;
        float s;
        std::memcpy(&s, &bits, 4);
        if (scales) scales->push_back(s);
        for (int i = 0; i < 128; ++i) {
            const int v = m > 0.f ? (int) std::nearbyint(x[b * 128 + i] * (1.0f / s)) : 0;
            if (q) q->push_back(v);
            y[b * 128 + i] = (float) v * s;
        }
    }
    return y;
}
// What the two sides hold after their rounding, from its definition: a block's codes under the largest of its four
// powers of two (a group one power below it exactly, one further below to the nearest code under half the largest), a
// row's 128 activations over their scale.
struct Mx6Host {
    std::vector<int> w, x;
    std::vector<double> ws, xs;
};
Mx6Host mx6_host(const std::vector<uint8_t>& w6, const std::vector<float>& x, int rows, int k) {
    Mx6Host h;
    for (size_t b = 0; b < (size_t) rows * (k / 128); ++b) {
        const uint8_t* p = w6.data() + b * 100;
        const int top = std::max(std::max(p[0], p[1]), std::max(p[2], p[3]));
        h.ws.push_back(std::ldexp(1.0, top - 127 - 4));   // a sixteenth: the codes of the largest groups count twice
        for (int u = 0; u < 4; ++u)
            for (int i = 0; i < 32; ++i) {
                const uint8_t c = e2m3_at(p + 4 + 24 * u, i);
                const int d = top - p[u] - 1;
                int v = e2m3_eighths(c);
                if (d < 0) v *= 2;
                else if (d > 0) {
                    const int a = (int) std::nearbyint(std::ldexp((double) std::abs(v), -d));   // then the code's three bits
                    v = (v < 0 ? -1 : 1) * (a < 16 ? a : a < 32 ? a & ~1 : a & ~3);
                }
                h.w.push_back(v);
            }
    }
    i8_values(x, &h.x, &h.xs);
    return h;
}

// The screen of a drafter's rows over two cards' halves of a head: what the signs' estimates let through, by the host's own
// estimates, with the logits of the whole product.
void test_draft_screen() {
    constexpr int K = 3072, B = K / 128, kBase = 4096, half[2] = {1600 * 41 + 336, 1600 * 5}, R = half[0] + half[1], C = 11, kBest = 8;
    // row r of the head is row r % kBase of a smaller one, its blocks turned by r / kBase
    const auto from = [&](int r, int b) { return (size_t) (r % kBase) * B + (b + r / kBase) % B; };
    const auto base = mx6_matrix(kBase, K, 81);
    std::vector<uint8_t> w6((size_t) R * B * 100);
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) std::copy_n(base.begin() + from(r, b) * 100, 100, w6.begin() + ((size_t) r * B + b) * 100);
    auto x = rnd((size_t) C * K, -1, 1, 82);
    for (size_t i = 0; i < x.size(); i += 611) x[i] *= 12.f;
    Mx6Host h = mx6_host(base, x, kBase, K);
    std::vector<int> size(kBase * B);   // a block's sum of magnitudes
    for (size_t i = 0; i < h.w.size(); ++i) size[i / 128] += std::abs(h.w[i]);
    std::vector<double> mean(R);
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) mean[r] += size[from(r, b)] * h.ws[from(r, b)] / K;
    const auto planted = [&](int c, int j) { return (c * 22501 + j * 4099) % R; };
    for (int c = 0; c < C; ++c)   // rows that a column points at, the first the most
        for (int j = 0; j < 40; ++j)
            for (int i = 0; i < K; ++i) {
                const size_t at = from(planted(c, j), i / 128);
                x[(size_t) c * K + i] += (float) (h.w[at * 128 + i % 128] * h.ws[at] / mean[planted(c, j)] * (0.02 + 0.2 / (1 + j)));
            }
    h = mx6_host(base, x, kBase, K);
    float* const d_x = dev(x);
    const I8Rows q = i8_room(C, K);
    i8_rows(d_x, q, C, K, nullptr);
    DraftPick* picks[2] = {zeros<DraftPick>((size_t) C * kDraftPicks), zeros<DraftPick>((size_t) C * 40)};
    std::vector<float> full((size_t) C * R);
    uint8_t* w[2];
    void *signs[2], *room[2];
    DraftPick* const passed = zeros<DraftPick>((size_t) C * kDraftPassed);
    for (int i : {0, 1}) {
        const size_t at = (size_t) (i ? half[0] : 0), bytes = (size_t) half[i] * B * 100;
        w[i] = dev(std::vector<uint8_t>(w6.begin() + at * B * 100, w6.begin() + at * B * 100 + bytes));
        void* const scratch = zeros<uint8_t>(bytes);
        mx6_order(w[i], K, half[i], scratch, nullptr);
        float* const y = zeros<float>((size_t) C * half[i]);
        mx6_mmvq(w[i], q, y, K, half[i], C, nullptr);
        const auto part = host(y, (size_t) C * half[i]);
        for (int c = 0; c < C; ++c) std::copy_n(part.begin() + (size_t) c * half[i], half[i], full.begin() + (size_t) c * R + at);
        signs[i] = zeros<uint8_t>(draft_signs_bytes(half[i]));
        room[i] = zeros<uint8_t>(draft_screen_scratch_bytes(half[i]));
        expect(draft_screen_takes(half[i], K), "draft_screen takes the head");
        draft_signs(w[i], half[i], signs[i], nullptr);
        draft_screen({signs[i], w[i], half[i], (int) at}, q, C, passed, room[i], nullptr);
        draft_pick(passed, i ? picks[0] : nullptr, C, kDraftPicks, picks[i], i ? 40 : kDraftPicks, nullptr);
        cudaFree(y), cudaFree(scratch);
    }
    const auto got = host(picks[1], (size_t) C * 40);
    int missed = 0, first = 0;
    bool bits = true, order = true;
    for (int c = 0; c < C; ++c) {
        std::vector<int> v(K);   // the column under one scale
        double most = 0;
        for (int b = 0; b < B; ++b) most = std::max(most, h.xs[(size_t) c * B + b]);
        for (int k = 0; k < K; ++k) v[k] = (int) std::nearbyint(h.x[(size_t) c * K + k] * (h.xs[(size_t) c * B + k / 128] / most));
        std::vector<std::pair<float, int>> want;
        for (int i : {0, 1}) {
            const int grid = (half[i] + 1599) / 1600;
            std::vector<std::pair<double, int>> all;
            for (int b = 0; b < grid; ++b) {
                std::vector<std::pair<double, int>> est;
                for (int r = b; r < half[i]; r += grid) {
                    const int id = r + (i ? half[0] : 0);
                    int n = 0;
                    for (int u = 0; u < B; ++u) {
                        const int *wb = &h.w[from(id, u) * 128], *vb = &v[u * 128];
                        for (int k = 0; k < 128; ++k) n += wb[k] < 0 ? -vb[k] : vb[k];
                    }
                    est.push_back({n * mean[id], id});
                }
                std::partial_sort(est.begin(), est.begin() + kBest, est.end(), std::greater<>());
                all.insert(all.end(), est.begin(), est.begin() + kBest);
            }
            std::sort(all.begin(), all.end(), std::greater<>());
            for (int k = 0; k < std::min<int>(kDraftPassed, (int) all.size()); ++k) want.push_back({full[(size_t) c * R + all[k].second], all[k].second});
        }
        std::partial_sort(want.begin(), want.begin() + kDraftPicks, want.end(), std::greater<>());
        const DraftPick* const g = &got[(size_t) c * 40];
        for (int k = 0; k < kDraftPicks; ++k) {
            bits &= g[k].id >= 0 && g[k].id < R && g[k].logit == full[(size_t) c * R + g[k].id];
            order &= k == 0 || g[k].logit <= g[k - 1].logit * 1.001f;
            missed += std::none_of(g, g + kDraftPicks, [&](const DraftPick& p) { return p.id == want[k].second; });
        }
        first += g[0].id == planted(c, 0);
    }
    std::printf("draft_screen: %d of %d columns' planted row first, %d of %d picks not the host's\n", first, C, missed, C * kDraftPicks);
    expect(bits, "draft_screen: the logits are the product's bits");
    expect(order && first == C, "draft_screen: the likeliest first");
    expect(missed <= C * kDraftPicks / 100, "draft_screen: the picks the estimates give");
    // a column whose estimates are all the same, and one that is no number: tokens of the head all the same, of its first half alone too
    std::vector<float> flat((size_t) 2 * K);
    std::fill(flat.begin() + K, flat.end(), std::numeric_limits<float>::quiet_NaN());
    float* const d_flat = dev(flat);
    i8_rows(d_flat, q, 2, K, nullptr);
    for (int i : {0, 1}) {
        const int ld = i ? 40 : kDraftPicks;
        draft_screen({signs[i], w[i], half[i], i ? half[0] : 0}, q, 2, passed, room[i], nullptr);
        draft_pick(passed, i ? picks[0] : nullptr, 2, kDraftPicks, picks[i], ld, nullptr);
        const auto same = host(picks[i], (size_t) 2 * ld);
        for (int c : {0, 1}) {
            std::set<int> ids;
            for (int k = 0; k < kDraftPicks; ++k) ids.insert(same[(size_t) c * ld + k].id);
            expect((int) ids.size() == kDraftPicks && *ids.begin() >= 0 && *ids.rbegin() < R, "draft_screen: tokens where the estimates tie");
        }
    }
    cudaFree(d_flat);
    for (int i : {0, 1})
        for (void* v : {(void*) w[i], signs[i], room[i], (void*) picks[i]}) cudaFree(v);
    for (void* v : {(void*) passed, (void*) d_x, (void*) q.q, (void*) q.s}) cudaFree(v);
}

void test_mx6_int8(int K) {
    constexpr int R = 304, C = 200, ld = R + 5;
    auto w6 = mx6_matrix(R, K, 71);
    for (size_t b = 0; b < w6.size() / 100; b += 3) w6[b * 100 + b % 4] += (uint8_t) (b % 11);   // groups far apart
    auto x = rnd((size_t) C * K, -3, 3, 72);
    for (size_t i = 0; i < x.size(); i += 977) x[i] *= 40.f;
    std::fill(x.begin() + 5 * K, x.begin() + 5 * K + 256, 0.f);   // groups of zeros
    uint8_t* w = dev(w6);
    auto* scratch = zeros<uint8_t>(w6.size());
    float* d_x = dev(x);
    const I8Rows q = i8_room(C, K);
    float* y = zeros<float>((size_t) C * ld);
    mx6_order(w, K, R, scratch, nullptr);
    i8_rows(d_x, q, C, K, nullptr);
    mx6_mmvq(w, q, y, K, R, C, nullptr, ld);
    cudaDeviceSynchronize();
    const auto all = host(y, (size_t) C * ld);
    const Mx6Host h = mx6_host(w6, x, R, K);
    double worst = 0, scale = 0;
    for (int c = 0; c < C; ++c)
        for (int r = 0; r < R; ++r) {
            double acc = 0;
            for (int b = 0; b < K / 128; ++b) {
                const size_t bw = (size_t) r * (K / 128) + b, bx = (size_t) c * (K / 128) + b;
                int64_t n = 0;
                for (int i = 0; i < 128; ++i) n += (int64_t) h.w[bw * 128 + i] * h.x[bx * 128 + i];
                acc += (double) n * h.ws[bw] * h.xs[bx];
            }
            worst = std::max(worst, std::fabs(all[(size_t) c * ld + r] - acc));
            scale = std::max(scale, std::fabs(acc));
        }
    std::printf("mx6_mmvq K=%d vs FP64 on the rounded values (relative to peak): %.3g\n", K, worst / scale);
    expect(worst < 1e-6 * scale, "mx6_mmvq against the host");
    // every width the engine asks for, at another place among the columns, and a range of rows
    bool same = true, kept = true;
    for (int cols : {1, 2, 5, 8, 9, 16, 17, 64, 191, 193}) {
        const int first = C - cols;
        cudaMemset(y, 0xff, (size_t) C * ld * 4);
        mx6_mmvq(w, {q.q + (size_t) first * K / 4, q.s + (size_t) first * K / 128}, y, K, R, cols, nullptr, ld);
        cudaDeviceSynchronize();
        const auto part = host(y, (size_t) C * ld);
        for (int c = 0; c < C; ++c) {
            if (c < cols) same &= std::memcmp(part.data() + (size_t) c * ld, all.data() + (size_t) (first + c) * ld, R * 4) == 0;
            for (int r = c < cols ? R : 0; r < ld; ++r) kept &= std::isnan(part[(size_t) c * ld + r]);
        }
        mx6_mmvq(w + (size_t) 48 * (K / 128) * 100, q, y, K, 16, cols, nullptr);
        cudaDeviceSynchronize();
        const auto range = host(y, (size_t) cols * 16);
        for (int c = 0; c < cols; ++c) same &= std::memcmp(range.data() + (size_t) c * 16, all.data() + (size_t) c * ld + 48, 64) == 0;
    }
    expect(same, "mx6_mmvq: a column's bits depend on neither its place nor its company");
    bool rounded = true;
    for (int cols : {5, 12, C}) {
        uint16_t* hy = zeros<uint16_t>((size_t) C * ld);
        mx6_mmvq(w, q, hy, K, R, cols, nullptr, ld);
        const auto h16 = host(hy, (size_t) C * ld), want = halves(all);
        for (int c = 0; c < cols; ++c) rounded &= std::memcmp(h16.data() + (size_t) c * ld, want.data() + (size_t) c * ld, R * 2) == 0;
        cudaFree(hy);
    }
    expect(rounded, "mx6_mmvq: the rows as FP16");
    expect(kept, "mx6_mmvq: the output stride");
    uint16_t* half = zeros<uint16_t>((size_t) C * K);
    float* back = zeros<float>((size_t) C * K);
    bf16_rows(d_x, half, (int64_t) C * K, nullptr);
    cudaDeviceSynchronize();
    auto wide = host(half, (size_t) C * K);
    std::vector<float> f(wide.size());
    for (size_t i = 0; i < f.size(); ++i) f[i] = bf16(wide[i]);
    cudaMemcpy(back, f.data(), f.size() * 4, cudaMemcpyHostToDevice);
    const I8Rows p = i8_room(C, K);
    i8_rows(back, q, C, K, nullptr);
    i8_from_bf16(half, p, C, K, nullptr);
    cudaDeviceSynchronize();
    expect(same_i8(p, q, C, K), "i8_from_bf16: the bits of the same values in fp32");
    for (void* v : {(void*) w, (void*) scratch, (void*) d_x, (void*) q.q, (void*) q.s, (void*) y, (void*) half, (void*) back, (void*) p.q, (void*) p.s}) cudaFree(v);
}

// w8_order against the host's rounding, and w8_mmvq against FP64 on the rounded values.
void test_w8(int R, int K) {
    constexpr int C = 200;
    const int B = K / 128;
    std::mt19937 gen(77);
    std::normal_distribution<float> draw(0.f, 0.02f);
    std::vector<uint16_t> w16((size_t) R * K);
    std::vector<float> w(w16.size());
    for (size_t i = 0; i < w.size(); ++i) {
        const size_t block = i / 128;
        float v = block % 97 == 5 ? 0.f : draw(gen) * (block % 13 == 3 ? 1e-6f : 1.f);
        if (i % 641 == 0) v *= 9.f;
        uint32_t u;
        std::memcpy(&u, &v, 4);
        w16[i] = (uint16_t) (u >> 16), w[i] = bf16(w16[i]);
    }
    auto x = rnd((size_t) C * K, -3, 3, 78);
    std::fill_n(x.begin() + 5 * K, 256, 0.f);
    uint16_t* d_in = dev(w16);
    uint8_t* d_w = zeros<uint8_t>(w8_bytes(K, R));
    float *d_x = dev(x), *y = zeros<float>((size_t) C * R);
    const I8Rows q = i8_room(C, K);
    w8_order(d_in, d_w, K, R, nullptr);
    i8_rows(d_x, q, C, K, nullptr);
    w8_mmvq(d_w, q, y, K, R, C, nullptr);
    cudaDeviceSynchronize();
    const auto tiles = host(d_w, w8_bytes(K, R));
    const size_t tile = tiles.size() / (R / 16) / B;
    std::vector<int> v, hx;
    std::vector<double> scale, hxs;
    i8_values(w, &v, &scale);
    double noise = 0, power = 0;
    bool rounded = true;
    for (int row = 0; row < R; ++row)
        for (int b = 0; b < B; ++b) {
            const uint8_t* const at = tiles.data() + ((size_t) row / 16 * B + b) * tile;
            const size_t block = (size_t) row * B + b;
            float s;
            std::memcpy(&s, at + 2048 + 4 * (row % 16), 4);
            rounded = rounded && s == (float) scale[block];
            for (int i = 0; i < 128; ++i) {   // value i: group i / 32, then a half, a lane's four, one of them
                const int place = 512 * (i / 32) + 16 * (4 * (row % 8) + i % 16 / 4) + 4 * (2 * (i % 32 / 16) + row % 16 / 8) + i % 4;
                rounded = rounded && (int8_t) at[place] == v[block * 128 + i];
                const double from = w[block * 128 + i], d = v[block * 128 + i] * scale[block] - from;
                noise += d * d, power += from * from;
            }
        }
    std::printf("w8_order K=%d: relative RMS error %.3g\n", K, std::sqrt(noise / power));
    expect(rounded, "w8_order: the host's rounding, each value in its place");
    i8_values(x, &hx, &hxs);
    const auto all = host(y, (size_t) C * R);
    double worst = 0, peak = 0;
    for (int c = 0; c < C; ++c)
        for (int row = 0; row < R; ++row) {
            double acc = 0;
            for (int b = 0; b < B; ++b) {
                int64_t n = 0;
                for (int i = 0; i < 128; ++i) n += (int64_t) v[((size_t) row * B + b) * 128 + i] * hx[((size_t) c * B + b) * 128 + i];
                acc += (double) n * scale[(size_t) row * B + b] * hxs[(size_t) c * B + b];
            }
            worst = std::max(worst, std::fabs(all[(size_t) c * R + row] - acc)), peak = std::max(peak, std::fabs(acc));
        }
    std::printf("w8_mmvq K=%d vs FP64 on the rounded values (relative to peak): %.3g\n", K, worst / peak);
    expect(worst < 1e-6 * peak, "w8_mmvq against the host");
    bool same = true;
    for (int cols : {1, 5, 8, 9, 16, 17, 40, 96, 97, 160, 191, 193}) {
        const int first = C - cols;
        w8_mmvq(d_w, {q.q + (size_t) first * K / 4, q.s + (size_t) first * K / 128}, y, K, R, cols, nullptr);
        cudaDeviceSynchronize();
        const auto part = host(y, (size_t) cols * R);
        same &= std::memcmp(part.data(), all.data() + (size_t) first * R, part.size() * 4) == 0;
    }
    expect(same, "w8_mmvq: a column's bits depend on neither its place nor its company");
    for (void* p : {(void*) d_in, (void*) d_w, (void*) d_x, (void*) y, (void*) q.q, (void*) q.s}) cudaFree(p);
}

// mx6_relu2 against the product and the squared ReLU one after another, bitwise, with a column of zeros.
void test_mx6_relu2() {
    constexpr int C = 200;
    constexpr float cap = 6.f;
    for (const auto& [R, K] : {std::pair{128, 768}, {2048, 3072}, {6144, 3072}}) {
        const auto w6 = mx6_matrix(R, K, 75);
        auto x = rnd((size_t) C * K, -3, 3, 76);
        std::fill_n(x.begin() + 3 * K, K, 0.f);
        uint8_t *w = dev(w6), *scratch = zeros<uint8_t>(w6.size());
        float *d_x = dev(x), *y = zeros<float>((size_t) C * R), *few = zeros<float>((size_t) C * R);
        const I8Rows q = i8_room(C, K);
        mx6_order(w, K, R, scratch, nullptr);
        i8_rows(d_x, q, C, K, nullptr);
        bool same = true, kept = true;
        for (int cols : {1, 16, 17, 41, 64, 65, 128, 160, 191, 193, C}) {
            const I8Rows a = i8_room(C, R), b = i8_room(C, R);
            for (const I8Rows& r : {a, b}) cudaMemset(r.q, 0x5a, (size_t) C * R), cudaMemset(r.s, 0x5a, (size_t) C * R / 32);
            mx6_mmvq(w, q, y, K, R, cols, nullptr);
            relu2(y, nullptr, nullptr, a, (int64_t) cols * R, cap, nullptr);
            mx6_relu2(w, q, b, K, R, cols, cap, few, nullptr);
            cudaDeviceSynchronize();
            same &= same_i8(a, b, cols, R), kept &= same_i8(a, b, C, R);
            for (void* p : {(void*) a.q, (void*) a.s, (void*) b.q, (void*) b.s}) cudaFree(p);
        }
        expect(same, "mx6_relu2: the bits of the kernels one after another");
        expect(kept, "mx6_relu2: nothing past its columns");
        for (void* p : {(void*) w, (void*) scratch, (void*) d_x, (void*) y, (void*) few, (void*) q.q, (void*) q.s}) cudaFree(p);
    }
}

// A card's MXFP6 projections at a window's rows and a prompt chunk's.
void bench_mx6() {
    struct Shape {
        const char* what;
        int rows, k;
    };
    for (const Shape& s : {Shape{"DeltaProduct in", 9216, 3072}, Shape{"shared expert up", 2048, 3072}, Shape{"shared expert down", 3072, 2048},
                           Shape{"DeltaProduct out", 3072, 768}}) {
        const auto w = mx6_matrix(s.rows, s.k, 23);
        uint8_t *d_w = dev(w), *scratch = zeros<uint8_t>(w.size());
        mx6_order(d_w, s.k, s.rows, scratch, nullptr);
        for (int cols : {1, 4, 9, 16, 32, 64, 2048}) {
            float *d_x = dev(rnd((size_t) cols * s.k, -3, 3, 24)), *d_y = zeros<float>((size_t) cols * s.rows);
            const I8Rows q = i8_room(cols, s.k);
            i8_rows(d_x, q, cols, s.k, nullptr);
            const double us = time_us([&] { mx6_mmvq(d_w, q, d_y, s.k, s.rows, cols, nullptr); }, 10);
            std::printf("bench mx6_mmvq %-18s [%4d][%4d] x %4d columns: %8.1f us, %6.1f GiB/s of weights, %6.2f TFLOP/s\n", s.what, s.rows, s.k,
                        cols, us, w.size() / us * 1e6 / (1 << 30), 2.0 * s.rows * s.k * cols / us * 1e-6);
            if (cols > 16 && s.rows == 2048) {
                const I8Rows h = i8_room(cols, s.rows);
                const double fused = time_us([&] { mx6_relu2(d_w, q, h, s.k, s.rows, cols, 6.f, d_y, nullptr); }, 10);
                const double after = time_us([&] { relu2(d_y, nullptr, nullptr, h, (int64_t) cols * s.rows, 6.f, nullptr); }, 10);
                std::printf("bench mx6_relu2 [%4d][%4d] x %4d columns: %8.1f us, the product and relu2 %.1f\n", s.rows, s.k, cols, fused, us + after);
                for (void* p : {(void*) h.q, (void*) h.s}) cudaFree(p);
            }
            for (void* p : {(void*) d_x, (void*) d_y, (void*) q.q, (void*) q.s}) cudaFree(p);
        }
        cudaFree(d_w);
        cudaFree(scratch);
    }
    for (const auto& [rows, k] : {std::pair{1280, 3072}, {3072, 768}}) {   // the router with the projection into the latent, and the one back
        uint16_t* d_in = dev(std::vector<uint16_t>((size_t) rows * k, 0x3c12));
        uint8_t* d_w = zeros<uint8_t>(w8_bytes(k, rows));
        w8_order(d_in, d_w, k, rows, nullptr);
        for (int cols : {1, 9, 16, 32, 96, 2048}) {
            float *d_x = dev(rnd((size_t) cols * k, -3, 3, 27)), *d_y = zeros<float>((size_t) cols * rows);
            const I8Rows q = i8_room(cols, k);
            i8_rows(d_x, q, cols, k, nullptr);
            std::printf("bench w8_mmvq [%4d][%4d] x %4d columns: %8.1f us\n", rows, k, cols, time_us([&] { w8_mmvq(d_w, q, d_y, k, rows, cols, nullptr); }, 10));
            for (void* p : {(void*) d_x, (void*) d_y, (void*) q.q, (void*) q.s}) cudaFree(p);
        }
        cudaFree(d_in), cudaFree(d_w);
    }
    {   // a card's half of the model's head, for a drafter's rows
        constexpr int R = 131072, K = 3072, C = 7;
        auto w = mx6_matrix(4096, K, 25);
        const size_t some = w.size();
        w.resize((size_t) R * (K / 128) * 100);
        for (size_t i = some; i < w.size(); i += some) std::copy_n(w.begin(), some, w.begin() + i);
        uint8_t *d_w = dev(w), *scratch = zeros<uint8_t>(w.size());
        mx6_order(d_w, K, R, scratch, nullptr);
        cudaFree(scratch);
        void *signs = zeros<uint8_t>(draft_signs_bytes(R)), *room = zeros<uint8_t>(draft_screen_scratch_bytes(R));
        draft_signs(d_w, R, signs, nullptr);
        float *d_x = dev(rnd((size_t) C * K, -3, 3, 26)), *d_y = zeros<float>((size_t) C * R);
        DraftPick *passed = zeros<DraftPick>((size_t) C * kDraftPassed), *out = zeros<DraftPick>((size_t) C * kDraftPicks);
        const I8Rows q = i8_room(C, K);
        i8_rows(d_x, q, C, K, nullptr);
        std::printf("bench a head's 131,072 rows x %d columns: the product %.1f us, draft_screen and draft_pick %.1f us\n", C,
                    time_us([&] { mx6_mmvq(d_w, q, d_y, K, R, C, nullptr); }, 20),
                    time_us([&] { draft_screen({signs, d_w, R, 0}, q, C, passed, room, nullptr); draft_pick(passed, nullptr, C, kDraftPicks, out, kDraftPicks, nullptr); }, 20));
        for (void* p : {(void*) d_w, signs, room, (void*) passed, (void*) d_x, (void*) d_y, (void*) out, (void*) q.q, (void*) q.s}) cudaFree(p);
    }
}

// ---- 6. the routed experts -------------------------------------------------------------------------------------------
uint16_t to_half(float f) {
    return static_cast<__half_raw>(__float2half(std::min(std::max(f, -65504.f), 65504.f))).x;
}
// An expert's rows in ggml's types `up` and `down`: a card's n_ff up rows, then its 768 down rows of n_ff values.
struct ExpertShape {
    int up, down, n_ff;
    size_t up_row() const { return (size_t) 3 * expert_block_bytes(up); }
    size_t down_row() const { return (size_t) n_ff / 256 * expert_block_bytes(down); }
    size_t down_at() const { return n_ff * up_row(); }
    size_t bytes() const { return down_at() + 768 * down_row(); }
};
// Random blocks under small positive FP16 scales.
std::vector<uint8_t> random_expert(const ExpertShape& e, std::mt19937& gen) {
    std::vector<uint8_t> blob(e.bytes());
    for (auto& b : blob) b = (uint8_t) gen();
    for (size_t at = 0; at < blob.size(); at += expert_block_bytes(at < e.down_at() ? e.up : e.down)) {
        const uint16_t d = to_half(0.002f + 0.004f * (float) (gen() & 255) / 255.f);
        std::memcpy(blob.data() + at, &d, 2);
    }
    return blob;
}
// `n` blobs one after another on the card, in the kernels' order.
void order_experts(const ExpertShape& e, uint8_t* first, int n) {
    expert_order(first, (int64_t) e.bytes(), n, e.n_ff, 768, e.up, nullptr);
    expert_order(first + e.down_at(), (int64_t) e.bytes(), n, 768, e.n_ff, e.down, nullptr);
}

// moe_plan of a window's pairs and of a prompt chunk's: the experts on the card in order, each with its pairs in any order.
void test_router() {
    constexpr int NE = 512, K = 10, R = 2048;
    const granite::kernels::RouterArgs a{NE, 3072, K, 1.5f, granite::kernels::RouterGate::Sigmoid};
    std::vector<float> logits = rnd((size_t) R * NE, -8, 8, 91), bias = rnd(NE, -0.2f, 0.2f, 92);
    bias[7] = bias[300];
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto row = [&](int r) { return logits.data() + (size_t) r * NE; };
    row(3)[7] = row(3)[300] = 9;                                    // a tie: the lower expert first
    std::fill_n(row(5), NE, nan);
    for (int e = 0; e < NE; ++e) if (e % 128 != 100) row(6)[e] = nan;   // four scores, fewer than a row picks
    const float* d_l = dev(logits);
    const float* d_b = dev(bias);
    int32_t* d_i = dev(std::vector<int32_t>((size_t) R * K, -1));
    float* d_w = zeros<float>((size_t) R * K);
    granite::kernels::router_select(d_l, d_b, R, a, d_i, d_w, nullptr);
    const std::vector<int32_t> got = host(d_i, (size_t) R * K);
    const std::vector<float> w = host(d_w, (size_t) R * K);
    bool chosen = true, nans = true;
    std::vector<float> finite;
    std::vector<double> weights;
    for (int r = 0; r < R; ++r) {
        const int32_t* ids = &got[(size_t) r * K];
        const auto rank = [&](int e) { return std::isnan(row(r)[e]) ? -INFINITY : sig(row(r)[e]) + bias[e]; };
        std::vector<int> order(NE);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return rank(x) > rank(y); });
        if (r == 3 || r == 5 || r == 6) chosen &= std::equal(ids, ids + K, order.begin());
        else   // two scores FP32 does not tell apart may change places
            for (int i = 0; i < K; ++i) chosen &= ids[i] >= 0 && ids[i] < NE && std::fabs(rank(ids[i]) - rank(order[i])) < 1e-6;
        chosen &= std::set<int32_t>(ids, ids + K).size() == K;
        if (!chosen) break;
        double sum = 0;
        for (int i = 0; i < K; ++i) sum += sig(row(r)[ids[i]]);
        for (int i = 0; i < K; ++i) {
            const float got_w = w[(size_t) r * K + i];
            if (std::isnan(sum)) {   // a NaN among the chosen reaches every weight
                nans &= std::isnan(got_w);
                continue;
            }
            finite.push_back(got_w);
            weights.push_back(sig(row(r)[ids[i]]) / sum * a.weight_scale);
        }
    }
    expect(chosen, "router_select: the experts, best first");
    expect(nans, "router_select: the weights of a row that chose a NaN score");
    const double err = rel_err(finite, weights, 1e-6);
    std::printf("router_select %d rows of %d experts, %d each: rel %.2e\n", R, NE, K, err);
    expect(err < 1e-5, "router_select: the weights");
    int32_t* d_i1 = zeros<int32_t>(K);
    float* d_w1 = zeros<float>(K);
    for (int r : {0, 3, 5, 6, 7, 1000, R - 1}) {
        granite::kernels::router_select(d_l + (size_t) r * NE, d_b, 1, a, d_i1, d_w1, nullptr);
        const std::vector<int32_t> i1 = host(d_i1, K);
        const std::vector<float> w1 = host(d_w1, K);
        expect(!std::memcmp(i1.data(), &got[(size_t) r * K], K * 4) && !std::memcmp(w1.data(), &w[(size_t) r * K], K * 4),
               "router_select: a row alone, bitwise");
    }
    if (benchmarks) {
        const double us = time_us([&] { granite::kernels::router_select(d_l, d_b, R, a, d_i, d_w, nullptr); }, 200);
        std::printf("bench router_select %d rows: %.2f us, %.0f GB/s of scores\n", R, us, (double) R * NE * 4 / us * 1e-3);
    }
    for (const void* p : {(const void*) d_l, (const void*) d_b, (const void*) d_i, (const void*) d_w, (const void*) d_i1, (const void*) d_w1})
        cudaFree(const_cast<void*>(p));
}

void test_plan() {
    namespace bk = granite::kernels;
    const int NE = 512, K = 10;
    std::mt19937 gen(97);
    std::vector<unsigned long long> blobs(NE);
    for (int e = 0; e < NE; ++e) blobs[e] = e % 37 == 5 ? 0ull : 0x100000ull + 4096ull * e;
    unsigned long long* d_blobs = dev(blobs);
    for (const int rows : {1, 16, 1024, 2048, 4096}) {
        const int n = rows * K;
        std::vector<int32_t> ids(n);
        for (auto& x : ids) x = (int32_t) (gen() % NE);
        int32_t *d_ids = dev(ids), *d_start = zeros<int32_t>(n + 2), *d_ng = zeros<int32_t>(1), *d_dst = zeros<int32_t>(n),
                *d_tok = zeros<int32_t>(n);
        unsigned long long* d_ptr = zeros<unsigned long long>(n);
        moe_plan(d_ids, rows, K, NE, d_blobs, d_ptr, d_start, d_ng, d_dst, d_tok, nullptr);
        cudaDeviceSynchronize();
        std::vector<unsigned long long> ptr;
        std::vector<int32_t> start, dst, tok;
        for (int e = 0; e < NE; ++e) {
            if (!blobs[e]) continue;
            const size_t at = dst.size();
            for (int i = 0; i < n; ++i)
                if (ids[i] == e) dst.push_back(i), tok.push_back(i / K);
            if (dst.size() > at) ptr.push_back(blobs[e]), start.push_back((int32_t) at);
        }
        const int groups = (int) ptr.size();
        start.push_back((int32_t) dst.size());
        start.push_back((int32_t) dst.size());
        const bool grouped = host(d_ng, 1)[0] == groups && host(d_ptr, groups) == ptr && host(d_start, groups + 2) == start;
        expect(grouped, "moe_plan: the groups");
        auto to = host(d_dst, dst.size()), from = host(d_tok, tok.size());
        bool rows_of = true;
        for (size_t i = 0; i < to.size(); ++i) rows_of = rows_of && from[i] == to[i] / K;
        if (grouped)
            for (int g = 0; g < groups; ++g) std::sort(to.begin() + start[g], to.begin() + start[g + 1]);
        expect(rows_of && to == dst, "moe_plan: the groups' pairs");
        if (benchmarks && rows >= 2048)
            std::printf("bench moe_plan %d rows: %.0f us\n", rows,
                        time_us([&] { moe_plan(d_ids, rows, K, NE, d_blobs, d_ptr, d_start, d_ng, d_dst, d_tok, nullptr); }, 9));
        for (void* p : {(void*) d_ids, (void*) d_start, (void*) d_ng, (void*) d_dst, (void*) d_tok, (void*) d_ptr}) cudaFree(p);
    }
    cudaFree(d_blobs);
}

// route_rows against router_select, i8_rows and moe_plan, bitwise: rows of ties, of NaN scores, that all choose the same experts and
// that choose ones the card does not hold, in windows of every size, one after another without a wait; and a chunk's rows.
void test_route_rows() {
    namespace bk = granite::kernels;
    const int NE = 512, K = 10, L = 768;
    const bk::RouterArgs ra{NE, 3072, K, 1.5f, bk::RouterGate::Sigmoid};
    std::vector<float> logits = rnd((size_t) kRows * NE, -8, 8, 101), bias = rnd(NE, -0.2f, 0.2f, 102), lat = rnd((size_t) kRows * L, -3, 3, 103);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto row = [&](int t) { return logits.data() + (size_t) t * NE; };
    bias[7] = bias[300];
    row(0)[7] = row(0)[300] = 9;
    std::fill_n(row(2), NE, 1.f);
    std::fill_n(row(3), NE, nan);
    for (int e = 0; e < NE; ++e) if (e % 128 != 100) row(5)[e] = nan;
    for (int e = 0; e < 32; ++e) row(6)[64 + e] = 7.f + e * 0.01f;   // all of a warp's
    std::copy_n(row(6), NE, row(7));
    std::vector<unsigned long long> blobs(NE);
    for (int e = 0; e < NE; ++e) blobs[e] = e % 37 == 5 ? 0ull : 0x100000ull + 4096ull * e;
    struct Out {
        int32_t *ids = zeros<int32_t>(kRows * 10), *start = zeros<int32_t>(kRows * 10 + 2), *ng = zeros<int32_t>(1), *dst = zeros<int32_t>(kRows * 10), *tok = zeros<int32_t>(kRows * 10);
        float* w = zeros<float>(kRows * 10);
        unsigned long long* ptr = zeros<unsigned long long>(kRows * 10);
        I8Rows x = i8_room(kRows, 768);
    } a, b;
    const auto beside = [&](const std::vector<float>& l, const std::vector<float>& x) {   // a row's scores, then its latent
        std::vector<float> all;
        for (size_t t = 0; t < l.size() / NE; ++t) {
            all.insert(all.end(), l.begin() + t * NE, l.begin() + (t + 1) * NE);
            all.insert(all.end(), x.begin() + t * L, x.begin() + (t + 1) * L);
        }
        return all;
    };
    float *d_l = dev(logits), *d_b = dev(bias), *d_lat = dev(lat), *d_rows = dev(beside(logits, lat));
    unsigned long long* const d_blobs = dev(blobs);
    uint32_t* const done = zeros<uint32_t>(1);
    const auto args = [&](int from) {
        RouteArgs r;
        r.rows = d_rows + (size_t) from * (NE + L), r.bias = d_b, r.blobs = d_blobs, r.k = K, r.width = L, r.scale = ra.weight_scale;
        r.ids = b.ids, r.weights = b.w, r.x = b.x, r.ptr = b.ptr, r.start = b.start, r.n_groups = b.ng, r.dst = b.dst, r.tok = b.tok, r.done = done;
        return r;
    };
    bool choice = true, latents = true, groups = true, pairs = true;
    for (int rows = 1; rows <= kRows; ++rows)
        for (int from = 0; from + rows <= kRows; ++from) {
            const int n = rows * K;
            bk::router_select(d_l + (size_t) from * NE, d_b, rows, ra, a.ids, a.w, nullptr);
            i8_rows(d_lat + (size_t) from * L, a.x, rows, L, nullptr);
            moe_plan(a.ids, rows, K, NE, d_blobs, a.ptr, a.start, a.ng, a.dst, a.tok, nullptr);
            route_rows(args(from), rows, nullptr);
            const auto wa = host(a.w, n), wb = host(b.w, n);
            choice = choice && host(a.ids, n) == host(b.ids, n) && !std::memcmp(wa.data(), wb.data(), (size_t) n * 4);
            latents = latents && same_i8(a.x, b.x, rows, L);
            const int ng = host(a.ng, 1)[0];
            const auto start = host(a.start, ng + 2);
            groups = groups && host(b.ng, 1)[0] == ng && host(a.ptr, ng) == host(b.ptr, ng) && start == host(b.start, ng + 2);
            auto to = host(a.dst, start[ng]);
            for (int g = 0; g < ng; ++g) std::sort(to.begin() + start[g], to.begin() + start[g + 1]);
            const auto got = host(b.dst, start[ng]), tok = host(b.tok, start[ng]);
            pairs = pairs && got == to;
            for (size_t i = 0; i < got.size(); ++i) pairs = pairs && tok[i] == got[i] / K;
        }
    expect(choice, "route_rows: router_select's experts and weights, bitwise");
    expect(latents, "route_rows: i8_rows' latents, bitwise");
    expect(groups && pairs, "route_rows: moe_plan's groups");
    const auto last = [&] { return host(b.dst, host(b.start, host(b.ng, 1)[0] + 1).back()); };
    const auto pairs_of = last();   // of the widest window
    for (int n = 0; n < 2000; ++n) route_rows(args(n % 5), 1 + n % 11, nullptr);
    route_rows(args(0), kRows, nullptr);
    expect(last() == pairs_of && host(done, 1)[0] == 0, "route_rows: the same after 2,000 windows without a wait");
    {
        const int n = 700;
        const auto cl = rnd((size_t) n * NE, -8, 8, 104), cx = rnd((size_t) n * L, -3, 3, 105);
        float *d_cl = dev(cl), *d_cx = dev(cx), *d_c = dev(beside(cl, cx)), *wa = zeros<float>((size_t) n * K), *wb = zeros<float>((size_t) n * K);
        int32_t *ia = zeros<int32_t>((size_t) n * K), *ib = zeros<int32_t>((size_t) n * K);
        const I8Rows xa = i8_room(n, L), xb = i8_room(n, L);
        bk::router_select(d_cl, d_b, n, ra, ia, wa, nullptr);
        i8_rows(d_cx, xa, n, L, nullptr);
        RouteArgs r = args(0);
        r.rows = d_c, r.ids = ib, r.weights = wb, r.x = xb, r.done = nullptr;
        route_rows(r, n, nullptr);
        expect(host(ia, (size_t) n * K) == host(ib, (size_t) n * K) && host(wa, (size_t) n * K) == host(wb, (size_t) n * K) && same_i8(xa, xb, n, L),
               "route_rows: a chunk's rows, bitwise");
        for (void* p : {(void*) d_cl, (void*) d_cx, (void*) d_c, (void*) wa, (void*) wb, (void*) ia, (void*) ib, (void*) xa.q, (void*) xa.s, (void*) xb.q, (void*) xb.s})
            cudaFree(p);
    }
    cudaStream_t stream;   // router_select waits on the null one
    cudaStreamCreate(&stream);
    if (benchmarks)
        for (const int rows : {1, 3, 9})
            std::printf("bench %d rows: router_select %.2f us, i8_rows %.2f, moe_plan %.2f; route_rows %.2f\n", rows,
                        time_us([&] { bk::router_select(d_l, d_b, rows, ra, a.ids, a.w, stream); }, 500),
                        time_us([&] { i8_rows(d_lat, a.x, rows, L, nullptr); }, 500),
                        time_us([&] { moe_plan(a.ids, rows, K, NE, d_blobs, a.ptr, a.start, a.ng, a.dst, a.tok, nullptr); }, 500),
                        time_us([&] { route_rows(args(0), rows, nullptr); }, 500));
    cudaStreamDestroy(stream);
    for (const Out* o : {&a, &b})
        for (void* p : {(void*) o->ids, (void*) o->start, (void*) o->ng, (void*) o->dst, (void*) o->tok, (void*) o->w, (void*) o->ptr, (void*) o->x.q, (void*) o->x.s}) cudaFree(p);
    for (void* p : {(void*) d_l, (void*) d_b, (void*) d_lat, (void*) d_rows, (void*) d_blobs, (void*) done}) cudaFree(p);
}

void test_experts() {
    const int NE = 768, T = 40;   // the latent, rows
    const float cap = 6.f;
    for (const ExpertShape shape : {ExpertShape{18, 18, 2048}, {21, 21, 2048}, {16, 22, 2048}, {18, 18, 4096}, {21, 21, 4096},
                                    {16, 22, 4096}})
        for (const std::vector<int>& sizes : {std::vector<int>{1, 2, 9, 33, 40}, {1, 80, 9, 171, 65},
                                              {1, 80, 9, 171, 221}}) {   // a window's entries, a short prompt's, a chunk's
            const int NF = shape.n_ff;
            std::vector<std::vector<uint8_t>> blob;
            std::vector<unsigned long long> ptr;
            std::vector<int32_t> start{0}, tok, dst;
            std::mt19937 gen(91 + NF);
            for (size_t x = 0; x < sizes.size(); ++x) {
                blob.push_back(random_expert(shape, gen));
                uint8_t* card = dev(blob[x]);
                order_experts(shape, card, 1);
                ptr.push_back((unsigned long long) card);
                for (int i = 0; i < sizes[x]; ++i) tok.push_back((int32_t) ((i * 7 + 3 * x) % T));
                start.push_back((int32_t) tok.size());
            }
            const int entries = (int) tok.size();
            for (int e = 0; e < entries; ++e) dst.push_back((e * 37) % entries);   // a row each: no plan has a multiple of 37
            const auto lat = rnd((size_t) T * NE, -2, 2, 92);
            float* d_lat = dev(lat);
            const I8Rows d_x = i8_room(T, NE), d_hid = i8_room(entries, NF);
            float *d_out = zeros<float>((size_t) entries * NE), *d_one = zeros<float>(NE);
            const std::vector<int32_t> ng{(int32_t) sizes.size()}, one_n{1}, zero{0};
            ExpertRun run;
            run.ptr = dev(ptr), run.start = dev(start), run.n_groups = dev(ng), run.tok = dev(tok), run.dst = dev(dst);
            run.groups = (int) sizes.size(), run.entries = entries, run.n_embd = NE, run.n_ff = NF, run.cap = cap;
            run.up_type = shape.up, run.down_type = shape.down;
            i8_rows(d_lat, d_x, T, NE, nullptr);
            expert_rows(run, d_x, d_hid, d_out, nullptr);
            cudaDeviceSynchronize();
            const auto out = host(d_out, (size_t) entries * NE);
            const auto x = i8_values(lat);
            // the host: its own dequantized rows against the activations as the card rounds them
            double worst = 0, scale = 0;
            std::vector<float> hid((size_t) NF);
            for (size_t gi = 0; gi < sizes.size(); ++gi) {
                std::vector<float> up((size_t) NF * NE), down((size_t) NE * NF);
                ggml_get_type_traits((ggml_type) shape.up)->to_float(blob[gi].data(), up.data(), (int64_t) up.size());
                ggml_get_type_traits((ggml_type) shape.down)->to_float(blob[gi].data() + shape.down_at(), down.data(), (int64_t) down.size());
                for (int e = start[gi]; e < start[gi + 1]; ++e) {
                    for (int r = 0; r < NF; ++r) {
                        double u = 0;
                        for (int i = 0; i < NE; ++i) u += (double) up[(size_t) r * NE + i] * x[(size_t) tok[e] * NE + i];
                        const float c = std::max(cap * std::tanh((float) u / cap), 0.f);
                        hid[r] = c * c;
                    }
                    const auto h = i8_values(hid);
                    for (int r = 0; r < NE; ++r) {
                        double o = 0;
                        for (int i = 0; i < NF; ++i) o += (double) down[(size_t) r * NF + i] * h[i];
                        worst = std::max(worst, std::fabs(o - out[(size_t) dst[e] * NE + r]));
                        scale = std::max(scale, std::fabs(o));
                    }
                }
            }
            std::printf("expert_rows types %d %d K=%d, %d entries: max abs %.8g, relative to peak %.8g\n", shape.up, shape.down, NF, entries, worst, worst / scale);
            expect(worst < 2e-3 * scale, "expert_rows against the host");
            // an entry alone: the bits it has in its group, at any place of a pass
            bool alone = true;
            for (const int e : {0, 2, 3, 11, 12, 20, 43, 44, 45, 76, 77, 84, 153, 154, 169, 170, 260, 261, 324, 325, 479, 480}) {
                if (e >= entries) break;
                size_t gi = 0;
                while (start[gi + 1] <= e) ++gi;
                const std::vector<unsigned long long> p1{ptr[gi]};
                const std::vector<int32_t> s1{0, 1}, t1{tok[e]};
                ExpertRun r1 = run;
                r1.ptr = dev(p1), r1.start = dev(s1), r1.n_groups = dev(one_n), r1.tok = dev(t1), r1.dst = dev(zero), r1.groups = r1.entries = 1;
                expert_rows(r1, d_x, d_hid, d_one, nullptr);
                cudaDeviceSynchronize();
                alone = alone && std::memcmp(host(d_one, NE).data(), out.data() + (size_t) dst[e] * NE, NE * 4) == 0;
                for (const void* q : {(const void*) r1.ptr, (const void*) r1.start, (const void*) r1.n_groups, (const void*) r1.tok,
                                      (const void*) r1.dst})
                    cudaFree(const_cast<void*>(q));
            }
            expect(alone, "expert_rows: an entry alone has its bits in its group");
            for (const void* q : {(const void*) run.ptr, (const void*) run.start, (const void*) run.n_groups, (const void*) run.tok,
                                  (const void*) run.dst, (const void*) d_lat, (const void*) d_x.q, (const void*) d_x.s,
                                  (const void*) d_hid.q, (const void*) d_hid.s, (const void*) d_out, (const void*) d_one})
                cudaFree(const_cast<void*>(q));
            for (const auto q : ptr) cudaFree((void*) q);
        }
    if (!benchmarks) return;
    // a card's half of 512 experts: a window's row (10 experts) and a prompt chunk's rows (10 experts each, a few
    // experts taking most rows)
    for (const auto& [up, down] : {std::pair{18, 18}, {21, 21}, {21, 18}, {16, 22}}) {
        const ExpertShape shape{up, down, 2048};
        const int NF = shape.n_ff, NX = 512, K = 10;
        const size_t bytes = shape.bytes();
        std::mt19937 gen(93);
        const auto blob = random_expert(shape, gen);
        uint8_t* d_blobs = nullptr;
        cudaMalloc(&d_blobs, bytes * NX);
        for (int x = 0; x < NX; ++x) cudaMemcpy(d_blobs + (size_t) x * bytes, blob.data(), bytes, cudaMemcpyHostToDevice);
        order_experts(shape, d_blobs, NX);
        for (const int rows : {1, 8, 1024}) {
            std::vector<std::vector<int32_t>> by((size_t) NX);
            std::uniform_real_distribution<float> u(0.f, 1.f);
            for (int r = 0; r < rows; ++r) {
                std::vector<int> chosen;
                while ((int) chosen.size() < K) {
                    const float v = u(gen);
                    const int x = std::min(NX - 1, (int) (NX * v * v));
                    if (std::find(chosen.begin(), chosen.end(), x) == chosen.end()) chosen.push_back(x);
                }
                for (int j = 0; j < K; ++j) by[(size_t) chosen[j]].push_back(r * K + j);
            }
            std::vector<unsigned long long> ptr;
            std::vector<int32_t> start{0}, tok, dst;
            size_t most = 0;
            for (int x = 0; x < NX; ++x) {
                if (by[(size_t) x].empty()) continue;
                ptr.push_back((unsigned long long) (d_blobs + (size_t) x * bytes));
                for (const int32_t pair : by[(size_t) x]) tok.push_back(pair / K), dst.push_back(pair);
                start.push_back((int32_t) tok.size());
                most = std::max(most, by[(size_t) x].size());
            }
            const std::vector<int32_t> ng{(int32_t) ptr.size()};
            ptr.resize((size_t) std::min(rows * K, NX)), start.resize(ptr.size() + 1);   // a call's room for its groups
            ExpertRun run;
            run.ptr = dev(ptr), run.start = dev(start), run.n_groups = dev(ng), run.tok = dev(tok), run.dst = dev(dst);
            run.groups = (int) ptr.size(), run.entries = rows * K, run.n_embd = NE, run.n_ff = NF, run.cap = cap;
        run.up_type = shape.up, run.down_type = shape.down;
            const I8Rows d_x = i8_room(rows, NE), d_hid = i8_room(rows * K, NF);
            float* d_lat = dev(rnd((size_t) rows * NE, -2, 2, 94));
            float* d_out = zeros<float>((size_t) rows * K * NE);
            i8_rows(d_lat, d_x, rows, NE, nullptr);
            const double us = time_us([&] { expert_rows(run, d_x, d_hid, d_out, nullptr); }, 10);
            std::printf("bench expert_rows types %d %d %4d rows x %d experts (%d groups, %zu entries at most): %8.1f us, %6.1f GiB/s of weights, "
                        "%5.2f TFLOP/s\n",
                        up, down, rows, K, ng[0], most, us, (double) ng[0] * bytes / us * 1e6 / (1 << 30),
                        4.0 * rows * K * NF * NE / us * 1e-6);
            for (const void* q : {(const void*) run.ptr, (const void*) run.start, (const void*) run.n_groups, (const void*) run.tok,
                                  (const void*) run.dst, (const void*) d_x.q, (const void*) d_x.s, (const void*) d_hid.q,
                                  (const void*) d_hid.s, (const void*) d_lat, (const void*) d_out})
                cudaFree(const_cast<void*>(q));
        }
        cudaFree(d_blobs);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--check-only") == 0) benchmarks = false;
    else if (argc != 1) return 2;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mistral5_kernels_parity: no GPU\n");
        return 1;
    }
    try {
        test_token_table();
        test_residual();
        test_norm_bf16();
        test_gdp();
        test_sdsa(KvFmt::Fp8);
        test_sdsa(KvFmt::Int8);
        test_small_codes();
        test_topk_split();
        test_scores_not_finite();
        test_vision();
        test_draft();
        test_draft_attn();
        test_products(768);
        test_products(2048);
        test_products(3072);
        for (int k : {768, 1024, 2048, 3072}) test_mx6_int8(k);
        test_mx6_relu2();
        for (const auto& [rows, k] : {std::pair{1280, 3072}, {3072, 768}}) test_w8(rows, k);
        test_draft_screen();
        if (benchmarks) bench_mx6();
        test_router();
        test_plan();
        test_route_rows();
        test_experts();
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "mistral5_kernels_parity: %d failed\n" : "mistral5_kernels_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
