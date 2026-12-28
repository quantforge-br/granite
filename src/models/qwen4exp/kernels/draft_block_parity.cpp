// src/models/qwen4exp/kernels/draft_block_parity.cpp - the drafter's block (draft_block.hpp) against FP64 references. The
// attention at positions from the ring's start to several turns of it, with rings that begin after the window's first
// position; the cells out of every row's window hold large values, and a row's outputs do not depend on the rows after it.
// The convolutions and norms, and a BF16 row as its FP32 row rounds. The choice over a mapped shortlist and a whole
// vocabulary, with ties. Then timed. Exit 77 without a GPU.
#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/models/qwen4exp/kernels/draft_block.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;

namespace {

constexpr int B = qk::kDraftRows, H = qk::kDraftHeads, KV = qk::kDraftKvHeads, D = qk::kDraftDim, C = qk::kDraftCells, W = qk::kDraftWindow;
constexpr int kPer = H / KV;

std::mt19937 rng(11);
int failures = 0;

void check(const char* what, bool ok) {
    std::printf("  %-76s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

struct Case {
    int pos, floor;
};
struct Rings {
    std::vector<uint16_t> k, v;
};

/// Keys and values near a query's own size for the positions [floor, pos + B), large ones elsewhere.
Rings rings_of(const Case& c) {
    Rings r{std::vector<uint16_t>((size_t) C * KV * D), std::vector<uint16_t>((size_t) C * KV * D)};
    std::normal_distribution<float> n(0.f, 1.f);
    std::vector<char> live((size_t) C, 0);
    for (int p = std::max(c.floor, c.pos - W + 1); p < c.pos + B; ++p) live[(size_t) (p % C)] = 1;
    for (int cell = 0; cell < C; ++cell)
        for (int i = 0; i < KV * D; ++i) {
            const float by = live[(size_t) cell] ? 1.f : 900.f;
            r.k[(size_t) cell * KV * D + i] = bk::f16_from_f32(by * n(rng));
            r.v[(size_t) cell * KV * D + i] = bk::f16_from_f32(by * n(rng));
        }
    return r;
}

std::vector<double> reference(const Case& c, const std::vector<float>& q, const Rings& r) {
    std::vector<double> out((size_t) B * H * D);
    const double scale = 1.0 / std::sqrt((double) D);
    for (int t = 0; t < B; ++t)
        for (int h = 0; h < H; ++h) {
            const int kv = h / kPer, to = c.pos + t, from = std::max(c.floor, to - W + 1);
            std::vector<double> s;
            double most = -1e300, sum = 0.0;
            for (int p = from; p <= to; ++p) {
                double x = 0.0;
                for (int d = 0; d < D; ++d) x += (double) q[((size_t) t * H + h) * D + d] * bk::f32_from_f16(r.k[((size_t) (p % C) * KV + kv) * D + d]);
                s.push_back(x * scale);
                most = std::max(most, s.back());
            }
            for (double& x : s) sum += x = std::exp(x - most);
            for (int p = from; p <= to; ++p)
                for (int d = 0; d < D; ++d)
                    out[((size_t) t * H + h) * D + d] += s[(size_t) (p - from)] / sum * bk::f32_from_f16(r.v[((size_t) (p % C) * KV + kv) * D + d]);
        }
    return out;
}

template <class F> double timed(cudaStream_t s, F call) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<float> ms;
    for (int i = 0; i < 21; ++i) {
        cudaEventRecord(e0, s);
        for (int j = 0; j < 20; ++j) call();
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float m = 0.f;
        cudaEventElapsedTime(&m, e0, e1);
        ms.push_back(m);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2] * 1e3 / 20;
}

void rows_case(cudaStream_t s) {
    constexpr int N = qk::kDraftEmbd, G = qk::kDraftGroups;
    std::normal_distribution<float> n(0.f, 1.f);
    const auto randn = [&](size_t count, float by) {
        std::vector<float> v(count);
        for (float& x : v) x = by * n(rng);
        return v;
    };
    const auto in = randn((size_t) B * N, 2.f), k = randn((size_t) B * 4 * G, .3f), base = randn(2 * N, .5f), norm = randn(N, 1.f), x = randn((size_t) B * N, 5.f);
    std::vector<double> conv((size_t) B * N), size((size_t) B * N);
    for (int t = 0; t < B; ++t)
        for (int c = 0; c < N; ++c)
            for (int tap = 0; tap < (t ? 2 : 1); ++tap) {
                const double w = (double) base[(size_t) tap * N + c] + k[(size_t) t * 4 * G + tap * G + c / qk::kDraftGroup], v = in[(size_t) (t - tap) * N + c];
                conv[(size_t) t * N + c] += w * v;
                size[(size_t) t * N + c] += std::fabs(w * v);
            }
    qk::DraftConv a;
    a.in = dev(in);
    a.k = dev(k);
    a.base = dev(base);
    uint16_t* act = dev(std::vector<uint16_t>((size_t) B * N));
    float *xd = dev(x), *xn = dev(x), *w = dev(norm);
    qk::draft_conv(a, act, s);
    cudaStreamSynchronize(s);
    const auto y = host(act, (size_t) B * N);
    double worst = 0.0;
    for (size_t i = 0; i < y.size(); ++i) worst = std::max(worst, (std::fabs(bk::f32_from_bf16(y[i]) - conv[i]) - std::fabs(conv[i]) / 256) / size[i]);
    check("the convolution's BF16 rows", worst < 1e-6);
    for (const bool add : {true, false}) {
        qk::DraftConv b = a;
        if (!add) b.in = nullptr;
        cudaMemcpy(xd, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        qk::draft_step(b, w, 1e-6f, xd, xn, act, s);
        cudaStreamSynchronize(s);
        const auto gx = host(xd, x.size()), gn = host(xn, x.size());
        const auto ga = host(act, x.size());
        double ex = 0.0, en = 0.0;
        bool same = true;
        for (int t = 0; t < B; ++t) {
            double sq = 0.0;
            std::vector<double> v((size_t) N);
            for (int c = 0; c < N; ++c) {
                const size_t i = (size_t) t * N + c;
                v[(size_t) c] = x[i] + (add ? conv[i] : 0.0);
                sq += v[(size_t) c] * v[(size_t) c];
                ex = std::max(ex, std::fabs(gx[i] - v[(size_t) c]) / (std::fabs(x[i]) + size[i]));
            }
            const double inv = 1.0 / std::sqrt(sq / N + 1e-6);
            for (int c = 0; c < N; ++c) {
                const size_t i = (size_t) t * N + c;
                en = std::max(en, std::fabs(gn[i] - v[(size_t) c] * inv * norm[(size_t) c]) / (1e-3 + std::fabs(norm[(size_t) c])));
                same = same && ga[i] == bk::bf16_from_f32(gn[i]);
            }
        }
        check(add ? "the rows and their convolution's sum" : "the rows alone keep their values", add ? ex < 1e-6 : ex == 0.0);
        check("  their norm", en < 3e-6);
        check("  its BF16 rows are the FP32 rows' rounded", same);
    }
    std::printf("  convolution %.2f us, sum and norm %.2f us\n", timed(s, [&] { qk::draft_conv(a, act, s); }),
                timed(s, [&] { qk::draft_step(a, w, 1e-6f, xd, xn, act, s); }));
    for (const void* p : {(const void*) a.in, (const void*) a.k, (const void*) a.base, (const void*) act, (const void*) xd, (const void*) xn, (const void*) w})
        cudaFree(const_cast<void*>(p));
}

void pick_case(cudaStream_t s, int width, int vocab, bool mapped) {
    constexpr int R = qk::kDraftRank, T = qk::kDraftTop, P = B - 1;
    std::normal_distribution<float> n(0.f, 1.f);
    std::vector<float> logits((size_t) P * width), h((size_t) P * R);
    for (float& x : logits) x = std::round(3.f * n(rng) * 8.f) / 8.f;   // many ties
    for (float& x : h) x = .2f * n(rng);
    std::vector<uint16_t> before((size_t) vocab * R), after((size_t) vocab * R);
    std::vector<uint16_t> some(4099);
    for (uint16_t& x : some) x = bk::bf16_from_f32(.5f * n(rng));
    for (size_t i = 0; i < before.size(); ++i) before[i] = some[(i * 7 + i / 911) % some.size()], after[i] = some[(i * 5 + i / 677) % some.size()];
    const int boundary = mapped ? width * 3 / 4 : width, offset = mapped ? vocab / 2 : 0;
    std::vector<int32_t> map((size_t) width);
    for (int i = 0; i < width; ++i) map[(size_t) i] = i < boundary ? i * 3 % (vocab / 2) : i;
    const std::vector<int32_t> anchor{vocab - 5};
    // the reference: a draft's order, then the walk over the pairs
    std::vector<int32_t> want((size_t) P);
    std::vector<double> share((size_t) P);
    std::vector<int32_t> tops;
    int32_t prev = anchor[0];
    double close = 1e9;   // the least lead of a choice
    for (int d = 0; d < P; ++d) {
        std::vector<int32_t> order((size_t) width);
        for (int i = 0; i < width; ++i) order[(size_t) i] = i;
        const float* const row = &logits[(size_t) d * width];
        std::partial_sort(order.begin(), order.begin() + T, order.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        std::vector<double> score;
        std::vector<int32_t> id;
        for (int i = 0; i < T; ++i) {
            const int at = order[(size_t) i], tok = (mapped ? map[(size_t) at] : at) + (at >= boundary ? offset : 0);
            double v = row[at];
            for (int r = 0; r < R; ++r)
                v += (double) bk::f32_from_bf16(before[(size_t) prev * R + r]) * h[(size_t) d * R + r] * bk::f32_from_bf16(after[(size_t) tok * R + r]);
            score.push_back(v);
            id.push_back(tok);
            tops.push_back(tok);
        }
        const size_t best = (size_t) (std::max_element(score.begin(), score.end()) - score.begin());
        double z = 0.0;
        for (size_t i = 0; i < score.size(); ++i) {
            z += std::exp(score[i] - score[best]);
            if (i != best) close = std::min(close, score[best] - score[i]);
        }
        want[(size_t) d] = prev = id[best];
        share[(size_t) d] = 1.0 / z;
    }
    qk::DraftPick p;
    p.logits = dev(logits);
    p.width = width;
    p.map = mapped ? dev(map) : nullptr;
    p.boundary = boundary;
    p.offset = offset;
    p.h = dev(h);
    p.before = dev(before);
    p.after = dev(after);
    p.anchor = dev(anchor);
    void* scratch = nullptr;
    cudaMalloc(&scratch, qk::draft_pick_scratch_bytes(width));
    qk::DraftChoice* out = nullptr;
    cudaHostAlloc(&out, sizeof *out, cudaHostAllocDefault);
    p.out = out;
    qk::draft_pick(p, scratch, s);
    cudaStreamSynchronize(s);
    int32_t ids[P];
    float conf[P];
    qk::draft_path(*out, ids, conf);
    char what[128];
    std::snprintf(what, sizeof what, "%d places%s: every draft's candidates in order", width, mapped ? ", mapped" : "");
    check(what, std::memcmp(out->token, tops.data(), tops.size() * 4) == 0);
    double worst = 0.0;
    for (int d = 0; d < P; ++d) worst = std::max(worst, std::fabs(conf[d] - share[(size_t) d]));
    std::snprintf(what, sizeof what, "  the path (least lead %.4f) and its shares within %.1e", close, worst);
    check(what, std::equal(want.begin(), want.end(), ids) && worst < 1e-5);
    std::printf("  the choice %.2f us\n", timed(s, [&] { qk::draft_pick(p, scratch, s); }));
    for (const void* q : {(const void*) p.logits, (const void*) p.map, (const void*) p.h, (const void*) p.before, (const void*) p.after, (const void*) p.anchor, (const void*) scratch})
        cudaFree(const_cast<void*>(q));
    cudaFreeHost(out);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    rows_case(s);
    pick_case(s, 40000, 248320, true);
    pick_case(s, 8192, 248320, true);
    pick_case(s, 248320, 248320, false);
    void* scratch = nullptr;
    cudaMalloc(&scratch, qk::draft_attn_scratch_bytes());
    cudaMemset(scratch, 0x7f, qk::draft_attn_scratch_bytes());
    const size_t n_out = (size_t) B * H * D;
    const auto run = [&](const Case& c, const std::vector<float>& q, const Rings& r, bool time_it, double& us) {
        float* qd = dev(q);
        uint16_t *k = dev(r.k), *v = dev(r.v), *out = dev(std::vector<uint16_t>(n_out + 8, 0x1234));
        int32_t* at = dev(std::vector<int32_t>{c.pos, c.floor});
        qk::DraftAttn a;
        a.q = qd;
        a.k = k;
        a.v = v;
        a.pos = at;
        a.floor = at + 1;
        a.out = out;
        qk::draft_attn(a, scratch, s);
        cudaStreamSynchronize(s);
        auto h = host(out, n_out + 8);
        us = time_it ? timed(s, [&] { qk::draft_attn(a, scratch, s); }) : 0.0;
        for (void* p : {(void*) qd, (void*) k, (void*) v, (void*) out, (void*) at}) cudaFree(p);
        return h;
    };
    const Case cases[] = {{1, 0},          {31, 0},        {63, 0},       {700, 0},       {2040, 0},      {2047, 0},         {2048, 0},
                          {2105, 0},       {2111, 0},      {2112, 65},    {5000, 2953},   {5000, 4999},   {5000, 4700},      {8441, 6394},
                          {131071, 129024}, {8448, 0}};
    std::normal_distribution<float> n(0.f, 1.f);
    for (const Case& c : cases) {
        std::vector<float> q((size_t) B * H * D);
        for (float& x : q) x = n(rng);
        const Rings r = rings_of(c);
        double us = 0.0;
        const auto got = run(c, q, r, false, us);
        const auto want = reference(c, q, r);
        // a row's scale is its values': of the order of one, the weights' roundings far under it
        double worst = 0.0, sq = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            const double d = std::fabs(bk::f32_from_bf16(got[i]) - want[i]);
            worst = std::max(worst, d - std::fabs(want[i]) / 256);   // BF16's own rounding apart
            sq += d * d;
        }
        char what[128];
        std::snprintf(what, sizeof what, "position %d, ring from %d: error past BF16's %.1e, rms %.1e", c.pos, c.floor, worst, std::sqrt(sq / (double) n_out));
        check(what, worst < 2e-3 && std::isfinite(sq));
        check("  nothing written past the rows", std::all_of(got.begin() + (long) n_out, got.end(), [](uint16_t x) { return x == 0x1234; }));
        // other rows after row 3: rows 0 .. 3 keep their bits
        std::vector<float> q2 = q;
        for (size_t i = (size_t) 4 * H * D; i < q2.size(); ++i) q2[i] = n(rng);
        Rings r2 = r;
        for (int p = c.pos + 4; p < c.pos + B; ++p)
            for (int i = 0; i < KV * D; ++i) r2.k[(size_t) (p % C) * KV * D + i] = r2.v[(size_t) (p % C) * KV * D + i] = bk::f16_from_f32(3.f * n(rng));
        const auto other = run(c, q2, r2, false, us);
        check("  the first rows' bits whatever the rows after them", std::memcmp(got.data(), other.data(), (size_t) 4 * H * D * 2) == 0);
    }
    for (const Case& c : {Case{700, 0}, Case{5000, 0}}) {
        std::vector<float> q((size_t) B * H * D);
        for (float& x : q) x = n(rng);
        double us = 0.0;
        run(c, q, rings_of(c), true, us);
        std::printf("  attention at position %d: %.2f us\n", c.pos, us);
    }
    std::printf("qwen4exp_draft_block_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
