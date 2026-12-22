// src/models/inkling2/kernels/dflash2_parity.cpp - the DFlash 2 drafter's kernels against plain CPU references (double
// accumulation) at the drafter's geometry: the features side by side (and a row's bits alone), the block's inputs, the
// head's likeliest tokens over the whole vocabulary (against its exact rows, ties and the floors' fallback), and the
// selector's path. Each is timed. Exit 77 without a GPU.
#include "granite/models/inkling2/dflash2_kernels.hpp"
#include "granite/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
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

namespace {

constexpr int E = kWidth;
constexpr int kVocab = 200058;   // Inkling 2 Mini's real vocabulary
constexpr int kQ8Row = E / 32 * 34, kQ81Row = E / 32 * 36;
std::mt19937 rng(31);
int failures = 0;
cudaStream_t stream = nullptr;

std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 16);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class T> T* zeros(size_t n) { return dev(std::vector<T>(n)); }

uint16_t to_bf16(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::vector<uint16_t> bf16s(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = to_bf16(v[i]);
    return o;
}
// Value i of a row of q8 blocks (`block` bytes: 34 a Q8_0's, 36 a q8_1's, whose codes follow a second half)
double q8_value(const uint8_t* row, int block, int i) {
    const uint8_t* blk = row + (size_t) (i / 32) * block;
    __half d;
    std::memcpy(static_cast<void*>(&d), blk, sizeof d);
    return (double) __half2float(d) * (double) (int8_t) blk[block - 32 + i % 32];
}
// Q8_0 rows with random codes and scales of `scale` (1 to 2 times)
std::vector<uint8_t> q8_0_rows(int64_t rows, float scale, uint32_t s) {
    std::vector<uint8_t> w((size_t) rows * kQ8Row);
    for (size_t blk = 0; blk < w.size() / 34; ++blk) {
        const __half d = __float2half(scale * (1.f + (float) (blk % 13) / 13.f));
        std::memcpy(&w[blk * 34], &d, 2);
        for (int i = 0; i < 32; ++i) {
            s = s * 1664525u + 1013904223u;
            w[blk * 34 + 2 + i] = (uint8_t) (s >> 24);
        }
    }
    return w;
}
// Rows of values as q8_1 blocks: an fp16 scale, the scaled sum, 32 codes
std::vector<uint8_t> q8_1(const std::vector<float>& x) {
    std::vector<uint8_t> o(x.size() / 32 * 36);
    for (size_t b = 0; b < x.size() / 32; ++b) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.f;
        int sum = 0;
        for (int i = 0; i < 32; ++i) {
            const int q = d > 0 ? (int) std::lround(x[b * 32 + i] / d) : 0;
            sum += q;
            o[b * 36 + 4 + i] = (uint8_t) (int8_t) q;
        }
        const __half h[2] = {__float2half(d), __float2half(d * (float) sum)};
        std::memcpy(&o[b * 36], h, 4);
    }
    return o;
}

void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double off = std::fabs(got[i] - ref[i]);
        max_abs = std::isfinite(off) ? std::max(max_abs, off) : INFINITY;
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = rel <= tol && std::isfinite(max_abs);
    std::printf("%-44s max abs %.3e  max rel %.3e  %s\n", what, max_abs, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}
void check(const char* what, bool ok) {
    std::printf("%-44s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}
void timing(const char* what, const std::function<void()>& f, double bytes, int n = 50) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) f();
    cudaDeviceSynchronize();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
    std::printf("%-44s %8.2f us  %7.1f GB/s\n", what, us, bytes / us * 1e-3);
}

void test_context_rows() {
    const int R = 11, stride_rows = 16;
    const auto tap = randn((size_t) kDfTargets * stride_rows * E);
    std::vector<int32_t> pos(R);
    std::iota(pos.begin(), pos.end(), 700);
    float* d_tap = dev(tap);
    int32_t *d_pos = dev(pos), *d_pos3 = zeros<int32_t>(R * 3), *d_bounds = zeros<int32_t>(2);
    float* d_out = zeros<float>((size_t) R * kDfContext);
    dflash2_context_rows(d_tap, (int64_t) stride_rows * E, R, d_pos, d_out, d_pos3, d_bounds, stream);
    const auto out = host(d_out, (size_t) R * kDfContext);
    bool ok = true;
    for (int r = 0; r < R; ++r)
        for (int k = 0; k < kDfTargets; ++k)
            ok = ok && !std::memcmp(&out[((size_t) r * kDfTargets + k) * E], &tap[((size_t) k * stride_rows + r) * E], E * 4);
    check("context rows: the slots side by side", ok);
    const auto p3 = host(d_pos3, R * 3);
    const auto b = host(d_bounds, 2);
    ok = b[0] == 0 && b[1] == R;
    for (int i = 0; i < R * 3; ++i) ok = ok && p3[(size_t) i] == 700 + i / 3;
    check("context rows: positions and bounds", ok);
    // row 5 alone
    dflash2_context_rows(d_tap + 5 * E, (int64_t) stride_rows * E, 1, d_pos + 5, d_out, d_pos3, nullptr, stream);
    check("context rows: a row alone", !std::memcmp(host(d_out, kDfContext).data(), &out[(size_t) 5 * kDfContext], kDfContext * 4));
    timing("context rows, 8 rows", [&] { dflash2_context_rows(d_tap, (int64_t) stride_rows * E, 8, d_pos, d_out, d_pos3, nullptr, stream); },
           2.0 * 8 * kDfContext * 4);
}

void test_block_inputs() {
    const int V = 64, anchor = 37;
    const auto emb = bf16s(randn((size_t) V * E, 0.05f));
    const auto embq = q8_0_rows(V, 4e-4f, 99u);
    const auto norm = randn(E, 0.2f, 1.f), mask = randn(E, 0.3f);
    uint16_t* d_emb = dev(emb);
    uint8_t* d_embq = dev(embq);
    float *d_norm = dev(norm), *d_mask = dev(mask), *d_x = zeros<float>((size_t) kDfBlock * E);
    int32_t *d_pos3 = zeros<int32_t>(kDfBlock * 3), *d_meta = dev(std::vector<int32_t>{anchor, 500});
    for (const bool q8 : {false, true}) {
        dflash2_block_inputs(q8 ? (const void*) d_embq : d_emb, q8, d_meta, d_norm, 1e-6f, d_mask, kDfBlock, d_x, d_pos3, stream);
        const auto x = host(d_x, (size_t) kDfBlock * E);
        const auto value = [&](int c) {
            return q8 ? q8_value(&embq[(size_t) anchor * kQ8Row], 34, c) : (double) from_bf16(emb[(size_t) anchor * E + c]);
        };
        double ss = 0;
        for (int c = 0; c < E; ++c) ss += value(c) * value(c);
        std::vector<double> ref;
        for (int c = 0; c < E; ++c) ref.push_back(value(c) / std::sqrt(ss / E + 1e-6) * norm[(size_t) c]);
        report(q8 ? "block inputs: the anchor (Q8_0 rows)" : "block inputs: the anchor (BF16 rows)", {x.begin(), x.begin() + E}, ref, 2e-6);
        bool ok = true;
        const auto p3 = host(d_pos3, kDfBlock * 3);
        for (int t = 0; t < kDfBlock; ++t) {
            ok = ok && (t == 0 || !std::memcmp(&x[(size_t) t * E], mask.data(), E * 4));
            for (int a = 0; a < 3; ++a) ok = ok && p3[(size_t) t * 3 + a] == 500 + t;
        }
        check("block inputs: masks and positions", ok);
        dflash2_block_inputs(q8 ? (const void*) d_embq : d_emb, q8, d_meta, d_norm, 1e-6f, nullptr, 1, d_x + E, d_pos3, stream);
        check("block inputs: a token's row alone", !std::memcmp(host(d_x + E, E).data(), x.data(), E * 4));
    }
}

// The likeliest kDfTop tokens of a row's exact logits, the lower token first among equals.
std::vector<int32_t> top_of(const float* l) {
    std::vector<int32_t> o(kVocab);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + kDfTop, o.end(),
                      [&](int32_t a, int32_t b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    o.resize(kDfTop);
    return o;
}

void test_shortlist() {
    const int R = kDfDrafts;
    const int64_t n_pad = dspark_screen_rows(kVocab);
    auto head = q8_0_rows(kVocab, 1.5e-4f, 777u);
    std::memcpy(&head[(size_t) 777 * kQ8Row], &head[(size_t) 150000 * kQ8Row], kQ8Row);   // a tie
    uint8_t* d_head = dev(head);
    void* d_sc = zeros<uint8_t>(dspark_screen_bytes(E, kVocab));
    dspark_screen_pack(d_head, E, kVocab, d_sc, stream);
    DsHead h;
    h.head = d_head;
    h.head_sc = d_sc;
    h.n_vocab = kVocab;
    float *d_approx = zeros<float>((size_t) R * n_pad), *d_logits = zeros<float>((size_t) R * kVocab), *d_raw = zeros<float>(R * kDfTop);
    int32_t* d_ids = zeros<int32_t>(R * kDfTop);
    std::uniform_int_distribution<int> any(0, kVocab - 1);
    int first = 0, all = 0, rows = 0, bad = 0;
    bool tie = true;
    std::vector<uint8_t> hq;
    for (int t = 0; t < 8; ++t) {
        // rows leaning toward eighteen tokens each, a step apart: a peaked head's
        auto x = randn((size_t) R * E, 5.f);
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < 18; ++j) {
                const int tok = j == 4 ? 150000 : any(rng);
                const uint8_t* w = &head[(size_t) tok * kQ8Row];
                double n2 = 0;
                for (int c = 0; c < E; ++c) n2 += q8_value(w, 34, c) * q8_value(w, 34, c);
                for (int c = 0; c < E; ++c) x[(size_t) r * E + c] += (float) ((34.0 - j) * q8_value(w, 34, c) / n2);
            }
        hq = q8_1(x);
        uint8_t* d_hq = dev(hq);
        dspark_head_base(h, d_hq, R, d_approx, stream);
        dflash2_shortlist(h, d_hq, d_approx, R, d_ids, d_raw, stream);
        dflash2_head_exact(h, d_hq, R, d_logits, stream);
        const auto ids = host(d_ids, R * kDfTop);
        const auto raw = host(d_raw, R * kDfTop);
        const auto l = host(d_logits, (size_t) R * kVocab);
        if (t == 0) {   // the exact logits against the CPU's
            std::vector<float> got;
            std::vector<double> ref;
            for (int k = 0; k < 64; ++k) {
                const int64_t v = (int64_t) k * (kVocab - 1) / 63;
                double a = 0;
                for (int c = 0; c < E; ++c) a += q8_value(&head[(size_t) v * kQ8Row], 34, c) * q8_value(&hq[(size_t) 3 * kQ81Row], 36, c);
                got.push_back(l[(size_t) 3 * kVocab + (size_t) v]);
                ref.push_back(a);
            }
            report("head: exact logits", got, ref, 1e-5);
        }
        for (int r = 0; r < R; ++r, ++rows) {
            const float* lr = &l[(size_t) r * kVocab];
            const auto want = top_of(lr);
            const int32_t* got = &ids[(size_t) r * kDfTop];
            first += got[0] == want[0];
            all += std::equal(want.begin(), want.end(), got);
            for (int k = 0; k < kDfTop; ++k) {
                bad += got[k] < 0 || got[k] >= kVocab || lr[got[k]] != raw[(size_t) r * kDfTop + k];
                bad += k > 0 && !(raw[(size_t) r * kDfTop + k - 1] > raw[(size_t) r * kDfTop + k] ||
                                  (raw[(size_t) r * kDfTop + k - 1] == raw[(size_t) r * kDfTop + k] && got[k - 1] < got[k]));
            }
            const int32_t* const low = std::find(got, got + kDfTop, 777);   // the copied row: beside its twin, first
            tie = tie && low < got + kDfTop - 1 && low[1] == 150000;
        }
        // a row alone has the bits it has among seven
        dspark_head_base(h, d_hq + 4 * kQ81Row, 1, d_approx, stream);
        dflash2_shortlist(h, d_hq + 4 * kQ81Row, d_approx, 1, d_ids, d_raw, stream);
        bad += std::memcmp(host(d_ids, kDfTop).data(), &ids[4 * kDfTop], kDfTop * 4) != 0;
        bad += std::memcmp(host(d_raw, kDfTop).data(), &raw[4 * kDfTop], kDfTop * 4) != 0;
        cudaFree(d_hq);
    }
    std::printf("%-44s first token the exact head's in %d of %d rows, all %d in %d\n", "shortlist", first, rows, kDfTop, all);
    check("shortlist: the likeliest token is the exact head's", first == rows);
    check("shortlist: exact logits in order, a row alone", bad == 0);
    check("shortlist: a tie takes the lower token first", tie);
    // the floors' fallback, from made-up scores: one thread's rows of the first read (every 2048th four) all high, so the
    // first floors let too many in; the exact list must still hold the highest score's row
    uint8_t* d_hq = dev(hq);
    std::vector<float> approx((size_t) n_pad);
    for (auto& v : approx) v = -1.f;
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int64_t r = 0; r < n_pad; ++r)
        if (r / 4 % 512 < 40) approx[(size_t) r] = 5.f + u(rng);
    const int64_t tiles = n_pad / 32;
    std::vector<int32_t> once, again;
    float* d_a = dev(approx);
    dflash2_shortlist(h, d_hq, d_a, 1, d_ids, d_raw, stream);
    once = host(d_ids, kDfTop);
    dflash2_shortlist(h, d_hq, d_a, 1, d_ids, d_raw, stream);
    again = host(d_ids, kDfTop);
    bool ok = once == again;
    for (int32_t id : once)
        if (id >= 0) {
            const int64_t row = ((int64_t) id % tiles) * 32 + id / tiles;
            ok = ok && approx[(size_t) row] >= 5.f;
        }
    check("shortlist: a crowded read (the higher floors)", ok && once[0] >= 0);
    // every score the same: only the last floor is left, and it lets everything in
    std::fill(approx.begin(), approx.end(), 1.f);
    cudaMemcpy(d_a, approx.data(), approx.size() * 4, cudaMemcpyHostToDevice);
    dflash2_shortlist(h, d_hq, d_a, 1, d_ids, d_raw, stream);
    ok = true;
    for (int32_t id : host(d_ids, kDfTop)) ok = ok && id >= 0 && id < kVocab;
    check("shortlist: equal scores stay in the vocabulary", ok);
    dspark_head_base(h, d_hq, R, d_approx, stream);
    timing("head base, 7 rows", [&] { dspark_head_base(h, d_hq, R, d_approx, stream); }, (double) dspark_screen_bytes(E, kVocab));
    timing("shortlist, 7 rows", [&] { dflash2_shortlist(h, d_hq, d_approx, R, d_ids, d_raw, stream); }, 2.0 * R * n_pad * 4);
}

void test_path() {
    const int V = 4096, R = kDfDrafts;
    const float cap = 30.f;
    const auto pred = bf16s(randn((size_t) V * kDfRank, 0.3f)), succ = bf16s(randn((size_t) V * kDfRank, 0.3f));
    uint16_t *d_pred = dev(pred), *d_succ = dev(succ);
    int32_t* d_out = zeros<int32_t>(R);
    float* d_conf = zeros<float>(R);
    std::uniform_int_distribution<int> any(0, V - 1);
    int differ = 0;
    std::vector<float> got;
    std::vector<double> ref;
    int32_t *d_ids = nullptr, *d_anchor = nullptr;
    float *d_raw = nullptr, *d_s = nullptr;
    for (int t = 0; t < 20; ++t) {
        std::vector<int32_t> ids(R * kDfTop), anchor{any(rng)};
        auto raw = randn(R * kDfTop, 3.f, t % 2 ? 40.f : 15.f);   // past the cap's knee, and before it
        for (auto& i : ids) i = any(rng);
        for (int k = 5; k < kDfTop; ++k) {   // a row with five candidates only
            ids[(size_t) 2 * kDfTop + k] = -1;
            raw[(size_t) 2 * kDfTop + k] = -INFINITY;
        }
        const auto s = randn((size_t) R * kDfRank, 0.5f);
        d_ids = dev(ids);
        d_anchor = dev(anchor);
        d_raw = dev(raw);
        d_s = dev(s);
        dflash2_path(d_ids, d_raw, d_s, d_pred, d_succ, cap, d_anchor, R, d_out, d_conf, stream);
        const auto out = host(d_out, R);
        const auto conf = host(d_conf, R);
        int prev = anchor[0];
        for (int r = 0; r < R; ++r) {
            double score[kDfTop];
            int best = 0;
            for (int k = 0; k < kDfTop; ++k) {
                const int c = ids[(size_t) r * kDfTop + k];
                score[k] = -INFINITY;
                if (c < 0) continue;
                double v = raw[(size_t) r * kDfTop + k];
                for (int i = 0; i < kDfRank; ++i)
                    v += (double) from_bf16(pred[(size_t) prev * kDfRank + i]) * s[(size_t) r * kDfRank + i] * from_bf16(succ[(size_t) c * kDfRank + i]);
                score[k] = v;
                if (v > score[best]) best = k;
            }
            double z = 0;
            for (int k = 0; k < kDfTop; ++k)
                if (std::isfinite(score[k])) z += std::exp(cap * std::tanh(score[k] / cap) - cap * std::tanh(score[best] / cap));
            const int want = ids[(size_t) r * kDfTop + best];
            differ += out[(size_t) r] != want;
            got.push_back(conf[(size_t) r]);
            ref.push_back(1.0 / z);
            prev = want;
        }
        dflash2_path(d_ids, d_raw, d_s, d_pred, d_succ, cap, d_anchor, 3, d_out, d_conf, stream);
        differ += std::memcmp(host(d_out, 3).data(), out.data(), 3 * 4) != 0;
        differ += std::memcmp(host(d_conf, 3).data(), conf.data(), 3 * 4) != 0;
    }
    check("path: the picks, and a shorter walk's", differ == 0);
    {   // a row without candidates ends the path; the rows before it keep theirs
        dflash2_path(d_ids, d_raw, d_s, d_pred, d_succ, cap, d_anchor, 2, d_out, d_conf, stream);
        const auto two = host(d_out, 2);
        auto ids = host(d_ids, R * kDfTop);
        std::fill(ids.begin() + 2 * kDfTop, ids.begin() + 3 * kDfTop, -1);
        dflash2_path(dev(ids), d_raw, d_s, d_pred, d_succ, cap, d_anchor, R, d_out, d_conf, stream);
        const auto out = host(d_out, R);
        const auto conf = host(d_conf, R);
        bool ok = out[0] == two[0] && out[1] == two[1];
        for (int r = 2; r < R; ++r) ok = ok && out[(size_t) r] == -1 && conf[(size_t) r] == 0.f;
        check("path: ends at a row without candidates", ok);
    }
    report("path: the picks' chances", got, ref, 2e-5);
    timing("path, 7 rows", [&] { dflash2_path(d_ids, d_raw, d_s, d_pred, d_succ, cap, d_anchor, R, d_out, d_conf, stream); },
           (double) R * 17 * kDfRank * 2);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    cudaStreamCreate(&stream);
    test_context_rows();
    test_block_inputs();
    test_shortlist();
    test_path();
    std::printf("inkling2_dflash2_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
