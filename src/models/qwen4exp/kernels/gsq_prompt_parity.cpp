// src/models/qwen4exp/kernels/gsq_prompt_parity.cpp - the routed experts' prompt kernels against CPU references.
//
// The plan against a stable sort by expert. The activation blocks against the rounding of each 32 values, and a
// row's blocks copied to its pairs against the pairs rounded one by one, bit for bit. Every format's product at the
// gate/up and the down shape against double dots over ggml's dequantized weights and the blocks' activations, for
// experts with no entry, with part of a tile, with exactly one and with more; then bit for bit: the same entries in
// another order within their experts, and the columns no entry names left as they were. SwiGLU against the CPU's.
#include "granite/ggml/ggml.h"
#include "granite/models/qwen4exp/kernels/gsq_prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace gp = granite::models::qwen4exp::kernels::gsq_prompt;

namespace {

constexpr int kQ8Bytes = 144;   // an activation block: four float scales, 128 codes
// entries of each expert: none, parts of a tile around the tensor-core tile of 8, one tile, more than one, more than two
const int kCounts[] = {0, 1, 7, 8, 9, 127, 128, 129, 300, 64, 0, 17};
constexpr int kExperts = (int) (sizeof(kCounts) / sizeof(kCounts[0]));

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template<class V> V* shared(size_t n) {
    V* p = nullptr;
    check(cudaMallocManaged(&p, std::max<size_t>(n, 1) * sizeof(V)));
    return p;
}

// random codes with a small finite block scale
void fill(uint8_t* rows, size_t bytes, ggml_type ty, std::mt19937& gen) {
    const size_t block = ggml_type_size(ty);
    for (size_t j = 0; j < bytes; ++j) rows[j] = (uint8_t) gen();
    for (size_t j = 0; j < bytes; j += block) {
        const uint16_t scale = ggml_fp32_to_fp16((float) (1 + gen() % 15) * 1e-5f);
        if (ty != GGML_TYPE_IQ1_M) {
            std::memcpy(rows + j, &scale, 2);
            continue;
        }
        uint16_t sc[4];   // IQ1_M: the scale's nibbles are the top nibbles of the four scale words
        std::memcpy(sc, rows + j + block - 8, 8);
        for (int k = 0; k < 4; ++k) sc[k] = (uint16_t) ((sc[k] & 0x0fff) | (((scale >> (4 * k)) & 0xf) << 12));
        std::memcpy(rows + j + block - 8, sc, 8);
    }
}

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

// value k of row r of `rows` rows of activation blocks: its code and its scale
struct Q8 {
    const uint8_t* xq;
    int64_t rows;
    const uint8_t* block(int64_t r, int64_t k) const { return xq + ((k / 128) * rows + r) * kQ8Bytes; }
    float scale(int64_t r, int64_t k) const {
        float d;
        std::memcpy(&d, block(r, k) + 4 * ((k % 128) / 32), 4);
        return d;
    }
    int code(int64_t r, int64_t k) const { return (int8_t) block(r, k)[16 + k % 128]; }
    double value(int64_t r, int64_t k) const { return (double) code(r, k) * (double) scale(r, k); }
};

bool test_sort(cudaStream_t s) {
    constexpr int kRows = 700, kUsed = 8, kN = 256, kPairs = kRows * kUsed;
    std::mt19937 gen(11);
    auto* ids = shared<int32_t>(kPairs);
    for (int i = 0; i < kPairs; ++i) ids[i] = (int32_t) (gen() % 7 == 0 ? gen() % 5 : gen() % kN);   // a few crowded experts
    auto* scratch = shared<uint8_t>(gp::sort_scratch(kPairs, kN));
    auto *bounds = shared<int32_t>(kN + 1), *tok = shared<int32_t>(kPairs), *dst = shared<int32_t>(kPairs),
         *exp = shared<int32_t>(kPairs);
    gp::sort(ids, kRows, kUsed, kN, scratch, bounds, tok, dst, exp, s);
    check(cudaStreamSynchronize(s));
    std::vector<int32_t> order(kPairs);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return ids[a] < ids[b]; });
    bool ok = bounds[0] == 0 && bounds[kN] == kPairs;
    for (int i = 0; i < kPairs && ok; ++i) {
        const int32_t pair = order[i];
        ok = dst[i] == pair && tok[i] == pair / kUsed && exp[i] == ids[pair] && bounds[ids[pair]] <= i && i < bounds[ids[pair] + 1];
    }
    std::printf("sort: %s\n", ok ? "ok" : "FAILED");
    for (void* p : {(void*) ids, (void*) scratch, (void*) bounds, (void*) tok, (void*) dst, (void*) exp}) cudaFree(p);
    return ok;
}

bool test_quantize(int cols, cudaStream_t s) {
    constexpr int kRows = 37, kPairs = 150;
    std::mt19937 gen(23 + cols);
    std::normal_distribution<float> normal;
    auto* x = shared<float>((size_t) kRows * cols);
    for (int i = 0; i < kRows * cols; ++i) x[i] = normal(gen) * (i % 97 == 0 ? 40.0f : 1.0f);
    for (int k = 64; k < 96; ++k) x[3 * cols + k] = 0.0f;   // a block of zeros
    const size_t bytes = gp::q8_bytes(kRows, cols), pair_bytes = gp::q8_bytes(kPairs, cols);
    auto *xq = shared<uint8_t>(bytes), *by_copy = shared<uint8_t>(pair_bytes), *by_pair = shared<uint8_t>(pair_bytes);
    auto* ids = shared<int32_t>(kPairs);
    auto* xp = shared<float>((size_t) kPairs * cols);
    for (int i = 0; i < kPairs; ++i) {
        ids[i] = (int32_t) (gen() % kRows);
        std::memcpy(xp + (size_t) i * cols, x + (size_t) ids[i] * cols, (size_t) cols * sizeof(float));
    }
    gp::quantize(x, xq, cols, kRows, s);
    gp::gather(xq, kRows, ids, by_copy, kPairs, cols, s);
    gp::quantize(xp, by_pair, cols, kPairs, s);
    // FP16 rows give the blocks of the same values in FP32
    auto* h = shared<uint16_t>((size_t) kRows * cols);
    auto* xh = shared<float>((size_t) kRows * cols);
    for (int i = 0; i < kRows * cols; ++i) xh[i] = ggml_fp16_to_fp32(h[i] = ggml_fp32_to_fp16(x[i]));
    auto *of_half = shared<uint8_t>(bytes), *of_float = shared<uint8_t>(bytes);
    gp::quantize(h, of_half, cols, kRows, s);
    gp::quantize(xh, of_float, cols, kRows, s);
    check(cudaStreamSynchronize(s));
    const bool half = std::memcmp(of_half, of_float, (size_t) kRows * pad512(cols) / 128 * kQ8Bytes) == 0;

    bool ok = true;
    const Q8 q{xq, kRows};
    double worst = 0;
    for (int r = 0; r < kRows && ok; ++r) {
        for (int k0 = 0; k0 < pad512(cols) && ok; k0 += 32) {
            float amax = 0;
            for (int k = k0; k < std::min(k0 + 32, cols); ++k) amax = std::max(amax, std::fabs(x[(size_t) r * cols + k]));
            const float d = q.scale(r, k0);
            if (amax == 0) {   // nothing to scale: the scale and the codes are zeros
                ok = d == 0.0f;
                for (int k = k0; k < k0 + 32; ++k) ok = ok && q.code(r, k) == 0;
                continue;
            }
            ok = std::fabs(d - amax / 127.0f) <= 4e-6f * amax / 127.0f;
            for (int k = k0; k < k0 + 32 && ok; ++k) {
                const float v = k < cols ? x[(size_t) r * cols + k] : 0.0f;
                const double off = std::fabs((double) q.code(r, k) * d - v) / d;   // in codes: half a code, and the scale's slack
                worst = std::max(worst, off);
                ok = off <= 0.501;
            }
        }
    }
    const size_t used = (size_t) kPairs * pad512(cols) / 128 * kQ8Bytes;
    const bool same = std::memcmp(by_copy, by_pair, used) == 0;
    std::printf("quantize %d values: %s (the furthest value %.3f of a code), a row's blocks copied to its pairs %s, FP16 rows' %s\n", cols,
                ok ? "ok" : "FAILED", worst, same ? "are the pairs' own" : "DIFFER from the pairs' own", half ? "ok" : "DIFFER");
    for (void* p : {(void*) x, (void*) xq, (void*) by_copy, (void*) by_pair, (void*) ids, (void*) xp, (void*) h, (void*) xh,
                    (void*) of_half, (void*) of_float})
        cudaFree(p);
    return ok && same && half;
}

bool test_product(ggml_type ty, int w_rows, int w_cols, cudaStream_t s) {
    std::mt19937 gen(977 + 13 * (int) ty + w_rows);
    std::vector<int32_t> hb(kExperts + 1, 0);
    for (int e = 0; e < kExperts; ++e) hb[e + 1] = hb[e] + kCounts[e];
    const int total = hb[kExperts], columns = total + 5;   // five output columns no entry names
    const size_t row_bytes = (size_t) w_cols / 256 * ggml_type_size(ty), expert_bytes = (size_t) w_rows * row_bytes;

    auto* w = shared<uint8_t>(expert_bytes * kExperts);
    fill(w, expert_bytes * kExperts, ty, gen);
    auto* x = shared<float>((size_t) total * w_cols);
    std::normal_distribution<float> normal;
    for (size_t i = 0; i < (size_t) total * w_cols; ++i) x[i] = normal(gen);
    const size_t q_bytes = gp::q8_bytes(total, w_cols);
    auto *xq = shared<uint8_t>(q_bytes), *xq2 = shared<uint8_t>(q_bytes);
    auto *bounds = shared<int32_t>(kExperts + 1), *ids = shared<int32_t>(total), *ids2 = shared<int32_t>(total),
         *moved = shared<int32_t>(total), *map = shared<int32_t>(gp::map_entries(total, kExperts));
    auto *out = shared<float>((size_t) columns * w_rows), *out2 = shared<float>((size_t) columns * w_rows);
    std::copy(hb.begin(), hb.end(), bounds);
    // entry i writes column ids[i]: a shuffle of the columns, five left out
    std::vector<int32_t> cols_of(columns);
    std::iota(cols_of.begin(), cols_of.end(), 0);
    std::shuffle(cols_of.begin(), cols_of.end(), gen);
    std::copy(cols_of.begin(), cols_of.begin() + total, ids);
    // the second plan: each expert's entries in another order
    for (int e = 0; e < kExperts; ++e) {
        std::vector<int32_t> at(kCounts[e]);
        std::iota(at.begin(), at.end(), hb[e]);
        std::shuffle(at.begin(), at.end(), gen);
        for (int i = 0; i < kCounts[e]; ++i) {
            moved[hb[e] + i] = at[i];
            ids2[hb[e] + i] = ids[at[i]];
        }
    }
    const float kUntouched = -12345.5f;
    std::fill(out, out + (size_t) columns * w_rows, kUntouched);
    std::fill(out2, out2 + (size_t) columns * w_rows, kUntouched);

    gp::quantize(x, xq, w_cols, total, s);
    gp::gather(xq, total, moved, xq2, total, w_cols, s);
    gp::Product p;
    p.w = w;
    p.type = (int) ty;
    p.w_rows = w_rows;
    p.w_cols = w_cols;
    p.expert_bytes = expert_bytes;
    p.n_expert = kExperts;
    p.xq = xq;
    p.bounds = bounds;
    p.ids = ids;
    p.total_rows = total;
    p.map = map;
    p.dst = out;
    p.ld_dst = w_rows;
    gp::product(p, s);
    gp::Product p2 = p;
    p2.xq = xq2;
    p2.ids = ids2;
    p2.dst = out2;
    gp::product(p2, s);
    check(cudaStreamSynchronize(s));

    // every seventh row of every expert against a double dot
    const Q8 q{xq, total};
    std::vector<float> wf(w_cols);
    double err = 0, peak = 0;
    bool ok = true;
    for (int e = 0; e < kExperts; ++e) {
        for (int r = e % 7; r < w_rows; r += 7) {
            ggml_get_type_traits(ty)->to_float(w + e * expert_bytes + r * row_bytes, wf.data(), w_cols);
            for (int i = hb[e]; i < hb[e + 1]; ++i) {
                double ref = 0, mag = 0;
                for (int k = 0; k < w_cols; ++k) {
                    const double term = (double) wf[k] * q.value(i, k);
                    ref += term;
                    mag += std::fabs(term);
                }
                const double got = out[(size_t) ids[i] * w_rows + r], d = std::fabs(got - ref);
                err = std::max(err, d / (mag + 1e-30));
                peak = std::max(peak, std::fabs(ref));
                if (!(d <= 2e-5 * mag + 1e-30)) ok = false;
            }
        }
    }
    const bool same = std::memcmp(out, out2, (size_t) columns * w_rows * sizeof(float)) == 0;
    bool untouched = true;
    for (int c = total; c < columns; ++c)
        for (int r = 0; r < w_rows; ++r) untouched = untouched && out[(size_t) cols_of[c] * w_rows + r] == kUntouched;
    std::printf("%s [%d][%d]: %s (error %.2e of the terms' sum, peak %.3g); another order of the entries %s; unnamed columns %s\n",
                ggml_type_name(ty), w_rows, w_cols, ok ? "ok" : "FAILED", err, peak, same ? "has the same bits" : "DIFFERS",
                untouched ? "untouched" : "WRITTEN");
    for (void* v : {(void*) w, (void*) x, (void*) xq, (void*) xq2, (void*) bounds, (void*) ids, (void*) ids2, (void*) moved,
                    (void*) map, (void*) out, (void*) out2})
        cudaFree(v);
    return ok && same && untouched && peak > 0;
}

bool test_swiglu(cudaStream_t s) {
    constexpr int kRows = 33, kFf = 256;
    std::mt19937 gen(5);
    std::normal_distribution<float> normal(0.0f, 3.0f);
    auto *gu = shared<float>(kRows * 2 * kFf), *h = shared<float>(kRows * kFf);
    for (int i = 0; i < kRows * 2 * kFf; ++i) gu[i] = normal(gen);
    gp::swiglu(gu, h, kRows, kFf, s);
    check(cudaStreamSynchronize(s));
    double worst = 0;
    for (int r = 0; r < kRows; ++r)
        for (int k = 0; k < kFf; ++k) {
            const double g = gu[r * 2 * kFf + k], u = gu[r * 2 * kFf + kFf + k], ref = g / (1.0 + std::exp(-g)) * u;
            worst = std::max(worst, std::fabs(h[r * kFf + k] - ref) / (std::fabs(ref) + 1e-6));
        }
    const bool ok = worst <= 1e-5;
    std::printf("swiglu: %s (relative error %.2e)\n", ok ? "ok" : "FAILED", worst);
    cudaFree(gu);
    cudaFree(h);
    return ok;
}

bool test_iota(cudaStream_t s) {
    constexpr int kN = 1000;
    auto* v = shared<int32_t>(kN);
    gp::iota(v, kN, s);
    check(cudaStreamSynchronize(s));
    bool ok = true;
    for (int i = 0; i < kN; ++i) ok = ok && v[i] == i;
    std::printf("iota: %s\n", ok ? "ok" : "FAILED");
    cudaFree(v);
    return ok;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("qwen4exp_gsq_prompt_parity: no CUDA device, skipped\n");
        return 77;
    }
    if (!gp::warm()) {
        std::printf("qwen4exp_gsq_prompt_parity: the device refuses the kernels' shared memory\n");
        return 1;
    }
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s));
    int failures = 0;
    failures += !test_sort(s);
    for (int cols : {2048, 256}) failures += !test_quantize(cols, s);
    for (auto ty : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M}) {
        failures += !gp::supported((int) ty);
        failures += !test_product(ty, 512, 2048, s);   // gate and up
        failures += !test_product(ty, 2048, 256, s);   // down: one pass a row tile, a block on several row tiles
        failures += !test_product(ty, 640, 256, s);    // ... and a last block with one row tile
        failures += !test_product(ty, 256, 512, s);    // one card's down: two passes a row tile
    }
    failures += gp::supported((int) GGML_TYPE_Q4_0);
    failures += !test_swiglu(s);
    failures += !test_iota(s);
    check(cudaStreamDestroy(s));
    std::printf("qwen4exp_gsq_prompt_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
