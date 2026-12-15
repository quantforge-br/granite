// prefill_mmq_q4_0_test - the prompt path's Q4_0 expert products through MMQ (moe_mmq.hpp): the Q4_0 tile loader (the
// codes centered by -8 as they land, the Q8_0 dot) at the Qwen4-35B-A3B experts' geometry, read in place from blobs
// laid out as the pack's (gate rows, up rows, down rows, one blob after another): gate+up [2 n_ff, 2048] and down
// [2048, n_ff] for a whole expert (n_ff 512) and a card's half under tensor parallelism (256). Four experts in one
// launch. Random codes with FP16 scales over 2^-10 .. 2^-5. Checked against double-precision math on MMQ's own
// activation rounding (x rounded to int8 per 32 values the way the quantizer does): only fp32 accumulation order
// differs. Tolerance: RMS 1e-5, worst row 1e-4; the compact grid (Product::compact) the same. Then a chunk's routing
// skewed as a prompt's is (2,048 tokens, top 8 of 256 experts, one expert taking every token, a few taking none): the
// compact grid's outputs are the bits of the full grid's, a block per tile. Then microbench lines: one layer of a card's
// half at a 2048-token chunk - gate+up, then down - in us and TOP/s, the rows spread evenly, then skewed on the full grid
// and the compact one. --no-bench. Exit 77 without a CUDA device.
#include "granite/prefill/moe_mmq.hpp"

#include "granite/ggml/ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mmq = granite::prefill::mmq;

constexpr int N = 2048, NE = 4, BLOCK = 18;
constexpr int kRows[NE] = {1, 7, 33, 130};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, n), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};

// MMQ's activation rounding (quantize.cu): per 32 values d = 1 / (127 / amax), q = round(x * 127 / amax)
void q8_round(const float* x, float* y, int n) {
    for (int b = 0; b < n; b += 32) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
        const float d_inv = 127.0f / amax, d = 1.0f / d_inv;
        for (int j = 0; j < 32; ++j) y[b + j] = amax == 0.0f ? 0.0f : std::round(x[b + j] * d_inv) * d;
    }
}

// Random Q4_0 rows: codes 0..15, FP16 scales 2^-10 .. 2^-5
void fill_q4_0(uint8_t* m, size_t bytes, std::mt19937& rng) {
    std::uniform_real_distribution<float> e(-10.0f, -5.0f);
    for (size_t o = 0; o < bytes; o += BLOCK) {
        const __half d = __float2half(std::exp2(e(rng)));
        std::memcpy(m + o, &d, 2);
        for (int j = 2; j < BLOCK; ++j) m[o + j] = (uint8_t) (rng() & 0xFF);
    }
}

int compare(const char* what, bool compact, const std::vector<float>& got, const std::vector<float>& ref, int rows, int cols,
            int total);

// One product over NE experts whose matrices start `off` into blobs `blob` bytes apart: rows x cols in the matrix.
int check(const char* what, const std::vector<uint8_t>& w, size_t blob, size_t off, int rows, int cols, std::mt19937& rng,
          cudaStream_t s, ggml_type t = GGML_TYPE_Q4_0) {
    const auto* tr = ggml_get_type_traits(t);
    std::vector<float> wf((size_t) NE * rows * cols);
    for (int e = 0; e < NE; ++e) tr->to_float(w.data() + (size_t) e * blob + off, wf.data() + (size_t) e * rows * cols, (int64_t) rows * cols);
    int total = 0;
    std::vector<int32_t> bounds(1, 0);
    for (int r : kRows) bounds.push_back(total += r);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) total * cols), xr(x.size());
    for (int r = 0; r < total; ++r)
        for (int k = 0; k < cols; ++k) x[(size_t) r * cols + k] = nd(rng) * (0.25f + (float) (r % 5));
    for (int r = 0; r < total; ++r) q8_round(x.data() + (size_t) r * cols, xr.data() + (size_t) r * cols, cols);
    Dev dw(w.size()), dx(x.size() * 4), dxq(mmq::q8_bytes(total, cols)), db(bounds.size() * 4), di((size_t) total * 4),
        dd((size_t) total * rows * 4);
    ck(cudaMemcpy(dw.p, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
    ck(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(db.p, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice), "bounds");
    ck(cudaMemset(dd.p, 0xFF, (size_t) total * rows * 4), "dst");
    mmq::iota(di.as<int32_t>(), total, s);
    mmq::load(t, rows);
    mmq::quantize(dx.as<float>(), nullptr, dxq.p, t, cols, cols, total, s);
    if (t != GGML_TYPE_Q4_0) {
        // Compare the mixed-stride products on the actual D4 codes. The device's reciprocal may round
        // a value on the other side of a half-integer from the host's division.
        struct Block { float d[4]; int8_t q[128]; };
        std::vector<Block> q((size_t) total * (cols / 128));
        ck(cudaMemcpyAsync(q.data(), dxq.p, q.size() * sizeof(Block), cudaMemcpyDeviceToHost, s), "q8");
        ck(cudaStreamSynchronize(s), "q8");
        for (int r = 0; r < total; ++r)
            for (int k = 0; k < cols; ++k) {
                const Block& b = q[(k / 128) * total + r];
                const float v = b.d[(k % 128) / 32] * b.q[k % 128];
                float& cpu = xr[(size_t) r * cols + k];
                if (std::abs(v - cpu) > 1.001f * b.d[(k % 128) / 32]) throw std::runtime_error("q8 rounding");
                cpu = v;
            }
    }
    std::vector<float> ref((size_t) total * rows);
    for (int e = 0; e < NE; ++e)
        for (int r = bounds[e]; r < bounds[e + 1]; ++r)
            for (int o = 0; o < rows; ++o) {
                const float* wr = wf.data() + ((size_t) e * rows + o) * cols;
                double acc = 0;
                for (int k = 0; k < cols; ++k) acc += (double) wr[k] * xr[(size_t) r * cols + k];
                ref[(size_t) r * rows + o] = (float) acc;
            }

    mmq::Product p;
    p.w = dw.as<uint8_t>() + off;
    p.type = t;
    p.w_rows = rows;
    p.w_cols = cols;
    p.expert_bytes = blob;
    p.n = NE;
    p.xq = dxq.p;
    p.bounds = db.as<int32_t>();
    p.ids = di.as<int32_t>();
    p.total_rows = total;
    p.max_rows = kRows[NE - 1];
    p.dst = dd.as<float>();
    p.ld_dst = rows;
    mmq::Context ctx;
    int failures = 0;
    for (bool compact : {false, true}) {
        p.compact = compact;
        ck(cudaMemset(dd.p, 0xFF, (size_t) total * rows * 4), "dst");
        ctx.run(p, s);
        ck(cudaStreamSynchronize(s), "run");
        std::vector<float> got((size_t) total * rows);
        ck(cudaMemcpy(got.data(), dd.p, got.size() * 4, cudaMemcpyDeviceToHost), "got");
        failures += compare(what, compact, got, ref, rows, cols, total);
    }
    return failures;
}

int compare(const char* what, bool compact, const std::vector<float>& got, const std::vector<float>& ref, int rows, int cols,
            int total) {

    double e2 = 0, r2 = 0, worst = 0;
    bool finite = true;
    for (int r = 0; r < total; ++r) {
        double me = 0, mr = 0;
        for (int o = 0; o < rows; ++o) {
            const float g = got[(size_t) r * rows + o], v = ref[(size_t) r * rows + o];
            finite = finite && std::isfinite(g);
            const double d = (double) g - v;
            e2 += d * d;
            r2 += (double) v * v;
            me = std::max(me, std::fabs(d));
            mr = std::max(mr, (double) std::fabs(v));
        }
        worst = std::max(worst, mr > 0 ? me / mr : me > 0 ? 1e30 : 0.0);
    }
    const double rms = r2 > 0 ? std::sqrt(e2 / r2) : 0;
    const bool ok = finite && rms <= 1e-5 && worst <= 1e-4;
    std::printf("%s [%d, %d], %d experts, %d rows%s: RMS %.2e, worst row %.2e%s  %s\n", what, rows, cols, NE, total,
                compact ? ", compact grid" : "", rms, worst, finite ? "" : ", non-finite outputs", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

// A 2,048-token chunk's expert bounds, top 8 of 256: expert 0 takes every token, the other seven fall on experts 1 ..
// 249 with weight 1 / e (experts 250 .. 255 take none).
std::vector<int32_t> skewed_bounds(int tokens, int top, int ne, std::mt19937& rng) {
    std::vector<double> wt(249);
    for (int e = 1; e <= 249; ++e) wt[(size_t) e - 1] = 1.0 / e;
    std::discrete_distribution<int> pick(wt.begin(), wt.end());
    std::vector<int> count((size_t) ne, 0);
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> mine{0};
        while ((int) mine.size() < top) {
            const int e = 1 + pick(rng);
            if (std::find(mine.begin(), mine.end(), e) == mine.end()) mine.push_back(e);
        }
        for (int e : mine) ++count[(size_t) e];
    }
    std::vector<int32_t> bounds(1, 0);
    for (int e = 0; e < ne; ++e) bounds.push_back(bounds.back() + count[(size_t) e]);
    return bounds;
}

/// The layer half's two products over `bounds`, on the full grid (a block per tile) and on the compact one: the same bits;
/// with `reps`, each timed.
int skewed(cudaStream_t s, int reps) {
    const int t = GGML_TYPE_Q4_0, ff = 256, ne = 256, tokens = 2048, top = 8, rows = tokens * top;
    const size_t gu = mmq::matrix_bytes(t, 2 * ff, N), down = mmq::matrix_bytes(t, N, ff), blob = gu + down;
    std::mt19937 rng(7);
    std::vector<uint8_t> w(blob * ne + mmq::read_past_bytes(t, ff));
    for (int e = 0; e < ne; ++e) fill_q4_0(w.data() + (size_t) e * blob, blob, rng);
    const std::vector<int32_t> bounds = skewed_bounds(tokens, top, ne, rng);
    int most = 0, empty = 0;
    for (int e = 0; e < ne; ++e) {
        most = std::max(most, bounds[(size_t) e + 1] - bounds[(size_t) e]);
        empty += bounds[(size_t) e + 1] == bounds[(size_t) e];
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) rows * N), h((size_t) rows * ff);
    for (float& v : x) v = nd(rng);
    for (float& v : h) v = nd(rng);
    Dev dw(w.size()), dx(x.size() * 4), dh(h.size() * 4), dxq(mmq::q8_bytes(rows, N)), dhq(mmq::q8_bytes(rows, ff)),
        db(bounds.size() * 4), di((size_t) rows * 4), dgu((size_t) rows * 2 * ff * 4), dd((size_t) rows * N * 4);
    ck(cudaMemcpy(dw.p, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
    ck(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(dh.p, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "h");
    ck(cudaMemcpy(db.p, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice), "bounds");
    mmq::iota(di.as<int32_t>(), rows, s);
    mmq::load(t, 2 * ff);
    mmq::load(t, N);
    mmq::quantize(dx.as<float>(), nullptr, dxq.p, t, N, N, rows, s);
    mmq::quantize(dh.as<float>(), nullptr, dhq.p, t, ff, ff, rows, s);
    mmq::Product a;
    a.w = dw.p;
    a.type = t;
    a.w_rows = 2 * ff;
    a.w_cols = N;
    a.expert_bytes = blob;
    a.n = ne;
    a.xq = dxq.p;
    a.bounds = db.as<int32_t>();
    a.ids = di.as<int32_t>();
    a.total_rows = rows;
    a.max_rows = most;
    a.opt_rows = rows / ne;
    a.dst = dgu.as<float>();
    a.ld_dst = 2 * ff;
    mmq::Product b = a;
    b.w = dw.as<uint8_t>() + gu;
    b.w_rows = N;
    b.w_cols = ff;
    b.xq = dhq.p;
    b.dst = dd.as<float>();
    b.ld_dst = N;
    mmq::Context ctx;
    std::vector<float> out[2][2];
    for (int compact = 0; compact < 2; ++compact) {
        a.compact = b.compact = compact != 0;
        ck(cudaMemset(dgu.p, 0xFF, (size_t) rows * 2 * ff * 4), "gu");
        ck(cudaMemset(dd.p, 0xFF, (size_t) rows * N * 4), "d");
        ctx.run(a, s);
        ctx.run(b, s);
        ck(cudaStreamSynchronize(s), "skewed");
        out[compact][0].resize((size_t) rows * 2 * ff);
        out[compact][1].resize((size_t) rows * N);
        ck(cudaMemcpy(out[compact][0].data(), dgu.p, out[compact][0].size() * 4, cudaMemcpyDeviceToHost), "gu");
        ck(cudaMemcpy(out[compact][1].data(), dd.p, out[compact][1].size() * 4, cudaMemcpyDeviceToHost), "d");
    }
    const bool same = std::memcmp(out[0][0].data(), out[1][0].data(), out[0][0].size() * 4) == 0 &&
                      std::memcmp(out[0][1].data(), out[1][1].data(), out[0][1].size() * 4) == 0;
    std::printf("Q4_0 skewed chunk (%d tokens x top %d, the most rows %d, %d experts empty): compact grid = full grid bits  %s\n",
                tokens, top, most, empty, same ? "ok" : "FAIL");
    if (reps > 0) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        const double ops = 2.0 * rows * (2.0 * ff * N + (double) N * ff);
        for (int compact = 0; compact < 2; ++compact) {
            a.compact = b.compact = compact != 0;
            for (int i = 0; i < 3; ++i) ctx.run(a, s), ctx.run(b, s);
            cudaEventRecord(e0, s);
            for (int i = 0; i < reps; ++i) ctx.run(a, s), ctx.run(b, s);
            cudaEventRecord(e1, s);
            ck(cudaEventSynchronize(e1), "bench");
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            const double us = 1e3 * ms / reps;
            std::printf("bench: Q4_0 MMQ layer half, skewed, %s grid: %.1f us, %.1f TOP/s\n", compact ? "compact" : "full", us,
                        ops / us * 1e-6);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    return same ? 0 : 1;
}

void bench(cudaStream_t s) {
    const int t = GGML_TYPE_Q4_0, ff = 256, ne = 256, tokens = 2048, top = 8, rows = tokens * top;
    const size_t gu = mmq::matrix_bytes(t, 2 * ff, N), down = mmq::matrix_bytes(t, N, ff), blob = gu + down;
    std::mt19937 rng(5);
    std::vector<uint8_t> w(blob * ne + mmq::read_past_bytes(t, ff));
    for (int e = 0; e < ne; ++e) fill_q4_0(w.data() + (size_t) e * blob, blob, rng);
    std::vector<int32_t> bounds(ne + 1);
    for (int e = 0; e <= ne; ++e) bounds[(size_t) e] = (int32_t) ((int64_t) rows * e / ne);
    Dev dw(w.size()), dx((size_t) rows * N * 4), dxq(mmq::q8_bytes(rows, N)), dhq(mmq::q8_bytes(rows, ff)), db(bounds.size() * 4),
        di((size_t) rows * 4), dgu((size_t) rows * 2 * ff * 4), dd((size_t) rows * N * 4);
    ck(cudaMemcpy(dw.p, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
    ck(cudaMemcpy(db.p, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice), "bounds");
    ck(cudaMemset(dxq.p, 0, mmq::q8_bytes(rows, N)), "xq");
    ck(cudaMemset(dhq.p, 0, mmq::q8_bytes(rows, ff)), "hq");
    mmq::iota(di.as<int32_t>(), rows, s);
    mmq::load(t, 2 * ff);
    mmq::load(t, N);
    mmq::Product a;
    a.w = dw.p;
    a.type = t;
    a.w_rows = 2 * ff;
    a.w_cols = N;
    a.expert_bytes = blob;
    a.n = ne;
    a.xq = dxq.p;
    a.bounds = db.as<int32_t>();
    a.ids = di.as<int32_t>();
    a.total_rows = rows;
    a.max_rows = rows / ne;
    a.dst = dgu.as<float>();
    a.ld_dst = 2 * ff;
    mmq::Product b = a;
    b.w = dw.as<uint8_t>() + gu;
    b.w_rows = N;
    b.w_cols = ff;
    b.xq = dhq.p;
    b.dst = dd.as<float>();
    b.ld_dst = N;
    mmq::Context ctx;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 3; ++i) ctx.run(a, s), ctx.run(b, s);
    const int reps = 20;
    cudaEventRecord(e0, s);
    for (int i = 0; i < reps; ++i) ctx.run(a, s), ctx.run(b, s);
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench");
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    const double us = 1e3 * ms / reps, ops = 2.0 * rows * (2.0 * ff * N + (double) N * ff);
    std::printf("bench: Q4_0 MMQ layer half, %d tokens x top %d over %d experts, n_ff %d: %.1f us, %.1f TOP/s\n", tokens, top,
                ne, ff, us, ops / us * 1e-6);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = true;
    for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("prefill_mmq_q4_0_test: no CUDA device, skipped\n");
        return 77;
    }
    try {
        cudaStream_t s;
        ck(cudaStreamCreate(&s), "stream");
        std::mt19937 rng(41);
        int failures = 0;
        for (int ff : {512, 256}) {
            // a blob as the pack lays it out: gate rows, up rows, down rows, then the next expert
            const size_t gu = mmq::matrix_bytes(GGML_TYPE_Q4_0, 2 * ff, N), down = mmq::matrix_bytes(GGML_TYPE_Q4_0, N, ff);
            const size_t blob = gu + down;
            std::vector<uint8_t> w(blob * NE + mmq::read_past_bytes(GGML_TYPE_Q4_0, std::min(N, ff)));
            for (int e = 0; e < NE; ++e) {
                fill_q4_0(w.data() + (size_t) e * blob, gu, rng);
                fill_q4_0(w.data() + (size_t) e * blob + gu, down, rng);
            }
            failures += check("Q4_0 gate+up", w, blob, 0, 2 * ff, N, rng, s);
            failures += check("Q4_0 down", w, blob, gu, N, ff, rng, s);
        }
        // Neither projection's block size divides the distance between consecutive experts.
        for (int ff : {256, 512}) {
            constexpr auto a = GGML_TYPE_IQ2_XXS, b = GGML_TYPE_IQ3_S;
            const size_t gu = mmq::matrix_bytes(a, 2 * ff, N), down = mmq::matrix_bytes(b, N, ff);
            const size_t blob = gu + down;
            std::vector<uint8_t> w(blob * NE);
            for (auto& x : w) x = (uint8_t) rng();
            for (int e = 0; e < NE; ++e) {
                for (size_t j = 0; j < blob; j += ggml_type_size(j < gu ? a : b)) {
                    const __half d = __float2half((1 + rng() % 10) * 1e-5f);
                    std::memcpy(w.data() + e * blob + j, &d, 2);
                }
            }
            failures += check("IQ2_XXS gate+up", w, blob, 0, 2 * ff, N, rng, s, a);
            failures += check("IQ3_S down", w, blob, gu, N, ff, rng, s, b);
        }
        failures += skewed(s, do_bench ? 20 : 0);
        if (do_bench) bench(s);
        cudaStreamDestroy(s);
        std::printf("prefill_mmq_q4_0_test: %d failures\n", failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "prefill_mmq_q4_0_test: %s\n", e.what());
        return 1;
    }
}
