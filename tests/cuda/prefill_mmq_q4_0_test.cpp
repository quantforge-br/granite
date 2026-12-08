// prefill_mmq_q4_0_test - the prompt path's Q4_0 expert products through MMQ (moe_mmq.hpp): the Q4_0 tile loader (the
// codes centered by -8 as they land, the Q8_0 dot) at the Qwen4-35B-A3B experts' geometry, read in place from blobs
// laid out as the pack's (gate rows, up rows, down rows, one blob after another): gate+up [2 n_ff, 2048] and down
// [2048, n_ff] for a whole expert (n_ff 512) and a card's half under tensor parallelism (256). Four experts in one
// launch. Random codes with FP16 scales over 2^-10 .. 2^-5. Checked against double-precision math on MMQ's own
// activation rounding (x rounded to int8 per 32 values the way the quantizer does): only fp32 accumulation order
// differs. Tolerance: RMS 1e-5, worst row 1e-4. Then a microbench line: one layer of a card's half at a 2048-token
// chunk (256 experts, top 8, the rows spread evenly) - gate+up, then down - in us and TOP/s. --no-bench. Exit 77
// without a CUDA device.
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

// One product over NE experts whose matrices start `off` into blobs `blob` bytes apart: rows x cols in the matrix.
int check(const char* what, const std::vector<uint8_t>& w, size_t blob, size_t off, int rows, int cols, std::mt19937& rng,
          cudaStream_t s) {
    const int t = GGML_TYPE_Q4_0;
    const auto* tr = ggml_get_type_traits(GGML_TYPE_Q4_0);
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
    std::vector<float> ref((size_t) total * rows);
    for (int e = 0; e < NE; ++e)
        for (int r = bounds[e]; r < bounds[e + 1]; ++r)
            for (int o = 0; o < rows; ++o) {
                const float* wr = wf.data() + ((size_t) e * rows + o) * cols;
                double acc = 0;
                for (int k = 0; k < cols; ++k) acc += (double) wr[k] * xr[(size_t) r * cols + k];
                ref[(size_t) r * rows + o] = (float) acc;
            }

    Dev dw(w.size()), dx(x.size() * 4), dxq(mmq::q8_bytes(total, cols)), db(bounds.size() * 4), di((size_t) total * 4),
        dd((size_t) total * rows * 4);
    ck(cudaMemcpy(dw.p, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
    ck(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(db.p, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice), "bounds");
    ck(cudaMemset(dd.p, 0xFF, (size_t) total * rows * 4), "dst");
    mmq::iota(di.as<int32_t>(), total, s);
    mmq::load(t, rows);
    mmq::quantize(dx.as<float>(), nullptr, dxq.p, t, cols, cols, total, s);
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
    ctx.run(p, s);
    ck(cudaStreamSynchronize(s), "run");
    std::vector<float> got((size_t) total * rows);
    ck(cudaMemcpy(got.data(), dd.p, got.size() * 4, cudaMemcpyDeviceToHost), "got");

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
    std::printf("Q4_0 %s [%d, %d], %d experts, %d rows: RMS %.2e, worst row %.2e%s  %s\n", what, rows, cols, NE, total, rms,
                worst, finite ? "" : ", non-finite outputs", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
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
            failures += check("gate+up", w, blob, 0, 2 * ff, N, rng, s);
            failures += check("down", w, blob, gu, N, ff, rng, s);
        }
        if (do_bench) bench(s);
        cudaStreamDestroy(s);
        std::printf("prefill_mmq_q4_0_test: %d failures\n", failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "prefill_mmq_q4_0_test: %s\n", e.what());
        return 1;
    }
}
