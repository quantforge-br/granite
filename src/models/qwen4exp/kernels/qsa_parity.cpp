// src/models/qwen4exp/kernels/qsa_parity.cpp - the sparse attention (QSA) decode kernels against plain CPU references
// (double accumulation) at the model's geometry: the weighted RMS norm, the output gate and the rotary embedding; the
// INT8 KV append and gather; the indexer's key cache (single, batched and committed appends); the fused K/V and query
// post-processing against the references and against the separate kernels they replace; the block scores and the
// top-k selection (every dispatch, with ties); and the attention over the selected cells with its gate and q8_1 rows,
// for windows of 1..8 rows at short, mid and long contexts, and the draft layer's wide window. Every kernel that takes
// several rows is checked for a row's bits not depending on the rows beside it, and one card's share of the heads
// (qsa_shapes(2)) for the whole's bits of those heads. Exit 77 without a GPU.
#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/kernels/rope_scaling.hpp"
#include "granite/models/qwen4exp/kernels/kv_q8.hpp"
#include "granite/models/qwen4exp/kernels/native_qsa.hpp"
#include "granite/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "granite/models/qwen4exp/kernels/native_rope.hpp"
#include "granite/models/qwen4exp/kernels/qsa.hpp"
#include "granite/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "granite/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "granite/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "granite/models/qwen4exp/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace granite::models::qwen4exp::kernels;
namespace bk = granite::kernels;

namespace {

constexpr int NH = 16, NKV = 2, HD = 256, ROT = 64, IQ = 4, ID = 128, R = 4, PS = 4, G = NH / NKV, MT = 8;
constexpr float EPS = 1e-6f;
constexpr double BASE = 1e7;
static_assert(qsa_is_model_shape(QsaShapes{NH, NKV, HD, ROT, IQ, ID, R, 2048, PS}), "the test's geometry is the model's");
const QsaShapes S = qsa_shapes();
const int CAP = (int) qsa_selection_width(kTopkMaxCells, S);   // a verify window's selection capacity
constexpr size_t Q8ROW = (size_t) NH * HD / 32 * 36;            // one row's q8_1 blocks, bytes

std::mt19937 rng(29);
int failures = 0;
std::vector<void*> live;
bk::RopeScaling scaling() {
    bk::RopeScaling s;
    s.freq_base = BASE;
    return s;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T> T* alloc(size_t n, int fill = 0) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "cudaMalloc");
    ck(cudaMemset(p, fill, n * sizeof(T) + 256), "cudaMemset");
    live.push_back(p);
    return static_cast<T*>(p);
}
template <class T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = alloc<T>(h.size());
    up(p, h);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}
template <class T> void copy(T* dst, const T* src, size_t n) {
    ck(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDeviceToDevice), "copy");
}
void release() {
    for (void* p : live) cudaFree(p);
    live.clear();
}
void sync(const char* what) { ck(cudaDeviceSynchronize(), what); }
std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

void line(const std::string& what, double max_abs, double rel, double tol, bool finite = true) {
    const bool ok = finite && std::isfinite(max_abs) && std::isfinite(rel) && rel <= tol;
    std::printf("%-48s max abs %.3e  max rel %.3e  %s\n", what.c_str(), max_abs, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}
// max |got - ref|, and that over max |ref|
void report(const std::string& what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    bool finite = got.size() == ref.size();
    for (size_t i = 0; i < got.size() && finite; ++i) {
        finite = std::isfinite(got[i]) && std::isfinite(ref[i]);
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    line(what, max_abs, max_abs / std::max(max_ref, 1e-30), tol, finite);
}
void same_bits(const std::string& what, const void* a, const void* b, size_t bytes) {
    const bool ok = std::memcmp(a, b, bytes) == 0;
    std::printf("%-48s %s\n", what.c_str(), ok ? "bitwise" : "FAIL");
    failures += !ok;
}
void verdict(const std::string& what, bool ok, const std::string& detail) {
    std::printf("%-48s %s  %s\n", what.c_str(), ok ? "ok" : "FAIL", detail.c_str());
    failures += !ok;
}
template <class T> size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    size_t n = a.size() != b.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}

// ---- CPU references

double h2d(uint16_t b) { return (double) bk::f32_from_f16(b); }
// the fp16 nearest to q >= 0 (ties to even), without a double rounding through f32
uint16_t f16_nearest(double q) {
    const uint16_t c = bk::f16_from_f32((float) q);
    uint16_t best = c;
    for (int dlt = -1; dlt <= 1; dlt += 2) {
        const int b = (int) c + dlt;
        if (b < 0 || b > 0x7bff) continue;
        const double e0 = std::fabs(h2d(best) - q), e1 = std::fabs(h2d((uint16_t) b) - q);
        if (e1 < e0 || (e1 == e0 && (b & 1) == 0)) best = (uint16_t) b;
    }
    return best;
}
// the INT8 rule for one 64-value group in exact arithmetic: the scale bits and the codes
uint16_t q8_group(const double* x, int8_t* code) {
    double amax = 0;
    for (int i = 0; i < KV_Q8_GROUP; ++i) amax = std::max(amax, std::fabs(x[i]));
    const uint16_t sb = f16_nearest(amax / 127.0);
    const double sf = h2d(sb);
    for (int i = 0; i < KV_Q8_GROUP; ++i)
        code[i] = sf > 0 ? (int8_t) std::clamp(std::nearbyint(x[i] / sf), -127.0, 127.0) : (int8_t) 0;
    return sb;
}

std::vector<double> ref_norm(const float* x, const float* g, int n) {
    double ss = 0;
    for (int d = 0; d < n; ++d) ss += (double) x[d] * x[d];
    const double sc = 1.0 / std::sqrt(ss / n + EPS);
    std::vector<double> y(n);
    for (int d = 0; d < n; ++d) y[d] = x[d] * sc * g[d];
    return y;
}
// NEOX pairs (i, i + 32) over the first 64 dims
void ref_rope(double* y, double pos, const int32_t* grid = nullptr) {
    for (int i = 0; i < ROT / 2; ++i) {
        const double th = (grid ? grid[i % 3] : pos) * std::pow(BASE, -2.0 * i / ROT), c = std::cos(th), s = std::sin(th);
        const double a = y[i], b = y[i + ROT / 2];
        y[i] = a * c - b * s;
        y[i + ROT / 2] = a * s + b * c;
    }
}
// the error of an fp32 rotation angle pos * base^(-2i/64): relative to the values, it grows with the position
double rope_tol(double max_pos) { return 4e-6 + 1.5e-7 * max_pos; }

// the indexer's pooled key of cells (four raw keys, rounded to fp16): mean, norm, gamma, rotation at rope_pos
std::vector<double> ref_pool(const float* const* raw, const float* gamma, double rope_pos, const int32_t* grid = nullptr) {
    std::vector<double> m(ID);
    double ss = 0;
    for (int d = 0; d < ID; ++d) {
        double s = 0;
        for (int j = 0; j < R; ++j) s += h2d(bk::f16_from_f32(raw[j][d]));
        m[d] = s / R;
        ss += m[d] * m[d];
    }
    const double sc = 1.0 / std::sqrt(ss / ID + EPS);
    for (int d = 0; d < ID; ++d) m[d] *= sc * gamma[d];
    ref_rope(m.data(), rope_pos, grid);
    return m;
}
// the indexer state after cells [0, n) with raw keys raw[c], block b rotated at rope[b]
struct RefIndexer {
    std::vector<double> dead, pooled;   // pooled: rows 0..n_bid
    std::vector<float> tail;            // the fp16-rounded raw keys, slot s = the last cell with cell % 4 == s
    int block_pos = -1;
};
RefIndexer ref_indexer(const std::vector<const float*>& raw, int n, const float* gamma, const std::vector<double>& rope) {
    RefIndexer r;
    const float* c0[R] = {raw[0], raw[0], raw[0], raw[0]};
    r.dead = ref_pool(c0, gamma, 0.0);
    const int nb = n / R;
    for (int b = 0; b < nb; ++b) {
        const float* cs[R] = {raw[4 * b], raw[4 * b + 1], raw[4 * b + 2], raw[4 * b + 3]};
        const auto y = ref_pool(cs, gamma, rope[b]);
        r.pooled.insert(r.pooled.end(), y.begin(), y.end());
        r.block_pos = 4 * b;
    }
    r.pooled.insert(r.pooled.end(), r.dead.begin(), r.dead.end());
    r.tail.assign((size_t) (R - 1) * ID, 0.0f);
    for (int s = 0; s < R - 1; ++s) {
        int c = n - 1;
        while (c >= 0 && c % R != s) --c;
        if (c < 0) continue;
        for (int d = 0; d < ID; ++d) r.tail[(size_t) s * ID + d] = bk::f32_from_f16(bk::f16_from_f32(raw[c][d]));
    }
    return r;
}

// the top-k's radix key: larger score, larger key; -0 is +0, NaN the smallest
uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// blocks by score (ties to the lower block), each block's cells in order until the width, then ascending
std::vector<int32_t> ref_select(const float* sc, const int32_t* step) {
    const int n_kv = step[kStepNKv], n_bid = step[kStepNBid], width = step[kStepWidth];
    std::vector<int32_t> out;
    if (n_kv <= width) {
        for (int i = 0; i < n_kv; ++i) out.push_back(i);
        return out;
    }
    std::vector<int> blocks;
    for (int b = 0; b <= n_bid; ++b)
        if (std::min(n_kv - 4 * b, R) > 0) blocks.push_back(b);
    std::stable_sort(blocks.begin(), blocks.end(), [&](int a, int b) { return order_key(sc[a]) > order_key(sc[b]); });
    for (int b : blocks) {
        for (int c = 4 * b; c < std::min(4 * b + R, n_kv) && (int) out.size() < width; ++c) out.push_back(c);
        if ((int) out.size() == width) break;
    }
    std::sort(out.begin(), out.end());
    return out;
}

// ---- the weighted RMS norm, the output gate and the rotary embedding

void test_norm_gate_rope() {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    for (int n_cols : {HD, ID}) {
        const int rows = 24;
        const auto x = randn((size_t) rows * n_cols, 1.5f), g = randn(n_cols, 0.2f, 1.0f);
        float *dx = dev(x), *dg = dev(g), *dy = alloc<float>(x.size()), *d1 = alloc<float>(n_cols);
        native_qsa_rms_norm_weighted(dx, dg, dy, n_cols, rows, EPS, st);
        native_qsa_rms_norm_weighted(dx + 5 * n_cols, dg, d1, n_cols, 1, EPS, st);
        native_qsa_rms_norm_weighted(dx, dg, dx, n_cols, rows, EPS, st);
        sync("rms_norm");
        const auto got = host(dy, x.size());
        std::vector<double> ref;
        for (int r = 0; r < rows; ++r) {
            const auto y = ref_norm(&x[(size_t) r * n_cols], g.data(), n_cols);
            ref.insert(ref.end(), y.begin(), y.end());
        }
        report(n_cols == HD ? "rms_norm (head rows)" : "rms_norm (indexer rows)", got, ref, 2e-6);
        same_bits("  in place", host(dx, x.size()).data(), got.data(), got.size() * 4);
        same_bits("  a row alone", host(d1, n_cols).data(), &got[(size_t) 5 * n_cols], (size_t) n_cols * 4);
    }
    {
        const auto a = randn((size_t) NH * HD, 0.5f), qf = randn((size_t) NH * 2 * HD, 2.0f);
        float *da = dev(a), *dq = dev(qf), *dy = alloc<float>(a.size());
        native_qsa_gate_apply(da, dq, dy, NH, HD, st);
        native_qsa_gate_apply(da, dq, da, NH, HD, st);
        sync("gate");
        const auto got = host(dy, a.size());
        std::vector<double> ref(a.size());
        for (int h = 0; h < NH; ++h)
            for (int d = 0; d < HD; ++d)
                ref[(size_t) h * HD + d] = a[(size_t) h * HD + d] / (1.0 + std::exp(-(double) qf[(size_t) h * 2 * HD + HD + d]));
        report("gate_apply", got, ref, 4e-6);
        same_bits("  in place", host(da, a.size()).data(), got.data(), got.size() * 4);
    }
    const auto sc = scaling();
    for (int hd : {HD, ID}) {
        const int rows = 40;   // rows 0..19 at positions below 2048, rows 20..39 up to 20000
        const auto x = randn((size_t) rows * hd, 1.2f);
        std::vector<int32_t> pos(rows);
        for (int r = 0; r < rows; ++r) pos[r] = r < 4 ? r : (int32_t) (rng() % (r < 20 ? 2048u : 20001u));
        pos[rows - 1] = 20000;
        float *dx = dev(x), *dy = alloc<float>(x.size());
        int32_t* dp = dev(pos);
        native_rope_apply(dx, dy, rows, hd, ROT, sc, dp, st);
        native_rope_apply(dx, dx, rows, hd, ROT, sc, dp, st);
        sync("rope");
        const auto got = host(dy, x.size());
        for (int half = 0; half < 2; ++half) {
            std::vector<float> g;
            std::vector<double> ref;
            for (int r = 20 * half; r < 20 * half + 20; ++r) {
                std::vector<double> y(x.begin() + (size_t) r * hd, x.begin() + (size_t) (r + 1) * hd);
                ref_rope(y.data(), pos[r]);
                ref.insert(ref.end(), y.begin(), y.end());
                g.insert(g.end(), got.begin() + (size_t) r * hd, got.begin() + (size_t) (r + 1) * hd);
            }
            const std::string what = std::string("rope (") + (hd == HD ? "head" : "indexer") +
                                     (half ? " rows, positions to 20000)" : " rows, positions below 2048)");
            report(what, g, ref, rope_tol(half ? 20000 : 2048));
        }
        same_bits("  in place", host(dx, x.size()).data(), got.data(), got.size() * 4);
    }
    ck(cudaStreamDestroy(st), "stream");
    release();
}

// ---- INT8 KV append and gather

void test_kv_q8() {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const int MAXC = 64, PAGES = MAXC / PS;
    const size_t ROWS = (size_t) PAGES * NKV * PS;
    std::vector<int32_t> table(PAGES);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), rng);
    const int lost = table[5];   // cells 20..23 are not held: their physical page is never written
    table[5] = -1;
    int8_t *kq = alloc<int8_t>(ROWS * HD, 0x5a), *vq = alloc<int8_t>(ROWS * HD, 0x5a);
    uint16_t *ks = alloc<uint16_t>(ROWS * HD / 64, 0x5a), *vs = alloc<uint16_t>(ROWS * HD / 64, 0x5a);
    int32_t* dt = dev(table);
    std::vector<int32_t> steps((size_t) MAXC * kStepCount);
    for (int c = 0; c < MAXC; ++c) qsa_step_fill(&steps[(size_t) c * kStepCount], c, S);
    int32_t* dsteps = dev(steps);
    auto k = randn((size_t) MAXC * NKV * HD, 1.5f), v = randn(k.size(), 1.0f);
    for (int i = 0; i < 64; ++i) {
        k[((size_t) 3 * NKV + 0) * HD + 64 + i] = 0.0f;                                // an all-zero group
        v[((size_t) 7 * NKV + 1) * HD + 128 + i] *= 1e-7f;                            // a scale below fp16's range
        v[((size_t) 9 * NKV + 0) * HD + i] *= 3e3f;                                    // a large group
        k[((size_t) 11 * NKV + 1) * HD + 192 + i] = (float) (i - 32) * 0.03125f;      // values on code boundaries
    }
    float *dk = dev(k), *dv = dev(v);
    for (int c = 0; c < MAXC; ++c)
        kv_append_q8_step(kq, vq, ks, vs, dt, dsteps + (size_t) c * kStepCount, dk + (size_t) c * NKV * HD,
                          dv + (size_t) c * NKV * HD, S, st);
    sync("kv_append_q8");
    const auto hkq = host(kq, ROWS * HD), hvq = host(vq, ROWS * HD);
    const auto hks = host(ks, ROWS * HD / 64), hvs = host(vs, ROWS * HD / 64);
    size_t bad_scale = 0, bad_code = 0, bad_lost = 0;
    double worst = 0;   // |code * scale - x| in units of the scale
    for (int c = 0; c < MAXC; ++c) {
        const int page = table[c / PS];
        for (int h = 0; h < NKV && page >= 0; ++h) {
            const size_t row = ((size_t) page * NKV + h) * PS + c % PS;
            for (int w = 0; w < 2; ++w) {
                const float* x = (w ? v : k).data() + ((size_t) c * NKV + h) * HD;
                const auto& codes = w ? hvq : hkq;
                const auto& scales = w ? hvs : hks;
                for (int g = 0; g < HD / 64; ++g) {
                    double xd[64];
                    int8_t want[64];
                    for (int i = 0; i < 64; ++i) xd[i] = x[g * 64 + i];
                    const uint16_t sb = q8_group(xd, want);
                    const uint16_t got_s = scales[row * 4 + g];
                    bad_scale += got_s != sb;
                    for (int i = 0; i < 64; ++i) {
                        const int8_t q = codes[row * HD + g * 64 + i];
                        bad_code += q != want[i];
                        if (h2d(got_s) > 0) worst = std::max(worst, std::fabs(q * h2d(got_s) - xd[i]) / h2d(got_s));
                        else worst = std::max(worst, q != 0 ? 1e9 : 0.0);
                    }
                }
            }
        }
    }
    for (int h = 0; h < NKV; ++h)
        for (int r = 0; r < PS; ++r) {
            const size_t row = ((size_t) lost * NKV + h) * PS + r;
            for (int d = 0; d < HD; ++d) bad_lost += hkq[row * HD + d] != 0x5a || hvq[row * HD + d] != 0x5a;
        }
    verdict("kv_append_q8 scales and codes", bad_scale == 0 && bad_code == 0,
            std::to_string(bad_scale) + " scales, " + std::to_string(bad_code) + " codes differ");
    line("  |code * scale - x| / scale", worst, worst, 0.5 + 1e-6);
    verdict("  an unheld cell is not written", bad_lost == 0, std::to_string(bad_lost) + " bytes changed");

    // the gather: 40 ascending cells (some unheld) into fp16 scratch
    std::vector<int32_t> ids(MAXC);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(40);
    ids[0] = 21;
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    const int n_ids = (int) ids.size();
    const std::vector<int32_t> gstep = {MAXC - 1, MAXC, MAXC / R, n_ids};
    int32_t *dids = dev(ids), *dgs = dev(gstep);
    uint16_t *kscr = alloc<uint16_t>((size_t) 48 * NKV * HD), *vscr = alloc<uint16_t>((size_t) 48 * NKV * HD);
    kv_gather_q8_step(kq, vq, ks, vs, dt, dids, dgs, 48, S, kscr, vscr, st);
    sync("kv_gather_q8");
    const auto gk = host(kscr, (size_t) n_ids * NKV * HD), gv = host(vscr, (size_t) n_ids * NKV * HD);
    size_t bad = 0;
    for (int i = 0; i < n_ids; ++i) {
        const int page = table[ids[i] / PS];
        for (int h = 0; h < NKV; ++h)
            for (int d = 0; d < HD; ++d) {
                uint16_t wk = 0, wv = 0;
                if (page >= 0) {   // a code times an fp16 scale is exact in double; one rounding to fp16
                    const size_t row = ((size_t) page * NKV + h) * PS + ids[i] % PS;
                    wk = f16_nearest(std::fabs(hkq[row * HD + d] * h2d(hks[row * 4 + d / 64])));
                    wv = f16_nearest(std::fabs(hvq[row * HD + d] * h2d(hvs[row * 4 + d / 64])));
                    if (hkq[row * HD + d] < 0) wk |= 0x8000;
                    if (hvq[row * HD + d] < 0) wv |= 0x8000;
                }
                const size_t o = ((size_t) i * NKV + h) * HD + d;
                bad += gk[o] != wk || gv[o] != wv;
            }
    }
    verdict("kv_gather_q8 (fp16 scratch, unheld cells zero)", bad == 0, std::to_string(bad) + " values differ");
    ck(cudaStreamDestroy(st), "stream");
    release();
}

// ---- the indexer's key cache: single appends, batched appends and the multi-layer commit

void test_indexer() {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const auto sc = scaling();
    const int MAXC = 64, N = 61, PSTR = ID + 4, NB = MAXC / R + 1, CUT = 53;
    const auto raw = randn((size_t) N * ID, 2.0f), raw2 = randn((size_t) N * ID, 2.0f), gamma = randn(ID, 0.2f, 1.0f);
    float *draw = dev(raw), *draw2 = dev(raw2), *dg = dev(gamma);
    std::vector<int32_t> pos(MAXC);
    std::iota(pos.begin(), pos.end(), 0);
    int32_t* dpos = dev(pos);
    struct State {
        QsaIndexerBuffers b;
        float* snap;
    };
    auto make = [&] {
        State s;
        s.b.tail = alloc<float>((size_t) (R - 1) * ID);
        s.b.dead = alloc<float>(ID);
        s.b.pooled = alloc<float>((size_t) NB * PSTR);
        s.b.pooled_stride = PSTR;
        s.b.block_pos = alloc<int32_t>(1);
        s.snap = alloc<float>((size_t) (R - 1) * ID);
        return s;
    };
    auto single = [&](const State& s, const float* r, int c0, int c1) {
        for (int c = c0; c < c1; ++c)
            native_qsa_indexer_append(r + (size_t) c * ID, dpos + c, 0, dg, EPS, s.b, S, MAXC, sc, st);
    };
    State A = make(), B = make(), C[2] = {make(), make()};
    single(A, draw, 0, N);
    native_qsa_indexer_append_batch(draw, 13, 0, 0, dg, EPS, B.b, S, MAXC, sc, st);
    native_qsa_indexer_append_batch(draw + 13 * ID, 17, 13, 0, dg, EPS, B.b, S, MAXC, sc, st);
    native_qsa_indexer_append_batch(draw + 30 * ID, N - 30, 30, 0, dg, EPS, B.b, S, MAXC, sc, st);
    // the commit: two layers at cell CUT, each with a rejected window's rows appended after its tail snapshot
    QsaCommitLayers cl;
    for (int l = 0; l < 2; ++l) {
        single(C[l], draw, 0, CUT);
        copy(C[l].snap, C[l].b.tail, (size_t) (R - 1) * ID);
        single(C[l], draw2, CUT, N);
        cl.layer[l] = QsaCommitLayer{draw + (size_t) CUT * ID, C[l].snap, dg, C[l].b.tail, C[l].b.dead, C[l].b.pooled,
                                     C[l].b.block_pos, MAXC, PSTR};
    }
    cl.pos = dpos + CUT;
    cl.epsilon = EPS;
    cl.n_layers = 2;
    cl.n_tok = N - CUT;
    native_qsa_indexer_commit_layers(cl, S, sc, st);
    sync("indexer");
    auto state = [&](const State& s) {
        std::vector<float> v = host(s.b.tail, (size_t) (R - 1) * ID);
        const auto d = host(s.b.dead, ID), p = host(s.b.pooled, (size_t) NB * PSTR);
        v.insert(v.end(), d.begin(), d.end());
        v.insert(v.end(), p.begin(), p.end());
        float bp;
        const int32_t b = host(s.b.block_pos, 1)[0];
        std::memcpy(&bp, &b, 4);
        v.push_back(bp);
        return v;
    };
    const auto sa = state(A), sb = state(B), sc0 = state(C[0]), sc1 = state(C[1]);
    same_bits("indexer append_batch = single appends", sb.data(), sa.data(), sa.size() * 4);
    same_bits("indexer commit_layers = single appends (l0)", sc0.data(), sa.data(), sa.size() * 4);
    same_bits("indexer commit_layers = single appends (l1)", sc1.data(), sa.data(), sa.size() * 4);
    std::vector<const float*> rows(N);
    for (int c = 0; c < N; ++c) rows[c] = &raw[(size_t) c * ID];
    std::vector<double> rope(N / R);
    for (int b = 0; b < N / R; ++b) rope[b] = 4.0 * b;
    const RefIndexer ref = ref_indexer(rows, N, gamma.data(), rope);
    const auto hp = host(A.b.pooled, (size_t) NB * PSTR);
    std::vector<float> got;
    for (int b = 0; b <= N / R; ++b) got.insert(got.end(), hp.begin() + (size_t) b * PSTR, hp.begin() + (size_t) b * PSTR + ID);
    report("indexer pooled keys and spare", got, ref.pooled, rope_tol(rope.back()));
    report("  the spare key (dead)", host(A.b.dead, ID), ref.dead, 2e-6);
    // Split inside an indexer block. Its pooled key rotates at the first patch, even in the second call.
    State image = make();
    std::vector<int32_t> grid;
    for (int t = 0; t < N; ++t) grid.insert(grid.end(), {0, t / 7, t % 7});
    const auto* xyz = dev(grid);
    native_qsa_indexer_append_batch(draw, 13, 0, 0, dg, EPS, image.b, S, MAXC, sc, st, xyz);
    native_qsa_indexer_append_batch(draw + 13 * ID, N - 13, 13, 0, dg, EPS, image.b, S, MAXC, sc, st, xyz + 39);
    sync("image indexer");
    const auto keys = host(image.b.pooled, (size_t) NB * PSTR);
    std::vector<double> expected;
    got.clear();
    for (int t = 0; t + R <= N; t += R) {
        const auto key = ref_pool(rows.data() + t, gamma.data(), 0, grid.data() + 3 * t);
        expected.insert(expected.end(), key.begin(), key.end());
        auto start = keys.begin() + (t / R) * PSTR;
        got.insert(got.end(), start, start + ID);
    }
    report("image pooled keys", got, expected, rope_tol(N));
    const auto tail = host(A.b.tail, (size_t) (R - 1) * ID);
    const int32_t bp = host(A.b.block_pos, 1)[0];
    verdict("  tail (fp16-rounded raw keys), block position", differ(tail, ref.tail) == 0 && bp == ref.block_pos,
            "block_pos " + std::to_string(bp) + " want " + std::to_string(ref.block_pos));
    ck(cudaStreamDestroy(st), "stream");
    release();
}

// ---- the fused query post-processing

void test_q_post() {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const auto sc = scaling();
    const auto qn = randn(HD, 0.2f, 1.0f), iqn = randn(ID, 0.2f, 1.0f);
    float *dqn = dev(qn), *diqn = dev(iqn);
    for (int p0 : {0, 19992}) {
        const auto qfull = randn((size_t) MT * NH * 2 * HD, 1.2f), qidx = randn((size_t) MT * IQ * ID, 1.2f);
        std::vector<int32_t> pq((size_t) MT * NH), pi((size_t) MT * IQ);
        for (int t = 0; t < MT; ++t) {
            for (int h = 0; h < NH; ++h) pq[(size_t) t * NH + h] = p0 + t;
            for (int h = 0; h < IQ; ++h) pi[(size_t) t * IQ + h] = p0 + t;
        }
        float *dqf = dev(qfull), *dqi0 = dev(qidx);
        int32_t *dpq = dev(pq), *dpi = dev(pi);
        float *qc[4], *qi[4];   // fused, separate kernels, one row a call, the two parts
        for (int i = 0; i < 4; ++i) {
            qc[i] = alloc<float>((size_t) MT * NH * HD);
            qi[i] = alloc<float>(qidx.size());
            copy(qi[i], dqi0, qidx.size());
        }
        QsaDecQPost a;
        a.q_full = dqf; a.qcur = qc[0]; a.pos_q = dpq; a.q_norm = dqn; a.q_idx = qi[0]; a.pos_i = dpi;
        a.idx_q_norm = diqn; a.eps = EPS;
        qsa_dec_q_post(a, MT, S, sc, st);
        ck(cudaMemcpy2DAsync(qc[1], (size_t) HD * 4, dqf, (size_t) 2 * HD * 4, (size_t) HD * 4, (size_t) MT * NH,
                             cudaMemcpyDeviceToDevice, st), "split");
        native_qsa_rms_norm_weighted(qc[1], dqn, qc[1], HD, MT * NH, EPS, st);
        native_rope_apply(qc[1], qc[1], MT * NH, HD, ROT, sc, dpq, st);
        native_qsa_rms_norm_weighted(qi[1], diqn, qi[1], ID, MT * IQ, EPS, st);
        native_rope_apply(qi[1], qi[1], MT * IQ, ID, ROT, sc, dpi, st);
        for (int t = 0; t < MT; ++t) {
            QsaDecQPost b = a;
            b.q_full = dqf + (size_t) t * NH * 2 * HD; b.qcur = qc[2] + (size_t) t * NH * HD; b.pos_q = dpq + t * NH;
            b.q_idx = qi[2] + (size_t) t * IQ * ID; b.pos_i = dpi + t * IQ;
            qsa_dec_q_post(b, 1, S, sc, st);
        }
        QsaDecQPost d = a;
        d.qcur = qc[3]; d.q_idx = qi[3];
        d.part = 1;
        qsa_dec_q_post(d, MT, S, sc, st);
        d.part = 2;
        qsa_dec_q_post(d, MT, S, sc, st);
        sync("q_post");
        std::vector<std::vector<float>> gq, gi;
        for (int i = 0; i < 4; ++i) {
            gq.push_back(host(qc[i], (size_t) MT * NH * HD));
            gi.push_back(host(qi[i], qidx.size()));
        }
        std::vector<double> rq, ri;
        for (int t = 0; t < MT; ++t) {
            for (int h = 0; h < NH; ++h) {
                auto y = ref_norm(&qfull[((size_t) t * NH + h) * 2 * HD], qn.data(), HD);
                ref_rope(y.data(), p0 + t);
                rq.insert(rq.end(), y.begin(), y.end());
            }
            for (int h = 0; h < IQ; ++h) {
                auto y = ref_norm(&qidx[((size_t) t * IQ + h) * ID], iqn.data(), ID);
                ref_rope(y.data(), p0 + t);
                ri.insert(ri.end(), y.begin(), y.end());
            }
        }
        const std::string at = " (positions " + std::to_string(p0) + "..)";
        report("q_post queries" + at, gq[0], rq, rope_tol(p0 + MT));
        report("q_post indexer queries" + at, gi[0], ri, rope_tol(p0 + MT));
        same_bits("  = norm + rope kernels", gq[1].data(), gq[0].data(), gq[0].size() * 4);
        same_bits("  = norm + rope kernels (indexer)", gi[1].data(), gi[0].data(), gi[0].size() * 4);
        same_bits("  each row alone", gq[2].data(), gq[0].data(), gq[0].size() * 4);
        same_bits("  each row alone (indexer)", gi[2].data(), gi[0].data(), gi[0].size() * 4);
        same_bits("  parts 1 and 2", gq[3].data(), gq[0].data(), gq[0].size() * 4);
        same_bits("  parts 1 and 2 (indexer)", gi[3].data(), gi[0].data(), gi[0].size() * 4);
        std::vector<int32_t> grid;
        rq.clear();
        ri.clear();
        for (int t = 0; t < MT; ++t) {
            grid.insert(grid.end(), {p0, p0 + t / 3, p0 + t % 3});
            for (int h = 0; h < NH + IQ; ++h) {
                auto y = h < NH ? ref_norm(&qfull[((size_t) t * NH + h) * 2 * HD], qn.data(), HD)
                                : ref_norm(&qidx[((size_t) t * IQ + h - NH) * ID], iqn.data(), ID);
                ref_rope(y.data(), 0, grid.data() + 3 * t);
                auto& out = h < NH ? rq : ri;
                out.insert(out.end(), y.begin(), y.end());
            }
        }
        a.grid = dev(grid);
        copy(qi[0], dqi0, qidx.size());
        qsa_dec_q_post(a, MT, S, sc, st);
        sync("image queries");
        report("image queries" + at, host(qc[0], rq.size()), rq, rope_tol(p0 + MT));
        report("image indexer queries" + at, host(qi[0], ri.size()), ri, rope_tol(p0 + MT));
    }
    ck(cudaStreamDestroy(st), "stream");
    release();
}

// ---- the fused K/V post-processing over a sequence of windows from cell 0

void test_kv_post() {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const auto sc = scaling();
    const int MAXC = 256, PAGES = MAXC / PS, NB = MAXC / R + 1;
    const size_t ROWS = (size_t) PAGES * NKV * PS;
    std::vector<int32_t> table(PAGES);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), rng);
    const int lost = table[9];
    table[9] = -1;
    int32_t* dt = dev(table);
    const auto kn = randn(HD, 0.2f, 1.0f), ikn = randn(ID, 0.2f, 1.0f);
    float *dkn = dev(kn), *dikn = dev(ikn);
    struct St {
        int8_t *kq, *vq;
        uint16_t *ks, *vs;
        float *tail, *dead, *pooled, *snap, *kc;
        int32_t* bpos;
    };
    St x[4];   // fused windows, separate kernels, one row a call, the indexer part then the K/V part
    for (auto& s : x) {
        s.kq = alloc<int8_t>(ROWS * HD, 0x5a); s.vq = alloc<int8_t>(ROWS * HD, 0x5a);
        s.ks = alloc<uint16_t>(ROWS * HD / 64, 0x5a); s.vs = alloc<uint16_t>(ROWS * HD / 64, 0x5a);
        s.tail = alloc<float>((size_t) (R - 1) * ID); s.dead = alloc<float>(ID);
        s.pooled = alloc<float>((size_t) NB * ID); s.snap = alloc<float>((size_t) (R - 1) * ID);
        s.kc = alloc<float>((size_t) MT * NKV * HD); s.bpos = alloc<int32_t>(1);
    }
    float *dk0 = alloc<float>((size_t) MT * NKV * HD), *dv = alloc<float>((size_t) MT * NKV * HD);
    float* draw = alloc<float>((size_t) MT * ID);
    int32_t *dsteps = alloc<int32_t>((size_t) MT * kStepCount), *dpk = alloc<int32_t>((size_t) MT * NKV);
    auto args = [&](const St& s) {
        QsaDecKvPost a;
        a.kcur = s.kc; a.vcur = dv; a.pos_k = dpk; a.k_norm = dkn; a.steps = dsteps;
        a.k_q = s.kq; a.v_q = s.vq; a.k_scale = s.ks; a.v_scale = s.vs; a.page_table = dt;
        a.idx_raw = draw; a.idx_k_norm = dikn; a.tail = s.tail; a.dead = s.dead; a.pooled = s.pooled;
        a.block_pos = s.bpos; a.tail_snap = s.snap; a.max_cells = MAXC; a.pooled_stride = ID; a.eps = EPS;
        return a;
    };
    std::vector<std::vector<double>> kref(MAXC);   // per cell [NKV][HD]
    std::vector<std::vector<float>> vin(MAXC), rin(MAXC);
    std::vector<int> off_of(MAXC, 0);
    const std::vector<int> ns = {1, 3, 2, 4, 1, 1, 5, 8, 7, 2, 6, 3, 1, 4, 8, 2, 2, 3};
    int p = 0, windows = 0;
    size_t bad_k = 0, bad_snap = 0;
    double k_abs = 0, k_ref = 0;
    for (int w = 0; p < MAXC - 8; ++w) {
        const int n = ns[w % ns.size()];
        const int off = w % 2 ? 37 : 0;   // the rotary position runs ahead of the cell on every other window
        std::vector<int32_t> hs((size_t) MT * kStepCount), hp((size_t) MT * NKV);
        for (int t = 0; t < n; ++t) {
            qsa_step_fill(&hs[(size_t) t * kStepCount], p + t, S);
            for (int h = 0; h < NKV; ++h) hp[(size_t) t * NKV + h] = p + t + off;
        }
        const auto k0 = randn((size_t) n * NKV * HD, 1.5f), v = randn(k0.size(), w % 5 == 0 ? 1e-3f : 1.0f);
        const auto raw = randn((size_t) n * ID, 2.0f);
        up(dsteps, hs);
        up(dpk, hp);
        up(dk0, k0);
        up(dv, v);
        up(draw, raw);
        for (auto& s : x) copy(s.kc, dk0, k0.size());
        if (w == 1) {
            std::vector<int32_t> grid;
            std::vector<double> expected;
            for (int t = 0; t < n; ++t) {
                grid.insert(grid.end(), {p, p + t / 3, p + t % 3});
                for (int h = 0; h < NKV; ++h) {
                    auto y = ref_norm(&k0[((size_t) t * NKV + h) * HD], kn.data(), HD);
                    ref_rope(y.data(), 0, grid.data() + 3 * t);
                    expected.insert(expected.end(), y.begin(), y.end());
                }
            }
            auto image = args(x[0]);
            image.grid = dev(grid);
            image.part = 1;
            qsa_dec_kv_post(image, n, S, sc, st);
            sync("image keys");
            report("image keys", host(x[0].kc, k0.size()), expected, rope_tol(p + n));
            copy(x[0].kc, dk0, k0.size());
        }
        const auto tail_before = host(x[1].tail, (size_t) (R - 1) * ID);
        qsa_dec_kv_post(args(x[0]), n, S, sc, st);
        native_qsa_rms_norm_weighted(x[1].kc, dkn, x[1].kc, HD, n * NKV, EPS, st);
        native_rope_apply(x[1].kc, x[1].kc, n * NKV, HD, ROT, sc, dpk, st);
        QsaIndexerBuffers ib{x[1].tail, x[1].dead, x[1].pooled, ID, x[1].bpos};
        for (int t = 0; t < n; ++t)
            kv_append_q8_step(x[1].kq, x[1].vq, x[1].ks, x[1].vs, dt, dsteps + t * kStepCount,
                              x[1].kc + (size_t) t * NKV * HD, dv + (size_t) t * NKV * HD, S, st);
        for (int t = 0; t < n; ++t)
            native_qsa_indexer_append(draw + (size_t) t * ID, dsteps + t * kStepCount + kStepPos, 0, dikn, EPS, ib, S,
                                      MAXC, sc, st, dpk + t * NKV);
        for (int t = 0; t < n; ++t) {
            QsaDecKvPost a = args(x[2]);
            a.kcur += (size_t) t * NKV * HD; a.vcur += (size_t) t * NKV * HD; a.pos_k += t * NKV;
            a.steps += t * kStepCount; a.idx_raw += (size_t) t * ID;
            qsa_dec_kv_post(a, 1, S, sc, st);
        }
        QsaDecKvPost d = args(x[3]);
        d.part = 2;
        qsa_dec_kv_post(d, n, S, sc, st);
        d.part = 1;
        qsa_dec_kv_post(d, n, S, sc, st);
        sync("kv_post window");
        const auto kA = host(x[0].kc, k0.size());
        for (int i = 1; i < 4; ++i) bad_k += differ(host(x[i].kc, k0.size()), kA);
        bad_snap += differ(host(x[0].snap, (size_t) (R - 1) * ID), tail_before);
        for (int t = 0; t < n; ++t) {
            const int c = p + t;
            kref[c].clear();
            for (int h = 0; h < NKV; ++h) {
                auto y = ref_norm(&k0[((size_t) t * NKV + h) * HD], kn.data(), HD);
                ref_rope(y.data(), c + off);
                for (int i = 0; i < HD; ++i) {
                    k_abs = std::max(k_abs, std::fabs(y[i] - kA[((size_t) t * NKV + h) * HD + i]));
                    k_ref = std::max(k_ref, std::fabs(y[i]));
                }
                kref[c].insert(kref[c].end(), y.begin(), y.end());
            }
            vin[c].assign(v.begin() + (size_t) t * NKV * HD, v.begin() + (size_t) (t + 1) * NKV * HD);
            rin[c].assign(raw.begin() + (size_t) t * ID, raw.begin() + (size_t) (t + 1) * ID);
            off_of[c] = off;
        }
        p += n;
        ++windows;
    }
    line("kv_post K rows (norm + rope) over " + std::to_string(windows) + " windows", k_abs, k_abs / k_ref,
         rope_tol(MAXC + 37));
    verdict("  = separate kernels, one row a call, two parts", bad_k == 0, std::to_string(bad_k) + " values differ");
    verdict("  tail snapshot = the tail before the window", bad_snap == 0, std::to_string(bad_snap) + " values differ");
    // the whole state of the four runs
    auto pools = [&](const St& s) {
        std::vector<uint8_t> v = host(reinterpret_cast<const uint8_t*>(s.kq), ROWS * HD);
        auto add = [&](const void* d, size_t bytes) {
            const auto h = host(static_cast<const uint8_t*>(d), bytes);
            v.insert(v.end(), h.begin(), h.end());
        };
        add(s.vq, ROWS * HD);
        add(s.ks, ROWS * HD / 64 * 2);
        add(s.vs, ROWS * HD / 64 * 2);
        add(s.tail, (size_t) (R - 1) * ID * 4);
        add(s.dead, ID * 4);
        add(s.pooled, (size_t) NB * ID * 4);
        add(s.bpos, 4);
        return v;
    };
    const auto s0 = pools(x[0]);
    for (int i = 1; i < 4; ++i)
        same_bits(i == 1 ? "  cache and indexer state = separate kernels" : i == 2 ? "  ... = one row a call"
                                                                                    : "  ... = the two parts",
                  pools(x[i]).data(), s0.data(), s0.size());
    // the INT8 cells against the reference rows, the indexer against its reference
    const auto hkq = host(x[0].kq, ROWS * HD), hvq = host(x[0].vq, ROWS * HD);
    const auto hks = host(x[0].ks, ROWS * HD / 64), hvs = host(x[0].vs, ROWS * HD / 64);
    size_t bad_v = 0, bad_lost = 0, bad_ks = 0, bad_kc = 0;
    double k_steps = 0;
    for (int c = 0; c < p; ++c) {
        const int page = table[c / PS];
        if (page < 0) continue;
        for (int h = 0; h < NKV; ++h) {
            const size_t row = ((size_t) page * NKV + h) * PS + c % PS;
            for (int g = 0; g < HD / 64; ++g) {
                double xd[64];
                int8_t want[64];
                for (int i = 0; i < 64; ++i) xd[i] = vin[c][(size_t) h * HD + g * 64 + i];
                bad_v += hvs[row * 4 + g] != q8_group(xd, want);
                for (int i = 0; i < 64; ++i) bad_v += hvq[row * HD + g * 64 + i] != want[i];
                for (int i = 0; i < 64; ++i) xd[i] = kref[c][(size_t) h * HD + g * 64 + i];
                const uint16_t ksb = q8_group(xd, want), got_s = hks[row * 4 + g];
                bad_ks += std::abs((int) got_s - (int) ksb) > 1;   // the scale of rows that differ in the last bits
                const double sf = h2d(got_s);
                for (int i = 0; i < 64; ++i) {
                    const int q = hkq[row * HD + g * 64 + i];
                    bad_kc += std::abs(q - want[i]) > 1;
                    k_steps = std::max(k_steps, std::fabs(q * sf - xd[i]) / sf);
                }
            }
        }
    }
    for (size_t i = (size_t) lost * NKV * PS * HD; i < (size_t) (lost + 1) * NKV * PS * HD; ++i)
        bad_lost += hkq[i] != 0x5a || hvq[i] != 0x5a;
    verdict("  V cells: scales and codes", bad_v == 0, std::to_string(bad_v) + " differ");
    verdict("  K cells: scale and codes within one step", bad_ks == 0 && bad_kc == 0,
            std::to_string(bad_ks) + " scales, " + std::to_string(bad_kc) + " codes off");
    line("  K |code * scale - reference| / scale", k_steps, k_steps, 0.5 + 1e-3);
    verdict("  an unheld cell is not written", bad_lost == 0, std::to_string(bad_lost) + " bytes changed");
    std::vector<const float*> rows(p);
    for (int c = 0; c < p; ++c) rows[c] = rin[c].data();
    std::vector<double> rope(p / R);
    for (int b = 0; b < p / R; ++b) rope[b] = 4.0 * b + off_of[4 * b + 3];   // the completing row's rotary offset
    const RefIndexer ref = ref_indexer(rows, p, ikn.data(), rope);
    const auto hp = host(x[0].pooled, (size_t) (p / R + 1) * ID);
    report("  indexer pooled keys and spare", hp, ref.pooled, rope_tol(p + 37));
    const int32_t bp = host(x[0].bpos, 1)[0];
    verdict("  indexer tail, block position", differ(host(x[0].tail, (size_t) (R - 1) * ID), ref.tail) == 0 &&
                                                   bp == ref.block_pos,
            "block_pos " + std::to_string(bp) + " want " + std::to_string(ref.block_pos));
    ck(cudaStreamDestroy(st), "stream");
    release();
}

// ---- block scores and top-k

void test_select() {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const int MAXC = 20480, MB = MAXC / R + 2, MBW = 34000;   // MBW: past the register top-k's reach
    const auto pooled = randn((size_t) MB * ID), dead = randn(ID);
    float *dpl = dev(pooled), *ddead = dev(dead);
    float *s8 = alloc<float>((size_t) MT * MB, 0xff), *s1 = alloc<float>((size_t) MT * MB, 0xff);
    float *s3 = alloc<float>((size_t) MT * MB, 0xff), *sp = alloc<float>((size_t) MT * MB, 0xff);
    float* sw = alloc<float>((size_t) MT * MBW, 0xff);
    int32_t* ids[6];   // reg (window), reg (one row a call), plain, wide, wide-capacity call with a block count
    for (auto& i : ids) i = alloc<int32_t>((size_t) MT * CAP, 0xff);
    int32_t* dsteps = alloc<int32_t>((size_t) MT * kStepCount);
    float* dq = alloc<float>((size_t) MT * IQ * ID);
    for (int p0 : {92, 2044, 2992, 19992}) {
        std::vector<int32_t> steps((size_t) MT * kStepCount);
        for (int t = 0; t < MT; ++t) qsa_step_fill(&steps[(size_t) t * kStepCount], p0 + t, S);
        const auto q = randn((size_t) MT * IQ * ID);
        up(dsteps, steps);
        up(dq, q);
        qsa_block_scores(dpl, ID, ddead, dq, dsteps, MT, MB, S, s8, st);
        for (int t = 0; t < MT; ++t)
            qsa_block_scores(dpl, ID, ddead, dq + (size_t) t * IQ * ID, dsteps + t * kStepCount, 1, MB, S,
                             s1 + (size_t) t * MB, st);
        qsa_block_scores(dpl, ID, ddead, dq, dsteps, 3, MB, S, s3, st);
        const int64_t active = steps[(size_t) (MT - 1) * kStepCount + kStepNBid] + 1;
        qsa_block_scores(dpl, ID, ddead, dq, dsteps, MT, MB, S, sp, st, active);
        sync("scores");
        const auto h8 = host(s8, (size_t) MT * MB), h1 = host(s1, (size_t) MT * MB), h3 = host(s3, (size_t) MT * MB),
                   hpl = host(sp, (size_t) MT * MB);
        size_t bad1 = 0, bad3 = 0, badp = 0, bad_bonus = 0;
        double worst = 0, worst_abs = 0;
        for (int t = 0; t < MT; ++t) {
            const int32_t* s = &steps[(size_t) t * kStepCount];
            for (int b = 0; b <= s[kStepNBid]; ++b) {
                const size_t i = (size_t) t * MB + b;
                bad1 += std::memcmp(&h1[i], &h8[i], 4) != 0;
                bad3 += t < 3 && std::memcmp(&h3[i], &h8[i], 4) != 0;
                badp += std::memcmp(&hpl[i], &h8[i], 4) != 0;
                const float* key = b == s[kStepNBid] ? dead.data() : &pooled[(size_t) b * ID];
                double score = 0, terms = 0;
                for (int h = 0; h < IQ; ++h) {
                    double dot = 0;
                    for (int d = 0; d < ID; ++d) {
                        const double v = (double) key[d] * q[((size_t) t * IQ + h) * ID + d];
                        dot += v;
                        terms += std::fabs(v);
                    }
                    score += std::max(dot, 0.0);
                }
                if (b == s[kStepNBid] && s[kStepNKv] % R != 0) {   // the tail's bonus: one float rounding at 1e9
                    bad_bonus += std::fabs(h8[i] - (score + 1e9)) > 64.0;
                    continue;
                }
                worst_abs = std::max(worst_abs, std::fabs(h8[i] - score));
                worst = std::max(worst, std::fabs(h8[i] - score) / terms);
            }
        }
        const std::string at = " (cells " + std::to_string(p0 + 1) + "..)";
        line("block scores" + at + ", rel to the terms", worst_abs, worst, 2e-6);
        verdict("  each row alone, 3 rows, plain kernel; the bonus", bad1 + bad3 + badp + bad_bonus == 0,
                std::to_string(bad1) + "/" + std::to_string(bad3) + "/" + std::to_string(badp) + " differ, " +
                    std::to_string(bad_bonus) + " bonus off");
        // the top-k on these scores through every dispatch
        ck(cudaMemcpy2D(sw, (size_t) MBW * 4, s8, (size_t) MB * 4, (size_t) MB * 4, MT, cudaMemcpyDeviceToDevice), "w");
        qsa_block_topk(s8, dsteps, MT, MB, CAP, S, ids[0], st);
        for (int t = 0; t < MT; ++t)
            qsa_block_topk(s8 + (size_t) t * MB, dsteps + t * kStepCount, 1, MB, CAP, S, ids[1] + (size_t) t * CAP, st);
        qsa_block_topk_ref(s8, dsteps, MT, MB, CAP, S, ids[2], st);
        qsa_block_topk(sw, dsteps, MT, MBW, CAP, S, ids[3], st);
        qsa_block_topk(sw, dsteps, MT, MBW, CAP, S, ids[4], st, active);
        sync("topk");
        size_t bad[5] = {};
        for (int v = 0; v < 5; ++v) {
            const auto got = host(ids[v], (size_t) MT * CAP);
            for (int t = 0; t < MT; ++t) {
                const auto want = ref_select(&h8[(size_t) t * MB], &steps[(size_t) t * kStepCount]);
                bad[v] += !std::equal(want.begin(), want.end(), got.begin() + (size_t) t * CAP);
            }
        }
        verdict("top-k" + at + ": reg, rows alone, plain, wide, counted",
                bad[0] + bad[1] + bad[2] + bad[3] + bad[4] == 0,
                std::to_string(bad[0]) + "/" + std::to_string(bad[1]) + "/" + std::to_string(bad[2]) + "/" +
                    std::to_string(bad[3]) + "/" + std::to_string(bad[4]) + " rows differ from the CPU selection");
    }
    release();
    // Decoding near the end of a long context. Check every width, including the padding in a
    // partially filled register tile and the per-row tail where a query switches to the dead key.
    {
        constexpr int cells = 524288, mb = cells / R + 2;
        const auto pl = randn((size_t) mb * ID), q = randn((size_t) MT * IQ * ID);
        const auto* keys = dev(pl);
        const auto* tail = dev(dead);
        const auto* query = dev(q);
        std::vector<int32_t> steps(MT * kStepCount);
        for (int t = 0; t < MT; ++t) qsa_step_fill(steps.data() + t * kStepCount, cells - MT + t, S);
        const auto* ds = dev(steps);
        auto* full = alloc<float>((size_t) MT * mb, 0xff);
        auto* window = alloc<float>((size_t) MT * mb, 0xff);
        qsa_block_scores(keys, ID, tail, query, ds, MT, mb, S, full, st, mb);
        sync("plain long scores");
        const auto expected = host(full, (size_t) MT * mb);
        for (int n = 1; n <= MT; ++n) {
            ck(cudaMemsetAsync(window, 0xff, (size_t) MT * mb * sizeof(float), st), "reset scores");
            qsa_block_scores(keys, ID, tail, query, ds, n, mb, S, window, st, -1, true);
            sync("long window scores");
            const auto got = host(window, (size_t) n * mb);
            const bool same = std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)) == 0;
            verdict("long scores vs plain, width " + std::to_string(n), same, same ? "bitwise" : "different bits");
        }
    }
    release();
    // ties: synthetic scores on few levels or all equal, at contexts up to past the register kernel's reach
    for (int ctx : {3000, 16384, 20000, 140000, 524288}) {
        const int mb = ctx / R + 2, nq = 4;
        std::vector<int32_t> steps((size_t) nq * kStepCount);
        for (int t = 0; t < nq; ++t) qsa_step_fill(&steps[(size_t) t * kStepCount], ctx - nq + t, S);
        int32_t* dst = dev(steps);
        float* ds = alloc<float>((size_t) nq * mb);
        int32_t *a = alloc<int32_t>((size_t) nq * CAP), *b = alloc<int32_t>((size_t) nq * CAP);
        size_t bad = 0;
        auto* tmp = alloc<uint8_t>(qsa_topk_scratch_bytes(nq));
        auto* filtered = alloc<int32_t>((size_t) nq * CAP);
        for (int set = 0; set < 5; ++set) {
            std::vector<float> h((size_t) nq * mb);
            for (int t = 0; t < nq; ++t) {
                const int32_t* s = &steps[(size_t) t * kStepCount];
                for (int j = 0; j < mb; ++j) {
                    float& v = h[(size_t) t * mb + j];
                    if (set < 3) {
                        const float x = randn(1)[0];
                        v = set == 0 ? x : set == 1 ? std::floor(x * 2.0f) / 2.0f : 0.25f;
                        if (set == 1 && v == 0.0f && (j & 1)) v = -0.0f;   // -0 ties with +0
                    } else {
                        // Either side of the coarse bins' endpoints and slope change.
                        // Exercise exact filtering and the full-row fallback with ties.
                        constexpr float cut[] = {4.f, 64.f, 128.f, 192.f};
                        const int count = set == 3 ? 600 : 2047 + t;
                        v = j < count ? cut[t] * (1.f + (j % 3 - 1) * 0x1p-20f) : 0.f;
                    }
                }
                if (s[kStepNKv] % R != 0) h[(size_t) t * mb + s[kStepNBid]] += 1e9f;
            }
            up(ds, h);
            qsa_block_topk(ds, dst, nq, mb, CAP, S, a, st);
            qsa_block_topk_ref(ds, dst, nq, mb, CAP, S, b, st);
            qsa_block_topk(ds, dst, nq, mb, CAP, S, filtered, st, -1, tmp);
            sync("topk ties");
            const auto gc = host(filtered, (size_t) nq * CAP);
            const auto ga = host(a, (size_t) nq * CAP), gb = host(b, (size_t) nq * CAP);
            for (int t = 0; t < nq; ++t) {
                const auto want = ref_select(&h[(size_t) t * mb], &steps[(size_t) t * kStepCount]);
                bad += !std::equal(want.begin(), want.end(), ga.begin() + (size_t) t * CAP);
                bad += !std::equal(want.begin(), want.end(), gb.begin() + (size_t) t * CAP);
                bad += !std::equal(want.begin(), want.end(), gc.begin() + (size_t) t * CAP);
            }
        }
        verdict("top-k ties (" + std::to_string(ctx) + " cells, " + (mb > 33792 ? "wide" : "reg") + ", tiled and plain)",
                bad == 0, std::to_string(bad) + " rows differ from the CPU selection");
        release();
    }
    ck(cudaStreamDestroy(st), "stream");
}

// ---- the attention over the selected cells, its gate and q8_1 rows

struct HostPools {
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs;
    std::vector<int32_t> table;
};
// one row: attn [NH][HD] and attn * sigmoid(gate) in double, over the selected cells the cache holds
void ref_attn(const HostPools& P, const float* q, const float* qfull, const int32_t* ids, int width,
              std::vector<double>& out, std::vector<double>& gated, int kv = NKV) {
    out.assign((size_t) kv * G * HD, 0.0);
    gated.assign((size_t) kv * G * HD, 0.0);
    std::vector<double> K, V, w;
    for (int kvh = 0; kvh < kv; ++kvh) {
        std::vector<size_t> rows;
        for (int e = 0; e < width; ++e) {
            const int page = P.table[ids[e] / PS];
            if (page >= 0) rows.push_back(((size_t) page * kv + kvh) * PS + ids[e] % PS);
        }
        const size_t n = rows.size();
        K.resize(n * HD);
        V.resize(n * HD);
        for (size_t i = 0; i < n; ++i)
            for (int d = 0; d < HD; ++d) {
                K[i * HD + d] = P.kq[rows[i] * HD + d] * h2d(P.ks[rows[i] * 4 + d / 64]);
                V[i * HD + d] = P.vq[rows[i] * HD + d] * h2d(P.vs[rows[i] * 4 + d / 64]);
            }
        w.resize(n);
        for (int hl = 0; hl < G; ++hl) {
            const int h = kvh * G + hl;
            double m = -INFINITY, L = 0;
            for (size_t i = 0; i < n; ++i) {
                double s = 0;
                for (int d = 0; d < HD; ++d) s += (double) q[(size_t) h * HD + d] * K[i * HD + d];
                w[i] = s / std::sqrt((double) HD);
                m = std::max(m, w[i]);
            }
            for (size_t i = 0; i < n; ++i) L += (w[i] = std::exp(w[i] - m));
            for (int d = 0; d < HD; ++d) {
                double o = 0;
                for (size_t i = 0; i < n; ++i) o += w[i] * V[i * HD + d];
                o /= L;
                out[(size_t) h * HD + d] = o;
                gated[(size_t) h * HD + d] = o / (1.0 + std::exp(-(double) qfull[(size_t) h * 2 * HD + HD + d]));
            }
        }
    }
}

// a row's selection: the identity under the width, else the tail block's cells and whole blocks at random
void pick_cells(int pos, int32_t* step, int32_t* out) {
    qsa_step_fill(step, pos, S);
    const int n_kv = pos + 1, width = step[kStepWidth];
    if (width == n_kv) {
        for (int i = 0; i < width; ++i) out[i] = i;
        return;
    }
    std::vector<int> cells;
    for (int c = n_kv / R * R; c < n_kv; ++c) cells.push_back(c);
    std::vector<int> blocks(n_kv / R);
    std::iota(blocks.begin(), blocks.end(), 0);
    std::shuffle(blocks.begin(), blocks.end(), rng);
    for (int b : blocks)
        for (int c = 0; c < R && (int) cells.size() < width; ++c) cells.push_back(4 * b + c);
    std::sort(cells.begin(), cells.end());
    std::copy(cells.begin(), cells.end(), out);
}

void test_attention() {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const int MAXC = 20544, PAGES = MAXC / PS, BIG = 20480;
    const size_t ROWS = (size_t) PAGES * NKV * PS;
    HostPools P;
    P.kq.resize(ROWS * HD);
    P.vq.resize(ROWS * HD);
    P.ks.resize(ROWS * HD / 64);
    P.vs.resize(ROWS * HD / 64);
    std::uniform_real_distribution<float> ud(0.002f, 0.05f);
    for (auto* c : {&P.kq, &P.vq})
        for (auto& v : *c) v = (int8_t) ((int) (rng() % 255) - 127);
    for (auto* s : {&P.ks, &P.vs})
        for (auto& v : *s) v = bk::f16_from_f32(ud(rng));
    P.table.resize(PAGES);
    std::iota(P.table.begin(), P.table.end(), 0);
    std::shuffle(P.table.begin(), P.table.end(), rng);
    for (int p = 7; p < PAGES; p += 97) P.table[p] = -1;   // pages the cache does not hold: their cells are masked
    QsaAttnPools pools;
    pools.k_q = dev(P.kq); pools.v_q = dev(P.vq); pools.k_scale = dev(P.ks); pools.v_scale = dev(P.vs);
    pools.page_table = dev(P.table);
    verdict("qsa_dec_attn_supported", qsa_dec_attn_supported(pools, S), "");
    const size_t sf = qsa_decode_attn_scratch_floats(CAP, S), sfb = qsa_decode_attn_scratch_floats(BIG, S);
    float* scr = alloc<float>(std::max(sf * MT, sfb * 2));
    float *dq = alloc<float>((size_t) MT * NH * HD), *dqf = alloc<float>((size_t) MT * NH * 2 * HD);
    int32_t *dsteps = alloc<int32_t>((size_t) MT * kStepCount), *dids = alloc<int32_t>((size_t) 2 * BIG);
    float *a1 = alloc<float>((size_t) MT * NH * HD), *g1 = alloc<float>((size_t) MT * NH * HD);
    float *aw = alloc<float>((size_t) MT * NH * HD), *gw = alloc<float>((size_t) MT * NH * HD);
    uint8_t *x1 = alloc<uint8_t>(MT * Q8ROW), *xw = alloc<uint8_t>(MT * Q8ROW), *xr = alloc<uint8_t>(MT * Q8ROW);
    cudaEvent_t ev;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "event");
    auto run = [&](int n, int r0, int cap, float* attn, float* gated, uint8_t* xq, cudaEvent_t after = nullptr) {
        qsa_dec_attn(dq + (size_t) r0 * NH * HD, pools, dids + (size_t) r0 * cap, dsteps + r0 * kStepCount, cap, S,
                     scr + (size_t) r0 * qsa_decode_attn_scratch_floats(cap, S), attn + (size_t) r0 * NH * HD, n, st,
                     dqf + (size_t) r0 * NH * 2 * HD, gated + (size_t) r0 * NH * HD, xq + r0 * Q8ROW, after);
    };
    for (int p0 : {92, 2044, 2992, 19992}) {
        std::vector<int32_t> steps((size_t) MT * kStepCount), ids((size_t) MT * CAP);
        for (int t = 0; t < MT; ++t) pick_cells(p0 + t, &steps[(size_t) t * kStepCount], &ids[(size_t) t * CAP]);
        const auto q = randn((size_t) MT * NH * HD, 1.5f), qf = randn((size_t) MT * NH * 2 * HD, 1.5f);
        up(dsteps, steps);
        up(dids, ids);
        up(dq, q);
        up(dqf, qf);
        for (int t = 0; t < MT; ++t) run(1, t, CAP, a1, g1, x1);
        bk::native_quantize_q8_1(g1, xr, NH * HD, MT, st);
        sync("attention rows");
        const auto ha = host(a1, (size_t) MT * NH * HD), hg = host(g1, (size_t) MT * NH * HD);
        const auto hx = host(x1, MT * Q8ROW), hr = host(xr, MT * Q8ROW);
        std::vector<double> ra, rg, o, og;
        for (int t = 0; t < MT; ++t) {
            ref_attn(P, &q[(size_t) t * NH * HD], &qf[(size_t) t * NH * 2 * HD], &ids[(size_t) t * CAP],
                     steps[(size_t) t * kStepCount + kStepWidth], o, og);
            ra.insert(ra.end(), o.begin(), o.end());
            rg.insert(rg.end(), og.begin(), og.end());
        }
        const std::string at = " (cells " + std::to_string(p0 + 1) + ".." + std::to_string(p0 + MT) + ")";
        report("attention" + at, ha, ra, 2e-3);
        report("  gated", hg, rg, 2e-3);
        same_bits("  q8_1 rows = native_quantize_q8_1", hx.data(), hr.data(), hx.size());
        // windows of 2..8 rows: each row the bits of the row alone
        size_t bad = 0;
        for (int n = 2; n <= MT; ++n) {
            if (n == MT) ck(cudaEventRecord(ev, st), "record");   // the merge's extra wait, already met
            run(n, 0, CAP, aw, gw, xw, n == MT ? ev : nullptr);
            sync("attention window");
            const size_t m = (size_t) n * NH * HD;
            bad += differ(host(aw, m), std::vector<float>(ha.begin(), ha.begin() + m)) +
                   differ(host(gw, m), std::vector<float>(hg.begin(), hg.begin() + m)) +
                   differ(host(xw, n * Q8ROW), std::vector<uint8_t>(hx.begin(), hx.begin() + n * Q8ROW));
        }
        verdict("  windows of 2..8 rows: each row = the row alone", bad == 0, std::to_string(bad) + " values differ");
    }
    // the wide windows: the drafter's one row (its own kernel) and two rows on the verify kernel, every cell
    // selected or a band of the newest
    for (int c : {0, 1, 2}) {
        const int pos = c == 0 ? 8999 : 19999, n = c == 2 ? 2 : 1;
        const int width = c == 1 ? 9000 : pos + 1;
        std::vector<int32_t> steps((size_t) n * kStepCount), ids((size_t) n * BIG);
        for (int t = 0; t < n; ++t) {
            int32_t* s = &steps[(size_t) t * kStepCount];
            const int p = pos - (n - 1) + t, w = c == 1 ? width : p + 1;
            s[kStepPos] = p; s[kStepNKv] = p + 1; s[kStepNBid] = (p + 1) / R; s[kStepWidth] = w;
            for (int i = 0; i < w; ++i) ids[(size_t) t * BIG + i] = p + 1 - w + i;
        }
        const auto q = randn((size_t) n * NH * HD, 1.5f), qf = randn((size_t) n * NH * 2 * HD, 1.5f);
        up(dsteps, steps);
        up(dids, ids);
        up(dq, q);
        up(dqf, qf);
        run(n, 0, BIG, a1, g1, x1);
        bk::native_quantize_q8_1(g1, xr, NH * HD, n, st);
        sync("attention wide");
        std::vector<double> ra, rg, o, og;
        for (int t = 0; t < n; ++t) {
            ref_attn(P, &q[(size_t) t * NH * HD], &qf[(size_t) t * NH * 2 * HD], &ids[(size_t) t * BIG],
                     steps[(size_t) t * kStepCount + kStepWidth], o, og);
            ra.insert(ra.end(), o.begin(), o.end());
            rg.insert(rg.end(), og.begin(), og.end());
        }
        const char* what[] = {"attention draft row (9000 cells)", "attention draft row (band of 9000 of 20000)",
                              "attention 2 rows, capacity 20480 (verify)"};
        report(what[c], host(a1, (size_t) n * NH * HD), ra, 2e-3);
        report("  gated", host(g1, (size_t) n * NH * HD), rg, 2e-3);
        same_bits("  q8_1 rows = native_quantize_q8_1", host(x1, n * Q8ROW).data(), host(xr, n * Q8ROW).data(),
                  n * Q8ROW);
    }
    ck(cudaEventDestroy(ev), "event");
    ck(cudaStreamDestroy(st), "stream");
    release();
}

// ---- the prompt path's attention: eight adjacent rows over the union of their selections

/// A row at `pos` selecting its tail cells and then the first blocks of `order` it holds (adjacent rows: nearly the
/// same blocks).
void pick_ordered(int pos, const std::vector<int>& order, int32_t* step, int32_t* out) {
    qsa_step_fill(step, pos, S);
    const int n_kv = pos + 1, width = step[kStepWidth];
    if (width == n_kv) {
        for (int i = 0; i < width; ++i) out[i] = i;
        return;
    }
    std::vector<int> cells;
    for (int c = n_kv / R * R; c < n_kv; ++c) cells.push_back(c);
    for (int b : order) {
        if ((int) cells.size() >= width) break;
        if (b < n_kv / R)
            for (int c = 0; c < R && (int) cells.size() < width; ++c) cells.push_back(4 * b + c);
    }
    std::sort(cells.begin(), cells.end());
    std::copy(cells.begin(), cells.end(), out);
}

/// The prompt's attention on `shapes` (the model's, or a card's half) against the CPU reference with the queries' rounding.
void test_prompt_attn(const QsaShapes& shapes) {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const int KV = (int) shapes.n_head_kv, H = (int) shapes.n_head;
    const int MAXC = 20544, PAGES = MAXC / PS, NQMAX = 1360;
    const size_t ROWS = (size_t) PAGES * KV * PS, W = (size_t) H * HD;
    HostPools P;
    P.kq.resize(ROWS * HD);
    P.vq.resize(ROWS * HD);
    P.ks.resize(ROWS * HD / 64);
    P.vs.resize(ROWS * HD / 64);
    std::uniform_real_distribution<float> ud(0.002f, 0.05f);
    for (auto* c : {&P.kq, &P.vq})
        for (auto& v : *c) v = (int8_t) ((int) (rng() % 255) - 127);
    for (auto* s : {&P.ks, &P.vs})
        for (auto& v : *s) v = bk::f16_from_f32(ud(rng));
    P.table.resize(PAGES);
    std::iota(P.table.begin(), P.table.end(), 0);
    std::shuffle(P.table.begin(), P.table.end(), rng);
    for (int p = 7; p < PAGES; p += 97) P.table[p] = -1;   // pages the cache does not hold: their cells are masked
    QsaAttnPools pools;
    pools.k_q = dev(P.kq); pools.v_q = dev(P.vq); pools.k_scale = dev(P.ks); pools.v_scale = dev(P.vs);
    pools.page_table = dev(P.table);
    float* scr = alloc<float>(qsa_prompt_attn_scratch_floats(NQMAX, CAP, shapes));
    float *dq = alloc<float>(NQMAX * W), *dqf = alloc<float>(NQMAX * W * 2), *dscale = alloc<float>(NQMAX);
    int8_t* dcodes = alloc<int8_t>(NQMAX * W);
    int32_t *dsteps = alloc<int32_t>((size_t) NQMAX * kStepCount), *dids = alloc<int32_t>((size_t) NQMAX * CAP);
    std::vector<int> order(MAXC / R);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    struct Case {
        int p0, nq, every;
        bool ordered;
    };
    // independent random selections (the widest unions), nearly shared ones, one tile, a few rows over the last tile's
    // edge, and a call wide enough for whole walks
    for (const Case c : {Case{92, 70, 1, false}, Case{2992, 70, 1, false}, Case{19992, 70, 1, false}, Case{19992, 70, 1, true},
                         Case{0, 3, 1, true}, Case{20000, 8, 1, false}, Case{5000, 333, 11, true}, Case{0, NQMAX, 41, true},
                         Case{8000, NQMAX - 5, 41, true}}) {
        std::vector<int32_t> steps((size_t) c.nq * kStepCount), ids((size_t) c.nq * CAP);
        for (int t = 0; t < c.nq; ++t) {
            int32_t* sp = &steps[(size_t) t * kStepCount];
            int32_t* ip = &ids[(size_t) t * CAP];
            if (c.ordered) pick_ordered(c.p0 + t, order, sp, ip);
            else pick_cells(c.p0 + t, sp, ip);
        }
        auto q = randn(c.nq * W, 1.5f);
        const auto qf = randn(c.nq * W * 2, 1.5f);
        std::fill_n(q.begin(), HD, 0.f);   // a head of zeros: every cell weighs the same
        up(dsteps, steps);
        up(dids, ids);
        up(dq, q);
        up(dqf, qf);
        qsa_prompt_attn(dq, dqf, pools, dids, dsteps, CAP, shapes, scr, dcodes, dscale, c.nq, st);
        sync("prompt attention");
        const auto codes = host(dcodes, c.nq * W);
        const auto scale = host(dscale, c.nq);
        // what the kernel multiplies: each head's groups of 64 values rounded to int8
        for (size_t g = 0; g < q.size(); g += 64) {
            float top = 0.f;
            for (int d = 0; d < 64; ++d) top = std::max(top, std::fabs(q[g + d]));
            for (int d = 0; d < 64 && top > 0.f; ++d) q[g + d] = std::nearbyint(q[g + d] * (127.f / top)) * (top / 127.f);
        }
        // past the rounding of the output rows, half a step of the row's scale
        double worst = 0, max_ref = 0, max_abs = 0, scales = 0;
        bool finite = true;
        std::vector<double> o, og;
        for (int t = 0; t < c.nq; t += c.every) {
            ref_attn(P, &q[t * W], &qf[t * W * 2], &ids[(size_t) t * CAP], steps[(size_t) t * kStepCount + kStepWidth], o, og, KV);
            double top = 0;
            for (size_t d = 0; d < W; ++d) {
                const double e = std::fabs(codes[t * W + d] * (double) scale[t] - og[d]);
                finite = finite && std::isfinite(og[d]) && std::isfinite(scale[t]);
                max_abs = std::max(max_abs, e);
                worst = std::max(worst, e - 0.5 * scale[t]);
                top = std::max(top, std::fabs(og[d]));
            }
            max_ref = std::max(max_ref, top);
            scales = std::max(scales, std::fabs(scale[t] * 127.0 - top) / top);
        }
        const std::string what = "prompt attention, " + std::to_string(KV) + " KV, " + std::to_string(c.nq) + " rows from cell " +
                                 std::to_string(c.p0 + 1) + (c.ordered ? ", shared order" : ", independent");
        line(what, max_abs, std::max(worst, 0.0) / max_ref, 2e-3, finite);
        verdict("  the rows' scales", scales < 2e-3, "relative error " + std::to_string(scales));
    }
    ck(cudaStreamDestroy(st), "stream");
    release();
}

// ---- one card's share (qsa_shapes(2)): its key/value head and the query heads that read it

/// `per` values of each of n records of `heads` heads, the heads [h0, h0 + nh) of each.
template <class T> std::vector<T> heads_of(const std::vector<T>& x, int n, int heads, int h0, int nh, size_t per) {
    std::vector<T> y;
    for (int t = 0; t < n; ++t) {
        const auto at = x.begin() + (std::ptrdiff_t) (((size_t) t * heads + h0) * per);
        y.insert(y.end(), at, at + (std::ptrdiff_t) (nh * per));
    }
    return y;
}

void test_card_share() {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const auto sc = scaling();
    const QsaShapes C2 = qsa_shapes(2);
    constexpr int CH = NH / 2;   // a card's query heads
    verdict("qsa_shapes(2): one key/value head and its query heads", qsa_is_model_shape(C2) && C2.n_head == CH &&
                                                                           C2.n_head_kv == 1 && C2.idx_n_head == IQ,
            "");
    // the query and key post-processing of a window: each card's heads are the whole's heads
    const int CELLS = 64, PAGES_S = CELLS / PS;
    std::vector<int32_t> tbl(PAGES_S);
    std::iota(tbl.begin(), tbl.end(), 0);
    std::shuffle(tbl.begin(), tbl.end(), rng);
    int32_t* dtbl = dev(tbl);
    const auto qn = randn(HD, 0.2f, 1.0f), kn = randn(HD, 0.2f, 1.0f);
    float *dqn = dev(qn), *dkn = dev(kn);
    const size_t WROWS = (size_t) PAGES_S * NKV * PS, CROWS = (size_t) PAGES_S * PS;
    int8_t *wk = alloc<int8_t>(WROWS * HD, 0x5a), *wv = alloc<int8_t>(WROWS * HD, 0x5a);
    uint16_t *wks = alloc<uint16_t>(WROWS * HD / 64, 0x5a), *wvs = alloc<uint16_t>(WROWS * HD / 64, 0x5a);
    int8_t *ck_[2], *cv_[2];
    uint16_t *cks[2], *cvs[2];
    for (int c = 0; c < 2; ++c) {
        ck_[c] = alloc<int8_t>(CROWS * HD, 0x5a); cv_[c] = alloc<int8_t>(CROWS * HD, 0x5a);
        cks[c] = alloc<uint16_t>(CROWS * HD / 64, 0x5a); cvs[c] = alloc<uint16_t>(CROWS * HD / 64, 0x5a);
    }
    size_t bad_q = 0, bad_k = 0;
    for (int p0 = 0; p0 < CELLS; p0 += MT) {
        std::vector<int32_t> steps((size_t) MT * kStepCount), pq((size_t) MT * NH), pk((size_t) MT * NKV);
        for (int t = 0; t < MT; ++t) {
            qsa_step_fill(&steps[(size_t) t * kStepCount], p0 + t, S);
            for (int h = 0; h < NH; ++h) pq[(size_t) t * NH + h] = p0 + t + 11;
            for (int h = 0; h < NKV; ++h) pk[(size_t) t * NKV + h] = p0 + t + 11;
        }
        const auto qf = randn((size_t) MT * NH * 2 * HD, 1.2f);
        const auto k0 = randn((size_t) MT * NKV * HD, 1.5f), v = randn(k0.size(), 1.0f);
        int32_t* dst = dev(steps);
        QsaDecQPost qa;
        qa.q_full = dev(qf); qa.qcur = alloc<float>((size_t) MT * NH * HD); qa.pos_q = dev(pq); qa.q_norm = dqn;
        qa.eps = EPS;
        qsa_dec_q_post(qa, MT, S, sc, st);
        QsaDecKvPost ka;
        ka.kcur = dev(k0); ka.vcur = dev(v); ka.pos_k = dev(pk); ka.k_norm = dkn; ka.steps = dst; ka.k_q = wk;
        ka.v_q = wv; ka.k_scale = wks; ka.v_scale = wvs; ka.page_table = dtbl; ka.max_cells = CELLS; ka.eps = EPS;
        ka.part = 1;
        qsa_dec_kv_post(ka, MT, S, sc, st);
        sync("whole post");
        const auto wq = host(qa.qcur, (size_t) MT * NH * HD), wkc = host(ka.kcur, k0.size());
        for (int c = 0; c < 2; ++c) {
            QsaDecQPost cq = qa;
            cq.q_full = dev(heads_of(qf, MT, NH, c * CH, CH, 2 * HD));
            cq.qcur = alloc<float>((size_t) MT * CH * HD);
            cq.pos_q = dev(heads_of(pq, MT, NH, c * CH, CH, 1));
            qsa_dec_q_post(cq, MT, C2, sc, st);
            QsaDecKvPost ck2 = ka;
            ck2.kcur = dev(heads_of(k0, MT, NKV, c, 1, HD));
            ck2.vcur = dev(heads_of(v, MT, NKV, c, 1, HD));
            ck2.pos_k = dev(heads_of(pk, MT, NKV, c, 1, 1));
            ck2.k_q = ck_[c]; ck2.v_q = cv_[c]; ck2.k_scale = cks[c]; ck2.v_scale = cvs[c];
            qsa_dec_kv_post(ck2, MT, C2, sc, st);
            sync("card post");
            bad_q += differ(host(cq.qcur, (size_t) MT * CH * HD), heads_of(wq, MT, NH, c * CH, CH, HD));
            bad_k += differ(host(ck2.kcur, (size_t) MT * HD), heads_of(wkc, MT, NKV, c, 1, HD));
        }
    }
    verdict("card q_post = the whole's query heads", bad_q == 0, std::to_string(bad_q) + " values differ");
    verdict("card kv_post K rows = the whole's", bad_k == 0, std::to_string(bad_k) + " values differ");
    // the cache rows: whole row (page NKV + h) PS + cell mod PS is card h's row page PS + cell mod PS
    {
        const auto hk = host(wk, WROWS * HD), hv = host(wv, WROWS * HD);
        const auto hks = host(wks, WROWS * HD / 64), hvs = host(wvs, WROWS * HD / 64);
        size_t bad = 0;
        for (int c = 0; c < 2; ++c) {
            const auto gk = host(ck_[c], CROWS * HD), gv = host(cv_[c], CROWS * HD);
            const auto gks = host(cks[c], CROWS * HD / 64), gvs = host(cvs[c], CROWS * HD / 64);
            for (size_t page = 0; page < (size_t) PAGES_S; ++page)
                for (size_t r = 0; r < (size_t) PS; ++r) {
                    const size_t w = (page * NKV + c) * PS + r, o = page * PS + r;
                    bad += !std::equal(gk.begin() + o * HD, gk.begin() + (o + 1) * HD, hk.begin() + w * HD) +
                           !std::equal(gv.begin() + o * HD, gv.begin() + (o + 1) * HD, hv.begin() + w * HD) +
                           !std::equal(gks.begin() + o * 4, gks.begin() + (o + 1) * 4, hks.begin() + w * 4) +
                           !std::equal(gvs.begin() + o * 4, gvs.begin() + (o + 1) * 4, hvs.begin() + w * 4);
                }
        }
        verdict("card cache rows = the whole's rows of its head", bad == 0, std::to_string(bad) + " rows differ");
    }
    release();
    // the attention: each card over its head's cells = the whole's heads, windows of MT rows and the draft row
    const int MAXC = 20544, PAGES = MAXC / PS, BIG = 20480;
    HostPools P;
    const size_t ROWS = (size_t) PAGES * NKV * PS;
    P.kq.resize(ROWS * HD);
    P.vq.resize(ROWS * HD);
    P.ks.resize(ROWS * HD / 64);
    P.vs.resize(ROWS * HD / 64);
    std::uniform_real_distribution<float> ud(0.002f, 0.05f);
    for (auto* x : {&P.kq, &P.vq})
        for (auto& v : *x) v = (int8_t) ((int) (rng() % 255) - 127);
    for (auto* x : {&P.ks, &P.vs})
        for (auto& v : *x) v = bk::f16_from_f32(ud(rng));
    P.table.resize(PAGES);
    std::iota(P.table.begin(), P.table.end(), 0);
    std::shuffle(P.table.begin(), P.table.end(), rng);
    for (int p = 7; p < PAGES; p += 97) P.table[p] = -1;
    QsaAttnPools whole, part[2];
    whole.k_q = dev(P.kq); whole.v_q = dev(P.vq); whole.k_scale = dev(P.ks); whole.v_scale = dev(P.vs);
    whole.page_table = dev(P.table);
    for (int c = 0; c < 2; ++c) {   // a page's rows of head c: rows (page NKV + c) PS .. + PS
        part[c].k_q = dev(heads_of(P.kq, PAGES, NKV, c, 1, (size_t) PS * HD));
        part[c].v_q = dev(heads_of(P.vq, PAGES, NKV, c, 1, (size_t) PS * HD));
        part[c].k_scale = dev(heads_of(P.ks, PAGES, NKV, c, 1, (size_t) PS * HD / 64));
        part[c].v_scale = dev(heads_of(P.vs, PAGES, NKV, c, 1, (size_t) PS * HD / 64));
        part[c].page_table = whole.page_table;
    }
    verdict("qsa_dec_attn_supported(card)", qsa_dec_attn_supported(part[0], C2), "");
    constexpr size_t CQ8 = (size_t) CH * HD / 32 * 36;
    struct Case { int pos, n, cap; const char* what; };
    const Case cases[] = {{2044, MT, CAP, "8 rows across the width"}, {19992, MT, CAP, "8 rows at 20k cells"},
                          {8999, 1, BIG, "the draft row (9000 cells)"}};
    for (const Case& k : cases) {
        std::vector<int32_t> steps((size_t) k.n * kStepCount), ids((size_t) k.n * k.cap);
        for (int t = 0; t < k.n; ++t) {
            const int p = k.pos + t;
            if (k.cap == CAP) {
                pick_cells(p, &steps[(size_t) t * kStepCount], &ids[(size_t) t * k.cap]);
                continue;
            }
            int32_t* s = &steps[(size_t) t * kStepCount];
            s[kStepPos] = p; s[kStepNKv] = p + 1; s[kStepNBid] = (p + 1) / R; s[kStepWidth] = p + 1;
            for (int i = 0; i <= p; ++i) ids[(size_t) t * k.cap + i] = i;
        }
        const auto q = randn((size_t) k.n * NH * HD, 1.5f), qf = randn((size_t) k.n * NH * 2 * HD, 1.5f);
        int32_t *dsteps = dev(steps), *dids = dev(ids);
        float* scr = alloc<float>((size_t) k.n * qsa_decode_attn_scratch_floats(k.cap, S));
        float *wa = alloc<float>((size_t) k.n * NH * HD), *wg = alloc<float>((size_t) k.n * NH * HD);
        uint8_t* wx = alloc<uint8_t>(k.n * Q8ROW);
        qsa_dec_attn(dev(q), whole, dids, dsteps, k.cap, S, scr, wa, k.n, st, dev(qf), wg, wx);
        sync("whole attention");
        const auto ha = host(wa, (size_t) k.n * NH * HD), hg = host(wg, (size_t) k.n * NH * HD);
        size_t bad = 0;
        for (int c = 0; c < 2; ++c) {
            float* cs = alloc<float>((size_t) k.n * qsa_decode_attn_scratch_floats(k.cap, C2));
            float *ca = alloc<float>((size_t) k.n * CH * HD), *cg = alloc<float>((size_t) k.n * CH * HD);
            uint8_t *cx = alloc<uint8_t>(k.n * CQ8), *cr = alloc<uint8_t>(k.n * CQ8);
            qsa_dec_attn(dev(heads_of(q, k.n, NH, c * CH, CH, HD)), part[c], dids, dsteps, k.cap, C2, cs, ca, k.n, st,
                         dev(heads_of(qf, k.n, NH, c * CH, CH, 2 * HD)), cg, cx);
            bk::native_quantize_q8_1(cg, cr, CH * HD, k.n, st);
            sync("card attention");
            const auto gg = host(cg, (size_t) k.n * CH * HD);
            bad += differ(host(ca, (size_t) k.n * CH * HD), heads_of(ha, k.n, NH, c * CH, CH, HD)) +
                   differ(gg, heads_of(hg, k.n, NH, c * CH, CH, HD)) + differ(host(cx, k.n * CQ8), host(cr, k.n * CQ8));
        }
        verdict(std::string("card attention = the whole's heads, ") + k.what, bad == 0,
                std::to_string(bad) + " values differ");
    }
    ck(cudaStreamDestroy(st), "stream");
    release();
}

}  // namespace

// the prompt rows' BF16 scorer: within BF16 rounding of the double scores, the tail block the FP32 kernel's bits, nothing
// written past a query's tail; and how far its selections move from the FP32 scores' (reported, not judged)
void test_select_bf16() {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const int NQB = 70, MAXC = 20480, MB = MAXC / R + 2;
    auto* packed = alloc<uint16_t>((size_t) MB * ID);
    const auto pooled = randn((size_t) MB * ID), dead = randn(ID);
    float *dpl = dev(pooled), *ddead = dev(dead);
    float *sf = alloc<float>((size_t) NQB * MB, 0xff), *sb = alloc<float>((size_t) NQB * MB, 0xff);
    int32_t *idf = alloc<int32_t>((size_t) NQB * CAP), *idb = alloc<int32_t>((size_t) NQB * CAP);
    int32_t* dsteps = alloc<int32_t>((size_t) NQB * kStepCount);
    float* dq = alloc<float>((size_t) NQB * IQ * ID);
    for (int p0 : {92, 2992, 19992}) {
        std::vector<int32_t> steps((size_t) NQB * kStepCount);
        for (int t = 0; t < NQB; ++t) qsa_step_fill(&steps[(size_t) t * kStepCount], p0 + t, S);
        const auto q = randn((size_t) NQB * IQ * ID);
        up(dsteps, steps);
        up(dq, q);
        const int64_t active = steps[(size_t) (NQB - 1) * kStepCount + kStepNBid] + 1;
        qsa_block_scores(dpl, ID, ddead, dq, dsteps, NQB, MB, S, sf, st, active);
        qsa_pack_keys_bf16(dpl, ID, active - 1, packed, st);
        qsa_block_scores_bf16(packed, ddead, dq, dsteps, NQB, MB, S, sb, st, active);
        qsa_block_topk(sf, dsteps, NQB, MB, CAP, S, idf, st, active);
        qsa_block_topk(sb, dsteps, NQB, MB, CAP, S, idb, st, active);
        sync("bf16 scores");
        const auto hf = host(sf, (size_t) NQB * MB), hb = host(sb, (size_t) NQB * MB);
        const auto got = host(packed, (size_t) (active - 1) * ID);
        size_t wrong = 0;
        for (size_t i = 0; i < got.size(); ++i) wrong += got[i] != bk::bf16_from_f32(pooled[i]);
        verdict("BF16 pooled keys vs CPU", wrong == 0, std::to_string(wrong) + " different bits");
        ck(cudaMemsetAsync(sb, 0xff, (size_t) NQB * MB * sizeof(float), st), "reset BF16 scores");
        for (int i = 0; i < NQB; i += 33) {
            const int n = std::min(NQB - i, 33);
            const int reach = steps[(i + n - 1) * kStepCount + kStepNBid] + 1;
            qsa_block_scores_bf16(packed, ddead, dq + i * IQ * ID, dsteps + i * kStepCount, n, MB, S,
                                  sb + (size_t) i * MB, st, reach);
        }
        sync("BF16 scores across batches");
        const auto parts = host(sb, hb.size());
        const bool equal = std::memcmp(hb.data(), parts.data(), hb.size() * sizeof(float)) == 0;
        verdict("BF16 scores across batches", equal, equal ? "bitwise" : "different bits");
        const auto gf = host(idf, (size_t) NQB * CAP), gb = host(idb, (size_t) NQB * CAP);
        double worst = 0, worst_abs = 0;
        size_t bad_tail = 0, bad_past = 0, moved = 0, picked = 0;
        for (int t = 0; t < NQB; ++t) {
            const int32_t* s = &steps[(size_t) t * kStepCount];
            for (int b = 0; b < MB; ++b) {
                const size_t i = (size_t) t * MB + b;
                if (b > s[kStepNBid]) {
                    uint32_t bits;
                    std::memcpy(&bits, &hb[i], 4);
                    bad_past += bits != 0xffffffffu;
                    continue;
                }
                if (b == s[kStepNBid]) {
                    bad_tail += std::memcmp(&hb[i], &hf[i], 4) != 0;
                    continue;
                }
                double score = 0, terms = 0;
                for (int h = 0; h < IQ; ++h) {
                    double dot = 0;
                    for (int d = 0; d < ID; ++d) {
                        const double v = (double) pooled[(size_t) b * ID + d] * q[((size_t) t * IQ + h) * ID + d];
                        dot += v;
                        terms += std::fabs(v);
                    }
                    score += std::max(dot, 0.0);
                }
                worst_abs = std::max(worst_abs, std::fabs(hb[i] - score));
                worst = std::max(worst, std::fabs(hb[i] - score) / terms);
            }
            if (s[kStepNKv] > s[kStepWidth]) {
                const int w = s[kStepWidth];
                std::vector<int32_t> a(gf.begin() + (size_t) t * CAP, gf.begin() + (size_t) t * CAP + w);
                std::vector<int32_t> c(gb.begin() + (size_t) t * CAP, gb.begin() + (size_t) t * CAP + w);
                std::vector<int32_t> common;
                std::set_intersection(a.begin(), a.end(), c.begin(), c.end(), std::back_inserter(common));
                moved += (size_t) w - common.size();
                picked += (size_t) w;
            }
        }
        const std::string at = " (cells " + std::to_string(p0 + 1) + "..)";
        line("bf16 block scores" + at + ", rel to the terms", worst_abs, worst, 4.5e-3);
        verdict("  tail block bits, nothing past it", bad_tail + bad_past == 0,
                std::to_string(bad_tail) + " tails differ, " + std::to_string(bad_past) + " written past");
        std::printf("  selected cells moved from the fp32 scores' : %zu of %zu\n", moved, picked);
    }
    release();
    ck(cudaStreamDestroy(st), "stream");
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    test_norm_gate_rope();
    test_kv_q8();
    test_indexer();
    test_q_post();
    test_kv_post();
    test_select();
    test_select_bf16();
    test_attention();
    test_prompt_attn(S);
    test_prompt_attn(qsa_shapes(2));
    test_card_share();
    std::printf("qwen4exp_qsa_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
