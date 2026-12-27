// src/models/qwen4exp/kernels/gdn_prompt_parity.cpp - the prompt path's GDN (gdn_prompt.hpp) at the geometries a card runs, 16 key /
// 32 value heads (one card) and 8 / 16 (a tensor-parallel card's half), from a random state and conv history:
//
//   - T rows (1, 15, 16, 17, 100, 2048, and 2048 in two calls on and off the 16-token grid) through gdn_recurrence_bf16
//     against (a) the decode path it replaces (dec_gdn_rec over windows of up to kDecMaxT rows,
//     each window's rows folded into the state by gdn_commit_layers) and (b) a double-precision CPU reference, on the same
//     BF16-rounded qkv and z and the same gates: the state after the rows (RMS relative error, max abs / max |ref|), the
//     conv history (bitwise the decode path's) and the normed rows (RMS relative error, the worst row's, max abs / max
//     |ref|);
//   - bitwise: the i8_gemm plane against i8::quantize of the normed rows, a token's outputs against the same token in a
//     longer call (they do not depend on the rows after it), and two calls split on the 16-token grid against one call;
//   - gdn_gates against the CPU;
//   - the calls timed at T = 2048, and the decode path's windows over the same rows.
//
//     gdn_prompt_parity
//
// Exit 0 on pass, 1 on a failure, 77 without a GPU.
#include "granite/kernels/bf16_bits.hpp"
#include "granite/models/qwen4exp/kernels/gdn_prompt.hpp"
#include "granite/models/qwen4exp/kernels/gdn_window.hpp"
#include "granite/models/qwen4exp/kernels/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;
namespace i8 = granite::models::qwen4exp::kernels::i8;

namespace {

constexpr int S = 128;
constexpr int N = 2048;              // the block width the decode path's gates read
constexpr int TMAX = 2048;
constexpr float EPS = 1e-6f;
constexpr int MT = qk::kDecMaxT;

std::mt19937 rng(43);
int failures = 0;

std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 256);
    cudaMemset(p, 0, n * sizeof(T) + 256);
    return p;
}
template <class T> void put(T* d, const std::vector<T>& h, size_t at = 0) {
    cudaMemcpy(d + at, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
bool cuda_ok(const char* what) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) return true;
    std::printf("%-44s FAIL (%s)\n", what, cudaGetErrorString(e));
    ++failures;
    return false;
}
// rounded to BF16: the bits, and their value
void to_bf16(const std::vector<float>& x, std::vector<uint16_t>& bits, std::vector<float>& val) {
    bits.resize(x.size());
    val.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        bits[i] = bk::bf16_from_f32(x[i]);
        val[i] = bk::f32_from_bf16(bits[i]);
    }
}

// ---- checks ------------------------------------------------------------------------------------------------------------

// got against want over rows of W values: the RMS relative error, the worst row's relative error (row norms), the max
// abs error against the max |want|
struct Err {
    double se = 0, sw = 0, max_abs = 0, max_ref = 0, worst = 0;
    int64_t worst_row = -1;
    bool finite = true;   // std::max drops a NaN difference, so every value is checked on its own
    template <class R> void add(const float* got, const R* want, int64_t rows, int64_t W, int64_t row0 = 0) {
        for (int64_t r = 0; r < rows; ++r) {
            double re = 0, rw = 0;
            for (int64_t i = 0; i < W; ++i) {
                const double g = got[r * W + i], w = (double) want[r * W + i], d = g - w;
                finite = finite && std::isfinite(g) && std::isfinite(w);
                re += d * d;
                rw += w * w;
                max_abs = std::max(max_abs, std::fabs(d));
                max_ref = std::max(max_ref, std::fabs(w));
            }
            se += re;
            sw += rw;
            const double rel = std::sqrt(re / std::max(rw, 1e-300));
            if (rel > worst || worst_row < 0) { worst = rel; worst_row = row0 + r; }
        }
    }
    double rms() const { return std::sqrt(se / std::max(sw, 1e-300)); }
    double rel_max() const { return max_abs / std::max(max_ref, 1e-300); }
};
// rows: the worst row is reported and held to worst_tol; a state is one block (worst_tol < 0)
void report(const char* what, const Err& e, double rms_tol, double worst_tol = -1.0) {
    const bool ok = e.finite && e.rms() <= rms_tol && (worst_tol < 0 || e.worst <= worst_tol);
    if (worst_tol < 0)
        std::printf("%-44s rms rel %.2e  max abs %.2e (max|ref| %.2e, rel %.2e)  %s\n", what, e.rms(), e.max_abs, e.max_ref,
                    e.rel_max(), ok ? "ok" : "FAIL");
    else
        std::printf("%-44s rms rel %.2e  worst row %.2e (row %lld)  max abs %.2e (rel %.2e)  %s\n", what, e.rms(), e.worst,
                    (long long) e.worst_row, e.max_abs, e.rel_max(), ok ? "ok" : "FAIL");
    failures += !ok;
}
struct Same {
    bool ok = true;
    int cases = 0;
    void add(const void* a, const void* b, size_t bytes) { flag(std::memcmp(a, b, bytes) == 0); }
    void flag(bool same) {
        ok = ok && same;
        ++cases;
    }
};
void report(const char* what, const Same& s) {
    std::printf("%-44s %s (%d cases)\n", what, s.ok && s.cases > 0 ? "bitwise" : "FAIL", s.cases);
    failures += !(s.ok && s.cases > 0);
}

// ---- one geometry --------------------------------------------------------------------------------------------------------

struct Geo {
    int hk, hv;
    int C() const { return (2 * hk + hv) * S; }
    int V() const { return hv * S; }
    size_t SS() const { return (size_t) S * hv * S; }    // floats of the recurrent state
    size_t SST() const { return SS() + (size_t) C() * 3; }   // ... and its conv history
};

// The layer's constants and TMAX rows of inputs, on the host and the device.
struct Net {
    Geo g;
    std::vector<float> conv_w, dt, ssm_a, gamma, st0;   // [C][4], [HV], [HV], [S], state then conv history
    std::vector<uint16_t> wa, wb, qkv16, z16;           // bf16 [HV][N] x2, [T][C], [T][V]
    std::vector<float> qkv, z, x;                       // qkv and z as rounded to BF16, the block input [T][N]
    std::vector<float> gate, beta;                      // [T][HV]: the decode path's gates, as the prompt path reads them
    float *d_cw, *d_dt, *d_sa, *d_gamma, *d_qkv, *d_z, *d_x, *d_gate, *d_beta;
    uint16_t *d_wa, *d_wb, *d_qkv16, *d_z16;

    explicit Net(Geo geo) : g(geo) {
        const int C = g.C(), V = g.V(), HV = g.hv;
        conv_w = randn((size_t) C * 4, 0.5f);
        dt = randn(HV);
        ssm_a = randn(HV);
        for (auto& v : ssm_a) v = -std::exp(v);
        gamma = randn(S, 0.1f, 1.0f);
        for (auto* w : {&wa, &wb}) {
            std::vector<float> val;
            to_bf16(randn((size_t) HV * N, 0.03f), *w, val);
        }
        st0 = randn(g.SST(), 0.1f);   // the state ~ 0.1, the conv history ~ 1
        const std::vector<float> h = randn((size_t) C * 3);
        std::copy(h.begin(), h.end(), st0.begin() + g.SS());
        to_bf16(randn((size_t) TMAX * C), qkv16, qkv);
        to_bf16(randn((size_t) TMAX * V), z16, z);
        x = randn((size_t) TMAX * N);
        d_cw = zeros<float>(conv_w.size()); put(d_cw, conv_w);
        d_dt = zeros<float>(HV); put(d_dt, dt);
        d_sa = zeros<float>(HV); put(d_sa, ssm_a);
        d_gamma = zeros<float>(S); put(d_gamma, gamma);
        d_wa = zeros<uint16_t>(wa.size()); put(d_wa, wa);
        d_wb = zeros<uint16_t>(wb.size()); put(d_wb, wb);
        d_qkv = zeros<float>(qkv.size()); put(d_qkv, qkv);
        d_qkv16 = zeros<uint16_t>(qkv16.size()); put(d_qkv16, qkv16);
        d_z = zeros<float>(z.size()); put(d_z, z);
        d_z16 = zeros<uint16_t>(z16.size()); put(d_z16, z16);
        d_x = zeros<float>(x.size()); put(d_x, x);
        d_gate = zeros<float>((size_t) TMAX * HV);
        d_beta = zeros<float>((size_t) TMAX * HV);
    }
    ~Net() {
        for (void* p : {(void*) d_cw, (void*) d_dt, (void*) d_sa, (void*) d_gamma, (void*) d_wa, (void*) d_wb, (void*) d_qkv,
                        (void*) d_qkv16, (void*) d_z, (void*) d_z16, (void*) d_x, (void*) d_gate, (void*) d_beta})
            cudaFree(p);
    }
    // the decode window's arguments over rows [t0, ...) from `state`, its outputs into the scratch
    qk::DecRecArgs dec_args(float* state, int t0, float* h, float* gt, float* bt, float* o, float* y, void* yq, uint32_t* done) const {
        qk::DecRecArgs a;
        a.state = state;
        a.qkv = d_qkv + (size_t) t0 * g.C();
        a.conv_w = d_cw;
        a.x = d_x + (size_t) t0 * N;
        a.w_alpha = d_wa;
        a.w_beta = d_wb;
        a.dt = d_dt;
        a.ssm_a = d_sa;
        a.z = d_z + (size_t) t0 * g.V();
        a.gamma = d_gamma;
        a.h = h;
        a.gate = gt;
        a.beta = bt;
        a.o = o;
        a.y = y;
        a.yq = yq;
        a.done = done;
        a.C = g.C();
        a.n_embd = N;
        a.h_k = g.hk;
        a.h_v = g.hv;
        a.eps = EPS;
        return a;
    }
    // the gates of every row, as the decode window computes them (dec_gdn_gates)
    void make_gates() {
        const int HV = g.hv;
        float* tmp = zeros<float>((size_t) 2 * qk::kDecBatchRows * HV);
        for (int t0 = 0; t0 < TMAX; t0 += qk::kDecBatchRows) {
            const int n = std::min(qk::kDecBatchRows, TMAX - t0);
            qk::dec_gdn_gates(dec_args(nullptr, t0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr), n, tmp, nullptr);
            cudaMemcpy(d_gate + (size_t) t0 * HV, tmp, (size_t) n * HV * 4, cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_beta + (size_t) t0 * HV, tmp + (size_t) n * HV, (size_t) n * HV * 4, cudaMemcpyDeviceToDevice);
        }
        cuda_ok("dec_gdn_gates");
        cudaFree(tmp);
        gate = host(d_gate, (size_t) TMAX * HV);
        beta = host(d_beta, (size_t) TMAX * HV);
    }
};

// What a run over rows [0, TMAX) gives: the normed rows of every token, the state and conv history after each mark.
struct Run {
    std::vector<double> y;                   // [TMAX][V]
    std::vector<std::vector<double>> st;     // per mark, SST values
};

// The double-precision reference from st0: conv + SiLU over [history | rows], q/k L2 norm, the delta rule from the
// decode path's gates, the gated RMS norm.
Run reference(const Net& n, const std::vector<int>& marks) {
    const Geo& g = n.g;
    const int C = g.C(), V = g.V(), HK = g.hk, HV = g.hv;
    Run r;
    r.y.assign((size_t) TMAX * V, 0.0);
    std::vector<double> run(n.st0.begin(), n.st0.begin() + g.SS());
    const float* hist0 = n.st0.data() + g.SS();
    auto seq = [&](int c, int p) { return p < 3 ? (double) hist0[c * 3 + p] : (double) n.qkv[(size_t) (p - 3) * C + c]; };
    std::vector<double> h(C), kv(S), delta(S), o(S);
    for (int t = 0; t < TMAX; ++t) {
        for (int c = 0; c < C; ++c) {
            double pre = 0;
            for (int j = 0; j < 4; ++j) pre += seq(c, t + j) * n.conv_w[(size_t) c * 4 + j];
            h[c] = pre / (1.0 + std::exp(-pre));
        }
        for (int part = 0; part < 2; ++part)
            for (int kh = 0; kh < HK; ++kh) {
                double* v = &h[(size_t) part * HK * S + kh * S];
                double ss = 0;
                for (int i = 0; i < S; ++i) ss += v[i] * v[i];
                const double sc = 1.0 / std::sqrt(ss + EPS);
                for (int i = 0; i < S; ++i) v[i] *= sc;
            }
        for (int hv = 0; hv < HV; ++hv) {
            const int kh = hv % HK;
            const double* q = &h[(size_t) kh * S];
            const double* kk = &h[(size_t) HK * S + kh * S];
            const double* v = &h[(size_t) 2 * HK * S + hv * S];
            const double decay = std::exp((double) n.gate[(size_t) t * HV + hv]), b = n.beta[(size_t) t * HV + hv];
            std::fill(kv.begin(), kv.end(), 0.0);
            std::fill(o.begin(), o.end(), 0.0);
            for (int i = 0; i < S; ++i) {
                const double* s = &run[((size_t) i * HV + hv) * S];
                for (int j = 0; j < S; ++j) kv[j] += s[j] * kk[i];
            }
            for (int j = 0; j < S; ++j) delta[j] = (v[j] - decay * kv[j]) * b;
            for (int i = 0; i < S; ++i) {
                double* s = &run[((size_t) i * HV + hv) * S];
                for (int j = 0; j < S; ++j) {
                    s[j] = decay * s[j] + kk[i] * delta[j];
                    o[j] += s[j] * q[i];
                }
            }
            double ss = 0;
            for (int j = 0; j < S; ++j) {
                o[j] /= std::sqrt((double) S);
                ss += o[j] * o[j];
            }
            const double sc = 1.0 / std::sqrt(ss / S + EPS);
            for (int j = 0; j < S; ++j) {
                const double zv = n.z[(size_t) t * V + hv * S + j];
                r.y[(size_t) t * V + hv * S + j] = o[j] * sc * n.gamma[j] / (1.0 + std::exp(-zv));
            }
        }
        if (std::find(marks.begin(), marks.end(), t + 1) != marks.end()) {
            std::vector<double> st(run);
            st.resize(g.SST());
            for (int c = 0; c < C; ++c)
                for (int j = 0; j < 3; ++j) st[g.SS() + (size_t) c * 3 + j] = seq(c, t + 1 + j);
            r.st.push_back(std::move(st));
        }
    }
    return r;
}

// The decode path from st0: windows of up to kDecMaxT rows that end at every mark, each folded into the state by the
// commit.  The normed rows of every token (fp32) and the state after each mark.
struct DecRun {
    std::vector<float> y;
    std::vector<std::vector<float>> st;
};
struct DecBufs {
    float *state, *h, *gt, *bt, *o, *y;
    uint8_t* yq;
    int32_t* keep;
    uint32_t* done;
    explicit DecBufs(const Geo& g)
        : state(zeros<float>(g.SST())), h(zeros<float>((size_t) MT * g.C())), gt(zeros<float>((size_t) MT * g.hv)),
          bt(zeros<float>((size_t) MT * g.hv)), o(zeros<float>((size_t) MT * g.V())), y(zeros<float>((size_t) TMAX * g.V())),
          yq(zeros<uint8_t>((size_t) MT * g.V() / 32 * 36)), keep(zeros<int32_t>(1)), done(zeros<uint32_t>(g.hv)) {}
    ~DecBufs() {
        for (void* p : {(void*) state, (void*) h, (void*) gt, (void*) bt, (void*) o, (void*) y, (void*) yq, (void*) keep, (void*) done})
            cudaFree(p);
    }
};
// one window of n rows at t0 and its commit
void dec_window(const Net& net, const DecBufs& b, int t0, int n, cudaStream_t s) {
    const qk::DecRecArgs a = net.dec_args(b.state, t0, b.h, b.gt, b.bt, b.o, b.y + (size_t) t0 * net.g.V(), b.yq, b.done);
    qk::dec_gdn_rec(a, n, s);
    qk::GdnCommitLayers c;
    c.state = b.state;
    c.h = b.h;
    c.qkv = a.qkv;
    c.gate = b.gt;
    c.beta = b.bt;
    c.state_stride = net.g.SST();
    c.h_stride = (size_t) MT * net.g.C();
    c.gb_stride = (size_t) MT * net.g.hv;
    c.C = net.g.C();
    c.h_k = net.g.hk;
    c.h_v = net.g.hv;
    c.n_layers = 1;
    c.n_keep = b.keep;
    qk::gdn_commit_layers(c, s);
}
DecRun decode_run(const Net& net, const DecBufs& b, const std::vector<int>& marks) {
    DecRun r;
    put(b.state, net.st0);
    int t = 0;
    for (const int m : marks) {
        while (t < m) {
            const int n = std::min(MT, m - t);
            cudaMemcpy(b.keep, &n, 4, cudaMemcpyHostToDevice);
            dec_window(net, b, t, n, nullptr);
            t += n;
        }
        if (!cuda_ok("decode path")) return r;
        r.st.push_back(host(b.state, net.g.SST()));
    }
    r.y = host(b.y, (size_t) TMAX * net.g.V());
    return r;
}

// The prompt path's buffers: state, work, the plane, the normed rows.
struct PromptBufs {
    float* state;
    void* work;
    int8_t* yq;
    float *scale, *yn;
    explicit PromptBufs(const Geo& g)
        : state(zeros<float>(g.SST())), work(zeros<uint8_t>(qk::gdn_work_bytes(TMAX, g.hk, g.hv))),
          yq(zeros<int8_t>((size_t) TMAX * g.V())), scale(zeros<float>(TMAX)), yn(zeros<float>((size_t) TMAX * g.V())) {}
    ~PromptBufs() {
        for (void* p : {(void*) state, work, (void*) yq, (void*) scale, (void*) yn}) cudaFree(p);
    }
    void poison(const Geo& g) const {   // NaN everywhere, so a row the kernels did not write fails
        cudaMemset(yq, 0xff, (size_t) TMAX * g.V());
        cudaMemset(scale, 0xff, TMAX * 4);
        cudaMemset(yn, 0xff, (size_t) TMAX * g.V() * 4);
    }
};
// rows [t0, t0 + T) through the prompt path from the state in b.state, outputs at rows t0.. of the buffers
void prompt_call(const Net& net, const PromptBufs& b, int t0, int T, cudaStream_t s, bool yn = true) {
    qk::GdnPromptArgs a;
    a.state = b.state;
    a.qkv = net.d_qkv16 + (size_t) t0 * net.g.C();
    a.conv_w = net.d_cw;
    a.gate = net.d_gate + (size_t) t0 * net.g.hv;
    a.beta = net.d_beta + (size_t) t0 * net.g.hv;
    a.z = net.d_z16 + (size_t) t0 * net.g.V();
    a.gamma = net.d_gamma;
    a.work = b.work;
    a.yq = b.yq + (size_t) t0 * net.g.V();
    a.yq_scale = b.scale + t0;
    a.yn = yn ? b.yn + (size_t) t0 * net.g.V() : nullptr;
    a.h_k = net.g.hk;
    a.h_v = net.g.hv;
    a.eps = EPS;
    qk::gdn_recurrence_bf16(a, T, s);
}

struct PromptOut {
    std::vector<float> st, yn, scale;
    std::vector<int8_t> yq;
};
// the calls (row counts, back to back) from st0
PromptOut prompt_run(const Net& net, const PromptBufs& b, const std::vector<int>& calls) {
    put(b.state, net.st0);
    b.poison(net.g);
    int t0 = 0;
    for (const int T : calls) {
        prompt_call(net, b, t0, T, nullptr);
        t0 += T;
    }
    PromptOut o;
    if (!cuda_ok("gdn_recurrence_bf16")) return o;
    const int V = net.g.V();
    o.st = host(b.state, net.g.SST());
    o.yn = host(b.yn, (size_t) t0 * V);
    o.yq = host(b.yq, (size_t) t0 * V);
    o.scale = host(b.scale, (size_t) t0);
    return o;
}

// the plane of `rows` normed rows against i8::quantize of them
bool plane_matches(const PromptOut& o, int rows, int V) {
    float* x = zeros<float>((size_t) rows * V);
    void* plane = zeros<uint8_t>(i8::plane_bytes(rows, V));
    put(x, std::vector<float>(o.yn.begin(), o.yn.begin() + (size_t) rows * V));
    i8::quantize(x, i8::In::F32, rows, V, V, plane, nullptr);
    if (!cuda_ok("i8::quantize")) return false;
    const std::vector<int8_t> codes = host(static_cast<const int8_t*>(plane), (size_t) rows * V);
    const std::vector<float> sc = host(i8::plane_scales(plane, rows, V), (size_t) rows);
    cudaFree(x);
    cudaFree(plane);
    return std::memcmp(codes.data(), o.yq.data(), (size_t) rows * V) == 0 && std::memcmp(sc.data(), o.scale.data(), (size_t) rows * 4) == 0;
}

// Relative tolerances of the chunked recurrence (BF16 q/k, BF16 state and deltas in the tensor-core products) against
// the fp32 decode path and the double reference.
constexpr double kStateTol = 1e-2, kRowsTol = 1e-2, kWorstRowTol = 4e-2;

void test_geometry(const Geo& g) {
    std::printf("geometry: %d key heads, %d value heads (C = %d)\n", g.hk, g.hv, g.C());
    if (!qk::gdn_prompt_supported(S, g.hk, g.hv, 4)) {
        std::printf("  gdn_prompt_supported                         FAIL\n");
        ++failures;
        return;
    }
    Net net(g);
    net.make_gates();
    const int V = g.V();
    const std::vector<int> marks = {1, 15, 16, 17, 100, TMAX};
    const Run ref = reference(net, marks);
    const DecBufs db(g);
    const DecRun dec = decode_run(net, db, marks);
    if (dec.st.size() != marks.size()) return;
    const PromptBufs pb(g);

    // the decode path against the reference: the baseline the prompt path's numbers sit next to
    {
        Err ey, es;
        ey.add(dec.y.data(), ref.y.data(), TMAX, V);
        es.add(dec.st.back().data(), ref.st.back().data(), 1, (int64_t) g.SS());
        report("  decode path vs ref, rows (T=2048)", ey, 1e-4, 1e-3);
        report("  decode path vs ref, state (T=2048)", es, 1e-4);
    }

    const PromptOut full = prompt_run(net, pb, {TMAX});
    if (full.st.empty()) return;
    Same hist, plane, prefix;
    for (size_t mi = 0; mi < marks.size(); ++mi) {
        const int T = marks[mi];
        const PromptOut o = T == TMAX ? full : prompt_run(net, pb, {T});
        if (o.st.empty()) return;
        Err ry, rs, dy, ds;
        ry.add(o.yn.data(), ref.y.data(), T, V);
        rs.add(o.st.data(), ref.st[mi].data(), 1, (int64_t) g.SS());
        dy.add(o.yn.data(), dec.y.data(), T, V);
        ds.add(o.st.data(), dec.st[mi].data(), 1, (int64_t) g.SS());
        char what[96];
        std::snprintf(what, sizeof what, "  T=%-4d rows  vs ref", T);
        report(what, ry, kRowsTol, kWorstRowTol);
        std::snprintf(what, sizeof what, "  T=%-4d rows  vs decode", T);
        report(what, dy, kRowsTol, kWorstRowTol);
        std::snprintf(what, sizeof what, "  T=%-4d state vs ref", T);
        report(what, rs, kStateTol);
        std::snprintf(what, sizeof what, "  T=%-4d state vs decode", T);
        report(what, ds, kStateTol);
        hist.add(o.st.data() + g.SS(), dec.st[mi].data() + g.SS(), (size_t) g.C() * 3 * 4);
        plane.flag(plane_matches(o, T, V));
        if (T < TMAX) {
            prefix.add(o.yn.data(), full.yn.data(), (size_t) T * V * 4);
            prefix.add(o.yq.data(), full.yq.data(), (size_t) T * V);
            prefix.add(o.scale.data(), full.scale.data(), (size_t) T * 4);
        }
    }
    report("  conv history = the decode path's", hist);
    report("  plane = i8::quantize of the rows", plane);
    report("  rows = the same rows of a longer call", prefix);

    // a prompt in two calls: on the 16-token grid bitwise one call; off it (and a one-row call first) against the
    // reference and the decode path
    Same aligned;
    for (const std::vector<int>& calls : {std::vector<int>{1024, 1024}, std::vector<int>{512, 1536}}) {
        const PromptOut o = prompt_run(net, pb, calls);
        if (o.st.empty()) return;
        aligned.add(o.st.data(), full.st.data(), g.SST() * 4);
        aligned.add(o.yn.data(), full.yn.data(), (size_t) TMAX * V * 4);
        aligned.add(o.yq.data(), full.yq.data(), (size_t) TMAX * V);
    }
    report("  two calls on the grid = one call", aligned);
    for (const std::vector<int>& calls : {std::vector<int>{1000, 1048}, std::vector<int>{1, 2047}, std::vector<int>{17, 15, 2016}}) {
        const PromptOut o = prompt_run(net, pb, calls);
        if (o.st.empty()) return;
        Err ry, rs, ds;
        ry.add(o.yn.data(), ref.y.data(), TMAX, V);
        rs.add(o.st.data(), ref.st.back().data(), 1, (int64_t) g.SS());
        ds.add(o.st.data(), dec.st.back().data(), 1, (int64_t) g.SS());
        Same h;
        h.add(o.st.data() + g.SS(), dec.st.back().data() + g.SS(), (size_t) g.C() * 3 * 4);
        char what[96];
        int at = std::snprintf(what, sizeof what, "  calls");
        for (const int T : calls) at += std::snprintf(what + at, sizeof what - (size_t) at, " %d", T);
        std::printf("%s:\n", what);
        report("    rows  vs ref", ry, kRowsTol, kWorstRowTol);
        report("    state vs ref", rs, kStateTol);
        report("    state vs decode", ds, kStateTol);
        report("    conv history = the decode path's", h);
    }
}

// gdn_gates against the CPU from random projections
void test_gates() {
    for (const int HV : {32, 16}) {
        constexpr int R = 300;
        const std::vector<float> ab = randn((size_t) R * 2 * HV, 2.0f), dt = randn(HV);
        std::vector<float> sa = randn(HV);
        for (auto& v : sa) v = -std::exp(v);
        float *d_ab = zeros<float>(ab.size()), *d_dt = zeros<float>(HV), *d_sa = zeros<float>(HV);
        float *d_g = zeros<float>((size_t) R * HV), *d_b = zeros<float>((size_t) R * HV);
        put(d_ab, ab);
        put(d_dt, dt);
        put(d_sa, sa);
        qk::gdn_gates(d_ab, d_dt, d_sa, d_g, d_b, R, HV, nullptr);
        if (!cuda_ok("gdn_gates")) return;
        const std::vector<float> g = host(d_g, (size_t) R * HV), b = host(d_b, (size_t) R * HV);
        std::vector<double> rg((size_t) R * HV), rb((size_t) R * HV);
        for (int t = 0; t < R; ++t)
            for (int h = 0; h < HV; ++h) {
                const double v = (double) ab[(size_t) t * 2 * HV + h] + dt[h];
                rg[(size_t) t * HV + h] = (v > 20 ? v : std::log1p(std::exp(v))) * sa[h];
                rb[(size_t) t * HV + h] = 1.0 / (1.0 + std::exp(-(double) ab[(size_t) t * 2 * HV + HV + h]));
            }
        Err eg, eb;
        eg.add(g.data(), rg.data(), 1, (int64_t) R * HV);
        eb.add(b.data(), rb.data(), 1, (int64_t) R * HV);
        char what[64];
        std::snprintf(what, sizeof what, "gdn_gates, %d heads: alpha", HV);
        report(what, eg, 1e-5);
        std::snprintf(what, sizeof what, "gdn_gates, %d heads: beta", HV);
        report(what, eb, 1e-5);
        for (void* p : {(void*) d_ab, (void*) d_dt, (void*) d_sa, (void*) d_g, (void*) d_b}) cudaFree(p);
    }
}

// ---- timing ------------------------------------------------------------------------------------------------------------

double time_us(cudaStream_t s, int n, const std::function<void()>& f) {
    f();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, s);
    for (int i = 0; i < n; ++i) f();
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 1000.0 * ms / n;
}

// T = 2048 rows: the prompt path (the plane only), and the decode path's windows of kDecMaxT rows with their commits.
// GB/s over the bytes a call must move: qkv and z in BF16, the gates, the state read and written, the plane written.
void bench(const Geo& g) {
    Net net(g);
    net.make_gates();
    const PromptBufs pb(g);
    const DecBufs db(g);
    put(pb.state, net.st0);
    put(db.state, net.st0);
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    qk::gdn_prompt_warm();
    const double bytes = (double) TMAX * g.C() * 2 + (double) TMAX * g.V() * 2 + (double) TMAX * g.hv * 8 + 2.0 * g.SST() * 4 +
                         (double) TMAX * (g.V() + 4);
    const double us = time_us(s, 50, [&] { prompt_call(net, pb, 0, TMAX, s, false); });
    const int n = MT;
    cudaMemcpy(db.keep, &n, 4, cudaMemcpyHostToDevice);
    const double dus = time_us(s, 3, [&] {
        for (int t = 0; t < TMAX; t += MT) dec_window(net, db, t, MT, s);
    });
    cuda_ok("gdn timing");
    std::printf("  %2d/%2d heads, T=%d: gdn_recurrence_bf16 %7.1f us (%5.1f us per 128 rows, %4.0f GB/s of its inputs and "
                "outputs)   decode windows %8.1f us (%.1fx)\n",
                g.hk, g.hv, TMAX, us, us * 128 / TMAX, bytes / us * 1e-3, dus, dus / us);
    cudaStreamDestroy(s);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    test_geometry({16, 32});
    test_geometry({8, 16});
    test_gates();
    std::printf("gdn prompt timing:\n");
    bench({16, 32});
    bench({8, 16});
    std::printf("gdn_prompt_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
