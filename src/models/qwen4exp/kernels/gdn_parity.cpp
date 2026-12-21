// src/models/qwen4exp/kernels/gdn_parity.cpp - the Gated DeltaNet decode window and its commit against a plain CPU
// reference (double accumulation) at the model's geometry: the conv (kernel 4) and SiLU, the q/k L2 norm, the alpha/beta
// gates, the delta-rule recurrence and the gated RMS norm with its q8_1 blocks, over windows of 1 to 8 rows whose
// accepted rows the commit replays into the state the next window starts from.  The scheduled commits (claimed items,
// the finisher, the lazy layers, layers written in place) against the plain one, bit for bit; a one-row window that
// writes its state in place, then the conv-only commit, against the window and the replay, bit for bit; a row's outputs
// against the same row in windows of other widths, bit for bit; then the kernels timed.  Exit 77 without a GPU.
#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/models/qwen4exp/kernels/gdn_window.hpp"
#include "granite/models/qwen4exp/kernels/gdn_commit.hpp"
#include "granite/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;
namespace qm = granite::models::qwen4exp;

namespace {

constexpr int N = qm::kA3b.embd;
constexpr int HK = qm::kGdnKeyHeads;
constexpr int HV = qm::kA3b.gdn_v;
constexpr int S = qm::kGdnHeadDim;
constexpr int C = qm::kA3b.conv();
constexpr int ZV = qm::kA3b.value();
constexpr int MT = qk::kDecMaxT;
constexpr float EPS = 1e-6f;
constexpr size_t SS = (size_t) S * HV * S;    // floats of one layer's recurrent state
constexpr size_t SST = SS + (size_t) C * 3;   // ... and its conv history
constexpr size_t Q8ROW = (size_t) ZV / 32 * 36;   // q8_1 bytes of one row's output

std::mt19937 rng(41);
int failures = 0;

std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 16);
    cudaMemset(p, 0, n * sizeof(T) + 16);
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
    std::printf("%-34s FAIL (%s)\n", what, cudaGetErrorString(e));
    ++failures;
    return false;
}

// ---- checks accumulated over every window and layer --------------------------------------------------------------------

struct Err {
    double max_abs = 0, max_ref = 0;
    bool finite = true;   // std::max drops a NaN difference, so every value is checked on its own
    void add(const float* got, const double* ref, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            finite = finite && std::isfinite(got[i]) && std::isfinite(ref[i]);
            max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
            max_ref = std::max(max_ref, std::fabs(ref[i]));
        }
    }
};
void report(const char* what, const Err& e, double tol) {
    const double rel = e.max_abs / std::max(e.max_ref, 1e-30);
    const bool ok = rel <= tol && e.finite && std::isfinite(e.max_abs);
    std::printf("%-34s max abs %.3e  max rel %.3e  %s\n", what, e.max_abs, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}
struct Same {
    bool ok = true;
    int cases = 0;
    void add(const void* a, const void* b, size_t bytes) {
        ok = ok && std::memcmp(a, b, bytes) == 0;
        ++cases;
    }
};
void report(const char* what, const Same& s) {
    std::printf("%-34s %s (%d cases)\n", what, s.ok && s.cases > 0 ? "bitwise" : "FAIL", s.cases);
    failures += !(s.ok && s.cases > 0);
}
void check(const char* what, bool ok) {
    std::printf("%-34s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}

// The q8_1 blocks against a CPU rounding of the kernel's own fp32 values: scale and codes exact, but for a scale or a
// code one off where the exact quotient lies at a rounding boundary (the kernel divides approximately); the sum to 1e-3.
struct Q8 {
    bool ok = true;
    size_t blocks = 0, ties = 0;
    void add(const uint8_t* q, const float* x, size_t nb) {
        for (size_t b = 0; b < nb; ++b, ++blocks) {
            const float* v = x + b * 32;
            float amax = 0.f;
            double sum = 0;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::fabs(v[i]));
                sum += v[i];
            }
            const float d = amax / 127.0f;
            uint16_t dh, sh;
            std::memcpy(&dh, q + b * 36, 2);
            std::memcpy(&sh, q + b * 36 + 2, 2);
            const uint16_t dr = bk::f16_from_f32(d);
            if (dh != dr) {
                const double mid = 0.5 * ((double) bk::f32_from_f16(dh) + bk::f32_from_f16(dr));
                const bool tie = std::abs((int) dh - (int) dr) == 1 && std::fabs(d - mid) <= 1e-6 * d;
                ok = ok && tie;
                ties += tie;
            }
            ok = ok && std::fabs(bk::f32_from_f16(sh) - sum) <= 1e-3 * std::max(1.0, std::fabs(sum));
            for (int i = 0; i < 32; ++i) {
                const float t = v[i] / d;
                const float r = amax == 0.f ? 0.f : std::max(-127.f, std::min(127.f, std::round(t)));
                const int got = (int8_t) q[b * 36 + 4 + i];
                if (got == (int) r) continue;
                const bool tie = std::abs(got - (int) r) == 1 && std::fabs(std::fabs(t - std::trunc(t)) - 0.5f) < 2e-4f;
                ok = ok && tie;
                ties += tie;
            }
        }
    }
};
void report(const char* what, const Q8& q) {
    std::printf("%-34s %s (%zu blocks, %zu at a rounding tie)\n", what, q.ok ? "ok" : "FAIL", q.blocks, q.ties);
    failures += !q.ok;
}

// ---- the layers ---------------------------------------------------------------------------------------------------------

struct Consts {                              // one layer's constants
    std::vector<float> conv_w, dt, ssm_a, gamma;   // [C][4], [HV], [HV], [S]
    std::vector<uint16_t> wa, wb;            // bf16 [HV][N]
};
Consts make_consts() {
    Consts k;
    k.conv_w = randn((size_t) C * 4, 0.5f);
    k.dt = randn(HV);
    k.ssm_a = randn(HV);
    for (auto& v : k.ssm_a) v = -std::exp(v);
    k.gamma = randn(S, 0.1f, 1.0f);
    for (auto* w : {&k.wa, &k.wb}) {
        const std::vector<float> f = randn((size_t) HV * N, 0.03f);
        w->resize(f.size());
        for (size_t i = 0; i < f.size(); ++i) (*w)[i] = bk::bf16_from_f32(f[i]);
    }
    return k;
}
std::vector<float> make_state(int L) {   // the state ~ 0.1, the conv history ~ 1
    std::vector<float> st((size_t) L * SST);
    for (int l = 0; l < L; ++l) {
        const std::vector<float> s = randn(SS, 0.1f), h = randn((size_t) C * 3);
        std::copy(s.begin(), s.end(), st.begin() + l * SST);
        std::copy(h.begin(), h.end(), st.begin() + l * SST + SS);
    }
    return st;
}

struct Rows {                                // a window's inputs: the raw projections, the block input, the gate input
    std::vector<float> qkv, x, z;            // [T][C], [T][N], [T][ZV]
};
Rows make_rows(int T) { return {randn((size_t) T * C), randn((size_t) T * N), randn((size_t) T * ZV)}; }

struct Out {                                 // a window's outputs
    std::vector<double> h, gate, beta, o, y;
};

// The window of T rows from `st` (one layer, the device layout, in double), as the kernels compute it; `st` is then the
// state and conv history after the first `keep` rows (0: unchanged), as the commit leaves them.
Out ref_window(const Consts& k, std::vector<double>& st, const Rows& in, int T, int keep) {
    Out r;
    r.h.assign((size_t) T * C, 0);
    r.gate.assign((size_t) T * HV, 0);
    r.beta.assign((size_t) T * HV, 0);
    r.o.assign((size_t) T * ZV, 0);
    r.y.assign((size_t) T * ZV, 0);
    const double* hist = st.data() + SS;
    auto seq = [&](int c, int p) { return p < 3 ? hist[c * 3 + p] : (double) in.qkv[(size_t) (p - 3) * C + c]; };
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c) {
            double pre = 0;
            for (int j = 0; j < 4; ++j) pre += seq(c, t + j) * k.conv_w[c * 4 + j];
            r.h[(size_t) t * C + c] = pre / (1.0 + std::exp(-pre));
        }
    for (int t = 0; t < T; ++t)
        for (int part = 0; part < 2; ++part)
            for (int kh = 0; kh < HK; ++kh) {
                double* v = &r.h[(size_t) t * C + part * HK * S + kh * S];
                double ss = 0;
                for (int i = 0; i < S; ++i) ss += v[i] * v[i];
                const double sc = 1.0 / std::sqrt(ss + EPS);
                for (int i = 0; i < S; ++i) v[i] *= sc;
            }
    for (int t = 0; t < T; ++t)
        for (int hv = 0; hv < HV; ++hv) {
            double u = 0, w = 0;
            for (int i = 0; i < N; ++i) {
                const double xi = in.x[(size_t) t * N + i];
                u += (double) bk::f32_from_bf16(k.wa[(size_t) hv * N + i]) * xi;
                w += (double) bk::f32_from_bf16(k.wb[(size_t) hv * N + i]) * xi;
            }
            const double g = u + k.dt[hv];
            r.gate[(size_t) t * HV + hv] = (g > 20 ? g : std::log1p(std::exp(g))) * k.ssm_a[hv];
            r.beta[(size_t) t * HV + hv] = 1.0 / (1.0 + std::exp(-w));
        }
    std::vector<double> run(st.begin(), st.begin() + SS), kv(S), delta(S), o(S);
    for (int t = 0; t < T; ++t) {
        for (int hv = 0; hv < HV; ++hv) {
            const int kh = hv % HK;
            const double* q = &r.h[(size_t) t * C + kh * S];
            const double* kk = &r.h[(size_t) t * C + HK * S + kh * S];
            const double* v = &r.h[(size_t) t * C + 2 * HK * S + hv * S];
            const double decay = std::exp(r.gate[(size_t) t * HV + hv]), b = r.beta[(size_t) t * HV + hv];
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
            for (int j = 0; j < S; ++j) r.o[(size_t) t * ZV + hv * S + j] = o[j] / std::sqrt((double) S);
        }
        if (t + 1 == keep) {
            std::copy(run.begin(), run.end(), st.begin());
            std::vector<double> nh((size_t) C * 3);
            for (int c = 0; c < C; ++c)
                for (int j = 0; j < 3; ++j) nh[(size_t) c * 3 + j] = seq(c, keep + j);
            std::copy(nh.begin(), nh.end(), st.begin() + SS);
        }
    }
    for (int t = 0; t < T; ++t)
        for (int hv = 0; hv < HV; ++hv) {
            const double* v = &r.o[(size_t) t * ZV + hv * S];
            double ss = 0;
            for (int j = 0; j < S; ++j) ss += v[j] * v[j];
            const double sc = 1.0 / std::sqrt(ss / S + EPS);
            for (int j = 0; j < S; ++j) {
                const double z = in.z[(size_t) t * ZV + hv * S + j];
                r.y[(size_t) t * ZV + hv * S + j] = v[j] * sc * k.gamma[j] / (1.0 + std::exp(-z));
            }
        }
    return r;
}

// ---- device buffers ----------------------------------------------------------------------------------------------------

struct Outs {   // per layer: MT rows of each output
    float *h, *gate, *beta, *o, *y, *gates;
    uint8_t* yq;
    explicit Outs(int L)
        : h(zeros<float>((size_t) L * MT * C)), gate(zeros<float>((size_t) L * MT * HV)),
          beta(zeros<float>((size_t) L * MT * HV)), o(zeros<float>((size_t) L * MT * ZV)),
          y(zeros<float>((size_t) L * MT * ZV)), gates(zeros<float>((size_t) L * 2 * MT * HV)),
          yq(zeros<uint8_t>((size_t) L * MT * Q8ROW)) {}
    void poison(int L) const {   // NaN everywhere, so a row a kernel did not write fails
        cudaMemset(h, 0xff, (size_t) L * MT * C * 4);
        cudaMemset(gate, 0xff, (size_t) L * MT * HV * 4);
        cudaMemset(beta, 0xff, (size_t) L * MT * HV * 4);
        cudaMemset(o, 0xff, (size_t) L * MT * ZV * 4);
        cudaMemset(y, 0xff, (size_t) L * MT * ZV * 4);
        cudaMemset(gates, 0xff, (size_t) L * 2 * MT * HV * 4);
        cudaMemset(yq, 0xff, (size_t) L * MT * Q8ROW);
    }
    void release() const {
        for (void* p : {(void*) h, (void*) gate, (void*) beta, (void*) o, (void*) y, (void*) gates, (void*) yq}) cudaFree(p);
    }
};
struct HostOuts {   // the first T rows of every layer, downloaded
    std::vector<float> h, gate, beta, o, y, gates;
    std::vector<uint8_t> yq;
    HostOuts(const Outs& d, int L)
        : h(host(d.h, (size_t) L * MT * C)), gate(host(d.gate, (size_t) L * MT * HV)),
          beta(host(d.beta, (size_t) L * MT * HV)), o(host(d.o, (size_t) L * MT * ZV)),
          y(host(d.y, (size_t) L * MT * ZV)), gates(host(d.gates, (size_t) L * 2 * MT * HV)),
          yq(host(d.yq, (size_t) L * MT * Q8ROW)) {}
};

struct Net {   // L layers' constants and window inputs (MT rows each)
    int L;
    float *st, *cw, *dt, *sa, *gamma, *qkv, *x, *z;
    uint16_t *wa, *wb;
    int32_t* keep;
    Net(int layers, const std::vector<Consts>& ks)
        : L(layers), st(zeros<float>((size_t) layers * SST)), cw(zeros<float>((size_t) layers * C * 4)),
          dt(zeros<float>((size_t) layers * HV)), sa(zeros<float>((size_t) layers * HV)),
          gamma(zeros<float>((size_t) layers * S)), qkv(zeros<float>((size_t) layers * MT * C)),
          x(zeros<float>((size_t) layers * MT * N)), z(zeros<float>((size_t) layers * MT * ZV)),
          wa(zeros<uint16_t>((size_t) layers * HV * N)), wb(zeros<uint16_t>((size_t) layers * HV * N)),
          keep(zeros<int32_t>(1)) {
        for (int l = 0; l < layers; ++l) {
            put(cw, ks[l].conv_w, (size_t) l * C * 4);
            put(dt, ks[l].dt, (size_t) l * HV);
            put(sa, ks[l].ssm_a, (size_t) l * HV);
            put(gamma, ks[l].gamma, (size_t) l * S);
            put(wa, ks[l].wa, (size_t) l * HV * N);
            put(wb, ks[l].wb, (size_t) l * HV * N);
        }
    }
    void put_rows(int l, const Rows& r) const {
        put(qkv, r.qkv, (size_t) l * MT * C);
        put(x, r.x, (size_t) l * MT * N);
        put(z, r.z, (size_t) l * MT * ZV);
    }
    // layer l's window over its input rows [row0, ...) from `state` (null: the net's), into `out`'s rows [0, ...)
    qk::DecRecArgs args(int l, const Outs& out, int row0 = 0, const float* state = nullptr) const {
        qk::DecRecArgs a;
        a.state = (state ? state : st) + (size_t) l * SST;
        a.qkv = qkv + ((size_t) l * MT + row0) * C;
        a.conv_w = cw + (size_t) l * C * 4;
        a.x = x + ((size_t) l * MT + row0) * N;
        a.w_alpha = wa + (size_t) l * HV * N;
        a.w_beta = wb + (size_t) l * HV * N;
        a.dt = dt + (size_t) l * HV;
        a.ssm_a = sa + (size_t) l * HV;
        a.z = z + ((size_t) l * MT + row0) * ZV;
        a.gamma = gamma + (size_t) l * S;
        a.h = out.h + (size_t) l * MT * C;
        a.gate = out.gate + (size_t) l * MT * HV;
        a.beta = out.beta + (size_t) l * MT * HV;
        a.o = out.o + (size_t) l * MT * ZV;
        a.y = out.y + (size_t) l * MT * ZV;
        a.yq = out.yq + (size_t) l * MT * Q8ROW;
        a.C = C;
        a.n_embd = N;
        a.h_k = HK;
        a.h_v = HV;
        a.eps = EPS;
        return a;
    }
    void window(const Outs& out, int T, cudaStream_t s, int row0 = 0, const float* state = nullptr) const {
        for (int l = 0; l < L; ++l) {
            const qk::DecRecArgs a = args(l, out, row0, state);
            qk::dec_gdn_rec_split(a, T, s);
            qk::dec_gdn_rec_norm(a, T, s);
            qk::dec_gdn_gates(a, T, out.gates + (size_t) l * 2 * MT * HV, s);
        }
    }
    // the commit of every layer of `state` from `out`'s window rows
    qk::GdnCommitLayers commit(const Outs& out, float* state, const int32_t* in_place = nullptr) const {
        qk::GdnCommitLayers c;
        c.state = state;
        c.h = out.h;
        c.qkv = qkv;
        c.gate = out.gate;
        c.beta = out.beta;
        c.state_stride = SST;
        c.h_stride = (size_t) MT * C;
        c.gb_stride = (size_t) MT * HV;
        c.C = C;
        c.h_k = HK;
        c.h_v = HV;
        c.n_layers = L;
        c.n_keep = keep;
        c.in_place = in_place;
        return c;
    }
    void set_keep(int n) const { cudaMemcpy(keep, &n, 4, cudaMemcpyHostToDevice); }
    void release() const {
        for (void* p : {(void*) st, (void*) cw, (void*) dt, (void*) sa, (void*) gamma, (void*) qkv, (void*) x, (void*) z,
                        (void*) wa, (void*) wb, (void*) keep})
            cudaFree(p);
    }
};

struct Sched {   // the scheduled commit's control words
    qk::CommitCtl* ctl = zeros<qk::CommitCtl>(1);
    int32_t* epoch_d = zeros<int32_t>(1);
    uint32_t* begun = zeros<uint32_t>(1);
    uint32_t* stop = zeros<uint32_t>(1);
    unsigned long long* abort = zeros<unsigned long long>(1);
    int epoch = 0;
    Sched() { qk::gdn_commit_lazy_none(ctl); }
    void begin(cudaStream_t s) {
        ++epoch;
        cudaMemcpy(epoch_d, &epoch, 4, cudaMemcpyHostToDevice);
        qk::gdn_commit_begin(ctl, epoch_d, begun, s);
    }
    void set_stop(uint32_t v) const { cudaMemcpy(stop, &v, 4, cudaMemcpyHostToDevice); }
    bool clean() const { return host(abort, 1)[0] == 0 && host(begun, 1)[0] == (uint32_t) epoch; }
    void release() const {
        for (void* p : {(void*) ctl, (void*) epoch_d, (void*) begun, (void*) stop, (void*) abort}) cudaFree(p);
    }
};

std::vector<double> to_double(const float* p, size_t n) { return std::vector<double>(p, p + n); }

// ---- windows with the state carried by the commit ----------------------------------------------------------------------

// Two layers over a run of windows of widths 1..8, each keeping a random number of rows.  Every output against the
// reference from the state the window read; the state the window left untouched; the commit (by one of four schedules,
// in turn) against the plain commit bit for bit and against the reference; the state after the run against a reference
// that carried its own state through every window.
void test_windows() {
    constexpr int L = 2;
    std::vector<Consts> ks(L);
    for (auto& k : ks) k = make_consts();
    const Net net(L, ks);
    Outs out(L);
    Sched sc;
    const std::vector<float> st0 = make_state(L);
    put(net.st, st0);
    float* plain = zeros<float>((size_t) L * SST);
    std::vector<std::vector<double>> carried(L);
    for (int l = 0; l < L; ++l) carried[l] = to_double(st0.data() + l * SST, SST);
    cudaStream_t s1, s2;
    cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
    cudaEvent_t ev;
    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);

    Err e_h, e_gate, e_beta, e_o, e_y, e_commit, e_carried;
    Same untouched, gates_same, sched[4], lazy_first, finish_again;
    Q8 q8;
    bool clean = true;
    const char* sched_name[4] = {"  commit, plain (again)", "  commit, claimed items", "  commit, finisher beside it",
                                 "  commit, lazy layers"};
    const int widths[] = {8, 3, 1, 5, 8, 2, 7, 4, 6, 1, 8, 3};
    int n_win = 0;
    for (const int T : widths) {
        const int keep = 1 + (int) (rng() % T), v = n_win++ % 4;
        std::vector<Rows> rows(L);
        for (int l = 0; l < L; ++l) {
            rows[l] = make_rows(T);
            net.put_rows(l, rows[l]);
        }
        out.poison(L);
        const std::vector<float> before = host(net.st, (size_t) L * SST);
        net.window(out, T, s1);
        if (!cuda_ok("gdn window")) return;
        const HostOuts g(out, L);
        untouched.add(before.data(), host(net.st, (size_t) L * SST).data(), (size_t) L * SST * 4);
        std::vector<std::vector<double>> after(L);
        for (int l = 0; l < L; ++l) {
            after[l] = to_double(before.data() + l * SST, SST);
            const Out r = ref_window(ks[l], after[l], rows[l], T, keep);
            e_h.add(&g.h[(size_t) l * MT * C], r.h.data(), (size_t) T * C);
            e_gate.add(&g.gate[(size_t) l * MT * HV], r.gate.data(), (size_t) T * HV);
            e_beta.add(&g.beta[(size_t) l * MT * HV], r.beta.data(), (size_t) T * HV);
            e_o.add(&g.o[(size_t) l * MT * ZV], r.o.data(), (size_t) T * ZV);
            e_y.add(&g.y[(size_t) l * MT * ZV], r.y.data(), (size_t) T * ZV);
            q8.add(&g.yq[(size_t) l * MT * Q8ROW], &g.y[(size_t) l * MT * ZV], (size_t) T * ZV / 32);
            const float* gl = &g.gates[(size_t) l * 2 * MT * HV];   // dec_gdn_gates: alpha [T][HV], then beta
            gates_same.add(gl, &g.gate[(size_t) l * MT * HV], (size_t) T * HV * 4);
            gates_same.add(gl + (size_t) T * HV, &g.beta[(size_t) l * MT * HV], (size_t) T * HV * 4);
            ref_window(ks[l], carried[l], rows[l], T, keep);
        }

        net.set_keep(keep);
        cudaMemcpy(plain, net.st, (size_t) L * SST * 4, cudaMemcpyDeviceToDevice);
        qk::gdn_commit_layers(net.commit(out, plain), s1);
        const qk::GdnCommitLayers ca = net.commit(out, net.st);
        if (v == 0) {
            qk::gdn_commit_layers(ca, s1);
        } else if (v == 1) {
            sc.begin(s1);
            qk::gdn_commit_layers_dyn(ca, sc.ctl, s1);
        } else if (v == 2) {   // the finisher's blocks take most items, the commit kernel's one block the rest
            sc.begin(s1);
            cudaEventRecord(ev, s1);
            cudaStreamWaitEvent(s2, ev, 0);
            qk::gdn_commit_finish(ca, sc.ctl, sc.abort, s2, 8);
            qk::gdn_commit_layers_dyn(ca, sc.ctl, s1, 1);
            if (!cuda_ok("gdn commit finisher")) return;
            const std::vector<float> done = host(net.st, (size_t) L * SST);
            qk::gdn_commit_finish(ca, sc.ctl, sc.abort, s1, 8);   // the epoch is finished: a no-op
            if (!cuda_ok("gdn commit finisher")) return;
            finish_again.add(done.data(), host(net.st, (size_t) L * SST).data(), (size_t) L * SST * 4);
            clean = clean && sc.clean();
        } else {   // the first layer owed, the stop word set; then the rest while it is not
            sc.begin(s1);
            sc.set_stop(5);
            qk::gdn_commit_lazy(ca, sc.ctl, 1, sc.stop, 5, s1, 4);
            if (!cuda_ok("gdn commit lazy")) return;
            lazy_first.add(host(net.st, SST).data(), host(plain, SST).data(), SST * 4);
            sc.set_stop(0);
            qk::gdn_commit_lazy(ca, sc.ctl, 0, sc.stop, 5, s1, 4);
            clean = clean && sc.clean();
        }
        if (!cuda_ok("gdn commit")) return;
        const std::vector<float> got = host(net.st, (size_t) L * SST), want = host(plain, (size_t) L * SST);
        sched[v].add(got.data(), want.data(), (size_t) L * SST * 4);
        for (int l = 0; l < L; ++l) e_commit.add(&want[(size_t) l * SST], after[l].data(), SST);
    }
    const std::vector<float> fin = host(net.st, (size_t) L * SST);
    for (int l = 0; l < L; ++l) e_carried.add(&fin[(size_t) l * SST], carried[l].data(), SST);

    std::printf("gdn window, %d windows of 1..8 rows, 2 layers:\n", n_win);
    report("  conv + SiLU + q/k L2 (h)", e_h, 1e-5);
    report("  alpha (log decay)", e_gate, 1e-5);
    report("  beta", e_beta, 1e-5);
    report("  recurrence output (o)", e_o, 1e-4);
    report("  gated RMS norm (y)", e_y, 1e-4);
    report("  its q8_1 blocks", q8);
    report("  dec_gdn_gates = the window's gates", gates_same);
    report("  the state untouched by the window", untouched);
    report("  commit (state after n_keep rows)", e_commit, 1e-5);
    for (int v = 0; v < 4; ++v) report(sched_name[v], sched[v]);
    report("  lazy: the owed layer first", lazy_first);
    report("  finisher of a finished epoch", finish_again);
    check("  no wait gave up, begun published", clean);
    report("  state carried through the run", e_carried, 1e-4);

    cudaEventDestroy(ev);
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);
    cudaFree(plain);
    sc.release();
    out.release();
    net.release();
}

// ---- width invariance --------------------------------------------------------------------------------------------------

// Row r's outputs in an 8-row window against (1) the same row in windows of 1..7 rows from the same state and (2) the row
// run in windows of 1 and 8 - r rows from the state the commit leaves after rows 0..r-1: every output, bit for bit.
void test_width() {
    const std::vector<Consts> ks{make_consts()};
    const Net net(1, ks);
    const Outs a(1), b(1);
    put(net.st, make_state(1));
    net.put_rows(0, make_rows(MT));
    float* work = zeros<float>(SST);
    cudaStream_t s = nullptr;
    net.window(a, MT, s);
    if (!cuda_ok("gdn width")) return;
    const HostOuts ref(a, 1);
    // rows [0, n) of b against rows [r0, r0 + n) of the 8-row window
    auto compare = [&](Same& same, int r0, int n) {
        const HostOuts g(b, 1);
        same.add(&g.h[0], &ref.h[(size_t) r0 * C], (size_t) n * C * 4);
        same.add(&g.gate[0], &ref.gate[(size_t) r0 * HV], (size_t) n * HV * 4);
        same.add(&g.beta[0], &ref.beta[(size_t) r0 * HV], (size_t) n * HV * 4);
        same.add(&g.o[0], &ref.o[(size_t) r0 * ZV], (size_t) n * ZV * 4);
        same.add(&g.y[0], &ref.y[(size_t) r0 * ZV], (size_t) n * ZV * 4);
        same.add(&g.yq[0], &ref.yq[(size_t) r0 * Q8ROW], (size_t) n * Q8ROW);
    };
    Same w_prefix, w_one, w_rest;
    for (int t = 1; t < MT; ++t) {
        b.poison(1);
        net.window(b, t, s);
        if (!cuda_ok("gdn width")) return;
        compare(w_prefix, 0, t);
    }
    for (int r = 1; r < MT; ++r) {
        cudaMemcpy(work, net.st, SST * 4, cudaMemcpyDeviceToDevice);
        net.set_keep(r);
        qk::gdn_commit_layers(net.commit(a, work), s);
        b.poison(1);
        net.window(b, 1, s, r, work);
        if (!cuda_ok("gdn width")) return;
        compare(w_one, r, 1);
        b.poison(1);
        net.window(b, MT - r, s, r, work);
        if (!cuda_ok("gdn width")) return;
        compare(w_rest, r, MT - r);
    }
    std::printf("gdn window width invariance (every output of a row):\n");
    report("  rows of 1..7-row windows", w_prefix);
    report("  row r alone after r committed", w_one);
    report("  rows r..7 after r committed", w_rest);
    cudaFree(work);
    b.release();
    a.release();
    net.release();
}

// dec_gdn_gates over more rows than a window: against the reference, and its first rows against a narrower call.
void test_gates_batch() {
    constexpr int R = 37;
    const Consts k = make_consts();
    const std::vector<Consts> ks{k};
    const Net net(1, ks);
    const std::vector<float> x = randn((size_t) R * N);
    float* dx = zeros<float>((size_t) R * N);
    put(dx, x);
    float* g37 = zeros<float>((size_t) 2 * R * HV);
    float* g5 = zeros<float>((size_t) 2 * 5 * HV);
    const Outs o(1);
    qk::DecRecArgs a = net.args(0, o);
    a.x = dx;
    qk::dec_gdn_gates(a, R, g37, nullptr);
    qk::dec_gdn_gates(a, 5, g5, nullptr);
    if (!cuda_ok("dec_gdn_gates")) return;
    const std::vector<float> got = host(g37, (size_t) 2 * R * HV), five = host(g5, (size_t) 2 * 5 * HV);
    std::vector<double> ref((size_t) 2 * R * HV);
    for (int t = 0; t < R; ++t)
        for (int hv = 0; hv < HV; ++hv) {
            double u = 0, w = 0;
            for (int i = 0; i < N; ++i) {
                u += (double) bk::f32_from_bf16(k.wa[(size_t) hv * N + i]) * x[(size_t) t * N + i];
                w += (double) bk::f32_from_bf16(k.wb[(size_t) hv * N + i]) * x[(size_t) t * N + i];
            }
            const double g = u + k.dt[hv];
            ref[(size_t) t * HV + hv] = (g > 20 ? g : std::log1p(std::exp(g))) * k.ssm_a[hv];
            ref[((size_t) R + t) * HV + hv] = 1.0 / (1.0 + std::exp(-w));
        }
    Err ea, eb;
    ea.add(got.data(), ref.data(), (size_t) R * HV);
    eb.add(got.data() + (size_t) R * HV, ref.data() + (size_t) R * HV, (size_t) R * HV);
    Same same;
    same.add(got.data(), five.data(), (size_t) 5 * HV * 4);
    same.add(got.data() + (size_t) R * HV, five.data() + (size_t) 5 * HV, (size_t) 5 * HV * 4);
    std::printf("dec_gdn_gates, %d rows:\n", R);
    report("  alpha", ea, 1e-5);
    report("  beta", eb, 1e-5);
    report("  rows 0..4 = a 5-row call", same);
    cudaFree(dx);
    cudaFree(g37);
    cudaFree(g5);
    o.release();
    net.release();
}

// Layers whose windows wrote them in place: their items pass, in every schedule.
void test_in_place() {
    constexpr int L = 2;
    std::vector<Consts> ks(L);
    for (auto& k : ks) k = make_consts();
    const Net net(L, ks);
    const Outs out(L);
    Sched sc;
    put(net.st, make_state(L));
    for (int l = 0; l < L; ++l) net.put_rows(l, make_rows(4));
    net.window(out, 4, nullptr);
    net.set_keep(3);
    float* plain = zeros<float>((size_t) L * SST);
    float* work = zeros<float>((size_t) L * SST);
    int32_t* ip = zeros<int32_t>(L);
    cudaMemcpy(plain, net.st, (size_t) L * SST * 4, cudaMemcpyDeviceToDevice);
    qk::gdn_commit_layers(net.commit(out, plain), nullptr);
    if (!cuda_ok("gdn in place")) return;
    const std::vector<float> pre = host(net.st, (size_t) L * SST), done = host(plain, (size_t) L * SST);
    Same same;
    // which: layer l's word; expect: per layer, committed (1) or untouched (0)
    auto run = [&](std::vector<int32_t> which, int how) {
        put(ip, which);
        cudaMemcpy(work, net.st, (size_t) L * SST * 4, cudaMemcpyDeviceToDevice);
        const qk::GdnCommitLayers ca = net.commit(out, work, ip);
        sc.begin(nullptr);
        if (how == 0) qk::gdn_commit_layers_dyn(ca, sc.ctl, nullptr);
        if (how == 1) {
            qk::gdn_commit_layers_dyn(ca, sc.ctl, nullptr, 1);
            qk::gdn_commit_finish(ca, sc.ctl, sc.abort, nullptr, 8);
        }
        if (how == 2) qk::gdn_commit_lazy(ca, sc.ctl, L, nullptr, 0, nullptr, 4);
        if (!cuda_ok("gdn in place")) return;
        const std::vector<float> got = host(work, (size_t) L * SST);
        for (int l = 0; l < L; ++l)
            same.add(&got[(size_t) l * SST], &(which[l] ? pre : done)[(size_t) l * SST], SST * 4);
    };
    for (int how = 0; how < 3; ++how) {
        run({1, 0}, how);
        run({0, 1}, how);
        run({1, 1}, how);
    }
    std::printf("gdn commit, layers written in place:\n");
    report("  their items pass (3 schedules)", same);
    check("  no wait gave up", sc.clean());
    cudaFree(plain);
    cudaFree(work);
    cudaFree(ip);
    sc.release();
    out.release();
    net.release();
}

// A one-row window with single_in_place, then the conv-only commit: its outputs, and the state and conv history after
// it, against the plain window and the replay, over a run of rows (each window starting from the last one's state).
void test_single_in_place() {
    constexpr int L = 2, steps = 6;
    std::vector<Consts> ks(L);
    for (auto& k : ks) k = make_consts();
    const Net net(L, ks);
    const Outs plain_out(L), own_out(L);
    put(net.st, make_state(L));
    float* own = zeros<float>((size_t) L * SST);
    cudaMemcpy(own, net.st, (size_t) L * SST * 4, cudaMemcpyDeviceToDevice);
    net.set_keep(1);
    Same outs, state;
    for (int step = 0; step < steps; ++step) {
        for (int l = 0; l < L; ++l) net.put_rows(l, make_rows(1));
        plain_out.poison(L);
        own_out.poison(L);
        net.window(plain_out, 1, nullptr);
        qk::gdn_commit_layers(net.commit(plain_out, net.st), nullptr);
        for (int l = 0; l < L; ++l) {
            qk::DecRecArgs a = net.args(l, own_out, 0, own);
            a.single_in_place = true;
            qk::dec_gdn_rec_split(a, 1, nullptr);
            qk::dec_gdn_rec_norm(a, 1, nullptr);
        }
        qk::GdnCommitLayers c = net.commit(own_out, own);
        c.conv_only = 1;
        qk::gdn_commit_layers(c, nullptr);
        if (!cuda_ok("gdn single in place")) return;
        const HostOuts a(plain_out, L), b(own_out, L);
        for (int l = 0; l < L; ++l) {
            outs.add(&b.o[(size_t) l * MT * ZV], &a.o[(size_t) l * MT * ZV], (size_t) ZV * 4);
            outs.add(&b.yq[(size_t) l * MT * Q8ROW], &a.yq[(size_t) l * MT * Q8ROW], Q8ROW);
        }
        const std::vector<float> want = host(net.st, (size_t) L * SST), got = host(own, (size_t) L * SST);
        state.add(got.data(), want.data(), (size_t) L * SST * 4);
    }
    std::printf("gdn one-row window written in place, then the conv-only commit (%d rows):\n", steps);
    report("  outputs as the plain window's", outs);
    report("  state and conv history as the replay's", state);
    cudaFree(own);
    plain_out.release();
    own_out.release();
    net.release();
}

// ---- timing ------------------------------------------------------------------------------------------------------------

// microseconds a call over `n` calls after a warm-up, the calls cycling `layers` layers' buffers
double time_us(cudaStream_t s, int n, const std::function<void(int)>& f) {
    f(0);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, s);
    for (int i = 0; i < n; ++i) f(i);
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 1000.0 * ms / n;
}

// Eight layers' buffers (more than the L2 holds), cycled: the window's two kernels at 1, 4 and 8 rows (and one row
// written in place), the gates alone, and the commit of eight layers (the replay, and the conv history alone).
void bench() {
    constexpr int L = 8, n = 400;
    std::vector<Consts> ks(L);
    for (auto& k : ks) k = make_consts();
    const Net net(L, ks);
    const Outs out(L);
    put(net.st, make_state(L));
    for (int l = 0; l < L; ++l) net.put_rows(l, make_rows(MT));
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    // bytes a window reads once whatever its width: state, conv history and weights, alpha/beta rows
    const double fixed = (double) SST * 4 + (double) C * 16 + 2.0 * HV * N * 2;
    std::printf("gdn timing (%d layers cycled):\n", L);
    for (const int T : {1, 4, 8}) {
        const double split = time_us(s, n, [&](int i) { qk::dec_gdn_rec_split(net.args(i % L, out), T, s); });
        const double norm = time_us(s, n, [&](int i) { qk::dec_gdn_rec_norm(net.args(i % L, out), T, s); });
        std::printf("  T=%d  dec_gdn_rec_split %6.2f us (%4.0f GB/s of state and weights)  dec_gdn_rec_norm %5.2f us\n", T,
                    split, fixed / split * 1e-3, norm);
    }
    const double own = time_us(s, n, [&](int i) {
        qk::DecRecArgs a = net.args(i % L, out);
        a.single_in_place = true;
        qk::dec_gdn_rec_split(a, 1, s);
    });
    std::printf("  T=1  dec_gdn_rec_split in place %6.2f us (%4.0f GB/s of state and weights, the state written back too)\n", own,
                (fixed + (double) SS * 4) / own * 1e-3);
    const double gates = time_us(s, n, [&](int i) {
        qk::dec_gdn_gates(net.args(i % L, out), MT, out.gates + (size_t) (i % L) * 2 * MT * HV, s);
    });
    std::printf("  T=8  dec_gdn_gates %6.2f us\n", gates);
    net.set_keep(MT);
    for (const int blocks : {32, 82, 164}) {
        const double us = time_us(s, 20, [&](int) { qk::gdn_commit_layers(net.commit(out, net.st), s, blocks); });
        std::printf("  gdn_commit_layers, 8 layers, 8 rows, %3d blocks: %6.2f us a layer (%4.0f GB/s of state)\n", blocks,
                    us / L, 2.0 * SS * 4 * L / us * 1e-3);
    }
    net.set_keep(1);
    qk::GdnCommitLayers conv = net.commit(out, net.st);
    conv.conv_only = 1;
    const double cus = time_us(s, 20, [&](int) { qk::gdn_commit_layers(conv, s, 164); });
    std::printf("  gdn_commit_layers conv_only, 8 layers, 1 row, 164 blocks: %5.2f us a layer\n", cus / L);
    cuda_ok("gdn timing");
    cudaStreamDestroy(s);
    out.release();
    net.release();
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    test_windows();
    test_width();
    test_gates_batch();
    test_in_place();
    test_single_in_place();
    bench();
    std::printf("qwen4exp_gdn_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
