// src/models/qwen4exp/kernels/hc_prompt_parity.cpp - the prompt chunk's hyper-connection read (hc_prompt.hpp) against
// the decode window's (hc_read.hpp) on the same rows: R' and the injections bit for bit (the same arithmetic), mixed to
// the FP32 order of the products' sums inside a segment, then FP16. With a write folded from bo, with the routed experts' combine
// (folded by the window read, given as bo to the prompt read), with the write's edit, and without a fold or injection
// (the head's read), over chunks of 1 to 4096 rows; a write in two cards' parts against the read of their sum, bit for
// bit, edited or not. Then timed against the decode windows. Exit 77 without a GPU.
#include "granite/kernels/bf16_bits.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/models/qwen4exp/kernels/hc_prompt.hpp"
#include "granite/models/qwen4exp/kernels/hc_read.hpp"
#include "granite/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace bk = granite::kernels;
namespace qm = granite::models::qwen4exp;

namespace {

constexpr int H = qm::kA3b.embd;
constexpr int S = qm::kHcStreams;
constexpr int D = H * S;
constexpr int LR = qm::kA3b.lr;
constexpr int K = 8;   // routed picks of the combine

std::mt19937 rng(11);
int failures = 0;

void check(const char* what, bool ok) {
    std::printf("  %-52s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}
std::vector<float> randn(size_t n, float s, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> T* dev(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T) + 256);
    return p;
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = dev<T>(h.size());
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class T> bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
std::vector<uint8_t> random_e4m3(size_t n) {
    std::uniform_int_distribution<int> d(0, 255);
    std::vector<uint8_t> v(n);
    for (auto& c : v) {
        do c = (uint8_t) d(rng);
        while ((c & 0x7F) == 0x7F);   // no NaN
    }
    return v;
}
std::vector<uint16_t> bf16_of(const std::vector<float>& f) {
    std::vector<uint16_t> h(f.size());
    for (size_t i = 0; i < f.size(); ++i) h[i] = bk::bf16_from_f32(f[i]);
    return h;
}

std::vector<uint16_t> f16_of(const std::vector<float>& f) {
    std::vector<uint16_t> h(f.size());
    for (size_t i = 0; i < f.size(); ++i) h[i] = bk::f16_from_f32(f[i]);
    return h;
}
std::vector<float> f32_of(const std::vector<uint16_t>& h) {
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i) f[i] = bk::f32_from_f16(h[i]);
    return f;
}
/// `n` values whose sums in pairs are FP16 values: multiples of 2^-8 below 2.
std::vector<float> grid(size_t n) {
    std::vector<float> v = randn(n, 0.5f);
    for (auto& x : v) x = std::nearbyint(std::clamp(x, -1.99f, 1.99f) * 256.f) / 256.f;
    return v;
}

struct Weights {
    float* norm;
    uint8_t *down, *up;
    uint16_t *down_s, *up_s, *inject;
    float* edit;   ///< a write's edit basis [H][2], scale kEditScale (orthonormality does not matter to bit equality)
};
constexpr float kEditScale = 1.5f;

Weights make_weights() {
    Weights w;
    w.norm = dev(randn(D, 0.1f, 1.f));
    w.down = dev(random_e4m3((size_t) LR * D));
    w.up = dev(random_e4m3((size_t) D * LR));
    // scales that put the dots in the gates' working range: the codes' values reach +-448
    w.down_s = dev(bf16_of(randn(LR, 2e-5f, 4e-5f)));
    w.up_s = dev(bf16_of(randn(D, 2e-5f, 4e-5f)));
    w.inject = dev(bf16_of(randn((size_t) S * D, 0.02f)));
    w.edit = dev(randn((size_t) H * 2, 1.f / std::sqrt((float) H)));
    return w;
}

enum class Fold { Bo, Combine, None, Edited };

struct Inputs {
    std::vector<float> R, bo, inj, parts, cw, shared;
};

Inputs make_inputs(int T) {
    Inputs in;
    in.R = randn((size_t) T * D, 1.f);
    in.bo = randn((size_t) T * H, 0.5f);
    in.inj = randn((size_t) T * S, 2.f);
    in.parts = randn((size_t) T * K * H, 0.5f);
    in.cw = randn((size_t) T * K, 0.3f, 0.2f);
    in.shared = randn((size_t) T * H, 0.3f);
    return in;
}

/// The experts' combine the way the read forms it (w0 p0, fma over the other picks, then the shared term).
std::vector<float> combine(const Inputs& in, int T) {
    std::vector<float> b((size_t) T * H);
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < H; ++d) {
            const float* p = in.parts.data() + (size_t) t * K * H + d;
            float v = p[0] * in.cw[(size_t) t * K];
            for (int j = 1; j < K; ++j) v = std::fmaf(p[(size_t) j * H], in.cw[(size_t) t * K + j], v);
            b[(size_t) t * H + d] = v + in.shared[(size_t) t * H + d];
        }
    return b;
}

struct Out {
    std::vector<float> R, inj, mixed;
};

struct Dev {
    float *R, *bo, *inj, *parts, *cw, *shared, *inj_out, *mixed;
    uint16_t *bo16, *mixed16;   // the prompt read's
};

Dev upload(const Inputs& in, int T) {
    Dev d;
    d.R = dev(in.R);
    d.bo = dev(in.bo);
    d.inj = dev(in.inj);
    d.parts = dev(in.parts);
    d.cw = dev(in.cw);
    d.shared = dev(in.shared);
    d.inj_out = dev<float>((size_t) T * S);
    d.mixed = dev<float>((size_t) T * H);
    d.bo16 = dev(f16_of(in.bo));
    d.mixed16 = dev<uint16_t>((size_t) T * H);
    return d;
}

void release(Dev& d) {
    for (float* p : {d.R, d.bo, d.inj, d.parts, d.cw, d.shared, d.inj_out, d.mixed}) cudaFree(p);
    for (uint16_t* p : {d.bo16, d.mixed16}) cudaFree(p);
}

qm::HcReadArgs window_args(const Weights& w, const Dev& d, int T, Fold f, void* scratch) {
    qm::HcReadArgs a;
    a.T = T;
    a.R = d.R;
    a.R_out = d.R;
    a.w_norm = w.norm;
    a.down_codes = w.down;
    a.down_scales = w.down_s;
    a.up_codes = w.up;
    a.up_scales = w.up_s;
    a.mixed = d.mixed;
    a.scratch = scratch;
    if (f != Fold::None) {
        a.w_inject = w.inject;
        a.inject_out = d.inj_out;
        a.apply = true;
        a.inj_prev = d.inj;
        if (f == Fold::Bo || f == Fold::Edited) {
            a.bo_prev = d.bo;
        } else {
            a.c_parts = d.parts;
            a.c_w = d.cw;
            a.c_shared = d.shared;
            a.c_k = K;
        }
        if (f == Fold::Edited) {
            a.edit = w.edit;
            a.edit_scale = kEditScale;
        }
    }
    return a;
}

/// hc_read over the T rows of `a`, eight at a time, on a zeroed scratch.
void read_windows(const qm::HcReadArgs& a, cudaStream_t st) {
    cudaMemsetAsync(a.scratch, 0, qm::hc_read_scratch_bytes(), st);
    qm::HcReadArgs r = a;
    for (int t = 0; t < a.T; t += qm::kHcReadRows, ++r.index) {
        const auto at = [t](auto* p, size_t row) { return p ? p + t * row : nullptr; };
        r.T = std::min(qm::kHcReadRows, a.T - t);
        r.R = at(a.R, D);
        r.R_out = at(a.R_out, D);
        r.bo_prev = at(a.bo_prev, H);
        r.c_parts = at(a.c_parts, K * H);
        r.c_w = at(a.c_w, K);
        r.c_shared = at(a.c_shared, H);
        r.inj_prev = at(a.inj_prev, S);
        r.inject_out = at(a.inject_out, S);
        r.mixed = at(a.mixed, H);
        qm::hc_read(r, st);
    }
}

qm::HcPromptArgs prompt_args(const Weights& w, const Dev& d, int T, Fold f, void* scratch) {
    qm::HcPromptArgs a;
    a.T = T;
    a.R = d.R;
    a.w_norm = w.norm;
    a.down_codes = w.down;
    a.down_scales = w.down_s;
    a.up_codes = w.up;
    a.up_scales = w.up_s;
    a.mixed = d.mixed16;
    a.scratch = scratch;
    if (f != Fold::None) {
        a.w_inject = w.inject;
        a.inject_out = d.inj_out;
        a.apply = true;
        a.inj_prev = d.inj;
        a.bo = d.bo16;
        if (f == Fold::Edited) {
            a.edit = w.edit;
            a.edit_scale = kEditScale;
        }
    }
    return a;
}

Out fetch(const Dev& d, int T, bool prompt) {
    return {host(d.R, (size_t) T * D), host(d.inj_out, (size_t) T * S),
            prompt ? f32_of(host(d.mixed16, (size_t) T * H)) : host(d.mixed, (size_t) T * H)};
}

void compare(const Weights& w, int T, Fold f, void* win_scratch, void* scratch, cudaStream_t st) {
    static const char* names[] = {"bo", "combine", "no fold", "bo, edited"};
    Inputs in = make_inputs(T);
    if (f == Fold::Combine) in.bo = combine(in, T);
    Dev a = upload(in, T), b = upload(in, T);
    read_windows(window_args(w, a, T, f, win_scratch), st);
    qm::hc_prompt_read(prompt_args(w, b, T, f, scratch), st);
    cudaStreamSynchronize(st);
    const Out wo = fetch(a, T, false), po = fetch(b, T, true);
    std::printf("%d rows, %s:\n", T, names[(int) f]);
    check("R' bit for bit", same_bits(wo.R, po.R));
    if (f != Fold::None) check("injections bit for bit", same_bits(wo.inj, po.inj));
    double err = 0, mag = 1e-30, se = 0, sm = 0;
    size_t equal = 0;
    for (size_t i = 0; i < wo.mixed.size(); ++i) {
        const double e = std::fabs((double) po.mixed[i] - wo.mixed[i]);
        err = std::max(err, e);
        mag = std::max(mag, std::fabs((double) wo.mixed[i]));
        se += e * e;
        sm += (double) wo.mixed[i] * wo.mixed[i];
        equal += po.mixed[i] == wo.mixed[i];
    }
    const double rms = std::sqrt(se / std::max(sm, 1e-30));
    std::printf("  mixed: max abs %.3e of %.3e, rms rel %.3e, %.1f%% equal\n", err, mag, rms,
                100.0 * (double) equal / (double) wo.mixed.size());
    check("mixed within the products' FP32 order", err <= 2e-2 * mag && rms <= 2e-3);
    release(a);
    release(b);
}

/// The write in two cards' parts, the other's added in the read: the read of their sum, bit for bit.
void compare_peer(const Weights& w, int T, Fold f, void* scratch, cudaStream_t st) {
    Inputs in = make_inputs(T);
    in.bo = grid((size_t) T * H);
    const std::vector<float> part = grid((size_t) T * H);
    Inputs sum = in;
    for (size_t i = 0; i < part.size(); ++i) sum.bo[i] = in.bo[i] + part[i];
    Dev a = upload(sum, T), b = upload(in, T);
    uint16_t* peer = dev(f16_of(part));
    qm::hc_prompt_read(prompt_args(w, a, T, f, scratch), st);
    qm::HcPromptArgs pa = prompt_args(w, b, T, f, scratch);
    pa.bo_peer = peer;
    qm::hc_prompt_read(pa, st);
    cudaStreamSynchronize(st);
    const Out so = fetch(a, T, true), po = fetch(b, T, true);
    std::printf("%d rows, bo and the other card's part%s:\n", T, f == Fold::Edited ? ", edited" : "");
    check("R', injections and mixed bit for bit", same_bits(so.R, po.R) && same_bits(so.inj, po.inj) &&
                                                     same_bits(so.mixed, po.mixed));
    // The next half of a prompt can receive into mixed. Its encode
    // stage must consume the peer row before the up projection writes.
    Dev c = upload(in, T);
    auto aliased = prompt_args(w, c, T, f, scratch);
    cudaMemcpyAsync(c.mixed16, peer, (size_t) T * H * sizeof(uint16_t), cudaMemcpyDeviceToDevice, st);
    aliased.bo_peer = c.mixed16;
    qm::hc_prompt_read(aliased, st);
    cudaStreamSynchronize(st);
    const Out co = fetch(c, T, true);
    check("peer in mixed, bit for bit", same_bits(so.R, co.R) && same_bits(so.inj, co.inj) && same_bits(so.mixed, co.mixed));
    release(c);
    cudaFree(peer);
    release(a);
    release(b);
}

void timing(const Weights& w, void* win_scratch, void* scratch, cudaStream_t st) {
    constexpr int T = 2048, reps = 20;
    const Inputs in = make_inputs(T);
    Dev d = upload(in, T);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms = 0.f;
    const qm::HcPromptArgs pa = prompt_args(w, d, T, Fold::Bo, scratch);
    qm::hc_prompt_read(pa, st);
    cudaEventRecord(e0, st);
    for (int r = 0; r < reps; ++r) qm::hc_prompt_read(pa, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("  hc_prompt_read %d rows, bo:               %8.1f us\n", T, 1e3f * ms / reps);
    const qm::HcReadArgs wa = window_args(w, d, T, Fold::Bo, win_scratch);
    read_windows(wa, st);
    cudaEventRecord(e0, st);
    for (int r = 0; r < 3; ++r) read_windows(wa, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("  hc_read in 8-row windows, %d rows, bo:  %8.1f us\n", T, 1e3f * ms / 3);
    release(d);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    cudaStream_t st;
    cudaStreamCreate(&st);
    const Weights w = make_weights();
    void* win_scratch = dev<uint8_t>(qm::hc_read_scratch_bytes());
    cudaMemset(win_scratch, 0, qm::hc_read_scratch_bytes());
    void* scratch = dev<uint8_t>(qm::hc_prompt_scratch_bytes(4096));
    for (int T : {1, 7, 64, 100, 2048, 3072, 4096})
        for (Fold f : {Fold::Bo, Fold::Combine, Fold::None, Fold::Edited}) compare(w, T, f, win_scratch, scratch, st);
    for (int T : {7, 2048, 3072, 4096})
        for (Fold f : {Fold::Bo, Fold::Edited}) compare_peer(w, T, f, scratch, st);
    timing(w, win_scratch, scratch, st);
    std::printf("qwen4exp_hc_prompt_parity: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
