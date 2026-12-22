// src/models/inkling2/kernels/iq_experts_parity.cpp - the tiled experts (iq_experts.hpp) against a plain CPU reference in
// double accumulation, for every type pair and both widths: a decode window's rows, a row's bits not depending on the rows
// beside it nor on where it sits, a captured graph's replay, and a prompt chunk's pairs; and against the general kernels
// of the same types. The weights are random GGUF blocks, so every code, sign and scale a type can hold is read. Exit 77
// without a GPU.
//   iq_experts_parity            the checks
//   iq_experts_parity --bench [tiled]   microseconds a call for windows and chunks, beside the kernels of any GGUF type
#include "granite/ggml/ggml.h"
#include "granite/kernels/iq_kernels.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/models/inkling2/iq_experts.hpp"
#include "granite/models/inkling2/kernels.hpp"
#include "granite/prefill/moe_mmq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

using namespace granite::models::inkling2;
namespace bk = granite::kernels;
namespace mmq = granite::prefill::mmq;

namespace {

constexpr int E = kWidth;
constexpr float kCg = 4.0f, kCu = 25.0f;
std::mt19937 rng(5);
int failures = 0;
cudaStream_t work;   // every call but the captured one

template <class T> T* zeros(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T) + 256) != cudaSuccess) {
        std::printf("out of device memory\n");
        std::exit(1);
    }
    cudaMemset(p, 0, n * sizeof(T) + 256);
    return static_cast<T*>(p);
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = zeros<T>(h.size());
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
std::vector<float> randn(size_t n, float s) {
    std::normal_distribution<float> d(0.f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
void must(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
void verdict(const std::string& what, bool ok, const std::string& detail = "") {
    std::printf("%-58s %s%s\n", what.c_str(), detail.c_str(), ok ? "ok" : "FAIL");
    failures += !ok;
}
// the largest difference over the root mean square of the reference
void close(const std::string& what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double worst = 0, ss = 0;
    bool finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        finite = finite && std::isfinite(got[i]);
        worst = std::max(worst, std::fabs(got[i] - ref[i]));
        ss += ref[i] * ref[i];
    }
    const double rel = worst / std::sqrt(ss / (double) ref.size());
    char d[64];
    std::snprintf(d, sizeof d, "max/rms %.2e  ", rel);
    verdict(what, finite && rel <= tol, d);
}

// Random blocks of a type whose values come out near `sigma`: every byte random but the blocks' fp16 scales.
struct Kind {
    int type, block, values;   // ggml's block: bytes, values
    float d;                   // a scale that gives values near 0.05
};
Kind kind(int type) {
    switch (type) {
        case 8: return {8, 34, 32, 4e-4f};
        case 16: return {16, 66, 256, 8e-4f};
        case 17: return {17, 74, 256, 8e-4f};
        case 18: return {18, 98, 256, 1.0e-3f};
        case 19: return {19, 50, 256, 6e-3f};
        case 20: return {20, 18, 32, 8e-4f};
        case 21: return {21, 110, 256, 8e-4f};
        case 22: return {22, 82, 256, 8e-4f};
        case 42: return {42, 18, 64, 4e-2f};
        case 40: return {40, 36, 64, 4e-3f};   // d: the matrix's scale, its blocks' being near 1
        default: return {type, 0, 0, 0.f};
    }
}
void random_rows(const Kind& k, uint8_t* out, size_t bytes) {
    std::uniform_int_distribution<uint32_t> u;
    size_t i = 0;
    for (; i + 4 <= bytes; i += 4) {
        const uint32_t v = u(rng);
        std::memcpy(out + i, &v, 4);
    }
    for (; i < bytes; ++i) out[i] = (uint8_t) u(rng);
    if (k.type == 40) {   // four E4M3 scales a block, now and then a zero, a subnormal, a NaN or a set top bit
        for (size_t b = 0; b < bytes; b += (size_t) k.block)
            for (int j = 0; j < 4; ++j) {
                const uint32_t q = u(rng) % 64, near_one = 0x30u + u(rng) % 24u;
                out[b + (size_t) j] = (uint8_t) (q == 0 ? 0u : q == 1 ? 1u + u(rng) % 7u : q == 2 ? 0x7fu : q == 3 ? 0xffu : q == 4 ? 0x80u | near_one : near_one);
            }
        return;
    }
    std::uniform_real_distribution<float> s(0.5f, 1.5f);
    for (size_t b = 0; b < bytes; b += (size_t) k.block) {
        const unsigned short d = __half_raw(__float2half(k.d * s(rng))).x;
        std::memcpy(out + b, &d, 2);
    }
}

// An NVFP4 blob's last 16 bytes: its three matrices' scales.
void random_tail(uint8_t* tail) {
    std::uniform_real_distribution<float> s(0.5f, 1.5f);
    const float d = kind(40).d, v[4] = {d * s(rng), d * s(rng), d * s(rng), 0.0f};
    std::memcpy(tail, v, 16);
}

struct Set {   // experts of one type pair: GGUF's blobs, the tiles on the card, the values
    TiledExperts L;
    int n = 0;
    std::vector<uint8_t> raw;
    uint8_t* tiles = nullptr;
    std::vector<std::vector<float>> gu, down;   // [2 FF][E], [E][FF]
    Set(int gt, int dt, int ff, int experts, bool values) : L(tiled_layout(gt, dt, ff, kCg, kCu)), n(experts), raw((size_t) experts * L.bytes) {
        for (int e = 0; e < n; ++e) {
            uint8_t* b = raw.data() + (size_t) e * L.bytes;
            random_rows(kind(gt), b, L.down_off);
            const size_t end = L.bytes - (gt == 40 ? 16 : 0);
            random_rows(kind(dt), b + L.down_off, end - L.down_off);
            float tail[4] = {1.0f, 1.0f, 1.0f, 0.0f};
            if (gt == 40) random_tail(b + end), std::memcpy(tail, b + end, 16);
            if (!values) continue;
            gu.emplace_back((size_t) 2 * ff * E);
            down.emplace_back((size_t) E * ff);
            ggml_get_type_traits((ggml_type) gt)->to_float(b, gu.back().data(), (int64_t) gu.back().size());
            ggml_get_type_traits((ggml_type) dt)->to_float(b + L.down_off, down.back().data(), (int64_t) down.back().size());
            for (size_t i = 0; i < gu.back().size(); ++i) gu.back()[i] *= tail[i < gu.back().size() / 2 ? 0 : 1];
            for (float& v : down.back()) v *= tail[2];
        }
        tiles = dev(raw);
        tile_experts(L, tiles, L.bytes, n, work);
        cudaDeviceSynchronize();
    }
    Set(const Set&) = delete;
    Set& operator=(const Set&) = delete;
    ~Set() { cudaFree(tiles); }
    std::vector<double> one(int e, const float* x) const {
        const int ff = L.n_ff;
        std::vector<double> h((size_t) ff), y((size_t) E, 0.0);
        const auto dot = [&](const float* w) {
            double s = 0;
            for (int c = 0; c < E; ++c) s += (double) w[c] * x[c];
            return s;
        };
        for (int f = 0; f < ff; ++f) {
            const double g = dot(&gu[(size_t) e][(size_t) f * E]), u = dot(&gu[(size_t) e][(size_t) (ff + f) * E]);
            h[(size_t) f] = kCg * std::tanh(g / kCg) / (1.0 + std::exp(-g)) * kCu * std::tanh(u / kCu);
        }
        for (int r = 0; r < E; ++r)
            for (int f = 0; f < ff; ++f) y[(size_t) r] += (double) down[(size_t) e][(size_t) r * ff + f] * h[(size_t) f];
        return y;
    }
};

// A window's plan and buffers.
struct Window {
    int cap;
    unsigned long long *table, *ptr = zeros<unsigned long long>(1024);
    int32_t *ids = zeros<int32_t>(1024), *start = zeros<int32_t>(1026), *ng = zeros<int32_t>(4), *dst = zeros<int32_t>(1024), *tok = zeros<int32_t>(1024);
    void *xq = zeros<uint8_t>(bk::native_q8_1_bytes(E, kDecodeRows)), *scr;
    float* out;
    Window(const uint8_t* blobs, size_t stride, int n, int k) : cap(n), out(zeros<float>((size_t) kDecodeRows * k * E)) {
        std::vector<unsigned long long> t((size_t) n);
        for (int e = 0; e < n; ++e) t[(size_t) e] = (unsigned long long) (blobs + (size_t) e * stride);
        table = dev(t);
        scr = zeros<uint8_t>(bk::native_expert_scratch_bytes(kDecodeRows * k, 1152));
    }
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;
    ~Window() {
        for (void* p : {(void*) table, (void*) ptr, (void*) ids, (void*) start, (void*) ng, (void*) dst, (void*) tok, xq, scr, (void*) out}) cudaFree(p);
    }
    void plan(const std::vector<int32_t>& id, int rows, int k) {
        cudaMemcpy(ids, id.data(), id.size() * 4, cudaMemcpyHostToDevice);
        moe_plan(ids, rows, k, cap, table, ptr, start, ng, dst, tok, work);
    }
};

void test_window(int gt, int dt, int ff) {
    constexpr int NE = 5, K = 4, R = 8;
    const Set s(gt, dt, ff, NE, true);
    const std::string name = std::string(ggml_type_name((ggml_type) gt)) + "/" + ggml_type_name((ggml_type) dt) + " " + std::to_string(ff);
    Window w(s.tiles, s.L.bytes, NE, K);
    std::vector<float> x = randn((size_t) R * E, 1.0f);
    std::vector<int32_t> ids;
    for (int r = 0; r < R; ++r) {
        std::vector<int32_t> p(NE);
        std::iota(p.begin(), p.end(), 0);
        std::shuffle(p.begin(), p.end(), rng);
        ids.insert(ids.end(), p.begin(), p.begin() + K);
    }
    float* dx = dev(x);
    const auto run = [&](int row0, int rows) {
        w.plan(std::vector<int32_t>(ids.begin() + row0 * K, ids.begin() + (row0 + rows) * K), rows, K);
        bk::native_quantize_q8_1(dx + (size_t) row0 * E, w.xq, E, rows, work);
        tiled_experts(s.L, w.ptr, w.start, w.ng, w.dst, w.tok, std::min(rows * K, NE), rows, w.xq, w.scr, w.out, work);
        cudaDeviceSynchronize();
        return host(w.out, (size_t) rows * K * E);
    };
    const std::vector<float> all = run(0, R);
    std::vector<double> ref;
    for (int r = 0; r < R; ++r)
        for (int k = 0; k < K; ++k) {
            const std::vector<double> y = s.one(ids[(size_t) r * K + k], &x[(size_t) r * E]);
            ref.insert(ref.end(), y.begin(), y.end());
        }
    close(name + " window", all, ref, 1.5e-1);   // the q8_1 rounding of x and h
    bool same = true;
    for (const auto& [row0, rows] : std::vector<std::pair<int, int>>{{0, 1}, {5, 1}, {2, 3}, {4, 4}, {1, 7}}) {
        const std::vector<float> part = run(row0, rows);
        same = same && std::memcmp(part.data(), &all[(size_t) row0 * K * E], part.size() * 4) == 0;
    }
    verdict(name + " a row's bits in any window", same);
    {   // the general kernels on the same blobs as GGUF holds them: the same integer sums, added in another order
        bk::NativeExpertLayout N = bk::native_expert_layout(gt, dt, E, ff);
        N.gate_softcap = kCg;
        N.up_softcap = kCu;
        uint8_t* raw = dev(s.raw);
        Window v(raw, s.L.bytes, NE, K);
        v.plan(ids, R, K);
        bk::native_quantize_q8_1(dx, v.xq, E, R, work);
        bk::native_expert_grouped(N, v.ptr, v.start, v.ng, v.dst, v.tok, NE, R * K, v.xq, v.scr, v.out, work);
        cudaDeviceSynchronize();
        const std::vector<float> old = host(v.out, all.size());
        close(name + " against the general kernels", all, std::vector<double>(old.begin(), old.end()), 2e-2);
        cudaFree(raw);
    }
    // a captured graph gives the same bits each replay
    cudaStream_t st;
    must(cudaStreamCreate(&st), "stream");
    w.plan(ids, R, K);
    bk::native_quantize_q8_1(dx, w.xq, E, R, work);
    cudaDeviceSynchronize();
    cudaGraph_t g;
    cudaGraphExec_t ex;
    must(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    tiled_experts(s.L, w.ptr, w.start, w.ng, w.dst, w.tok, NE, R, w.xq, w.scr, w.out, st);
    must(cudaStreamEndCapture(st, &g), "end capture");
    must(cudaGraphInstantiateWithFlags(&ex, g, 0), "instantiate");
    bool replay = true;
    for (int i = 0; i < 3; ++i) {
        cudaMemset(w.out, 0, (size_t) R * K * E * 4);
        must(cudaGraphLaunch(ex, st), "graph launch");
        must(cudaStreamSynchronize(st), "graph run");
        replay = replay && std::memcmp(host(w.out, all.size()).data(), all.data(), all.size() * 4) == 0;
    }
    verdict(name + " a captured graph's replays", replay);
    cudaGraphExecDestroy(ex);
    cudaGraphDestroy(g);
    cudaStreamDestroy(st);

    // a chunk: expert 0 with no entries, 1 with one, 2 with a whole block of them, 3 with one more, 4 with some
    const std::vector<int> counts = {0, 1, 128, 129, 37};
    std::vector<int32_t> bounds = {0}, tok, order;
    for (int c : counts) bounds.push_back(bounds.back() + c);
    const int pairs = bounds.back(), rows = 200;
    for (int i = 0; i < pairs; ++i) tok.push_back((int32_t) (rng() % rows)), order.push_back(i);
    std::shuffle(order.begin(), order.end(), rng);
    const std::vector<float> cx = randn((size_t) rows * E, 1.0f);
    float *dcx = dev(cx), *out = zeros<float>((size_t) pairs * E);
    uint16_t *xh = zeros<uint16_t>((size_t) rows * E), *h = zeros<uint16_t>((size_t) pairs * ff);
    int32_t *db = dev(bounds), *dt_ = dev(tok), *dd = dev(order);
    rows_to_f16(dcx, (int64_t) rows * E, xh, work);
    tiled_experts_prompt(s.L, s.tiles, s.L.bytes, NE, db, dt_, dd, pairs, xh, h, out, work);
    cudaDeviceSynchronize();
    const std::vector<float> got = host(out, (size_t) pairs * E);
    std::vector<float> pick;
    std::vector<double> want;
    for (int e = 0; e < NE; ++e)
        for (int i = bounds[(size_t) e]; i < bounds[(size_t) e + 1]; i += i + 1 < bounds[(size_t) e + 1] && i % 8 ? 1 : 5) {
            const std::vector<double> y = s.one(e, &cx[(size_t) tok[(size_t) i] * E]);
            want.insert(want.end(), y.begin(), y.end());
            const float* p = &got[(size_t) order[(size_t) i] * E];
            pick.insert(pick.end(), p, p + E);
        }
    close(name + " chunk", pick, want, 2e-2);   // the fp16 rounding of x, h and the weights
    for (void* p : {(void*) dx, (void*) dcx, (void*) out, (void*) xh, (void*) h, (void*) db, (void*) dt_, (void*) dd}) cudaFree(p);
}

double time_us(const std::function<void(int)>& f, int n) {
    for (int i = 0; i < 8; ++i) f(i);
    cudaDeviceSynchronize();
    std::vector<double> t;
    for (int rep = 0; rep < 7; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) f(i);
        cudaDeviceSynchronize();
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// A card's half of a layer (128 experts of n_ff 576), 8 experts a row: windows that take other experts each call.
void bench(bool only_tiled) {
    constexpr int NE = 128, K = 8, FF = 576, kPlans = 16, CR = 2048;
    std::vector<float> x = randn((size_t) CR * E, 1.0f);
    float* dx = dev(x);
    std::printf("%-22s %8s | %s\n", "types", "MiB", "window us at 1, 2, 3, 4, 6, 8 rows | chunk of 2048 rows, us");
    const auto line = [&](int gt, int dt, bool tiled) {
        bk::NativeExpertLayout N = bk::native_expert_layout(gt, dt, E, FF);
        N.gate_softcap = kCg;
        N.up_softcap = kCu;
        std::vector<uint8_t> raw((size_t) NE * N.bytes);
        TiledExperts L;
        if (tiled) L = tiled_layout(gt, dt, FF, kCg, kCu);
        const Kind kg = kind(gt), kd = kind(dt);
        for (int e = 0; e < NE; ++e) {
            uint8_t* b = raw.data() + (size_t) e * N.bytes;
            if (kg.block) random_rows(kg, b, N.down_off);
            if (kd.block) random_rows(kd, b + N.down_off, N.bytes - N.down_off - (gt == 40 ? 16 : 0));
            if (gt == 40) random_tail(b + N.bytes - 16);
        }
        // MMQ steps from expert to expert in whole blocks of each type (NVFP4's 36 bytes), a blob on 16 bytes
        const size_t unit = std::lcm((size_t) 16, std::lcm((size_t) (kg.block ? kg.block : 36), (size_t) (kd.block ? kd.block : 36)));
        const size_t use = tiled ? N.bytes : (N.bytes + unit - 1) / unit * unit;
        uint8_t* blobs = zeros<uint8_t>((size_t) NE * use + 65536);
        for (int e = 0; e < NE; ++e) cudaMemcpy(blobs + (size_t) e * use, raw.data() + (size_t) e * N.bytes, N.bytes, cudaMemcpyHostToDevice);
        if (tiled) tile_experts(L, blobs, use, NE, work);
        std::printf("%-22s %8.2f |", (std::string(ggml_type_name((ggml_type) gt)) + "/" + ggml_type_name((ggml_type) dt) + (tiled ? " tiled" : "")).c_str(),
                    (double) N.bytes / (1 << 20));
        for (const int rows : {1, 2, 3, 4, 6, 8}) {
            std::vector<std::unique_ptr<Window>> w;
            for (int p = 0; p < kPlans; ++p) {
                w.push_back(std::make_unique<Window>(blobs, use, NE, K));
                std::vector<int32_t> ids;
                for (int r = 0; r < rows; ++r) {
                    std::vector<int32_t> q(NE);
                    std::iota(q.begin(), q.end(), 0);
                    std::shuffle(q.begin(), q.end(), rng);
                    ids.insert(ids.end(), q.begin(), q.begin() + K);
                }
                w.back()->plan(ids, rows, K);
                bk::native_quantize_q8_1(dx, w.back()->xq, E, rows, work);
            }
            std::printf(" %7.1f", time_us([&](int i) {
                Window& v = *w[(size_t) (i % kPlans)];
                if (tiled) tiled_experts(L, v.ptr, v.start, v.ng, v.dst, v.tok, std::min(rows * K, NE), rows, v.xq, v.scr, v.out, work);
                else bk::native_expert_grouped(N, v.ptr, v.start, v.ng, v.dst, v.tok, std::min(rows * K, NE), rows * K, v.xq, v.scr, v.out, work);
            }, 64));
        }
        const int pairs = CR * K;
        std::vector<int32_t> ids((size_t) pairs);
        for (int r = 0; r < CR; ++r) {
            std::vector<int32_t> q(NE);
            std::iota(q.begin(), q.end(), 0);
            std::shuffle(q.begin(), q.end(), rng);
            std::copy(q.begin(), q.begin() + K, ids.begin() + r * K);
        }
        int32_t *dids = dev(ids), *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>((size_t) pairs), *dst = zeros<int32_t>((size_t) pairs),
                *exp = zeros<int32_t>((size_t) pairs), *ident = zeros<int32_t>((size_t) pairs);
        uint8_t* scr = zeros<uint8_t>(mmq::sort_scratch(pairs, NE));
        mmq::sort(dids, CR, K, NE, scr, bounds, tok, dst, exp, work);
        mmq::iota(ident, pairs, work);
        uint8_t* xq = zeros<uint8_t>(mmq::q8_bytes(pairs, E));
        float *gu = zeros<float>((size_t) pairs * E), *h = zeros<float>((size_t) pairs * FF);
        if (tiled) {
            std::printf(" | %8.0f\n", time_us([&](int) {
                rows_to_f16(dx, (int64_t) CR * E, (uint16_t*) xq, work);
                tiled_experts_prompt(L, blobs, use, NE, bounds, tok, dst, pairs, (const uint16_t*) xq, (uint16_t*) h, gu, work);
            }, 8));
        } else {
            mmq::Context ctx;
            mmq::load(gt, 2 * FF);
            mmq::load(dt, E);
            const auto chunk = [&](bool compact) {
                mmq::quantize(dx, tok, xq, gt, E, E, pairs, work);
                mmq::Product p;
                p.w = blobs;
                p.type = gt;
                p.w_rows = 2 * FF;
                p.w_cols = E;
                p.expert_bytes = use;
                p.n = NE;
                p.xq = xq;
                p.bounds = bounds;
                p.ids = ident;
                p.total_rows = pairs;
                p.max_rows = CR;
                p.opt_rows = (pairs + NE - 1) / NE;
                p.dst = gu;
                p.ld_dst = 2 * FF;
                p.compact = compact;
                ctx.run(p, work);
                mmq::SwigluForm form;
                form.gate_softcap = kCg;
                form.up_softcap = kCu;
                form.row_expert = exp;
                form.tail_stride = use;
                mmq::swiglu(gu, h, pairs, FF, false, work, gt == 40 ? (const float*) (blobs + N.bytes - 16) : nullptr, nullptr, 0, form);
                mmq::quantize(h, nullptr, xq, dt, FF, FF, pairs, work);
                mmq::Product d = p;
                d.w = blobs + N.down_off;
                d.type = dt;
                d.w_rows = E;
                d.w_cols = FF;
                d.ids = dst;
                d.ld_dst = E;
                ctx.run(d, work);
            };
            std::printf(" | %8.0f, compact grid %8.0f\n", time_us([&](int) { chunk(false); }, 8), time_us([&](int) { chunk(true); }, 8));
        }
        for (void* p : {(void*) blobs, (void*) dids, (void*) bounds, (void*) tok, (void*) dst, (void*) exp, (void*) ident, (void*) scr, (void*) xq,
                        (void*) gu, (void*) h})
            cudaFree(p);
        std::fflush(stdout);
    };
    if (!only_tiled) line(40, 40, false);
    line(40, 40, true);
    if (!only_tiled) line(8, 8, false);
    for (const int gt : {21, 18, 22, 17, 16, 19}) {
        const int dt = gt == 19 ? 42 : 20;
        if (!only_tiled) line(gt, dt, false);
        line(gt, dt, true);
    }
    cudaFree(dx);
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    must(cudaStreamCreate(&work), "stream");
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench(argc > 2 && std::string(argv[2]) == "tiled");
        return 0;
    }
    for (const int ff : {576, 1152}) {
        test_window(40, 40, ff);
        for (const int gt : {16, 17, 18, 19, 21, 22})
            for (const int dt : {20, 42}) test_window(gt, dt, ff);
    }
    std::printf("iq_experts_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
