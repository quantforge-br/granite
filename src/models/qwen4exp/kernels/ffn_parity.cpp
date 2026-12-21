// src/models/qwen4exp/kernels/ffn_parity.cpp - the Qwen4-35B-A3B feed-forward kernels of a decode window against plain
// CPU references (double accumulation) at the model's geometry: the router (softmax, top 8 of 256, renormalised, ties
// to the lower expert), its fused plan and resident_plan against a CPU plan builder, the shared expert, the MoE combine
// and the W8A8 and W4A8 output heads (sampled rows of every token, every row of two tokens and their argmax). Every
// kernel that takes several rows is checked for a row's bits not depending on the rows beside it, and timed. Exit 77
// without a GPU.
#include "granite/kernels/peer_exchange.hpp"
#include "granite/kernels/bf16_gemv.hpp"
#include "granite/kernels/logprobs.hpp"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/models/qwen4exp/kernels/dense_i8row.hpp"
#include "granite/models/qwen4exp/kernels/dense_w8a8.hpp"
#include "granite/models/qwen4exp/kernels/native_moe.hpp"
#include "granite/models/qwen4exp/kernels/native_router.hpp"
#include "granite/models/qwen4exp/kernels/resident_plan.hpp"
#include "granite/models/qwen4exp/kernels/shared_expert.hpp"
#include "granite/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace granite::models::qwen4exp;
using namespace granite::models::qwen4exp::kernels;
namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;

namespace {

constexpr int E = kA3b.embd;
constexpr int FF = kA3b.ff;
constexpr int NX = kExperts;
constexpr int K = kTopK;
constexpr int V = (int) kVocab;

std::mt19937 rng(29);
int failures = 0;

std::vector<float> randn(size_t n, float s = 1.f) {
    std::normal_distribution<float> d(0.f, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    if (cudaMalloc(&p, h.size() * sizeof(T) + 16) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class T> T* zeros(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T) + 16) != cudaSuccess) throw std::runtime_error("cudaMalloc");
    cudaMemset(p, 0, n * sizeof(T) + 16);
    return p;
}

void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    bool finite = true;
    for (size_t i = 0; i < got.size(); ++i) {
        finite = finite && std::isfinite(got[i]) && std::isfinite(ref[i]);
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = rel <= tol && finite && std::isfinite(max_abs) && max_ref > 0;   // an all-zero pair proves nothing
    std::printf("%-44s max abs %.3e  max rel %.3e  %s\n", what, max_abs, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}
void same_bits(const char* what, const void* a, const void* b, size_t bytes) {
    const bool ok = std::memcmp(a, b, bytes) == 0;
    std::printf("%-44s %s\n", what, ok ? "bitwise" : "FAIL");
    failures += !ok;
}
void expect(const char* what, bool ok) {
    std::printf("%-44s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}
double time_us(const std::function<void()>& f, int n = 50) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
}

float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    float f;
    if (e == 0) {
        f = std::ldexp((float) m, -24);
        return s ? -f : f;
    }
    const uint32_t bits = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
    std::memcpy(&f, &bits, 4);
    return f;
}
uint16_t float_to_bf16(float f) {   // round to nearest even (finite inputs)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf16_to_float(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// An int8-row plane (kI8RowType): codes [n_out][n_in], then the FP32 row scales.
struct I8Plane {
    int n_in, n_out;
    std::vector<int8_t> codes;
    std::vector<float> scales;
    std::vector<uint8_t> bytes() const {
        std::vector<uint8_t> b(codes.size() + 4 * scales.size());
        std::memcpy(b.data(), codes.data(), codes.size());
        std::memcpy(b.data() + codes.size(), scales.data(), 4 * scales.size());
        return b;
    }
};
I8Plane make_plane(int n_in, int n_out) {
    I8Plane p{n_in, n_out, std::vector<int8_t>((size_t) n_in * n_out), std::vector<float>(n_out)};
    std::uniform_int_distribution<int> c(-127, 127);
    std::uniform_real_distribution<float> s(0.5f / 127.f, 2.f / 127.f);
    for (auto& v : p.codes) v = (int8_t) c(rng);
    for (auto& v : p.scales) v = s(rng) / std::sqrt((float) n_in);
    return p;
}
// the int8 rows against the q8_1 columns the GPU read
std::vector<double> i8row_ref(const I8Plane& w, const std::vector<uint8_t>& q81, int ncols) {
    const int nb = w.n_in / 32;
    std::vector<double> y((size_t) ncols * w.n_out);
    for (int c = 0; c < ncols; ++c)
        for (int r = 0; r < w.n_out; ++r) {
            double acc = 0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = q81.data() + ((size_t) c * nb + b) * 36;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                const int8_t* q = reinterpret_cast<const int8_t*>(blk + 4);
                const int8_t* wr = w.codes.data() + (size_t) r * w.n_in + 32 * b;
                int dot = 0;
                for (int i = 0; i < 32; ++i) dot += (int) wr[i] * (int) q[i];
                acc += (double) half_to_float(dh) * dot;
            }
            y[(size_t) c * w.n_out + r] = acc * w.scales[r];
        }
    return y;
}
// the same rows against float columns (no activation rounding)
std::vector<double> i8row_float_ref(const I8Plane& w, const std::vector<double>& x, int ncols) {
    std::vector<double> y((size_t) ncols * w.n_out);
    for (int c = 0; c < ncols; ++c)
        for (int r = 0; r < w.n_out; ++r) {
            double acc = 0;
            for (int i = 0; i < w.n_in; ++i) acc += (double) w.codes[(size_t) r * w.n_in + i] * x[(size_t) c * w.n_in + i];
            y[(size_t) c * w.n_out + r] = acc * w.scales[r];
        }
    return y;
}

// ---- the router --------------------------------------------------------------------------------------------------

// softmax in double, the top k by probability then by lower expert, the picks renormalised
void router_ref(const float* logits, std::vector<int>& ids, std::vector<double>& p) {
    p.assign(NX, 0.0);
    double m = -INFINITY, sum = 0;
    for (int x = 0; x < NX; ++x) m = std::max(m, (double) logits[x]);
    for (int x = 0; x < NX; ++x) sum += (p[x] = std::exp((double) logits[x] - m));
    for (auto& v : p) v /= sum;
    std::vector<int> order(NX);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
    ids.assign(order.begin(), order.begin() + K);
}

struct PlanRef {
    std::vector<int> start, dst, tok;
    std::vector<uint64_t> ptr;
};
PlanRef plan_ref(const std::vector<int32_t>& ids, int n, int k, const std::vector<int32_t>& res,
                 const std::vector<unsigned long long>* slot_off, uint64_t base, long long blob) {
    std::vector<int> order;
    std::map<int, std::vector<int>> ent;
    for (int j = 0; j < n; ++j) {
        if (ent[ids[j]].empty()) order.push_back(ids[j]);
        ent[ids[j]].push_back(j);
    }
    PlanRef r;
    int at = 0;
    for (int x : order) {
        const auto& es = ent[x];
        const int slot = res[x];
        const uint64_t p = base + (slot_off ? (*slot_off)[slot] : (uint64_t) slot * (uint64_t) blob);
        for (size_t q = 0; q < es.size(); q += kGroupMaxEntries) {
            r.start.push_back(at + (int) q);
            r.ptr.push_back(p);
        }
        for (int e : es) {
            r.dst.push_back(e);
            r.tok.push_back(e / k);
        }
        at += (int) es.size();
    }
    return r;
}
long long plan_words(long long capx) { return (((4 + (capx + 1) + 2 * capx) + 1) & ~1ll) + 5 * capx + 8; }
bool plan_matches(const std::vector<int32_t>& pl, long long capx, const PlanRef& r, int n) {
    const int groups = (int) r.start.size();
    const int32_t* start = pl.data() + 4;
    const int32_t* dst = start + capx + 1;
    const int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const int32_t* start2 = pl.data() + ptr_off + 4 * capx;
    bool ok = pl[0] == groups && pl[1] == n && pl[2] == 0 && start[groups] == n && start2[0] == n;
    for (int g = 0; g < groups && ok; ++g) {
        uint64_t p;
        std::memcpy(&p, pl.data() + ptr_off + 2 * g, 8);
        ok = start[g] == r.start[g] && p == r.ptr[g];
    }
    for (int e = 0; e < n && ok; ++e) ok = dst[e] == r.dst[e] && tok[e] == r.tok[e];
    return ok;
}

void test_router(cudaStream_t st) {
    constexpr int N = 128;   // the widest window the fused plan takes (128 x 8 entries)
    std::vector<float> logits = randn((size_t) N * NX, 2.f);
    // row 0: every logit equal (the first eight experts, each 1/8); row 1: ties at every rank, the lower expert first
    std::fill(logits.begin(), logits.begin() + NX, 0.f);
    float* r1 = logits.data() + NX;
    std::fill(r1, r1 + NX, -5.f);
    r1[200] = r1[10] = 3.f;
    r1[100] = r1[3] = 2.f;
    r1[50] = 1.5f;
    r1[251] = r1[250] = r1[128] = r1[7] = 1.f;   // four equal at ranks 6..9: 7, 128, 250 picked
    const std::vector<int> want1 = {10, 200, 3, 100, 50, 7, 128, 250};
    float* dl = dev(logits);
    int32_t* di = zeros<int32_t>((size_t) N * K);
    float* dw = zeros<float>((size_t) N * K);
    native_router_multi(dl, di, dw, N, NX, K, st);
    cudaStreamSynchronize(st);
    const std::vector<int32_t> ids = host(di, (size_t) N * K);
    const std::vector<float> w = host(dw, (size_t) N * K);

    int near_ties = 0, mismatches = 0;
    std::vector<double> wref((size_t) N * K);
    for (int t = 0; t < N; ++t) {
        std::vector<int> rid;
        std::vector<double> p;
        router_ref(logits.data() + (size_t) t * NX, rid, p);
        double sel = 0;
        for (int j = 0; j < K; ++j) sel += p[ids[(size_t) t * K + j]];
        for (int j = 0; j < K; ++j) wref[(size_t) t * K + j] = p[ids[(size_t) t * K + j]] / sel;
        for (int j = 0; j < K; ++j) {
            const int g = ids[(size_t) t * K + j];
            if (g == rid[j]) continue;
            if (t >= 2 && std::fabs(p[g] - p[rid[j]]) <= 1e-6 * p[rid[j]]) ++near_ties;   // a tie fp32 cannot order
            else ++mismatches;
        }
    }
    std::printf("%-44s %s (%d near-tie swaps)\n", "router: top-8 ids vs CPU", mismatches ? "FAIL" : "ok", near_ties);
    failures += mismatches != 0;
    report("router: weights vs CPU", w, wref, 1e-5);
    bool tie0 = true, tie1 = true;
    for (int j = 0; j < K; ++j) {
        tie0 = tie0 && ids[j] == j && w[j] == 0.125f;
        tie1 = tie1 && ids[K + j] == want1[j];
    }
    expect("router: all equal -> experts 0..7, 1/8", tie0);
    expect("router: ties -> the lower expert", tie1);
    {
        bool same = true;
        for (int t : {0, 1, 5, 77, N - 1}) {
            native_router_multi(dl + (size_t) t * NX, di, dw, 1, NX, K, st);
            cudaStreamSynchronize(st);
            same = same && host(di, K) == std::vector<int32_t>(ids.begin() + (size_t) t * K, ids.begin() + (size_t) (t + 1) * K) &&
                   host(dw, K) == std::vector<float>(w.begin() + (size_t) t * K, w.begin() + (size_t) (t + 1) * K);
        }
        std::printf("%-44s %s\n", "  a row alone vs in a 128-row window", same ? "bitwise" : "FAIL");
        failures += !same;
    }
    {
        bool threw = false;
        try { native_router_multi(dl, di, dw, 1, NX, K, st, false); } catch (const std::invalid_argument&) { threw = true; }
        expect("router: unnormalised picks refused", threw);
    }
    std::printf("  router: 1 row %.2f us, 8 rows %.2f us\n", time_us([&] { native_router_multi(dl, di, dw, 1, NX, K, st); }),
                time_us([&] { native_router_multi(dl, di, dw, 8, NX, K, st); }));

    // the fused plan: the same ids and weights as native_router_multi, the plan resident_plan's
    std::vector<int32_t> res(NX);
    for (int x = 0; x < NX; ++x) res[x] = (x * 37 + 11) % NX;   // every expert resident, slots permuted
    std::vector<unsigned long long> slot_off(NX);
    for (int s = 0; s < NX; ++s) slot_off[s] = (unsigned long long) s * 3 * 4096 + 64;
    int32_t* dres = dev(res);
    unsigned long long* doff = dev(slot_off);
    const uint64_t base = 0x7f0000000000ull;
    const long long blob = 1ll << 22, capx = kRoutePlanMax;
    int32_t* dplan = zeros<int32_t>((size_t) plan_words(capx));
    uint32_t* derr = zeros<uint32_t>(1);
    int32_t* pi = zeros<int32_t>((size_t) N * K);
    float* pw = zeros<float>((size_t) N * K);
    for (const bool use_off : {false, true}) {
        ResidentPlanArgs a{dres, NX, reinterpret_cast<const uint8_t*>(base), use_off ? doff : nullptr, blob, dplan, capx, derr};
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 64, N}) {
            cudaMemsetAsync(dplan, 0x55, 4 * (size_t) plan_words(capx), st);
            cudaMemsetAsync(pi, 0xff, 4 * (size_t) N * K, st);
            native_router_plan(dl, pi, pw, n, NX, K, true, a, st);
            cudaStreamSynchronize(st);
            const std::vector<int32_t> gi = host(pi, (size_t) n * K);
            const std::vector<float> gw = host(pw, (size_t) n * K);
            const bool same = gi == std::vector<int32_t>(ids.begin(), ids.begin() + (size_t) n * K) &&
                              gw == std::vector<float>(w.begin(), w.begin() + (size_t) n * K);
            const PlanRef r = plan_ref(gi, n * K, K, res, use_off ? &slot_off : nullptr, base, blob);
            const bool plan_ok = plan_matches(host(dplan, (size_t) plan_words(capx)), capx, r, n * K);
            char what[96];
            std::snprintf(what, sizeof what, "router_plan (%d rows%s): ids/weights, plan", n, use_off ? ", slot offsets" : "");
            std::printf("%-44s %s, %s\n", what, same ? "bitwise" : "FAIL", plan_ok ? "plan ok" : "plan FAIL");
            failures += !same + !plan_ok;
        }
    }
    {   // A full window with ties, sharing all eight experts across rows.
        ResidentPlanArgs a{dres, NX, reinterpret_cast<const uint8_t*>(base), nullptr, blob, dplan, capx, derr};
        auto* equal = zeros<float>(8 * NX);
        native_router_plan(equal, pi, pw, 8, NX, K, true, a, st);
        cudaStreamSynchronize(st);
        std::vector<int32_t> expected(8 * K);
        for (int i = 0; i < 8 * K; ++i) expected[i] = i % K;
        const PlanRef r = plan_ref(expected, 8 * K, K, res, nullptr, base, blob);
        expect("router_plan: all picks shared", host(pi, 8 * K) == expected &&
               plan_matches(host(dplan, (size_t) plan_words(capx)), capx, r, 8 * K));
        cudaFree(equal);
    }
    {   // an expert not in VRAM: the empty plan, the host told
        std::vector<int32_t> res_bad = res;
        res_bad[ids[0]] = -1;
        int32_t* dbad = dev(res_bad);
        ResidentPlanArgs a{dbad, NX, reinterpret_cast<const uint8_t*>(base), nullptr, blob, dplan, capx, derr};
        bool ok = true;
        for (int n : {1, 3, 8, 64}) {
            cudaMemsetAsync(dplan, 0x55, 4 * (size_t) plan_words(capx), st);
            cudaMemsetAsync(derr, 0, 4, st);
            native_router_plan(dl, pi, pw, n, NX, K, true, a, st);
            cudaStreamSynchronize(st);
            const std::vector<int32_t> pl = host(dplan, 3);
            ok = ok && pl[0] == 0 && pl[1] == 0 && pl[2] == 0 && host(derr, 1)[0] == 1u;
        }
        expect("router_plan: an expert off the card", ok);
        cudaFree(dbad);
    }
    {
        ResidentPlanArgs a{dres, NX, reinterpret_cast<const uint8_t*>(base), nullptr, blob, dplan, capx, derr};
        std::printf("  router_plan: 1 row %.2f us, 3 rows %.2f us, 8 rows %.2f us\n",
                    time_us([&] { native_router_plan(dl, pi, pw, 1, NX, K, true, a, st); }),
                    time_us([&] { native_router_plan(dl, pi, pw, 3, NX, K, true, a, st); }),
                    time_us([&] { native_router_plan(dl, pi, pw, 8, NX, K, true, a, st); }));
    }

    // resident_plan alone: entries crowding a few experts (several groups an expert), and the most entries a plan takes
    for (const auto& [rows, experts] : {std::pair{96, 12}, std::pair{256, NX}}) {
        const int n = rows * K;
        const long long cap = 2048;
        std::uniform_int_distribution<int> pick(0, experts - 1);
        std::vector<int32_t> eids(n);
        for (auto& v : eids) v = pick(rng);
        int32_t* de = dev(eids);
        int32_t* dp = zeros<int32_t>((size_t) plan_words(cap));
        uint32_t* dskip = zeros<uint32_t>(1);
        cudaMemsetAsync(dp, 0x55, 4 * (size_t) plan_words(cap), st);
        cudaMemsetAsync(dskip, 0x7, 4, st);
        resident_plan(de, n, K, dres, NX, reinterpret_cast<const uint8_t*>(base), doff, blob, dp, cap, dskip, 42u, st);
        cudaStreamSynchronize(st);
        const PlanRef r = plan_ref(eids, n, K, res, &slot_off, base, blob);
        const bool ok = plan_matches(host(dp, (size_t) plan_words(cap)), cap, r, n) && host(dskip, 1)[0] == 42u;
        char what[96];
        std::snprintf(what, sizeof what, "resident_plan (%d entries, %zu groups)", n, r.start.size());
        expect(what, ok);
        // an expert not resident: with `skip`, skip cleared and the plan left alone; without, the empty plan
        std::vector<int32_t> res_bad = res;
        res_bad[eids[n / 2]] = -1;
        int32_t* dbad = dev(res_bad);
        cudaMemsetAsync(dp, 0x55, 4 * (size_t) plan_words(cap), st);
        resident_plan(de, n, K, dbad, NX, reinterpret_cast<const uint8_t*>(base), doff, blob, dp, cap, dskip, 42u, st);
        cudaStreamSynchronize(st);
        bool bad_ok = host(dskip, 1)[0] == 0u && host(dp, 1)[0] == 0x55555555;
        cudaMemsetAsync(derr, 0, 4, st);
        resident_plan(de, n, K, dbad, NX, reinterpret_cast<const uint8_t*>(base), doff, blob, dp, cap, nullptr, 0u, st, derr);
        cudaStreamSynchronize(st);
        const std::vector<int32_t> pl = host(dp, 3);
        bad_ok = bad_ok && pl[0] == 0 && pl[1] == 0 && pl[2] == 0 && host(derr, 1)[0] == 1u;
        std::snprintf(what, sizeof what, "  an expert off the card (%d entries)", n);
        expect(what, bad_ok);
        cudaFree(de); cudaFree(dp); cudaFree(dskip); cudaFree(dbad);
    }
    cudaFree(dl); cudaFree(di); cudaFree(dw); cudaFree(dres); cudaFree(doff); cudaFree(dplan); cudaFree(derr);
    cudaFree(pi); cudaFree(pw);
}

// ---- the shared expert -------------------------------------------------------------------------------------------

void test_shared_expert(cudaStream_t st) {
    constexpr int T = 8;
    const I8Plane gate = make_plane(E, FF), up = make_plane(E, FF), down = make_plane(FF, E);
    uint8_t *dg = dev(gate.bytes()), *du = dev(up.bytes()), *dd = dev(down.bytes());
    std::vector<uint16_t> gin(E);
    {
        const std::vector<float> f = randn(E, 0.05f);
        for (int i = 0; i < E; ++i) gin[i] = float_to_bf16(f[i]);
    }
    uint16_t* dgin = dev(gin);
    const std::vector<float> x = randn((size_t) T * E);
    float* dx = dev(x);
    NativeSharedWeights nw{qk::kI8RowType, qk::kI8RowType, qk::kI8RowType, dg, du, dd,
                           zeros<uint8_t>(bk::native_q8_1_bytes(E, T))};
    float *sg = zeros<float>((size_t) T * FF), *su = zeros<float>((size_t) T * FF), *g = zeros<float>(T);
    float* out = zeros<float>((size_t) T * E);
    shared_expert_multi(T, dx, nw, dgin, sg, su, g, out, E, FF, st);
    cudaStreamSynchronize(st);
    const std::vector<float> h_gate = host(sg, (size_t) T * FF), h_up = host(su, (size_t) T * FF), h_g = host(g, T),
                             h_out = host(out, (size_t) T * E);
    // references from the q8_1 bytes each projection read
    uint8_t* qx = zeros<uint8_t>(bk::native_q8_1_bytes(E, T));
    uint8_t* qh = zeros<uint8_t>(bk::native_q8_1_bytes(FF, T));
    bk::native_quantize_q8_1(dx, qx, E, T, st);
    bk::native_swiglu_quantize_q8_1(sg, su, qh, FF, T, st);
    cudaStreamSynchronize(st);
    const std::vector<uint8_t> hqx = host(qx, bk::native_q8_1_bytes(E, T)), hqh = host(qh, bk::native_q8_1_bytes(FF, T));
    report("shared expert: gate (8 rows) vs CPU", h_gate, i8row_ref(gate, hqx, T), 2e-6);
    report("shared expert: up (8 rows) vs CPU", h_up, i8row_ref(up, hqx, T), 2e-6);
    std::vector<double> gref(T);
    for (int t = 0; t < T; ++t) {
        double acc = 0;
        for (int i = 0; i < E; ++i) acc += (double) bf16_to_float(gin[i]) * x[(size_t) t * E + i];
        gref[t] = acc;
    }
    report("shared expert: gate_inp dot vs CPU", h_g, gref, 1e-5);
    const std::vector<double> dref = i8row_ref(down, hqh, T);
    std::vector<double> oref((size_t) T * E);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < E; ++i) oref[(size_t) t * E + i] = dref[(size_t) t * E + i] / (1.0 + std::exp(-gref[t]));
    report("shared expert: out (8 rows) vs CPU", h_out, oref, 1e-5);
    {   // the whole expert in double from the floats: the two q8_1 roundings' error
        std::vector<double> xd(x.begin(), x.end());
        const std::vector<double> fg = i8row_float_ref(gate, xd, T), fu = i8row_float_ref(up, xd, T);
        std::vector<double> hd((size_t) T * FF);
        for (size_t i = 0; i < hd.size(); ++i) hd[i] = fg[i] / (1.0 + std::exp(-fg[i])) * fu[i];
        const std::vector<double> fd = i8row_float_ref(down, hd, T);
        std::vector<double> fo((size_t) T * E);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < E; ++i) fo[(size_t) t * E + i] = fd[(size_t) t * E + i] / (1.0 + std::exp(-gref[t]));
        report("shared expert: out vs float (q8_1 error)", h_out, fo, 3e-2);
    }
    // a row's bits in windows of 1, 2 and 3 rows (the one-launch paths) and alone
    {
        NativeSharedWeights n1 = nw;
        n1.q8_1 = zeros<uint8_t>(bk::native_q8_1_bytes(E, T));
        bool same = true;
        for (const auto& [t0, n] : {std::pair{0, 1}, std::pair{3, 1}, std::pair{7, 1}, std::pair{2, 2}, std::pair{4, 3}, std::pair{1, 5}}) {
            shared_expert_multi(n, dx + (size_t) t0 * E, n1, dgin, sg, su, g, out, E, FF, st);
            cudaStreamSynchronize(st);
            const std::vector<float> o = host(out, (size_t) n * E);
            same = same && std::memcmp(o.data(), h_out.data() + (size_t) t0 * E, 4 * o.size()) == 0;
        }
        std::printf("%-44s %s\n", "  rows alone / in 2,3,5 vs in 8", same ? "bitwise" : "FAIL");
        failures += !same;
        // the scalar gate from the router's pair GEMV (gate_inp null, g ready): the same bits
        std::vector<uint16_t> rw((size_t) NX * E);
        {
            const std::vector<float> f = randn(rw.size(), 0.05f);
            for (size_t i = 0; i < rw.size(); ++i) rw[i] = float_to_bf16(f[i]);
        }
        uint16_t* drw = dev(rw);
        float* logits = zeros<float>((size_t) T * NX);
        float* g2 = zeros<float>(T);
        cudaEvent_t ready;
        cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
        bk::bf16_gemv_fp32_mmvf_pair(dx, E, drw, logits, NX, NX, dgin, g2, 1, 1, E, T, st);
        cudaEventRecord(ready, st);
        shared_expert_multi(T, dx, n1, nullptr, sg, su, g2, out, E, FF, st, ready);
        cudaStreamSynchronize(st);
        const std::vector<float> o = host(out, (size_t) T * E);
        same_bits("  gate from the router's pair vs own", o.data(), h_out.data(), 4 * o.size());
        // the projections alone: shared_expert_multi before its gate (a gate of exactly 1)
        std::vector<float> ones(T, 100.f);
        float* gbig = dev(ones);
        shared_expert_multi(T, dx, n1, nullptr, sg, su, gbig, out, E, FF, st);
        float* out_rows = zeros<float>((size_t) T * E);
        bk::native_quantize_q8_1(dx, n1.q8_1, E, T, st);
        shared_expert_multi_rows(T, n1, sg, su, out_rows, E, FF, st);
        cudaStreamSynchronize(st);
        const std::vector<float> a = host(out, (size_t) T * E), b = host(out_rows, (size_t) T * E);
        same_bits("  shared_expert_multi_rows vs ungated", a.data(), b.data(), 4 * a.size());
        {   // the combine with the gate folded in and the sum sent as LL words: the bits of the gated row's combine
            const std::vector<float> parts = randn((size_t) T * K * E);
            std::vector<float> w((size_t) T * K);
            std::uniform_real_distribution<float> u(0.01f, 0.3f);
            for (auto& v : w) v = u(rng);
            float *dp = dev(parts), *dw = dev(w), *gated = dev(h_out), *ref = zeros<float>((size_t) T * E);
            float* got = zeros<float>((size_t) T * E);
            uint2 *ll0 = zeros<uint2>((size_t) T * E), *ll1 = zeros<uint2>((size_t) T * E);
            uint32_t* seq = dev(std::vector<uint32_t>{4u});
            native_moe_combine_multi(dp, dw, gated, ref, E, K, T, st);
            CombineMore more;
            more.shared_gate = g2;
            native_moe_combine_multi(dp, dw, out_rows, got, E, K, T, st, more);
            cudaStreamSynchronize(st);
            const std::vector<float> r = host(ref, (size_t) T * E), q = host(got, (size_t) T * E);
            same_bits("  combine, gate folded vs the gated row", q.data(), r.data(), 4 * q.size());
            more.peer_ll[0] = ll0;
            more.peer_ll[1] = ll1;
            more.seq = seq;
            for (int i = 0; i < 3; ++i) native_moe_combine_multi(dp, dw, out_rows, got, E, K, T, st, more);
            cudaStreamSynchronize(st);
            const std::vector<float> q2 = host(got, (size_t) T * E);
            same_bits("  combine, sent: the sum", q2.data(), r.data(), 4 * q2.size());
            // exchange 5: its words in the odd buffer, the even one untouched, the count left to the reader
            const std::vector<uint2> odd = host(ll1, (size_t) T * E), even = host(ll0, (size_t) T * E);
            std::vector<float> sums(odd.size());
            bool flags = host(seq, 1)[0] == 4u;
            for (size_t i = 0; i < odd.size(); ++i) {
                uint32_t u;
                constexpr int tile = granite::kernels::kLlTile;
                const size_t j = (i / tile) * (2 * tile) + i % tile;
                std::memcpy(&u, reinterpret_cast<const char*>(odd.data()) + 4 * j, 4);
                u ^= granite::kernels::kLlEscape;
                std::memcpy(&sums[i], &u, 4);
                flags = flags && even[i].x == 0u && even[i].y == 0u;
            }
            same_bits("  combine, sent: the LL words' values", sums.data(), r.data(), 4 * sums.size());
            std::printf("%-44s %s\n", "  combine, sent: odd buffer, count kept", flags ? "ok" : "FAIL");
            failures += !flags;
            more.peer_ll[0] = more.peer_ll[1] = nullptr;
            more.seq = nullptr;
            const double plain = time_us([&] { native_moe_combine_multi(dp, dw, gated, ref, E, K, 1, st); });
            const double gate_only = time_us([&] { native_moe_combine_multi(dp, dw, out_rows, got, E, K, 1, st, more); });
            more.peer_ll[0] = ll0;
            more.peer_ll[1] = ll1;
            more.seq = seq;
            std::printf("  combine 1 row: %.2f us, gate folded %.2f us, and sent (same card) %.2f us\n", plain, gate_only,
                        time_us([&] { native_moe_combine_multi(dp, dw, out_rows, got, E, K, 1, st, more); }));
            const double sent = time_us([&] { native_moe_combine_multi(dp, dw, out_rows, got, E, K, T, st, more); });
            std::printf("  combine sent (same card) %d rows: %.2f us, %.1f GB/s\n", T, sent,
                        (double) T * E * (K + 3) * sizeof(float) / sent / 1e3);
            cudaFree(dp); cudaFree(dw); cudaFree(gated); cudaFree(ref); cudaFree(got); cudaFree(ll0); cudaFree(ll1); cudaFree(seq);
        }
        cudaEventDestroy(ready);
        cudaFree(drw); cudaFree(logits); cudaFree(g2); cudaFree(gbig); cudaFree(out_rows); cudaFree(n1.q8_1);
    }
    std::printf("  shared expert: 1 row %.2f us, 3 rows %.2f us, 8 rows %.2f us\n",
                time_us([&] { shared_expert_multi(1, dx, nw, dgin, sg, su, g, out, E, FF, st); }),
                time_us([&] { shared_expert_multi(3, dx, nw, dgin, sg, su, g, out, E, FF, st); }),
                time_us([&] { shared_expert_multi(8, dx, nw, dgin, sg, su, g, out, E, FF, st); }));
    // the fallback for other weight types (Q8_0): up beside gate on a second stream, the same bits
    {
        auto q80 = [&](int n_in, int n_out) {
            std::vector<uint8_t> b((size_t) n_out * (n_in / 32) * 34);
            std::uniform_int_distribution<int> c(-127, 127);
            for (size_t blk = 0; blk < b.size() / 34; ++blk) {
                const uint16_t d = 0x1400;   // 2^-10
                std::memcpy(b.data() + blk * 34, &d, 2);
                for (int i = 0; i < 32; ++i) b[blk * 34 + 2 + i] = (uint8_t) (int8_t) c(rng);
            }
            return dev(b);
        };
        NativeSharedWeights q{8, 8, 8, q80(E, FF), q80(E, FF), q80(FF, E), zeros<uint8_t>(bk::native_q8_1_bytes(E, T))};
        cudaStream_t s2;
        cudaStreamCreate(&s2);
        cudaEvent_t join;
        cudaEventCreateWithFlags(&join, cudaEventDisableTiming);
        float* o1 = zeros<float>((size_t) T * E);
        float* o2 = zeros<float>((size_t) T * E);
        bk::native_quantize_q8_1(dx, q.q8_1, E, T, st);
        shared_expert_multi_rows(T, q, sg, su, o1, E, FF, st);
        bk::native_quantize_q8_1(dx, q.q8_1, E, T, st);
        cudaEvent_t q_ready;
        cudaEventCreateWithFlags(&q_ready, cudaEventDisableTiming);
        cudaEventRecord(q_ready, st);
        cudaStreamWaitEvent(s2, q_ready, 0);
        shared_expert_multi_rows(T, q, sg, su, o2, E, FF, st, s2, join);
        cudaStreamSynchronize(st);
        const std::vector<float> a = host(o1, (size_t) T * E), b = host(o2, (size_t) T * E);
        same_bits("  Q8_0 weights: up on a second stream", a.data(), b.data(), 4 * a.size());
        cudaEventDestroy(join); cudaEventDestroy(q_ready); cudaStreamDestroy(s2);
        cudaFree(o1); cudaFree(o2); cudaFree(const_cast<void*>(q.gate_data)); cudaFree(const_cast<void*>(q.up_data));
        cudaFree(const_cast<void*>(q.down_data)); cudaFree(q.q8_1);
    }
    cudaFree(dg); cudaFree(du); cudaFree(dd); cudaFree(dgin); cudaFree(dx); cudaFree(nw.q8_1); cudaFree(sg); cudaFree(su);
    cudaFree(g); cudaFree(out); cudaFree(qx); cudaFree(qh);
}

// ---- the MoE combine ---------------------------------------------------------------------------------------------

void test_combine(cudaStream_t st) {
    constexpr int T = 8;
    const std::vector<float> parts = randn((size_t) T * K * E), shared = randn((size_t) T * E);
    std::vector<float> w((size_t) T * K);
    std::uniform_real_distribution<float> u(0.01f, 0.3f);
    for (auto& v : w) v = u(rng);
    float *dp = dev(parts), *ds = dev(shared), *dw = dev(w), *out = zeros<float>((size_t) T * E), *one = zeros<float>(E);
    for (const bool with_shared : {true, false}) {
        native_moe_combine_multi(dp, dw, with_shared ? ds : nullptr, out, E, K, T, st);
        cudaStreamSynchronize(st);
        const std::vector<float> got = host(out, (size_t) T * E);
        std::vector<double> ref((size_t) T * E);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < E; ++i) {
                double s = with_shared ? shared[(size_t) t * E + i] : 0.0;
                for (int e = 0; e < K; ++e) s += (double) parts[((size_t) t * K + e) * E + i] * w[(size_t) t * K + e];
                ref[(size_t) t * E + i] = s;
            }
        report(with_shared ? "combine (8 rows, + shared) vs CPU" : "combine (8 rows, no shared) vs CPU", got, ref, 1e-6);
        bool same = true;
        for (int t : {0, 4, 7}) {
            native_moe_combine_multi(dp + (size_t) t * K * E, dw + (size_t) t * K, with_shared ? ds + (size_t) t * E : nullptr,
                                     one, E, K, 1, st);
            cudaStreamSynchronize(st);
            same = same && std::memcmp(host(one, E).data(), got.data() + (size_t) t * E, 4 * (size_t) E) == 0;
        }
        std::printf("%-44s %s\n", "  a row alone vs in 8", same ? "bitwise" : "FAIL");
        failures += !same;
    }
    std::printf("  combine: 1 row %.2f us, 8 rows %.2f us\n",
                time_us([&] { native_moe_combine_multi(dp, dw, ds, out, E, K, 1, st); }),
                time_us([&] { native_moe_combine_multi(dp, dw, ds, out, E, K, T, st); }));
    cudaFree(dp); cudaFree(ds); cudaFree(dw); cudaFree(out); cudaFree(one);
}

// ---- the W8A8 head -----------------------------------------------------------------------------------------------

// w8a8_quantize's rounding, step for step in FP32 (IEEE division and product, nearest-even)
void quantize_ref(const float* x, int n, std::vector<int8_t>& q, float& s) {
    float amax = 0.f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    s = amax / 127.0f;
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    q.resize(n);
    for (int i = 0; i < n; ++i) q[i] = (int8_t) std::max(-127, std::min(127, (int) std::nearbyint(x[i] * inv)));
}

void test_draft_rows(cudaStream_t st) {
    constexpr int split = V / 2 + 8;
    auto scores = randn(8 * V);
    for (int t = 0; t < 8; ++t)
        std::fill_n(scores.begin() + t * V + split, 32, -1.f);
    float* logits = dev(scores);
    int32_t* ids = zeros<int32_t>(V);
    for (int nt : {0, 1, 3, 8}) {
        std::vector<int32_t> ref;
        for (const DraftRange r : {DraftRange{0, split, 32768, 0}, DraftRange{split, V - split, 0, 512}}) {
            draft_row_map(nt ? logits : nullptr, V, nt, r, ids + ref.size(), st);
            for (int i = 0; i < r.prefix; ++i) ref.push_back(i);
            for (int i = r.prefix; i < r.rows - r.suffix; i += r.group) {
                int pick = i;
                float best = -INFINITY;
                for (int j = i; j < std::min(i + r.group, r.rows - r.suffix); ++j)
                    for (int t = 0; t < nt; ++t) {
                        const float x = scores[t * V + r.first + j];
                        if (x > best) { best = x; pick = j; }
                    }
                ref.push_back(pick);
            }
            for (int i = r.rows - r.suffix; i < r.rows; ++i) ref.push_back(i);
        }
        cudaStreamSynchronize(st);
        same_bits("draft rows vs CPU, including ties and tails", host(ids, ref.size()).data(), ref.data(), ref.size() * 4);
        const int boundary = DraftRange{0, split, 32768, 0}.size();
        std::vector<float> lp(7 * bk::kLogprobStride, -1.f), expected = lp;
        for (int t = 0; t < 7; ++t)
            for (int j = 0; j < 16; ++j) {
                const int i = t * bk::kLogprobStride + 2 + 2 * j;
                const int k = j == 0 ? -1 : j <= 2 ? boundary + j - 2 : (int) (rng() % ref.size());
                const int token = k < 0 ? k : ref[k] + (k < boundary ? 0 : split);
                std::memcpy(&lp[i], &k, 4);
                std::memcpy(&expected[i], &token, 4);
            }
        float* dl = dev(lp);
        draft_map_tokens(dl, 7, 16, ids, boundary, split, st);
        cudaStreamSynchronize(st);
        same_bits("draft ids in both shards vs CPU", host(dl, lp.size()).data(), expected.data(), lp.size() * 4);
        cudaFree(dl);
    }
    cudaFree(logits); cudaFree(ids);
}

void test_head(cudaStream_t st) {
    constexpr int TMAX = 100;
    const size_t plane_bytes = w8a8_plane_bytes(V, E);
    std::vector<uint8_t> plane(plane_bytes, 0);
    {
        uint64_t z = 0x9e3779b97f4a7c15ull;
        for (size_t i = 0; i < (size_t) V * E; i += 8) {
            z ^= z << 13; z ^= z >> 7; z ^= z << 17;
            for (int b = 0; b < 8; ++b) {
                const int8_t c = (int8_t) (uint8_t) (z >> (8 * b));
                plane[i + b] = (uint8_t) (c == -128 ? -127 : c);
            }
        }
        std::uniform_real_distribution<float> s(0.5f, 1.5f);
        float* sc = reinterpret_cast<float*>(plane.data() + (plane_bytes - 4 * (size_t) V));
        for (int r = 0; r < V; ++r) sc[r] = s(rng) / 127.f / std::sqrt((float) E);
    }
    const int8_t* codes = reinterpret_cast<const int8_t*>(plane.data());
    const float* wsc = reinterpret_cast<const float*>(plane.data() + (plane_bytes - 4 * (size_t) V));
    expect("w8a8_plane_bytes: codes, then 16-byte aligned scales",
           plane_bytes == (((size_t) V * E + 15) & ~(size_t) 15) + 4 * (size_t) V);
    uint8_t* dplane = dev(plane);
    const std::vector<float> x = randn((size_t) TMAX * E);
    float* dx = dev(x);
    std::vector<std::vector<int8_t>> q(TMAX);
    std::vector<float> sa(TMAX);
    for (int t = 0; t < TMAX; ++t) quantize_ref(x.data() + (size_t) t * E, E, q[t], sa[t]);
    auto logit_ref = [&](int t, int r) {
        const int8_t* w = codes + (size_t) r * E;
        int dot = 0;
        for (int i = 0; i < E; ++i) dot += (int) w[i] * (int) q[t][i];
        return (double) dot * sa[t] * wsc[r];
    };
    // windows of several widths, each its own activation buffer (key)
    const int widths[] = {1, 2, 3, 5, 8, 9, TMAX};
    std::vector<char> keys(16);
    float* y = zeros<float>((size_t) TMAX * V);
    std::vector<float> y8, y100;
    std::vector<float> y_prev;
    bool width_same = true;
    for (int wi = 0; wi < 7; ++wi) {
        const int nc = widths[wi];
        w8a8_quantize(dx, &keys[wi], E, nc, st);
        cudaMemsetAsync(y, 0xff, 4 * (size_t) nc * V, st);
        w8a8_head(dplane, E, V, &keys[wi], nc, y, st);
        cudaStreamSynchronize(st);
        std::vector<float> got = host(y, (size_t) nc * V);
        if (wi > 0)   // the tokens this window shares with the last
            width_same = width_same && std::memcmp(got.data(), y_prev.data(), 4 * y_prev.size()) == 0;
        if (nc == 8) y8 = got;
        if (nc == TMAX) y100 = got;
        y_prev = std::move(got);
    }
    std::printf("%-44s %s\n", "head: a token's logits in 1..100 wide", width_same ? "bitwise" : "FAIL");
    failures += !width_same;
    {   // sampled rows of every token of the widest window (its tensor-core path)
        std::vector<int> rows;
        for (int r = 0; r < 16; ++r) { rows.push_back(r); rows.push_back(V - 1 - r); }
        std::uniform_int_distribution<int> pick(0, V - 1);
        for (int i = 0; i < 1024; ++i) rows.push_back(pick(rng));
        std::vector<float> got;
        std::vector<double> ref, fref;
        for (int t = 0; t < TMAX; ++t)
            for (int r : rows) {
                got.push_back(y100[(size_t) t * V + r]);
                ref.push_back(logit_ref(t, r));
                double f = 0;
                for (int i = 0; i < E; ++i) f += (double) codes[(size_t) r * E + i] * x[(size_t) t * E + i];
                fref.push_back(f * wsc[r]);
            }
        report("head: 1056 rows x 100 tokens vs CPU", got, ref, 1e-6);
        report("head: same vs float activations (int8 err)", got, fref, 3e-2);
    }
    for (int t : {0, 7}) {   // every row of two tokens of the 8-wide window (its warp-a-row path), and their argmax
        std::vector<double> ref(V);
        for (int r = 0; r < V; ++r) ref[r] = logit_ref(t, r);
        const std::vector<float> got(y8.begin() + (size_t) t * V, y8.begin() + (size_t) (t + 1) * V);
        char what[96];
        std::snprintf(what, sizeof what, "head: token %d, all %d rows vs CPU", t, V);
        report(what, got, ref, 1e-6);
        const int ga = (int) (std::max_element(got.begin(), got.end()) - got.begin());
        const int ca = (int) (std::max_element(ref.begin(), ref.end()) - ref.begin());
        std::snprintf(what, sizeof what, "  argmax (GPU %d, CPU %d)", ga, ca);
        expect(what, ga == ca || std::fabs(ref[ga] - ref[ca]) <= 1e-6 * std::fabs(ref[ca]));
    }
    {   // selected rows, read in place: the same bits as those rows of the whole head
        constexpr int NR = 1000;
        std::vector<int32_t> ids(NR);
        std::uniform_int_distribution<int> pick(0, V - 1);
        for (auto& v : ids) v = pick(rng);
        ids[3] = -1;
        ids[500] = -7;
        int32_t* di = dev(ids);
        constexpr int ld = NR + 13;
        float* yr = zeros<float>((size_t) TMAX * ld);
        bool same = true;
        for (const auto& [wi, nc] : {std::pair{4, 8}, std::pair{6, TMAX}}) {
            w8a8_head_rows(dplane, E, V, di, NR, &keys[wi], nc, yr, ld, st);
            cudaStreamSynchronize(st);
            const std::vector<float> got = host(yr, (size_t) nc * ld);
            const std::vector<float>& full = nc == 8 ? y8 : y100;
            for (int t = 0; t < nc; ++t)
                for (int i = 0; i < NR; ++i) {
                    const float a = got[(size_t) t * ld + i], b = full[(size_t) t * V + std::max(ids[i], 0)];
                    same = same && std::memcmp(&a, &b, 4) == 0;
                }
        }
        std::printf("%-44s %s\n", "head_rows (1000 ids, 8 and 100 tokens)", same ? "bitwise" : "FAIL");
        failures += !same;
        cudaFree(di); cudaFree(yr);
    }
    {   // two cards' parts: the whole plane's first rows, then a plane of the rest, each at the full row stride
        const int split = V / 2 + 8, rest = V - split;
        const size_t rest_bytes = w8a8_plane_bytes(rest, E);
        std::vector<uint8_t> tail(rest_bytes, 0);
        std::memcpy(tail.data(), codes + (size_t) split * E, (size_t) rest * E);
        std::memcpy(tail.data() + (rest_bytes - 4 * (size_t) rest), wsc + split, 4 * (size_t) rest);
        uint8_t* dtail = dev(tail);
        bool same = true;
        for (const auto& [wi, nc] : {std::pair{0, 1}, std::pair{4, 8}, std::pair{6, TMAX}}) {
            cudaMemsetAsync(y, 0xff, 4 * (size_t) nc * V, st);
            w8a8_head_part(dplane, E, V, 0, split, &keys[wi], nc, y, V, st);
            const int chunk = nc == 1 ? 49152 : 32768;
            for (int i = 0; i < rest; i += chunk)
                w8a8_head_part(dtail, E, rest, i, std::min(chunk, rest - i), &keys[wi], nc, y + split + i, V, st);
            cudaStreamSynchronize(st);
            const std::vector<float> got = host(y, (size_t) nc * V);
            w8a8_head(dplane, E, V, &keys[wi], nc, y, st);
            cudaStreamSynchronize(st);
            same = same && std::memcmp(got.data(), host(y, (size_t) nc * V).data(), 4 * got.size()) == 0;
        }
        std::printf("%-44s %s\n", "head_part: two parts = the whole (1, 8, 100)", same ? "bitwise" : "FAIL");
        failures += !same;
        cudaFree(dtail);
    }
    for (const auto& [wi, nc] : {std::pair{0, 1}, std::pair{4, 8}, std::pair{6, TMAX}}) {
        const double us = time_us([&] { w8a8_head(dplane, E, V, &keys[wi], nc, y, st); }, 20);
        std::printf("  head %d x %d, %d token%s: %.1f us, %.0f GB/s\n", V, E, nc, nc > 1 ? "s" : "", us,
                    (double) plane_bytes / us / 1e3);
    }
    std::printf("  w8a8_quantize 8 tokens: %.2f us\n", time_us([&] { w8a8_quantize(dx, &keys[4], E, 8, st); }));
    cudaFree(dplane); cudaFree(dx); cudaFree(y);
}

// ---- the W4A8 head --------------------------------------------------------------------------------------------

// A host plane of n rows in w4a8_plane_bytes' layout: codes [n/32][E/32][32][16], then FP16 scales [n/32][E/32][32]
struct Plane4 {
    int rows = 0;
    std::vector<uint8_t> bytes;
    const uint8_t* group(int r, int b) const { return bytes.data() + (((size_t) (r / 32) * (E / 32) + b) * 32 + r % 32) * 16; }
    uint16_t scale(int r, int b) const {
        uint16_t h;
        std::memcpy(&h, bytes.data() + (size_t) rows * E / 2 + (((size_t) (r / 32) * (E / 32) + b) * 32 + r % 32) * 2, 2);
        return h;
    }
};

// rows [first, first + n) of `p` as a plane of their own
Plane4 plane4_rows(const Plane4& p, int first, int n) {
    Plane4 o;
    o.rows = n;
    o.bytes.resize(w4a8_plane_bytes(n, E));
    std::memcpy(o.bytes.data(), p.bytes.data() + (size_t) first * E / 2, (size_t) n * E / 2);
    std::memcpy(o.bytes.data() + (size_t) n * E / 2, p.bytes.data() + (size_t) p.rows * E / 2 + (size_t) first * E / 16,
                (size_t) n * E / 16);
    return o;
}

void test_head4(cudaStream_t st) {
    constexpr int TMAX = 100;
    Plane4 pl;
    pl.rows = V;
    pl.bytes.resize(w4a8_plane_bytes(V, E));
    expect("w4a8_plane_bytes: codes, then FP16 group scales", pl.bytes.size() == (size_t) V * E / 2 + (size_t) V * E / 16);
    {
        uint64_t z = 0x2545f4914f6cdd1dull;
        for (size_t i = 0; i < (size_t) V * E / 2; i += 8) {
            z ^= z << 13; z ^= z >> 7; z ^= z << 17;
            std::memcpy(pl.bytes.data() + i, &z, 8);
        }
        std::uniform_int_distribution<int> ex(6, 8), man(0, 1023);   // positive FP16 scales, 2^-9 to 2^-6
        for (size_t i = 0; i < (size_t) V * E / 32; ++i) {
            const uint16_t h = (uint16_t) ((ex(rng) << 10) | man(rng));
            std::memcpy(pl.bytes.data() + (size_t) V * E / 2 + 2 * i, &h, 2);
        }
    }
    uint8_t* dplane = dev(pl.bytes);
    const std::vector<float> x = randn((size_t) TMAX * E);
    float* dx = dev(x);
    std::vector<std::vector<int8_t>> q(TMAX);
    std::vector<float> sa(TMAX);
    for (int t = 0; t < TMAX; ++t) quantize_ref(x.data() + (size_t) t * E, E, q[t], sa[t]);
    auto code = [&](int r, int i) {
        const uint8_t c = pl.group(r, i / 32)[i % 16];
        return (int) ((i % 32) < 16 ? c & 15 : c >> 4) - 8;
    };
    // the kernel's arithmetic step for step in FP32: each group's exact dot, the groups in order by FMA, the token scale
    auto logit_exact = [&](int t, int r) {
        float acc = 0.0f;
        for (int b = 0; b < E / 32; ++b) {
            int dot = 0;
            for (int i = b * 32; i < b * 32 + 32; ++i) dot += code(r, i) * (int) q[t][i];
            acc = std::fma(half_to_float(pl.scale(r, b)), (float) dot, acc);
        }
        return acc * sa[t];
    };
    auto logit_float = [&](int t, int r) {   // the same weights on the float activations
        double f = 0;
        for (int i = 0; i < E; ++i) f += (double) half_to_float(pl.scale(r, i / 32)) * code(r, i) * x[(size_t) t * E + i];
        return f;
    };
    const int widths[] = {1, 2, 3, 5, 8, 9, TMAX};
    std::vector<char> keys(16);
    float* y = zeros<float>((size_t) TMAX * V);
    std::vector<float> y8, y100, y_prev;
    bool width_same = true;
    for (int wi = 0; wi < 7; ++wi) {
        const int nc = widths[wi];
        w8a8_quantize(dx, &keys[wi], E, nc, st);
        cudaMemsetAsync(y, 0xff, 4 * (size_t) nc * V, st);
        w4a8_head_part(dplane, E, V, V, &keys[wi], nc, y, V, st);
        cudaStreamSynchronize(st);
        std::vector<float> got = host(y, (size_t) nc * V);
        if (wi > 0) width_same = width_same && std::memcmp(got.data(), y_prev.data(), 4 * y_prev.size()) == 0;
        if (nc == 8) y8 = got;
        if (nc == TMAX) y100 = got;
        y_prev = std::move(got);
    }
    std::printf("%-44s %s\n", "head4: a token's logits in 1..100 wide", width_same ? "bitwise" : "FAIL");
    failures += !width_same;
    {   // sampled rows of every token of the widest window
        std::vector<int> rows;
        for (int r = 0; r < 40; ++r) { rows.push_back(r); rows.push_back(V - 1 - r); }
        std::uniform_int_distribution<int> pick(0, V - 1);
        for (int i = 0; i < 1000; ++i) rows.push_back(pick(rng));
        bool exact = true;
        std::vector<float> got;
        std::vector<double> fref;
        for (int t = 0; t < TMAX; ++t)
            for (int r : rows) {
                const float a = y100[(size_t) t * V + r], b = logit_exact(t, r);
                exact = exact && std::memcmp(&a, &b, 4) == 0;
                if (t % 10 == 0) {
                    got.push_back(a);
                    fref.push_back(logit_float(t, r));
                }
            }
        std::printf("%-44s %s\n", "head4: 1080 rows x 100 tokens vs FP32 steps", exact ? "bitwise" : "FAIL");
        failures += !exact;
        report("head4: same vs float activations (int8 err)", got, fref, 3e-2);
    }
    for (int t : {0, 7}) {   // every row of two tokens of the 8-wide window, and their argmax
        bool exact = true;
        int ca = 0;
        float cv = -INFINITY;
        for (int r = 0; r < V; ++r) {
            const float a = y8[(size_t) t * V + r], b = logit_exact(t, r);
            exact = exact && std::memcmp(&a, &b, 4) == 0;
            if (b > cv) cv = b, ca = r;
        }
        const int ga = (int) (std::max_element(y8.begin() + (size_t) t * V, y8.begin() + (size_t) (t + 1) * V) -
                              (y8.begin() + (size_t) t * V));
        char what[96];
        std::snprintf(what, sizeof what, "head4: token %d, all %d rows vs FP32 steps", t, V);
        std::printf("%-44s %s\n", what, exact ? "bitwise" : "FAIL");
        failures += !exact;
        std::snprintf(what, sizeof what, "  argmax (GPU %d, CPU %d)", ga, ca);
        expect(what, ga == ca);
    }
    {   // two cards' parts: the whole plane's first rows, then a plane of the rest, each at the full row stride
        const int split = V / 2 + 32, rest = V - split;
        uint8_t* dtail = dev(plane4_rows(pl, split, rest).bytes);
        bool same = true;
        for (const auto& [wi, nc] : {std::pair{0, 1}, std::pair{4, 8}, std::pair{6, TMAX}}) {
            cudaMemsetAsync(y, 0xff, 4 * (size_t) nc * V, st);
            w4a8_head_part(dplane, E, V, split, &keys[wi], nc, y, V, st);
            w4a8_head_part(dtail, E, rest, rest, &keys[wi], nc, y + split, V, st);
            cudaStreamSynchronize(st);
            const std::vector<float> got = host(y, (size_t) nc * V);
            same = same && std::memcmp(got.data(), y100.data(), 4 * got.size()) == 0;   // a token's bits at any width
        }
        std::printf("%-44s %s\n", "head4 parts: two parts = the whole (1, 8, 100)", same ? "bitwise" : "FAIL");
        failures += !same;
        cudaFree(dtail);
    }
    {
        bool refused = false;
        try {
            w4a8_head_part(dplane, E, V, V - 16, &keys[0], 1, y, V, st);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        expect("head4: rows not in blocks of 32 refused", refused);
    }
    const int half = V / 2;
    for (const auto& [wi, nc, rows] : {std::tuple{0, 1, V}, std::tuple{0, 1, half}, std::tuple{4, 8, half},
                                       std::tuple{6, TMAX, half}}) {
        const double us = time_us([&] { w4a8_head_part(dplane, E, V, rows, &keys[wi], nc, y, V, st); }, 20);
        std::printf("  head4 %d x %d, %d token%s: %.1f us, %.0f GB/s\n", rows, E, nc, nc > 1 ? "s" : "", us,
                    (double) w4a8_plane_bytes(rows, E) / us / 1e3);
    }
    cudaFree(dplane); cudaFree(dx); cudaFree(y);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    cudaStream_t st;
    cudaStreamCreate(&st);   // ordered after the default stream's memsets
    try {
        test_router(st);
        test_shared_expert(st);
        test_combine(st);
        test_head(st);
        test_head4(st);
        test_draft_rows(st);
    } catch (const std::exception& e) {
        std::printf("exception: %s\n", e.what());
        return 1;
    }
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("CUDA error: %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf("%s (%d failure%s)\n", failures ? "FAIL" : "PASS", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
