// src/models/qwen4exp/kernels/i8_gemm_test.cu - the int8 products (i8_gemm.hpp) against a CPU reference, bit for bit:
// the CPU sums each output exactly in int32 and applies the kernels' float expression, (float) sum * s_token * s_row
// (rounded to BF16 or FP16 for StoreBF16 and StoreF16). Random weights and activations at real widths, every epilogue,
// several segments in one call; a token's outputs must not depend on how many tokens share the call. quantize against the
// CPU's rounding (codes and scales exact).
// --bench: a microbench line per shape instead (us, TOPS, GB/s). Exit 77 without a GPU.
#include "granite/models/qwen4exp/kernels/i8_gemm.hpp"
#include "granite/kernels/f16_bits.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace i8 = granite::models::qwen4exp::kernels::i8;

namespace {

constexpr int kMaxT = 2048;
int fails = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        s += 0x9e3779b97f4a7c15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float uniform() { return (float) (next() >> 40) * (1.0f / 16777216.0f); }   // [0, 1)
    int8_t code() { return (int8_t) ((int) (next() % 255) - 127); }
};

uint32_t bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return u;
}
float from_bits(uint32_t u) {
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}
uint16_t bf16_rn(float v) {
    const uint32_t u = bits(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
// the nearest FP16, ties to even, the finite range's ends for what lies past them (half_bits.cuh)
uint16_t half_rn(float v) { return granite::kernels::f16_from_f32(std::clamp(v, -65504.0f, 65504.0f)); }
bool narrow(i8::Epilogue e) { return e == i8::Epilogue::StoreBF16 || e == i8::Epilogue::StoreF16; }
// the kernels' value of a sum (volatile: each product rounded to float on its own, never fused or kept wider)
float value(int32_t s, float sa, float sw) {
    volatile float a = (float) s;
    volatile float b = a * sa;
    volatile float c = b * sw;
    return c;
}

void parallel_for(int n, const auto& f) {
    const int nt = std::max(1, std::min<int>(n, (int) std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i)
        th.emplace_back([&, i] {
            for (int j = i; j < n; j += nt) f(j);
        });
    for (auto& t : th) t.join();
}

int32_t dot(const int8_t* a, const int8_t* b, int K) {
    int32_t s = 0;
    for (int k = 0; k < K; ++k) s += (int32_t) a[k] * (int32_t) b[k];
    return s;
}

// ---- activations: kMaxT rows of K values, rounded by the CPU; a T-token call reads the first T rows ----

struct Acts {
    int K;
    i8::In in;
    std::vector<uint8_t> raw;      // kMaxT x K values of type `in`
    std::vector<int8_t> codes;     // the CPU's codes [kMaxT][K]
    std::vector<float> scales;     // [kMaxT]
    void* d_raw = nullptr;
};

float raw_value(const Acts& a, int64_t i) {
    if (a.in == i8::In::F32) return reinterpret_cast<const float*>(a.raw.data())[i];
    const uint16_t h = reinterpret_cast<const uint16_t*>(a.raw.data())[i];
    if (a.in == i8::In::BF16) return from_bits((uint32_t) h << 16);
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}

Acts make_acts(int K, i8::In in, uint64_t seed) {
    Acts a;
    a.K = K;
    a.in = in;
    const size_t es = in == i8::In::F32 ? 4 : 2;
    a.raw.resize((size_t) kMaxT * K * es);
    Rng r{seed};
    for (int t = 0; t < kMaxT; ++t) {
        const float amp = t == 0 ? 0.0f : 0.05f + 8.0f * r.uniform();   // row 0 all zeros: scale 0, every code 0
        for (int k = 0; k < K; ++k) {
            float v = amp * (r.uniform() + r.uniform() + r.uniform() - 1.5f);
            if (t % 7 == 3 && k == (t * 13) % K) v = 40.0f * amp + 1.0f;   // an outlier now and then
            const size_t i = (size_t) t * K + k;
            if (in == i8::In::F32) {
                reinterpret_cast<float*>(a.raw.data())[i] = v;
            } else if (in == i8::In::BF16) {
                reinterpret_cast<uint16_t*>(a.raw.data())[i] = bf16_rn(v);
            } else {
                const __half h = __float2half_rn(v);
                reinterpret_cast<uint16_t*>(a.raw.data())[i] = __half_raw(h).x;
            }
        }
    }
    a.codes.resize((size_t) kMaxT * K);
    a.scales.resize(kMaxT);
    for (int t = 0; t < kMaxT; ++t) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(raw_value(a, (int64_t) t * K + k)));
        volatile float s = amax / 127.0f;
        volatile float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        a.scales[t] = s;
        for (int k = 0; k < K; ++k) {
            volatile float p = raw_value(a, (int64_t) t * K + k) * inv;
            const int q = (int) std::nearbyint((float) p);
            a.codes[(size_t) t * K + k] = (int8_t) std::max(-127, std::min(127, q));
        }
    }
    ck(cudaMalloc(&a.d_raw, a.raw.size()), "malloc raw");
    ck(cudaMemcpy(a.d_raw, a.raw.data(), a.raw.size(), cudaMemcpyHostToDevice), "upload raw");
    return a;
}

// the plane of the first T rows, rounded on the GPU and checked against the CPU's codes and scales
void* plane_of(const Acts& a, int T) {
    void* plane = nullptr;
    const size_t bytes = i8::plane_bytes(T, a.K);
    ck(cudaMalloc(&plane, bytes), "malloc plane");
    i8::quantize(a.d_raw, a.in, T, a.K, a.K, plane, nullptr);
    std::vector<int8_t> codes((size_t) T * a.K);
    std::vector<float> sc(T);
    ck(cudaMemcpy(codes.data(), plane, codes.size(), cudaMemcpyDeviceToHost), "quantize");
    ck(cudaMemcpy(sc.data(), i8::plane_scales(plane, T, a.K), T * 4, cudaMemcpyDeviceToHost), "quantize");
    int bad = 0;
    for (size_t i = 0; i < codes.size(); ++i) bad += codes[i] != a.codes[i];
    for (int t = 0; t < T; ++t) bad += bits(sc[t]) != bits(a.scales[t]);
    if (bad) {
        ++fails;
        std::printf("FAIL quantize K=%d T=%d: %d codes or scales differ\n", a.K, T, bad);
    }
    return plane;
}

// ---- weights: N rows of K codes with their scales, in a plane (scales after the codes) and a second copy of the
// scales apart; the CPU's exact sums against every activation row ----

struct Weight {
    int N, K;
    std::vector<int8_t> codes;
    std::vector<float> scales;
    std::vector<int32_t> sums;   // [kMaxT][N]
    void* d_plane = nullptr;
    float* d_scales = nullptr;   // the same scales outside the plane
};

Weight make_weight(int N, int K, const Acts& a, uint64_t seed) {
    Weight w;
    w.N = N;
    w.K = K;
    Rng r{seed};
    w.codes.resize((size_t) N * K);
    for (auto& c : w.codes) c = r.code();
    for (int k = 0; k < K; ++k) w.codes[k] = 127;   // row 0 at the extremes
    w.scales.resize(N);
    for (auto& s : w.scales) s = 1e-4f + 0.02f * r.uniform();
    w.sums.resize((size_t) kMaxT * N);
    parallel_for(kMaxT, [&](int t) {
        const int8_t* ar = a.codes.data() + (size_t) t * K;
        for (int n = 0; n < N; ++n) w.sums[(size_t) t * N + n] = dot(ar, w.codes.data() + (size_t) n * K, K);
    });
    ck(cudaMalloc(&w.d_plane, i8::plane_bytes(N, K)), "malloc weight");
    ck(cudaMemcpy(w.d_plane, w.codes.data(), w.codes.size(), cudaMemcpyHostToDevice), "upload weight");
    ck(cudaMemcpy(i8::plane_scales(w.d_plane, N, K), w.scales.data(), (size_t) N * 4, cudaMemcpyHostToDevice), "upload");
    ck(cudaMalloc(&w.d_scales, (size_t) N * 4), "malloc scales");
    ck(cudaMemcpy(w.d_scales, w.scales.data(), (size_t) N * 4, cudaMemcpyHostToDevice), "upload scales");
    return w;
}

// ---- one output of a call and its check ----

struct Out {
    const Weight* w;
    int row0 = 0;                 // output row r reads weight row row0 + r
    bool own_scales = true;       // the plane's scales (false: the copy apart)
    int rows;
    int64_t ld;
    void* d_dst = nullptr;
};

i8::Segment segment(const Out& o) {
    const int8_t* base = static_cast<const int8_t*>(o.w->d_plane) + (size_t) o.row0 * o.w->K;
    i8::Segment s{base, o.rows, o.d_dst, o.ld};
    if (!o.own_scales) s.scales = o.w->d_scales + o.row0;
    return s;
}

constexpr uint32_t kGuard32 = 0x7fc0dead;
constexpr uint16_t kGuard16 = 0x7fc1;

// guards all over the destination
void prepare(Out& o, int T, i8::Epilogue epi) {
    const bool half = narrow(epi);
    const size_t n = (size_t) T * o.ld, bytes = n * (half ? 2 : 4);
    if (o.d_dst == nullptr) ck(cudaMalloc(&o.d_dst, (size_t) kMaxT * o.ld * 4), "malloc dst");
    if (half) {
        std::vector<uint16_t> h(n, kGuard16);
        ck(cudaMemcpy(o.d_dst, h.data(), bytes, cudaMemcpyHostToDevice), "upload dst");
        return;
    }
    const std::vector<uint32_t> w(n, kGuard32);
    ck(cudaMemcpy(o.d_dst, w.data(), bytes, cudaMemcpyHostToDevice), "upload dst");
}

// the outputs against the CPU, bit for bit; returns the FP32 outputs (Store) for the cross-T check
std::vector<uint32_t> verify(const Out& o, const Acts& a, int T, i8::Epilogue epi, const char* what) {
    const bool half = narrow(epi);
    const size_t n = (size_t) T * o.ld;
    std::vector<uint32_t> got32;
    std::vector<uint16_t> got16;
    if (half) {
        got16.resize(n);
        ck(cudaMemcpy(got16.data(), o.d_dst, n * 2, cudaMemcpyDeviceToHost), what);
    } else {
        got32.resize(n);
        ck(cudaMemcpy(got32.data(), o.d_dst, n * 4, cudaMemcpyDeviceToHost), what);
    }
    std::vector<int> bad(T, 0), first(T, -1);
    parallel_for(T, [&](int t) {
        for (int64_t r = 0; r < o.ld; ++r) {
            const size_t i = (size_t) t * o.ld + r;
            uint32_t want, got;
            if (r >= o.rows) {
                want = half ? kGuard16 : kGuard32;
            } else {
                const int wr = o.row0 + (int) r;
                const float v = value(o.w->sums[(size_t) t * o.w->N + wr], a.scales[t], o.w->scales[wr]);
                if (half) {
                    want = epi == i8::Epilogue::StoreBF16 ? bf16_rn(v) : half_rn(v);
                } else {
                    want = bits(v);
                }
            }
            got = half ? got16[i] : got32[i];
            if (got != want) {
                if (bad[t]++ == 0) first[t] = (int) r;
            }
        }
    });
    int total = 0;
    for (int t = 0; t < T; ++t) {
        if (bad[t] && total == 0) {
            const int r = first[t];
            std::printf("FAIL %s: token %d row %d (and %d more in the token)\n", what, t, r, bad[t] - 1);
        }
        total += bad[t];
    }
    if (total) ++fails;
    return got32;
}

const char* epi_name(i8::Epilogue e) {
    return e == i8::Epilogue::Store ? "store" : e == i8::Epilogue::StoreBF16 ? "bf16" : "f16";
}

// the largest first: the others are checked against its rows
constexpr int kTs[] = {2048, 1300, 511, 128, 64, 9, 8, 3, 1};
constexpr i8::Epilogue kEpis[] = {i8::Epilogue::Store, i8::Epilogue::StoreBF16, i8::Epilogue::StoreF16};

struct Planes {
    std::vector<void*> by_t;   // the plane of kTs[i]'s first tokens
};

// one call of `outs` (one segment each) at every T and every epilogue
void run_calls(std::vector<Out>& outs, const Acts& a, const Planes& pl, const char* name, int& cases) {
    std::vector<std::vector<uint32_t>> full(outs.size());   // the largest T's Store outputs
    for (int ti = 0; ti < (int) (sizeof kTs / sizeof kTs[0]); ++ti) {
        const int T = kTs[ti];
        for (const i8::Epilogue epi : kEpis) {
            std::vector<i8::Segment> segs;
            for (auto& o : outs) {
                prepare(o, T, epi);
                segs.push_back(segment(o));
            }
            i8::gemm_segmented(segs.data(), (int) segs.size(), a.K, pl.by_t[ti], T, epi, nullptr);
            ck(cudaDeviceSynchronize(), name);
            for (size_t i = 0; i < outs.size(); ++i) {
                char what[160];
                std::snprintf(what, sizeof what, "%s seg %zu (%d rows) T=%d %s", name, i, outs[i].rows, T, epi_name(epi));
                std::vector<uint32_t> got = verify(outs[i], a, T, epi, what);
                ++cases;
                if (epi != i8::Epilogue::Store) continue;
                // a token's outputs are the same bits whatever the token count of the call
                if (full[i].empty()) {
                    full[i] = std::move(got);
                } else if (std::memcmp(full[i].data(), got.data(), (size_t) T * outs[i].ld * 4) != 0) {
                    ++fails;
                    std::printf("FAIL %s: the first %d tokens differ from the same tokens in a larger call\n", what, T);
                }
            }
        }
    }
    for (auto& o : outs) {
        cudaFree(o.d_dst);
        o.d_dst = nullptr;
    }
}

Planes planes_of(const Acts& a) {
    Planes p;
    for (const int T : kTs) p.by_t.push_back(plane_of(a, T));
    return p;
}

int parity() {
    int cases = 0;
    struct Group {
        int K;
        i8::In in;
        std::vector<int> ns;
    };
    const Group groups[] = {{2048, i8::In::F32, {8192, 4096, 512, 128, 2048}}, {4096, i8::In::BF16, {2048}}, {512, i8::In::F16, {2048}},
                            {256, i8::In::F32, {2048}}};
    for (const Group& g : groups) {
        const auto t0 = std::chrono::steady_clock::now();
        Acts a = make_acts(g.K, g.in, 0x1234 + g.K);
        const Planes pl = planes_of(a);
        std::vector<Weight> ws_list;
        ws_list.reserve(g.ns.size());
        for (const int n : g.ns) ws_list.push_back(make_weight(n, g.K, a, 0x9876 + n * 31 + g.K));
        const double prep = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const int before = fails;
        for (const Weight& w : ws_list) {
            char name[64];
            std::snprintf(name, sizeof name, "K=%d N=%d", g.K, w.N);
            std::vector<Out> one(1);
            one[0].w = &w;
            one[0].rows = w.N;
            one[0].ld = w.N + (w.N == 512 ? 6 : 0);   // a padded row stride now and then
            run_calls(one, a, pl, name, cases);
        }
        std::printf("%s single segments K=%d N=", fails == before ? "OK" : "FAIL", g.K);
        for (const int n : g.ns) std::printf("%d ", n);
        std::printf("(CPU reference %.1f s)\n", prep);
        if (g.K == 2048) {
            const Weight &w8k = ws_list[0], &w4k = ws_list[1], &w512 = ws_list[2], &w128 = ws_list[3];
            // five segments: whole planes with their own scales, and row slices of a larger matrix with the scales apart
            int b = fails;
            std::vector<Out> five(5);
            five[0].w = &w4k, five[0].rows = 4096, five[0].ld = 4096;
            five[1].w = &w8k, five[1].row0 = 1000, five[1].own_scales = false, five[1].rows = 512, five[1].ld = 520;
            five[2].w = &w128, five[2].rows = 128, five[2].ld = 130;
            five[3].w = &w8k, five[3].row0 = 4096, five[3].own_scales = false, five[3].rows = 2048, five[3].ld = 2048;
            five[4].w = &w512, five[4].rows = 512, five[4].ld = 512;
            run_calls(five, a, pl, "five segments", cases);
            std::printf("%s five segments in one call (4096, 512, 128, 2048, 512 rows)\n", fails == b ? "OK" : "FAIL");
            b = fails;
            std::vector<Out> three(3);
            three[0].w = &w128, three[0].rows = 128, three[0].ld = 128;
            three[1].w = &w8k, three[1].row0 = 6000, three[1].own_scales = false, three[1].rows = 384, three[1].ld = 384;
            three[2].w = &w8k, three[2].rows = 8192, three[2].ld = 8192;
            run_calls(three, a, pl, "three segments", cases);
            std::printf("%s three segments in one call (128, 384, 8192 rows)\n", fails == b ? "OK" : "FAIL");
        }
        for (Weight& w : ws_list) {
            cudaFree(w.d_plane);
            cudaFree(w.d_scales);
        }
        for (void* p : pl.by_t) cudaFree(p);
        cudaFree(a.d_raw);
    }
    std::printf("%s: %d calls checked bit for bit, %d failures\n", fails ? "FAIL" : "OK", cases, fails);
    return fails ? 1 : 0;
}

// ---- microbench: the median of timed calls; TOPS against the int MACs, GB/s against the bytes the call must move ----

int bench() {
    struct Shape {
        int K, N;
    };
    const Shape shapes[] = {{2048, 6144}, {2048, 2048}, {2048, 512}, {256, 2048}};
    const int Ts[] = {100, 512, 1024, 4096};
    void *dst = nullptr, *w = nullptr, *act = nullptr;
    ck(cudaMalloc(&dst, (size_t) 8192 * 8192 * 4), "malloc dst");
    Rng r{5};
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (const Shape& sh : shapes) {
        ck(cudaMalloc(&w, i8::plane_bytes(sh.N, sh.K)), "malloc w");
        ck(cudaMalloc(&act, i8::plane_bytes(8192, sh.K)), "malloc act");
        {
            std::vector<int8_t> h(i8::plane_bytes(8192, sh.K));
            for (auto& c : h) c = r.code();
            float* s = reinterpret_cast<float*>(h.data() + (i8::plane_bytes(8192, sh.K) - 8192 * 4));
            for (int i = 0; i < 8192; ++i) s[i] = 0.01f;
            ck(cudaMemcpy(w, h.data(), i8::plane_bytes(sh.N, sh.K) - (size_t) sh.N * 4, cudaMemcpyHostToDevice), "w");
            ck(cudaMemcpy(i8::plane_scales(w, sh.N, sh.K), s, (size_t) sh.N * 4, cudaMemcpyHostToDevice), "w");
            ck(cudaMemcpy(act, h.data(), h.size(), cudaMemcpyHostToDevice), "act");
        }
        for (const int T : Ts) {
            // the plane of T tokens: its scales right after its T rows of codes
            const std::vector<float> sa(T, 0.01f);
            ck(cudaMemcpy(i8::plane_scales(act, T, sh.K), sa.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "scales");
            for (const i8::Epilogue epi : {i8::Epilogue::Store, i8::Epilogue::StoreBF16}) {
                const i8::Segment s{w, sh.N, dst, sh.N};
                const auto call = [&] { i8::gemm_segmented(&s, 1, sh.K, act, T, epi, nullptr); };
                for (int i = 0; i < 3; ++i) call();
                ck(cudaDeviceSynchronize(), "warm-up");
                std::vector<float> ms;
                const auto start = std::chrono::steady_clock::now();
                const auto wall0 = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                while (ms.size() < 20 || std::chrono::steady_clock::now() - start < std::chrono::milliseconds(400)) {
                    cudaEventRecord(e0);
                    call();
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float t = 0;
                    cudaEventElapsedTime(&t, e0, e1);
                    ms.push_back(t);
                }
                ck(cudaGetLastError(), "bench");
                const auto wall1 = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                std::sort(ms.begin(), ms.end());
                const double us = 1e3 * ms[ms.size() / 2], spread = 1e3 * (ms[ms.size() * 9 / 10] - ms[ms.size() / 10]);
                const double ops = 2.0 * T * sh.N * sh.K;
                const double bytes = (double) sh.N * sh.K + (double) T * sh.K + (double) T * sh.N * (epi == i8::Epilogue::Store ? 4 : 2);
                std::printf("bench K=%d N=%d T=%d %s: %.1f us (p10-p90 %.1f), %.1f TOPS, %.0f GB/s, %zu calls, "
                            "wall %lld-%lld ms\n",
                            sh.K, sh.N, T, epi_name(epi), us, spread, ops / us * 1e-6, bytes / us * 1e-3, ms.size(),
                            (long long) wall0, (long long) wall1);
            }
        }
        cudaFree(w);
        cudaFree(act);
    }
    cudaFree(dst);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    return do_bench ? bench() : parity();
}
