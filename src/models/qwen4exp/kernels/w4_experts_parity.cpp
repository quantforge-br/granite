// src/models/qwen4exp/kernels/w4_experts_parity.cpp - the int4 experts (w4_experts.hpp) against a CPU reference in double
// over ggml's dequantizer, at both widths: the tiles, a window's h and output, a chunk's with its weights folded to int8 as
// the kernels say they are, the activation rows and the sum of a row's parts. Then bit for bit: a window's outputs for every entry count, beside other groups, past the window's
// groups and from a replayed graph; a chunk's whatever entries stand beside them. Scales of both signs, a row without
// values, one of equal values and one past what an fp16 scale holds. Exit 77 without a GPU.
//   w4_experts_parity            the checks
//   w4_experts_parity --bench    microseconds a call, beside the kernels of IQ3_S
#include "granite/ggml/ggml.h"
#include "granite/kernels/native_mmvq.hpp"
#include "granite/models/qwen4exp/kernels/gsq_moe.hpp"
#include "granite/models/qwen4exp/kernels/gsq_prompt.hpp"
#include "granite/models/qwen4exp/kernels/i8_gemm.hpp"
#include "granite/models/qwen4exp/kernels/native_moe.hpp"
#include "granite/models/qwen4exp/kernels/w4_experts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace bk = granite::kernels;
namespace qk = granite::models::qwen4exp::kernels;
namespace gp = granite::models::qwen4exp::kernels::gsq_prompt;
namespace w4 = granite::models::qwen4exp::kernels::w4;
namespace i8 = granite::models::qwen4exp::kernels::i8;

namespace {

constexpr int N = 2048, T = w4::kWindowRows;
constexpr size_t kBlock = 18, kQ8 = 36, kRec = 272;   // bytes of a Q4_0 block, a q8_1 block, 256 activations
constexpr double kHalfStep = 0x1p-25;                 // half of fp16's smallest step
std::mt19937 rng(11);
int failures = 0;
cudaStream_t work;

void must(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class V> V* zeros(size_t n) {
    void* p = nullptr;
    must(cudaMalloc(&p, n * sizeof(V) + 256), "memory");
    must(cudaMemset(p, 0, n * sizeof(V) + 256), "memory");
    return static_cast<V*>(p);
}
template <class V> void put(V* d, const std::vector<V>& h) { must(cudaMemcpy(d, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice), "copy"); }
template <class V> V* dev(const std::vector<V>& h) {
    V* p = zeros<V>(h.size());
    put(p, h);
    return p;
}
template <class V> std::vector<V> host(const V* d, size_t n) {
    must(cudaStreamSynchronize(work), "stream");
    std::vector<V> h(n);
    must(cudaMemcpy(h.data(), d, n * sizeof(V), cudaMemcpyDeviceToHost), "copy");
    return h;
}
void release(std::initializer_list<void*> all) {
    for (void* p : all) must(cudaFree(p), "free");
}
void verdict(const std::string& what, bool ok, const std::string& detail = "") {
    std::printf("%-46s %s%s\n", what.c_str(), detail.c_str(), ok ? "ok" : "FAIL");
    failures += !ok;
}
float half_at(const void* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return ggml_fp16_to_fp32(v);
}

// Q4_0 blocks of random codes under scales of either sign
std::vector<uint8_t> random_blobs(size_t bytes) {
    std::vector<uint8_t> b(bytes);
    for (uint8_t& v : b) v = (uint8_t) rng();
    for (size_t i = 0; i < bytes; i += kBlock) {
        const float d = (float) (1 + rng() % 1000) * 1e-5f;
        const uint16_t h = ggml_fp32_to_fp16(rng() & 1 ? d : -d);
        std::memcpy(&b[i], &h, 2);
    }
    return b;
}

// Rows of normal values; row 1 is zero, row 2 one value, and row 3 has a block past an fp16 scale.
std::vector<float> random_rows(int rows) {
    std::normal_distribution<float> normal;
    std::vector<float> x((size_t) rows * N);
    for (float& v : x) v = normal(rng);
    if (rows > 3) {
        std::fill_n(&x[N], N, 0.0f);
        std::fill_n(&x[2 * N], N, 1.5f);
        x[3 * N + 40] = 3e7f;
    }
    return x;
}
constexpr int kHugeRow = 3;
/// x to FP16, the finite range's ends for what lies past them; x keeps the values.
std::vector<uint16_t> to_half(std::vector<float>& x) {
    std::vector<uint16_t> h(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        h[i] = ggml_fp32_to_fp16(std::clamp(x[i], -65504.0f, 65504.0f));
        x[i] = ggml_fp16_to_fp32(h[i]);
    }
    return h;
}

// Activation rows on the host: 256 codes and 8 scales at a time.
struct Rows {
    std::vector<uint8_t> b;
    int cols;
    const int8_t* codes(int row, int col) const { return reinterpret_cast<const int8_t*>(&b[at(row, col)]) + col % 256; }
    double scale(int row, int col) const { return half_at(&b[at(row, col) + 256 + (size_t) (col % 256 / 32) * 2]); }
    size_t at(int row, int col) const { return ((size_t) row * (cols / 256) + col / 256) * kRec; }
};

// Experts as the pack holds them, on the device as tiles, and dequantized.
struct Experts {
    int n, ff;
    qk::ExpertBlob L;
    std::vector<uint8_t> raw;
    uint8_t* tiles;
    std::vector<std::vector<float>> w;   // [expert]: gate rows, up rows, down rows
    Experts(int count, int width) : n(count), ff(width), L(w4::layout(width)), raw(random_blobs(count * L.bytes)), tiles(dev(raw)) {
        w4::tile(L, tiles, n, work);
        for (int e = 0; e < n; ++e) {
            w.emplace_back((size_t) 3 * ff * N);
            ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(&raw[(size_t) e * L.bytes], w.back().data(), (int64_t) 3 * ff * N);
        }
    }
    ~Experts() { release({tiles}); }
    const float* gate(int e, int r) const { return &w[(size_t) e][(size_t) r * N]; }
    const float* up(int e, int r) const { return gate(e, ff + r); }
    const float* down(int e, int r) const { return &w[(size_t) e][(size_t) 2 * ff * N + (size_t) r * ff]; }
};

struct Dot {
    double sum = 0, size = 0;   // the terms' magnitudes added up: what bounds the rounding of an fp32 sum
};
Dot dot(const float* w, const Rows& x, int row, int cols) {
    Dot d;
    for (int j = 0; j < cols; j += 32) {
        const int8_t* q = x.codes(row, j);
        double c = 0;
        for (int k = 0; k < 32; ++k) c += (double) w[j + k] * q[k];
        c *= x.scale(row, j);
        d.sum += c;
        d.size += std::abs(c);
    }
    return d;
}

// How far entries are from the reference, each in units of what its rounding may lose.
struct Error {
    double h = 0, out = 0;
    std::string text() const {
        char t[80];
        std::snprintf(t, sizeof t, "h %.2f, out %.2f of the bound  ", h, out);
        return t;
    }
    bool ok() const { return h <= 1 && out <= 1; }
};
// Entry `at` of h is expert e's on row `row` of x, and `out` its output, whose rounding adds `rel` of the value.
void compare(const Experts& s, int e, const Rows& x, int row, const Rows& h, int at, const std::function<double(int)>& out, double rel, Error& err) {
    for (int b = 0; b < s.ff; b += 32) {
        double want[32], slack[32], peak = 0;
        for (int k = 0; k < 32; ++k) {
            const Dot g = dot(s.gate(e, b + k), x, row, N), u = dot(s.up(e, b + k), x, row, N);
            const double sig = 1.0 / (1.0 + std::exp(-g.sum));
            want[k] = g.sum * sig * u.sum;
            slack[k] = 4e-6 * (g.size * std::abs(u.sum) + u.size * std::abs(g.sum) * sig) + 2e-6 * std::abs(want[k]);
            peak = std::max(peak, std::abs(want[k]));
        }
        const double d = h.scale(at, b);
        for (int k = 0; k < 32; ++k) {   // half a step, and what the scale's own rounding moves the largest code
            const double miss = std::abs(d * h.codes(at, b)[k] - want[k]), may = 0.5 * d + peak * 0x1p-11 + 128 * kHalfStep + slack[k];
            err.h = std::max(err.h, miss / may);
        }
    }
    for (int r = 0; r < N; ++r) {
        const Dot d = dot(s.down(e, r), h, at, s.ff);
        const double may = 4e-6 * d.size + rel * std::abs(d.sum) + (rel > 0 ? kHalfStep : 1e-30);
        err.out = std::max(err.out, std::abs(out(r) - d.sum) / may);
    }
}

void test_tiles(const Experts& s) {
    const std::vector<uint8_t> t = host(s.tiles, s.raw.size());
    bool ok = true;
    const auto matrix = [&](size_t at, int rows, int cols) {
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < cols; ++j) {
                const uint8_t* block = &s.raw[at + ((size_t) r * (cols / 32) + j / 32) * kBlock];
                const int k = j % 32, code = (k < 16 ? block[2 + k] & 15 : block[2 + k - 16] >> 4) - 8;
                const uint8_t* unit = &t[at + (size_t) (r / 16) * (cols / 64) * 576 + (size_t) (j / 64) * 576];
                const int step = j / 32 % 2, g = r % 8, lower = r % 16 / 8;
                const uint8_t pair = unit[(4 * g + k / 8) * 16 + step * 8 + lower * 4 + k % 4];
                const int8_t high = (int8_t) (k % 8 < 4 ? pair & 0xf0 : pair << 4);
                ok = ok && high == 16 * code && !std::memcmp(unit + 512 + g * 8 + step * 4 + lower * 2, block, 2);
            }
    };
    for (int e = 0; e < s.n; ++e) {
        matrix((size_t) e * s.L.bytes, 2 * s.ff, N);
        matrix((size_t) e * s.L.bytes + s.L.down_off, N, s.ff);
    }
    verdict("tiles " + std::to_string(s.ff), ok);
}

// q8_1 blocks as activation rows
Rows rows_of(const std::vector<uint8_t>& q8, int rows) {
    Rows r{std::vector<uint8_t>((size_t) rows * (N / 256) * kRec), N};
    for (size_t b = 0; b < (size_t) rows * (N / 32); ++b) {
        uint8_t* to = &r.b[b / 8 * kRec];
        std::memcpy(to + b % 8 * 32, &q8[b * kQ8 + 4], 32);
        std::memcpy(to + 256 + b % 8 * 2, &q8[b * kQ8], 2);
    }
    return r;
}

constexpr int kCap = 8 * T;
struct Window {
    const qk::ExpertPlan p = qk::expert_plan(zeros<int32_t>((size_t) qk::expert_plan_words(kCap)), kCap);
    uint8_t *xq, *scratch;
    float* out = zeros<float>((size_t) kCap * N);
    int entries = 0;
    explicit Window(int ff) : xq(zeros<uint8_t>((size_t) T * (N / 32) * kQ8)), scratch(zeros<uint8_t>(std::max(qk::gsq_moe_scratch_bytes(kCap, ff), w4::row_bytes(kCap, ff)))) {}
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;
    ~Window() { release({p.counts, xq, scratch, out}); }

    // group g: expert `experts[g]` on the rows `rows[g]`; entry i writes row i of out
    void plan(const uint8_t* blobs, size_t stride, const std::vector<int>& experts, const std::vector<std::vector<int>>& rows) {
        std::vector<int32_t> t, d;
        std::vector<qk::ExpertGroup> to;
        for (size_t g = 0; g < experts.size(); ++g) {
            to.push_back({(unsigned long long) (blobs + (size_t) experts[g] * stride), (int32_t) t.size(), (int32_t) rows[g].size()});
            t.insert(t.end(), rows[g].begin(), rows[g].end());
        }
        entries = (int) t.size();
        d.resize(t.size());
        std::iota(d.begin(), d.end(), 0);
        to.resize(kCap);   // the groups past the plan's: no entries
        put(p.groups, to), put(p.tok, t), put(p.dst, d), put(p.counts, std::vector<int32_t>{(int32_t) experts.size(), entries});
    }
    std::vector<float> run(const qk::ExpertBlob& L, int cap) {
        w4::window(L, p, cap, xq, scratch, out, work);
        return host(out, (size_t) entries * N);
    }
};

void test_window(const Experts& s) {
    const std::string name = "window " + std::to_string(s.ff);
    const std::vector<float> x = random_rows(T);
    float* dx = dev(x);
    Window w(s.ff);
    bk::native_quantize_q8_1(dx, w.xq, N, T, work);
    const Rows xr = rows_of(host(w.xq, (size_t) T * (N / 32) * kQ8), T);

    // every expert on every row
    std::vector<int> experts(s.n), all(T);
    std::iota(experts.begin(), experts.end(), 0);
    std::iota(all.begin(), all.end(), 0);
    w.plan(s.tiles, s.L.bytes, experts, std::vector<std::vector<int>>(s.n, all));
    const std::vector<float> base = w.run(s.L, kCap);
    const Rows h{host(w.scratch, w4::row_bytes(w.entries, s.ff)), s.ff};
    Error err;
    bool finite = true;
    for (int i = 0; i < w.entries; ++i) {
        for (int r = 0; r < N; ++r) finite = finite && std::isfinite(base[(size_t) i * N + r]);
        if (i % T != kHugeRow) compare(s, i / T, xr, i % T, h, i, [&](int r) { return (double) base[(size_t) i * N + r]; }, 0, err);
    }
    verdict(name, err.ok() && finite, err.text());

    const auto same = [&](const std::vector<float>& got, int i, int e, int row) {
        return !std::memcmp(&got[(size_t) i * N], &base[((size_t) e * T + row) * N], N * sizeof(float));
    };
    bool counts = true;
    for (int n = 1; n <= T; ++n) {
        std::vector<int> rows(n);
        for (int i = 0; i < n; ++i) rows[i] = (3 * i + n) % T;
        w.plan(s.tiles, s.L.bytes, {n % s.n}, {rows});
        const std::vector<float> got = w.run(s.L, n % 2 ? 1 : kCap);
        for (int i = 0; i < n; ++i) counts = counts && same(got, i, n % s.n, rows[i]);
    }
    verdict(name + ", any number of entries", counts);

    std::vector<int> many;
    std::vector<std::vector<int>> rows;
    for (int g = 0; g < kCap; ++g) many.push_back((5 * g + 1) % s.n), rows.push_back({(7 * g + 2) % T});
    w.plan(s.tiles, s.L.bytes, many, rows);
    std::vector<float> got = w.run(s.L, kCap);
    bool groups = true;
    for (int g = 0; g < kCap; ++g) groups = groups && same(got, g, many[g], rows[g][0]);
    verdict(name + ", as many groups as it can have", groups);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    must(cudaStreamBeginCapture(work, cudaStreamCaptureModeRelaxed), "capture");
    w4::window(s.L, w.p, kCap, w.xq, w.scratch, w.out, work);
    must(cudaStreamEndCapture(work, &graph), "capture");
    must(cudaGraphInstantiate(&exec, graph, 0), "graph");
    bool replay = true;
    for (int pass = 0; pass < 3; ++pass) {
        const std::vector<std::vector<int>> r = {{pass, pass + 1, pass + 4}, {pass + 2}};
        const std::vector<int> e = {pass % s.n, (pass + 1) % s.n};
        w.plan(s.tiles, s.L.bytes, e, r);
        must(cudaGraphLaunch(exec, work), "graph");
        got = host(w.out, (size_t) w.entries * N);
        for (int i = 0; i < 3; ++i) replay = replay && same(got, i, e[0], r[0][i]);
        replay = replay && same(got, 3, e[1], r[1][0]);
    }
    verdict(name + ", replayed", replay);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    release({dx});
}

constexpr int kPartTops = N / w4::kPartRun;   // scales of a part

// A chunk's plan and buffers: `rows` rows of x, and per expert the rows it takes.
struct Prompt {
    w4::Chunk c;
    std::vector<int32_t> bounds{0}, tok, dst;
    Prompt(const Experts& s, const uint16_t* tops, const int8_t* xq, const float* xs, const std::vector<std::vector<int>>& rows) {
        for (const std::vector<int>& r : rows) {
            tok.insert(tok.end(), r.begin(), r.end());
            bounds.push_back((int32_t) tok.size());
        }
        const int pairs = (int) tok.size();
        dst.resize(tok.size());
        std::iota(dst.begin(), dst.end(), 0);
        std::shuffle(dst.begin(), dst.end(), rng);
        c.experts = s.tiles;
        c.n_expert = (int) rows.size();
        c.pairs = pairs;
        c.bounds = dev(bounds);
        c.tok = dev(tok);
        c.dst = dev(dst);
        c.xq = xq;
        c.xs = xs;
        c.tops = tops;
        c.h = zeros<uint16_t>((size_t) pairs * s.ff);
        c.map = zeros<int32_t>(w4::map_entries(pairs, c.n_expert));
        c.parts = {zeros<int8_t>((size_t) pairs * N), zeros<uint16_t>((size_t) pairs * kPartTops)};
    }
    Prompt(const Prompt&) = delete;
    Prompt& operator=(const Prompt&) = delete;
    ~Prompt() { release({(void*) c.bounds, (void*) c.tok, (void*) c.dst, c.h, c.map, c.parts.codes, c.parts.tops}); }
};

// An expert's weights as a chunk multiplies them: int8 under one scale a row, gate rows, up rows, down rows.
struct Folded {
    std::vector<std::vector<int8_t>> w;
    std::vector<double> scale;
    std::vector<uint16_t> tops;   // each row's largest group scale, without sign
    Folded(const Experts& s, int e) {
        const auto matrix = [&](size_t at, int rows, int cols) {
            for (int r = 0; r < rows; ++r) {
                const uint8_t* row = &s.raw[(size_t) e * s.L.bytes + at + (size_t) r * (cols / 32) * kBlock];
                uint16_t top = 0;
                for (int j = 0; j < cols / 32; ++j) {
                    uint16_t d;
                    std::memcpy(&d, row + j * kBlock, 2);
                    top = std::max<uint16_t>(top, d & 0x7fff);
                }
                const float in = top ? 254.0f / ggml_fp16_to_fp32(top) : 0.0f;
                std::vector<int8_t> f((size_t) cols);
                for (int j = 0; j < cols; ++j) {
                    const uint8_t* block = row + j / 32 * kBlock;
                    const int k = j % 32, q = (k < 16 ? block[2 + k] & 15 : block[2 + k - 16] >> 4) - 8;
                    f[(size_t) j] = (int8_t) std::floor(q * std::nearbyint((double) half_at(block) * in) / 16 + 0.5);
                }
                w.push_back(std::move(f));
                scale.push_back((double) ggml_fp16_to_fp32(top) * 16 / 254);
                tops.push_back(top);
            }
        };
        matrix(0, s.ff, N);
        matrix(s.L.up_off, s.ff, N);
        matrix(s.L.down_off, N, s.ff);
    }
    double dot(int row, const int8_t* x, double sx) const {
        const std::vector<int8_t>& f = w[(size_t) row];
        int64_t sum = 0;
        for (size_t j = 0; j < f.size(); ++j) sum += (int64_t) f[j] * x[j];
        return (double) sum * scale[(size_t) row] * sx;
    }
};

// Entry `at` of h and its output against expert f's on row x of codes under scale sx, in units of what rounding may lose.
void compare_chunk(const Folded& f, int ff, const int8_t* x, double sx, const uint16_t* h,
                   const int8_t* out, const uint16_t* tops, Error& err) {
    std::vector<double> v((size_t) ff);
    double top = 0;
    for (int r = 0; r < ff; ++r) {
        const double g = f.dot(r, x, sx), u = f.dot(ff + r, x, sx), want = g / (1.0 + std::exp(-g)) * u;
        const double got = v[(size_t) r] = ggml_fp16_to_fp32(h[r]);
        top = std::max(top, std::abs(got));
        err.h = std::max(err.h, std::abs(got - want) / ((0x1p-11 + 2e-6 * (1 + std::abs(g))) * std::abs(want) + kHalfStep));
    }
    std::vector<int8_t> q((size_t) ff);
    for (int r = 0; r < ff && top > 0; ++r) q[(size_t) r] = (int8_t) std::nearbyint(v[(size_t) r] * (double) (127.0f / (float) top));   // rounded once
    for (int r = 0; r < N; ++r) {
        const double want = f.dot(2 * ff + r, q.data(), top / 127), step = ggml_fp16_to_fp32(tops[r / w4::kPartRun]) / 127;
        err.out = std::max(err.out,
                           std::abs(out[r] * step - want) / ((0x1p-11 + 2e-6) * std::abs(want) + kHalfStep + 0.5001 * step));
    }
}

void test_chunk(const Experts& s) {
    const std::string name = "chunk " + std::to_string(s.ff);
    constexpr int R = 150;
    std::vector<float> x = random_rows(R);
    uint16_t* half = dev(to_half(x));
    int8_t *xq = zeros<int8_t>((size_t) R * N), *plane = zeros<int8_t>(i8::plane_bytes(R, N)), *ref = zeros<int8_t>(i8::plane_bytes(R, N));
    float* xs = i8::plane_scales(plane, R, N);
    w4::quantize(half, xq, plane, xs, R, work);
    i8::quantize(half, i8::In::F16, R, N, N, ref, work);
    const std::vector<int8_t> codes = host(plane, i8::plane_bytes(R, N)), turned = host(xq, (size_t) R * N);
    const std::vector<float> scales = host(xs, R);
    bool order = true;   // of a step's 32 columns: 8 t + j at 4 t + j, 8 t + 4 + j at 16 + 4 t + j
    for (size_t i = 0; i < turned.size(); ++i) order = order && turned[i / 32 * 32 + i % 32 / 8 * 4 + i % 8 / 4 * 16 + i % 4] == codes[i];
    verdict("activation rows, i8_gemm's codes and scales", codes == host(ref, i8::plane_bytes(R, N)));
    verdict("activation rows, the products' order", order);

    uint16_t* tops = zeros<uint16_t>(w4::tops_count(s.L, s.n));
    w4::row_tops(s.L, s.tiles, s.n, tops, work);
    const std::vector<uint16_t> all = host(tops, w4::tops_count(s.L, s.n));
    std::vector<Folded> folded;
    bool same_tops = true;
    for (int e = 0; e < s.n; ++e) {
        folded.emplace_back(s, e);
        same_tops = same_tops && std::equal(folded.back().tops.begin(), folded.back().tops.end(), all.begin() + (std::ptrdiff_t) (all.size() / s.n * e));
    }
    verdict("rows' largest scales " + std::to_string(s.ff), same_tops);

    // experts without entries, with one, a block of them, one more, and tails of a tile, two and three
    std::vector<std::vector<int>> rows(s.n);
    const int counts[] = {1, 0, 128, 129, 37, 11, 0, 21};
    for (int e = 0; e < s.n; ++e) {
        std::vector<int> r(R);
        std::iota(r.begin(), r.end(), 0);
        std::shuffle(r.begin(), r.end(), rng);
        rows[e].assign(r.begin(), r.begin() + counts[e % 8]);
    }
    rows[2][0] = kHugeRow;
    const Prompt p(s, tops, xq, xs, rows);
    w4::chunk(s.L, p.c, work);
    const std::vector<int8_t> parts = host(p.c.parts.codes, (size_t) p.c.pairs * N);
    const std::vector<uint16_t> part_tops = host(p.c.parts.tops, (size_t) p.c.pairs * kPartTops);
    const std::vector<uint16_t> h = host(p.c.h, (size_t) p.c.pairs * s.ff);
    Error err;
    bool finite = true;
    for (int e = 0; e < s.n; ++e)
        for (int i = p.bounds[e]; i < p.bounds[e + 1]; ++i) {
            const int8_t* y = &parts[(size_t) p.dst[i] * N];
            const uint16_t* t = &part_tops[(size_t) p.dst[i] * kPartTops];
            for (int j = 0; j < kPartTops; ++j) {   // the run's largest value is 127 steps, whatever the block had beside it
                int most = 0;
                for (int r = 0; r < w4::kPartRun; ++r) most = std::max(most, std::abs((int) y[j * w4::kPartRun + r]));
                finite = finite && std::isfinite(ggml_fp16_to_fp32(t[j])) && most == (t[j] ? 127 : 0);
            }
            const int k = i - p.bounds[e];
            if (p.tok[i] != kHugeRow && (k % 8 == 0 || p.bounds[e + 1] - i < 8 || (k > 60 && k < 70)))
                compare_chunk(folded[(size_t) e], s.ff, &codes[(size_t) p.tok[i] * N], scales[(size_t) p.tok[i]],
                              &h[(size_t) i * s.ff], y, t, err);
        }
    verdict(name, err.ok() && finite, err.text());

    // the same pairs, an expert's in the other order and without its first five
    std::vector<std::vector<int>> less = rows;
    for (std::vector<int>& r : less) {
        std::reverse(r.begin(), r.end());
        if (r.size() > 5) r.resize(r.size() - 5);
    }
    const Prompt q(s, tops, xq, xs, less);
    w4::chunk(s.L, q.c, work);
    const std::vector<int8_t> other = host(q.c.parts.codes, (size_t) q.c.pairs * N);
    const std::vector<uint16_t> other_tops = host(q.c.parts.tops, (size_t) q.c.pairs * kPartTops);
    bool same = true;
    for (int e = 0; e < s.n; ++e)
        for (size_t i = 0; i < less[e].size(); ++i) {
            const size_t a = (size_t) q.dst[q.bounds[e] + i], b = (size_t) p.dst[p.bounds[e] + rows[e].size() - 1 - i];
            same = same && !std::memcmp(&other[a * N], &parts[b * N], N) &&
                   !std::memcmp(&other_tops[a * kPartTops], &part_tops[b * kPartTops], kPartTops * 2);
        }
    verdict(name + ", any entries beside", same);
    release({half, xq, plane, ref, tops});
}

void test_combine() {
    constexpr int R = 9, K = 8;
    std::normal_distribution<float> normal;
    std::uniform_int_distribution<int> any(-127, 127);
    std::vector<int8_t> parts((size_t) R * K * N);
    std::vector<uint16_t> tops((size_t) R * K * kPartTops), shared((size_t) R * N);
    for (int8_t& v : parts) v = (int8_t) any(rng);
    for (uint16_t& v : tops) v = ggml_fp32_to_fp16(std::abs(normal(rng)));
    for (uint16_t& v : shared) v = ggml_fp32_to_fp16(normal(rng));
    std::vector<float> weights(R * K), gate(R);
    for (std::vector<float>* v : {&weights, &gate})
        for (float& f : *v) f = normal(rng);
    const w4::Parts dp{dev(parts), dev(tops)};
    float *dw = dev(weights), *dg = dev(gate);
    uint16_t *ds = dev(shared), *out = zeros<uint16_t>((size_t) R * N);
    w4::combine(dp, dw, ds, dg, out, R, work);
    const std::vector<uint16_t> got = host(out, (size_t) R * N);
    double worst = 0;
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < N; ++j) {
            const double last = (double) ggml_fp16_to_fp32(shared[(size_t) r * N + j]) / (1.0 + std::exp(-(double) gate[r]));
            double sum = last, size = std::abs(last);
            for (int k = 0; k < K; ++k) {
                const size_t part = (size_t) r * K + k;
                const double v = parts[part * N + j] *
                                 (double) ggml_fp16_to_fp32(tops[part * kPartTops + j / w4::kPartRun]) / 127 * weights[part];
                sum += v, size += std::abs(v);
            }
            const double y = ggml_fp16_to_fp32(got[(size_t) r * N + j]);   // half an FP16 step at most: 2^-11 of it, or 2^-25
            worst = std::max(worst, std::abs(y - sum) / (1e-6 * size + std::max(0x1p-11 * std::abs(sum), 0x1p-25)));
        }
    char t[48];
    std::snprintf(t, sizeof t, "%.2f of the bound  ", worst);
    verdict("a row's parts together", worst <= 1, t);
    release({dp.codes, dp.tops, dw, ds, dg, out});
}

double time_us(const std::function<void(int)>& f, int n) {
    for (int i = 0; i < 8; ++i) f(i);
    must(cudaStreamSynchronize(work), "stream");
    std::vector<double> t;
    for (int rep = 0; rep < 9; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) f(i);
        must(cudaStreamSynchronize(work), "stream");
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// A layer of 256 experts, eight a row: windows that take other experts each call, and chunks.
void bench(int ff) {
    constexpr int NE = 256, K = 8, kPlans = 16;
    enum Way { kInt4, kIq3s, kWays };
    const char* names[kWays] = {"int4", "IQ3_S"};
    const qk::ExpertBlob L = w4::layout(ff), G = qk::gsq_layout(GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S, ff);
    uint8_t* blobs[kWays] = {dev(random_blobs(NE * L.bytes)), nullptr};
    w4::tile(L, blobs[kInt4], NE, work);
    {
        std::vector<uint8_t> b(NE * G.bytes);
        const size_t block = ggml_type_size(GGML_TYPE_IQ3_S);
        const uint16_t d = ggml_fp32_to_fp16(1e-3f);
        for (uint8_t& v : b) v = (uint8_t) rng();
        for (size_t i = 0; i < b.size(); i += block) std::memcpy(&b[i], &d, 2);
        blobs[kIq3s] = dev(b);
    }
    const auto eight = [&](std::vector<int32_t>& ids) {
        std::vector<int32_t> e(NE);
        std::iota(e.begin(), e.end(), 0);
        std::shuffle(e.begin(), e.end(), rng);
        ids.insert(ids.end(), e.begin(), e.begin() + K);
    };
    std::printf("n_ff %d: %.2f MiB an expert, IQ3_S %.2f\n%-22s", ff, (double) L.bytes / (1 << 20), (double) G.bytes / (1 << 20), "us a window of");
    for (int way = 0; way < kWays; ++way) std::printf("%10s", names[way]);
    std::printf("\n");
    for (const int rows : {1, 2, 3, 4, 6, 8}) {
        std::printf("%-22d", rows);
        std::vector<std::vector<int>> experts(kPlans);
        std::vector<std::vector<std::vector<int>>> of(kPlans);
        for (int p = 0; p < kPlans; ++p) {
            std::vector<int32_t> ids;
            for (int r = 0; r < rows; ++r) eight(ids);
            std::vector<std::vector<int>> by(NE);
            for (size_t i = 0; i < ids.size(); ++i) by[ids[i]].push_back((int) i / K);
            for (int e = 0; e < NE; ++e)
                if (!by[e].empty()) experts[p].push_back(e), of[p].push_back(by[e]);
        }
        float* dx = dev(random_rows(rows));
        for (int way = 0; way < kWays; ++way) {
            std::vector<Window*> w;
            for (int p = 0; p < kPlans; ++p) {
                w.push_back(new Window(ff));
                w[p]->plan(blobs[way], way == kIq3s ? G.bytes : L.bytes, experts[p], of[p]);
                bk::native_quantize_q8_1(dx, w[p]->xq, N, rows, work);
            }
            std::printf("%10.2f", time_us([&](int i) {
                Window& v = *w[(size_t) (i % kPlans)];
                const int cap = rows * K;
                if (way == kInt4) w4::window(L, v.p, cap, v.xq, v.scratch, v.out, work);
                else qk::gsq_moe(G, v.p, cap, v.xq, v.scratch, v.out, work);
            }, 256));
            for (Window* v : w) delete v;
        }
        std::printf("\n");
        release({dx});
    }
    for (const int rows : {512, 2048, 4096}) {
        const int pairs = rows * K;
        std::vector<int32_t> ids;
        for (int r = 0; r < rows; ++r) eight(ids);
        std::vector<float> x = random_rows(rows);
        uint16_t *dx = dev(to_half(x)), *sum = zeros<uint16_t>((size_t) rows * N);
        float *weights = zeros<float>(pairs), *shared = zeros<float>((size_t) rows * N), *gate = zeros<float>(rows);
        int32_t *di = dev(ids), *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(pairs), *dst = zeros<int32_t>(pairs), *exp = zeros<int32_t>(pairs),
                *ident = zeros<int32_t>(pairs), *map = zeros<int32_t>(std::max(gp::map_entries(pairs, NE), w4::map_entries(pairs, NE)));
        uint8_t *scratch = zeros<uint8_t>(gp::sort_scratch(pairs, NE)), *xt = zeros<uint8_t>(gp::q8_bytes(rows, N)), *xq = zeros<uint8_t>(gp::q8_bytes(pairs, N));
        float *parts = zeros<float>((size_t) pairs * N), *h = zeros<float>((size_t) pairs * ff);
        gp::sort(di, rows, K, NE, scratch, bounds, tok, dst, exp, work);
        gp::iota(ident, pairs, work);
        w4::Chunk c;
        int8_t *codes = zeros<int8_t>((size_t) rows * N), *plane = zeros<int8_t>(i8::plane_bytes(rows, N));
        uint16_t* tops = zeros<uint16_t>(w4::tops_count(L, NE));
        w4::row_tops(L, blobs[kInt4], NE, tops, work);
        c.experts = blobs[kInt4], c.n_expert = NE, c.pairs = pairs, c.bounds = bounds, c.tok = tok, c.dst = dst, c.xq = codes, c.map = map;
        c.xs = i8::plane_scales(plane, rows, N), c.tops = tops, c.h = reinterpret_cast<uint16_t*>(h);
        c.parts = {reinterpret_cast<int8_t*>(parts), reinterpret_cast<uint16_t*>(parts) + (size_t) pairs * N};
        const double int4 = time_us([&](int) {
            w4::quantize(dx, codes, plane, i8::plane_scales(plane, rows, N), rows, work);
            w4::chunk(L, c, work);
            w4::combine(c.parts, weights, reinterpret_cast<const uint16_t*>(shared), gate, sum, rows, work);
        }, 8);
        const double iq3 = time_us([&](int) {
            gp::quantize(dx, xt, N, rows, work);
            gp::gather(xt, rows, tok, xq, pairs, N, work);
            gp::Product p;
            p.w = blobs[kIq3s], p.type = G.gu_type, p.w_rows = 2 * ff, p.w_cols = N, p.expert_bytes = G.bytes, p.n_expert = NE, p.xq = xq;
            p.bounds = bounds, p.ids = ident, p.total_rows = pairs, p.map = map, p.dst = parts, p.ld_dst = 2 * ff;
            gp::product(p, work);
            gp::swiglu(parts, h, pairs, ff, work);
            gp::quantize(h, xq, ff, pairs, work);
            p.w = blobs[kIq3s] + G.down_off, p.type = G.d_type, p.w_rows = N, p.w_cols = ff, p.ids = dst, p.ld_dst = N;
            gp::product(p, work);
            qk::CombineMore more;
            more.shared_gate = gate;
            more.half = true;
            qk::native_moe_combine_multi(parts, weights, shared, sum, N, K, rows, work, more);
        }, 8);
        std::printf("chunk of %-13d%10.0f%10.0f\n", rows, int4, iq3);
        release({dx, weights, shared, gate, sum, di, bounds, tok, dst, exp, ident, map, scratch, xt, xq, parts, h, codes, plane, tops});
    }
    release({blobs[0], blobs[1]});
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("w4_experts_parity: no CUDA device, skipped\n");
        return 77;
    }
    must(cudaStreamCreate(&work), "stream");
    if (!w4::warm() || !gp::warm()) {
        std::printf("the device refuses the kernels\n");
        return 1;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        for (const int ff : {256, 512}) bench(ff);
        return 0;
    }
    test_combine();
    for (const int ff : {256, 512}) {
        const Experts s(6, ff);
        test_tiles(s);
        test_window(s);
        test_chunk(s);
    }
    std::printf("w4_experts_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
