// src/models/nemotron_h/kernels/kernels_parity.cpp - GPU parity of Nemotron Cascade 3's kernels (granite/models/nemotron_h/
// kernels.hpp) against FP64 host references, the row-independence they promise (a row's bits the same alone, anywhere in a
// window and in a prompt), and a microbench line for each kernel a window or a prompt spends its time in.
//   kernels_parity [--no-bench] [SECTION...]     sections: load experts router ssm products attention residual draft
#include "granite/models/nemotron_h/kernels.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/kernels/router.hpp"
#include "granite/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace granite::models::nemotron_h;

int g_fail = 0;
bool g_bench = true;

void expect(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    g_fail += !ok;
}
void must(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
std::vector<void*> g_memory;   // a section's
template <class T>
T* alloc(size_t n) {
    void* p = nullptr;
    must(cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16)));
    g_memory.push_back(p);
    return static_cast<T*>(p);
}
void release() {
    for (void* p : g_memory) must(cudaFree(p));
    g_memory.clear();
}
template <class T>
T* dev(const std::vector<T>& h) {
    T* p = alloc<T>(h.size());
    must(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    must(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
template <class T>
bool same(const T* a, const T* b, size_t n) { return std::memcmp(a, b, n * sizeof(T)) == 0; }

template <class F>
double time_us(F&& f, int reps = 200) {
    f();
    must(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    must(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

// A projection as values and as the pack's units. Scales are of the size the weights have.
struct Matrix {
    Units type;
    int rows, cols;
    std::vector<uint8_t> units;
    std::vector<double> value;   // [rows][cols]
    Matrix(Units u, int rows, int cols, unsigned seed) : type(u), rows(rows), cols(cols), units(units_bytes(u, rows, cols)), value((size_t) rows * cols) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> size(0.5e-3f, 4e-3f);
        for (int r = 0; r < rows; r += kUnit)
            for (int c = 0; c < cols; c += kUnit) {
                uint8_t* const at = units.data() + ((size_t) (r / kUnit) * (cols / kUnit) + c / kUnit) * unit_bytes(u);
                int code[32][32];
                for (int i = 0; i < 32; ++i) {
                    uint16_t d = granite::kernels::f16_from_f32(size(rng) * (rng() & 1 ? 1 : -1)), m = granite::kernels::f16_from_f32(-16 * size(rng));
                    if (const unsigned odd = rng() % 256; odd < 4) d = odd == 0 ? 0 : odd == 1 ? 1 : odd == 2 ? 0x83FF : 0x0400, m = odd == 0 ? 0x8001 : m;   // zero, FP16's subnormals
                    const double df = granite::kernels::f32_from_f16(d), mf = granite::kernels::f32_from_f16(m);
                    for (int j = 0; j < 32; ++j) {
                        code[i][j] = u == Units::Q8_0 ? (int) (rng() % 255) - 127 : (int) (rng() % 32);
                        value[(size_t) (r + i) * cols + c + j] = u == Units::Q8_0 ? df * code[i][j] : u == Units::Q5_0 ? df * (code[i][j] - 16) : df * code[i][j] + mf;
                        if (u == Units::Q5_0) code[i][j] ^= 16;
                    }
                    const int g = i % 8, place = 8 * g + 2 * (i / 8);   // scales [g][4]
                    std::memcpy(at + (u == Units::Q8_0 ? 1024 : 640) + place, &d, 2);
                    if (u == Units::Q5_1) std::memcpy(at + 704 + place, &m, 2);
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane / 4, t = lane % 4;
                    uint8_t w[8][4];
                    for (int h = 0; h < 2; ++h)
                        for (int k = 0; k < 2; ++k)
                            for (int s = 0; s < 2; ++s)
                                for (int b = 0; b < 4; ++b) w[4 * h + 2 * k + s][b] = (uint8_t) code[16 * h + 8 * s + g][8 * t + 4 * k + b];
                    if (u == Units::Q8_0) {
                        std::memcpy(at + 16 * lane, w, 16);
                        std::memcpy(at + 512 + 16 * lane, w + 4, 16);
                        continue;
                    }
                    uint8_t five[5][4];
                    for (int b = 0; b < 4; ++b) {   // bits 7..3 a value of its own, bits 2..0 a part of the other three words
                        const int a5 = w[5][b], a6 = w[6][b], a7 = w[7][b];
                        const int low[5] = {a5 >> 2, a6 >> 2, a7 >> 2, (a5 & 3) | (a7 >> 1 & 1) << 2, (a6 & 3) | (a7 & 1) << 2};
                        for (int i = 0; i < 5; ++i) five[i][b] = (uint8_t) (w[i][b] << 3 | low[i]);
                    }
                    std::memcpy(at + 16 * lane, five, 16);
                    std::memcpy(at + 512 + 4 * lane, five + 4, 4);
                }
            }
    }
};

// Rows rounded as Act8 has them, on both sides.
struct Acts {
    int rows, cols;
    std::vector<uint8_t> q;
    std::vector<float> s, sum;
    Act8 on;
    Acts(int rows, int cols) : rows(rows), cols(cols), q((size_t) rows * cols), s((size_t) rows * cols / kUnit), sum(s.size()) {}
    void random(unsigned seed, bool is_signed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> n(0, 1);
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < cols / kUnit; ++g) {
                float v[32], top = 0;
                for (float& x : v) x = is_signed ? n(rng) : std::max(0.f, n(rng)), top = std::max(top, std::fabs(x));
                uint32_t bits;
                const float raw = top / (is_signed ? 127.f : 255.f);
                std::memcpy(&bits, &raw, 4);
                bits = (bits + 3) & ~3u;
                float& scale = s[(size_t) r * (cols / kUnit) + g];
                std::memcpy(&scale, &bits, 4);
                int total = 0;
                for (int i = 0; i < 32; ++i) {
                    const int c = (int) std::nearbyint(v[i] / scale);
                    q[(size_t) r * cols + g * 32 + i] = (uint8_t) (int8_t) c, total += c;
                }
                sum[(size_t) r * (cols / kUnit) + g] = scale * total;
            }
        on = {dev(q), dev(s), dev(sum)};
    }
    void blank() { on = {alloc<uint8_t>(q.size()), alloc<float>(s.size()), alloc<float>(sum.size())}; }
    void fetch() { q = host(on.q, q.size()), s = host(on.s, s.size()), sum = host(on.sum, sum.size()); }
    double value(int r, int c, bool is_signed) const {
        const uint8_t b = q[(size_t) r * cols + c];
        return (is_signed ? (double) (int8_t) b : (double) b) * s[(size_t) r * (cols / kUnit) + c / kUnit];
    }
};

// y = w x of one row, and the sum of the products' sizes, which the rounding errors are measured against.
void multiply(const Matrix& w, const std::vector<double>& x, std::vector<double>& y, std::vector<double>& size) {
    y.assign(w.rows, 0), size.assign(w.rows, 0);
    for (int r = 0; r < w.rows; ++r)
        for (int c = 0; c < w.cols; ++c) {
            const double p = w.value[(size_t) r * w.cols + c] * x[c];
            y[r] += p, size[r] += std::fabs(p);
        }
}

// A plan's memory, for up to `rows` rows.
struct PlanMemory {
    ExpertPlan on;
    explicit PlanMemory(int rows) {
        const int groups = plan_groups(rows, kChunkPass) + plan_groups(kRows, kPass), n = plan_entries(rows);
        on = {alloc<int32_t>(1), alloc<int32_t>(groups), alloc<int32_t>(groups + 1), alloc<int32_t>(groups), alloc<int32_t>(n), alloc<int32_t>(n), alloc<float>(n)};
    }
    struct Host {
        int groups;
        std::vector<int32_t> expert, start, row, slot;
        std::vector<float> weight;
    };
    Host fetch(int T) const {
        const int groups = host(on.groups, 1)[0], n = plan_entries(T);
        return {groups, host(on.expert, groups), host(on.start, groups + 1), host(on.row, n), host(on.slot, n), host(on.weight, n)};
    }
};

void experts(Units down_type) {
    const std::string name = down_type == Units::Q5_1 ? "experts, down Q5_1" : "experts, down Q5_0";
    const std::vector<int> pool = {0, 1, 2, 31, 64, 77, 126, 127};   // few enough for groups of more than a pass
    const size_t up_bytes = units_bytes(Units::Q5_0, kFfShare, kEmbd), down_bytes = units_bytes(down_type, kEmbd, kFfShare);
    ExpertWeights w;
    w.down_type = down_type;
    uint8_t *up = alloc<uint8_t>(kExperts * up_bytes), *down = alloc<uint8_t>(kExperts * down_bytes);
    w.up = up, w.down = down;
    std::map<int, Matrix> ups, downs;
    for (int e : pool) {
        const Matrix& u = ups.emplace(e, Matrix(Units::Q5_0, kFfShare, kEmbd, 10 + e)).first->second;
        const Matrix& d = downs.emplace(e, Matrix(down_type, kEmbd, kFfShare, 500 + e)).first->second;
        must(cudaMemcpy(up + e * up_bytes, u.units.data(), up_bytes, cudaMemcpyHostToDevice));
        must(cudaMemcpy(down + e * down_bytes, d.units.data(), down_bytes, cudaMemcpyHostToDevice));
    }
    const Matrix shared_up(Units::Q8_0, kSharedShare, kEmbd, 7), shared_down(Units::Q8_0, kEmbd, kSharedShare, 8);
    w.shared_up = dev(shared_up.units), w.shared_down = dev(shared_down.units);

    constexpr int N = 90;   // rows: groups of more than a prompt's pass
    const PlanMemory plan(kChunk);
    std::mt19937 rng(3);
    std::vector<uint16_t> whole;   // all rows' parts
    std::vector<int32_t> ids;
    std::vector<float> weights;
    for (int r = 0; r < N; ++r) {
        std::vector<int> p = pool;
        std::shuffle(p.begin(), p.end(), rng);
        for (int k = 0; k < kUsed; ++k) ids.push_back(p[k]), weights.push_back(0.1f + (rng() % 1000) * 1e-3f);
    }
    Acts x(N, kEmbd);
    x.random(5, true);
    const size_t row_values = (size_t) kSlots * kEmbd;
    for (const int T : {N, 33, 16, 1, 3}) {   // a prompt, then a shorter one and windows of its rows from `first` on
        const int first = T == N ? 0 : 5;
        const int32_t* const id = dev(std::vector<int32_t>(ids.begin() + first * kUsed, ids.begin() + (first + T) * kUsed));
        const float* const wt = dev(std::vector<float>(weights.begin() + first * kUsed, weights.begin() + (first + T) * kUsed));
        Act8 in = x.on;
        in.q += (size_t) first * kEmbd, in.s += (size_t) first * (kEmbd / kUnit), in.sum += (size_t) first * (kEmbd / kUnit);
        Acts h(T * kSlots, kFfShare);
        h.blank();
        uint16_t* const out = alloc<uint16_t>(T * row_values);
        expert_plan(id, wt, T, plan.on, nullptr);
        experts_up(w, plan.on, T, in, h.on, nullptr);
        experts_down(w, plan.on, T, h.on, out, nullptr);
        must(cudaDeviceSynchronize());
        const std::vector<uint16_t> got = host(out, T * row_values);
        const PlanMemory::Host p = plan.fetch(T);
        const int pass = T > kRows ? kChunkPass : kPass;
        h.fetch();
        // the plan: every (row, slot) once, an expert's entries together in groups of at most a pass
        std::set<std::pair<int, int>> seen;
        bool planned = p.groups <= plan_groups(T, pass);
        for (int g = 0; planned && g < p.groups; ++g) {
            const int n = p.start[g + 1] - p.start[g];
            planned = n >= 1 && n <= pass;
            for (int e = p.start[g]; planned && e < p.start[g + 1]; ++e) {
                const int r = p.row[e], s = p.slot[e], want = s < kUsed ? ids[(first + r) * kUsed + s] : kExperts + s - kUsed;
                planned = seen.insert({r, s}).second && want == p.expert[g] && p.weight[e] == (s < kUsed ? weights[(first + r) * kUsed + s] : 1.0f);
            }
        }
        expect(planned && (int) seen.size() == T * kSlots && p.start[p.groups] == plan_entries(T), name + ": plan of " + std::to_string(T) + " rows");
        if (T == N) {
            whole = got;
            double up_err = 0, down_err = 0, sum_err = 0;
            for (int e = 0; e < plan_entries(T); e += 11) {   // a sample over every expert
                const int expert = p.expert[std::upper_bound(p.start.begin(), p.start.end(), e) - p.start.begin() - 1], half = expert - kExperts;
                const Matrix& u = half < 0 ? ups.at(expert) : shared_up;
                const Matrix& d = half < 0 ? downs.at(expert) : shared_down;
                std::vector<double> v(kEmbd), y, size;
                for (int c = 0; c < kEmbd; ++c) v[c] = x.value(p.row[e], c, true);
                multiply(u, v, y, size);
                const int at = half == 1 ? kFfShare : 0;
                std::vector<double> hidden(d.cols, 0.0);
                for (int i = 0; i < kFfShare; ++i) {
                    const double want = y[at + i] > 0 ? y[at + i] * y[at + i] : 0, unit = h.s[(size_t) e * (kFfShare / kUnit) + i / kUnit];
                    // half a step of the rounding, and the fp32 sum's own error
                    const double slack = 0.5 * unit + 4e-6 * size[at + i] * std::max(size[at + i] * 4e-6, 2 * std::fabs(y[at + i]));
                    const double off = std::fabs(h.value(e, i, false) - want);
                    if (slack > 0) up_err = std::max(up_err, off / slack);
                    else if (off > 0) up_err = 1e9;
                    hidden[at + i] = h.value(e, i, false);
                }
                for (int g = 0; g < kFfShare / kUnit; ++g) {
                    double want = 0;
                    for (int i = 0; i < kUnit; ++i) want += h.value(e, g * kUnit + i, false);
                    sum_err = std::max(sum_err, std::fabs(want - h.sum[(size_t) e * (kFfShare / kUnit) + g]) / std::max(want, 1e-20));
                }
                multiply(d, hidden, y, size);
                for (int i = 0; i < kEmbd; ++i) {
                    const double want = p.weight[e] * y[i], off = std::fabs(granite::kernels::f32_from_f16(got[p.row[e] * row_values + p.slot[e] * (size_t) kEmbd + i]) - want);
                    down_err = std::max(down_err, off / (0x1p-11 * std::fabs(want) + 0x1p-25 + 2e-6 * p.weight[e] * size[i]));   // FP16's half step, and the sum's own
                }
            }
            char line[160];
            std::snprintf(line, sizeof line, ": up within %.3f of its rounding, sums %.1e, down within %.3f", up_err, sum_err, down_err);
            expect(up_err <= 1.001 && sum_err < 2e-7 && down_err < 1.0, name + line);
        } else {
            expect(same(got.data(), whole.data() + first * row_values, T * row_values), name + ": " + std::to_string(T) + " rows alone, the same bits");
        }
    }
    if (g_bench) {
        std::vector<int32_t> spread(kChunk * kUsed);   // experts as a model's rows choose them: mostly apart
        for (int r = 0; r < kChunk; ++r)
            for (int k = 0; k < kUsed; ++k) spread[r * kUsed + k] = (r * 17 + k * 21 + (r * k) % 5) % kExperts;
        const int32_t* const id = dev(spread);
        const float* const wt = dev(std::vector<float>(spread.size(), 0.4f));
        Acts in(kChunk, kEmbd), h(plan_entries(kChunk), kFfShare);
        in.random(6, true), h.blank();
        uint16_t* const out = alloc<uint16_t>(kChunk * row_values);
        for (const int T : {1, 2, 4, 8, 256, 1024, kChunk}) {
            expert_plan(id, wt, T, plan.on, nullptr);
            must(cudaDeviceSynchronize());
            const PlanMemory::Host p = plan.fetch(T);
            double up_mb = 0, down_mb = 0;
            const std::set<int> of(p.expert.begin(), p.expert.end());
            for (int e : of)
                up_mb += units_bytes(e < kExperts ? Units::Q5_0 : Units::Q8_0, kFfShare, kEmbd) * 1e-6,
                    down_mb += units_bytes(e < kExperts ? down_type : Units::Q8_0, kEmbd, kFfShare) * 1e-6;
            const int reps = T > kRows ? 20 : 200;
            const double tp = time_us([&] { expert_plan(id, wt, T, plan.on, nullptr); }, reps);
            const double tu = time_us([&] { experts_up(w, plan.on, T, in.on, h.on, nullptr); }, reps);
            const double td = time_us([&] { experts_down(w, plan.on, T, h.on, out, nullptr); }, reps);
            const double gmac = (double) plan_entries(T) * kFfShare * kEmbd * 1e-9;
            std::printf("bench %s, %d rows: plan %.1f us; up %.1f us (%.0f GB/s, %.0f TMAC/s); down %.1f us (%.0f GB/s, %.0f TMAC/s)\n", name.c_str(), T, tp, tu,
                        up_mb * 1e3 / tu, gmac * 1e3 / tu, td, down_mb * 1e3 / td, gmac * 1e3 / td);
        }
    }
}

std::vector<float> uniform(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
double half(double x) { return granite::kernels::f32_from_f16(granite::kernels::f16_from_f32((float) x)); }
std::vector<uint16_t> halves(const std::vector<float>& x) {
    std::vector<uint16_t> h(x.size());
    std::transform(x.begin(), x.end(), h.begin(), granite::kernels::f16_from_f32);
    return h;
}

// One of Mamba's projections as values and as the pack's units: of the sizes the weights have, of the largest and of the least.
struct SmallMatrix {
    int rows, cols;
    std::vector<double> value;   // [rows][cols]
    std::vector<uint32_t> units;
    SmallMatrix(int rows, int cols, unsigned seed) : SmallMatrix(rows, cols, [rng = std::mt19937(seed), size = std::normal_distribution<float>(0, 0.02f)](int, int) mutable {
        const unsigned odd = rng() % 64;
        return odd == 0 ? 1.9921875f : odd == 1 ? -1.9921875f : odd == 2 ? 0x1p-13f : odd == 3 ? 0.0f : size(rng);
    }) {}
    template <class F>
    SmallMatrix(int rows, int cols, F&& of) : rows(rows), cols(cols), value((size_t) rows * cols), units(small_bytes(rows, cols) / 4) {
        std::vector<uint32_t> operand((size_t) rows * cols / 2);   // [unit][lane][16 words]
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                const float x = of(r, c), size = std::fabs(x);
                const int e = std::max(-6, size > 0 ? std::ilogb(size) : -6);
                const uint32_t code = (uint32_t) ((e + 6) * 128 + (int) std::nearbyint(std::ldexp(size, 7 - e)));   // three bits of exponent, seven of mantissa
                value[(size_t) r * cols + c] = std::copysign(granite::kernels::f32_from_f16((uint16_t) (code << 3)) * 256.0, x);
                const int lane = 4 * (r % 8) + c % 16 / 4, word = c % 64 / 16 * 4 + 2 * (c % 4 / 2) + r / 8 % 2;
                operand[(((size_t) (r / 16) * (cols / 64) + c / 64) * 32 + lane) * 16 + word] |= (code << 3 | (std::signbit(x) ? 0x8000u : 0u)) << 16 * (c % 2);
            }
        for (size_t u = 0; u < units.size() / 352; ++u)
            for (int lane = 0; lane < 32; ++lane) {
                const uint32_t* const o = &operand[(u * 32 + lane) * 16];
                uint32_t w[11];
                std::copy(o, o + 11, w);
                constexpr int kSign[5] = {1, 2, 13, 14, 15};
                for (int n = 0; n < 5; ++n) {
                    const uint32_t v = o[11 + n];
                    w[2 * n] |= (v << 2 & 0x60006000u) | (v >> 8 & 0x00070007u), w[2 * n + 1] |= (v << 7 & 0x60006000u) | (v >> 3 & 0x00070007u);
                    w[10] |= (v & 0x80008000u) >> kSign[n];
                }
                uint32_t* const to = &units[u * 352];
                std::copy(w, w + 4, to + 4 * lane), std::copy(w + 4, w + 8, to + 128 + 4 * lane), std::copy(w + 8, w + 10, to + 256 + 2 * lane), to[320 + lane] = w[10];
            }
    }
};
const uint8_t* dev_units(const SmallMatrix& m) { return reinterpret_cast<const uint8_t*>(dev(m.units)); }

float bf16_value(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// A BF16 projection as values and as the pack's units.
struct Bf16Matrix {
    int rows, cols;
    std::vector<uint16_t> bits, units;
    uint16_t& at(int r, int c) { return bits[(size_t) r * cols + c]; }
    Bf16Matrix(int rows, int cols, unsigned seed) : rows(rows), cols(cols), bits((size_t) rows * cols), units(bits.size()) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> n(0, 0.02f);
        for (uint16_t& b : bits) b = bf16_bits(n(rng));
        pack();
    }
    void pack() {
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                const int in = r % 32, lane = 4 * (in % 8) + c % 16 / 4, word = 2 * (c % 4 / 2) + in / 8 % 2;
                units[((size_t) (r / 32) * (cols / 16) + c / 16) * 512 + in / 16 * 256 + lane * 8 + word * 2 + c % 2] = bits[(size_t) r * cols + c];
            }
    }
};

void load() {
    constexpr int R = 96, C = 192;
    Bf16Matrix m(R, C, 31);
    const std::vector<uint16_t> odd{0x0000, 0x8000, 0x3fff, 0xbfff, 0x3f80, 0x3c80, 0x3c7f, 0x3900, 0x3880, 0x3881, 0x3800, 0x0001, 0x3f81};   // 0, about 2, 1, 2^-6, 2^-13 and halves of steps
    const SmallMatrix want(R, C, [&](int r, int c) { return bf16_value(m.at(r, c) = r * C + c < 3 * (int) odd.size() ? odd[(size_t) (r * C + c) % odd.size()] : m.at(r, c)); });
    m.pack();
    uint8_t* const to = alloc<uint8_t>(small_bytes(R, C));
    uint32_t* const beyond = dev(std::vector<uint32_t>{0});
    const auto run = [&] {
        small_units(reinterpret_cast<const uint8_t*>(dev(m.units)), R, C, to, beyond, nullptr);
        return host(beyond, 1)[0];
    };
    const uint32_t none = run();
    const std::vector<uint32_t> got = host(reinterpret_cast<const uint32_t*>(to), small_bytes(R, C) / 4);
    expect(none == 0 && same(got.data(), want.units.data(), got.size()), "small_units: the units of the values rounded on the host");
    m.at(40, 130) = 0x7fc0;
    m.at(80, 3) = 0xc000;
    m.pack();
    expect(run() == 2, "small_units: the units with a value that is not below 2");
}

void ssm() {
    constexpr int N = 61;   // rows
    const std::vector<float> conv = uniform((size_t) kConvShare * kTaps, -0.5f, 0.5f, 1), bias = uniform(kConvShare, -0.1f, 0.1f, 2), a = uniform(kSsmHeadsShare, -16, -1, 3),
                             d = uniform(kSsmHeadsShare, 0.5f, 1.5f, 4), dt_bias = uniform(kSsmHeadsShare, -7, -2, 5), norm = uniform(kInnerShare, 0.1f, 2, 6),
                             in = uniform((size_t) N * kSsmInRows, -2, 2, 7);
    SsmRun run;
    run.w = {dev(conv), dev(bias), dev(a), dev(d), dev(dt_bias), dev(norm)};
    float *const ring = alloc<float>((size_t) kRing * kSsmInRows), *const state = alloc<float>(kStateShare), *const y = alloc<float>((size_t) N * kInnerShare);
    uint16_t* const out = alloc<uint16_t>((size_t) N * kInnerShare);
    uint32_t* const arrived = alloc<uint32_t>(kGroupsShare);
    Place* const at = alloc<Place>(1);
    float* const rows = dev(in);
    must(cudaMemset(arrived, 0, kGroupsShare * 4));
    run.ring = ring, run.state = state, run.at = at, run.arrived = arrived, run.inputs = alloc<float>((size_t) (kChunk + kRing) * kSsmInputs);
    Place now;
    std::vector<uint16_t> got((size_t) N * kInnerShare);
    const auto reset = [&] {
        must(cudaMemset(ring, 0, (size_t) kRing * kSsmInRows * 4));
        must(cudaMemset(state, 0, kStateShare * 4));
        now = {};
    };
    const auto go = [&](int T, bool keep) {
        must(cudaMemcpy(at, &now, sizeof now, cudaMemcpyHostToDevice));
        run.T = T, run.keep = keep;
        run.y = y + (size_t) now.pos * kInnerShare, run.out = out + (size_t) now.pos * kInnerShare;
        ssm_run(run, nullptr);
        must(cudaDeviceSynchronize());
    };
    const auto prompt = [&](int T) {
        run.rows = rows + (size_t) now.pos * kSsmInRows;
        go(T, true);
        ssm_ring(run.rows, T, at, ring, nullptr);
        now.pos += T, now.state = now.pos;
    };
    // a window of T rows of which `kept` are the text's; the others are of drafts that were wrong
    const auto window = [&](int T, int kept, bool keep = false) {
        for (int t = 0; t < T; ++t) {
            std::vector<float> r(in.begin() + (size_t) (now.pos + t) * kSsmInRows, in.begin() + (size_t) (now.pos + t + 1) * kSsmInRows);
            if (t >= kept)
                for (float& v : r) v = 1.0f - v;
            must(cudaMemcpy(ring + (size_t) ((now.pos + t) % kRing) * kSsmInRows, r.data(), r.size() * 4, cudaMemcpyHostToDevice));
        }
        run.rows = nullptr;
        go(T, keep);
        now.state = keep ? now.pos + T : now.pos;
        now.pos += kept;
    };
    reset();
    prompt(N);
    const std::vector<uint16_t> whole = host(out, got.size());
    const std::vector<float> whole_state = host(state, kStateShare), whole_y = host(y, (size_t) N * kInnerShare);
    // the reference
    std::vector<double> S(kStateShare, 0.0);
    double y_err = 0, out_err = 0, state_err = 0;
    const auto silu = [](double v) { return v / (1 + std::exp(-v)); };
    for (int t = 0; t < N; ++t) {
        std::vector<double> c(kConvShare), ref(kInnerShare), size(kInnerShare);
        for (int i = 0; i < kConvShare; ++i) {
            double v = bias[i];
            for (int j = 0; j < kTaps; ++j)
                if (const int r = t - (kTaps - 1) + j; r >= 0) v += (double) conv[(size_t) i * kTaps + j] * in[(size_t) r * kSsmInRows + kInnerShare + i];
            c[i] = silu(v);
        }
        for (int h = 0; h < kSsmHeadsShare; ++h) {
            const double step = std::log1p(std::exp((double) in[(size_t) t * kSsmInRows + kInnerShare + kConvShare + h] + dt_bias[h])), decay = std::exp(step * a[h]);
            const double *B = &c[kInnerShare + h / kGroupHeads * kStates], *C = B + kBcShare;
            for (int i = 0; i < kSsmHeadDim; ++i) {
                const int k = h * kSsmHeadDim + i;
                double sum = d[h] * c[k], abs = std::fabs(sum);
                for (int n = 0; n < kStates; ++n) {
                    double& s = S[(size_t) k * kStates + n];
                    s = s * decay + step * c[k] * B[n];
                    sum += s * C[n], abs += std::fabs(s * C[n]);
                }
                const double gate = silu(in[(size_t) t * kSsmInRows + k]);
                ref[k] = sum * gate, size[k] = abs * std::fabs(gate);
            }
        }
        const double mean = std::accumulate(size.begin(), size.end(), 0.0) / kInnerShare;
        for (int k = 0; k < kInnerShare; ++k) y_err = std::max(y_err, std::fabs(whole_y[(size_t) t * kInnerShare + k] - ref[k]) / (size[k] + mean));
        for (int g = 0; g < kGroupsShare; ++g) {
            double ss = 0;
            for (int i = 0; i < kGroupWidth; ++i) ss += ref[g * kGroupWidth + i] * ref[g * kGroupWidth + i];
            const double inv = 1 / std::sqrt(ss / kGroupWidth + kNormEps);
            for (int i = g * kGroupWidth; i < (g + 1) * kGroupWidth; ++i) {
                const double want = ref[i] * inv * norm[i];
                out_err = std::max(out_err, std::fabs(granite::kernels::f32_from_f16(whole[(size_t) t * kInnerShare + i]) - want) / (std::fabs(want) * 0x1p-11 + 1e-5));
            }
        }
    }
    double most = 0;
    for (const double s : S) most = std::max(most, std::fabs(s));
    for (size_t i = 0; i < S.size(); ++i) state_err = std::max(state_err, std::fabs(whole_state[i] - S[i]) / most);
    char line[160];
    std::snprintf(line, sizeof line, "ssm: %d rows, y %.1e of the products' sizes, out within %.3f of FP16's rounding, state %.1e", N, y_err, out_err, state_err);
    expect(y_err < 3e-6 && out_err < 1.01 && state_err < 1e-6, line);

    // the same text in pieces: prompts, windows that lose rows, one that keeps none past its first, a state brought up to date
    reset();
    prompt(2);
    prompt(15);
    window(5, 2);
    window(1, 1);
    window(1, 1, true);
    window(16, 16);
    window(9, 0);
    window(8, 1);
    prompt(3);
    window(8, 5);
    run.rows = nullptr;
    go(0, true);
    now.state = now.pos;
    {   // a conversation that is put away and taken back: its state and the rows its convolution still reads
        float* const history = alloc<float>((size_t) (kTaps - 1) * kSsmInRows);
        ssm_history(ring, at, history, 1, false, nullptr);
        must(cudaMemset(ring, 0x7F, (size_t) kRing * kSsmInRows * 4));
        ssm_history(ring, at, history, 1, true, nullptr);
        must(cudaDeviceSynchronize());
    }
    window(2, 2);
    prompt(N - now.pos);
    got = host(out, got.size());
    const std::vector<float> pieces = host(state, kStateShare);
    expect(same(got.data(), whole.data(), got.size()), "ssm: prompts and windows in pieces, the same bits");
    expect(same(pieces.data(), whole_state.data(), pieces.size()), "ssm: the state after them, the same bits");
    if (g_bench) {
        constexpr int P = 2048;
        float *const many = alloc<float>((size_t) P * kSsmInRows), *const wide = alloc<float>((size_t) P * kInnerShare);
        uint16_t* const act = alloc<uint16_t>((size_t) P * kInnerShare);
        for (int t = 0; t < P; t += N) must(cudaMemcpy(many + (size_t) t * kSsmInRows, rows, (size_t) std::min(N, P - t) * kSsmInRows * 4, cudaMemcpyDeviceToDevice));
        for (const int T : {1, 2, 4, 8}) {
            now = {64, 64 - std::min(T, 3)};
            must(cudaMemcpy(at, &now, sizeof now, cudaMemcpyHostToDevice));
            run.rows = nullptr, run.T = T, run.keep = false, run.y = wide, run.out = act;
            std::printf("bench ssm, a window of %d rows after %d kept: %.1f us\n", T, now.pos - now.state, time_us([&] { ssm_run(run, nullptr); }));
        }
        run.rows = many, run.T = P, run.keep = true;
        const double us = time_us([&] { ssm_run(run, nullptr); }, 20);
        std::printf("bench ssm, a prompt of %d rows: %.0f us, %.1f ns a row\n", P, us, us * 1e3 / P);
    }
}

// The largest error of rows of a product against the sizes of its terms.
template <class W, class X, class Y>
double product_error(int rows, int cols, int T, const W& w, const X& x, const Y& y, bool halved = false) {
    double err = 0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            double sum = 0, size = 0;
            for (int c = 0; c < cols; ++c) {
                const double p = w(r, c) * x(t, c);
                sum += p, size += std::fabs(p);
            }
            err = std::max(err, std::fabs(y(t, r) - sum) / (size + (halved ? std::fabs(sum) * 1e3 : 0)));
        }
    return err;
}

void products() {
    constexpr int T = 11, N = 75;   // more than a pass of a window's, and of a prompt's
    const auto report = [](const char* what, double err, double most) {
        char line[160];
        std::snprintf(line, sizeof line, "%s: %.1e of the products' sizes", what, err);
        expect(err < most, line);
    };
    Link link;
    link.to = alloc<uint32_t>((size_t) kRows * kEmbd / 2);
    uint16_t *const own = alloc<uint16_t>((size_t) kRows * kEmbd), *const all = alloc<uint16_t>((size_t) N * kEmbd);
    // rows from the fifth on alone have the bits they have among the others
    const auto alone = [&](const char* what, auto&& run, auto* y, size_t width) {
        run(0, T);
        const auto all = host(y, T * width);
        run(5, 2);
        const auto two = host(y, 2 * width);
        expect(same(two.data(), all.data() + 5 * width, 2 * width), std::string(what) + ": two rows alone, the same bits");
        return all;
    };
    const auto rows_of = [](Act8 a, int first, int cols) {
        a.q += (size_t) first * cols, a.s += (size_t) first * (cols / kUnit), a.sum += (size_t) first * (cols / kUnit);
        return a;
    };
    const auto sent_too = [&](const char* what, const std::vector<uint16_t>& all) {
        const std::vector<uint32_t> words = host(link.to, (size_t) T * kEmbd / 2);
        bool ok = true;
        for (size_t i = 0; i < words.size(); ++i) ok = ok && ~words[i] == (all[2 * i] | (uint32_t) all[2 * i + 1] << 16);
        expect(ok, std::string(what) + ": the words for the other card");
    };
    {
        const Matrix w(Units::Q8_0, kAttnRows, kEmbd, 21);
        const uint8_t* const units = dev(w.units);
        Acts x(N, kEmbd);
        x.random(22, true);
        float* const y = alloc<float>((size_t) T * kAttnRows);
        const auto got = alone("q8_rows", [&](int first, int n) { q8_rows(units, kAttnRows, rows_of(x.on, first, kEmbd), n, y, kAttnRows, nullptr); }, y, kAttnRows);
        report("q8_rows", product_error(kAttnRows, kEmbd, T, [&](int r, int c) { return w.value[(size_t) r * kEmbd + c]; }, [&](int t, int c) { return x.value(t, c, true); },
                                        [&](int t, int r) { return got[(size_t) t * kAttnRows + r]; }), 5e-7);
        // attn_in deals the same values to the queries and the cache, a prompt's too
        constexpr int pos = 9;
        float* const q = alloc<float>((size_t) N * kQShare);
        const Cells cells{alloc<uint16_t>((size_t) (pos + N) * kHeadDim), alloc<uint16_t>((size_t) (pos + N) * kHeadDim)};
        const Place* const at = dev(std::vector<Place>{Place{pos, pos}});
        const auto dealt = [&](int rows) {
            const std::vector<float> qh = host(q, (size_t) rows * kQShare);
            const std::vector<uint16_t> k = host(cells.k + pos * kHeadDim, (size_t) rows * kHeadDim), v = host(cells.v + pos * kHeadDim, (size_t) rows * kHeadDim);
            bool ok = true;
            for (int t = 0; t < T; ++t) {
                const float* const row = got.data() + (size_t) t * kAttnRows;
                ok = ok && same(&qh[(size_t) t * kQShare], row, kQShare);
                for (int i = 0; i < kHeadDim; ++i)
                    ok = ok && k[(size_t) t * kHeadDim + i] == granite::kernels::f16_from_f32(row[kQShare + i]) &&
                         v[(size_t) t * kHeadDim + i] == granite::kernels::f16_from_f32(row[kQShare + kHeadDim + i]);
            }
            return ok;
        };
        attn_in(units, x.on, T, q, cells, at, nullptr);
        expect(dealt(T), "attn_in: the queries, and the key and value in the cache");
        must(cudaMemset(q, 0, (size_t) N * kQShare * 4)), must(cudaMemset(cells.k, 0, (size_t) (pos + N) * kHeadDim * 2)), must(cudaMemset(cells.v, 0, (size_t) (pos + N) * kHeadDim * 2));
        attn_in_prompt(units, x.on, N, q, cells, pos, nullptr);
        expect(dealt(N), "attn_in of a prompt: the window's bits");
        if (g_bench)
            for (const int n : {1, 8}) std::printf("bench attn_in, %d rows: %.1f us\n", n, time_us([&] { q8_rows(units, kAttnRows, x.on, n, y, kAttnRows, nullptr); }));
    }
    {
        const Matrix w(Units::Q8_0, kEmbd, kQShare, 23);
        const uint8_t* const units = dev(w.units);
        Acts x(N, kQShare);
        x.random(24, true);
        const auto got = alone("attn_out", [&](int first, int n) { attn_out(units, rows_of(x.on, first, kQShare), n, own, link, nullptr); }, own, kEmbd);
        attn_out(units, x.on, T, own, link, nullptr);
        sent_too("attn_out", got);
        attn_out_prompt(units, x.on, N, all, nullptr);
        expect(same(host(all, got.size()).data(), got.data(), got.size()), "attn_out of a prompt: the window's bits");
        report("attn_out", product_error(kEmbd, kQShare, T, [&](int r, int c) { return w.value[(size_t) r * kQShare + c]; }, [&](int t, int c) { return x.value(t, c, true); },
                                         [&](int t, int r) { return granite::kernels::f32_from_f16(got[(size_t) t * kEmbd + r]); }, true), 5.2e-7);
        if (g_bench)
            for (const int n : {1, 8}) std::printf("bench attn_out, %d rows: %.1f us\n", n, time_us([&] { attn_out(units, x.on, n, own, link, nullptr); }));
    }
    const auto acts = [](int cols, unsigned seed) {
        std::vector<float> x((size_t) N * cols);
        std::mt19937 rng(seed);
        std::normal_distribution<float> n(0, 1);
        for (float& v : x) v = n(rng);
        return halves(x);
    };
    {
        const SmallMatrix w(kSsmInRows, kEmbd, 25u);
        const uint8_t* const units = dev_units(w);
        const std::vector<uint16_t> x = acts(kEmbd, 26);
        const uint16_t* const xd = dev(x);
        float* const ring = alloc<float>((size_t) kRing * kSsmInRows);
        const Place place{kRing + 30, kRing + 30};   // the rows go around the ring's end
        const Place* const at = dev(std::vector<Place>{place});
        ssm_in(units, xd, T, at, ring, nullptr);
        const std::vector<float> got = host(ring, (size_t) kRing * kSsmInRows);
        report("ssm_in", product_error(kSsmInRows, kEmbd, T, [&](int r, int c) { return w.value[(size_t) r * kEmbd + c]; },
                                       [&](int t, int c) { return (double) granite::kernels::f32_from_f16(x[(size_t) t * kEmbd + c]); },
                                       [&](int t, int r) { return got[(size_t) ((place.pos + t) % kRing) * kSsmInRows + r]; }), 3e-6);   // the tensor cores truncate, a step after the other
        float* const rows = alloc<float>((size_t) N * kSsmInRows);
        ssm_in_prompt(units, xd, N, rows, nullptr);
        const std::vector<float> many = host(rows, (size_t) T * kSsmInRows);
        bool ok = true;
        for (int t = 0; t < T; ++t) ok = ok && same(&many[(size_t) t * kSsmInRows], &got[(size_t) ((place.pos + t) % kRing) * kSsmInRows], kSsmInRows);
        expect(ok, "ssm_in of a prompt: the window's bits");
        if (g_bench)
            for (const int n : {1, 8}) std::printf("bench ssm_in, %d rows: %.1f us\n", n, time_us([&] { ssm_in(units, xd, n, at, ring, nullptr); }));
    }
    {
        const SmallMatrix w(kEmbd, kInnerShare, 27u);
        const uint8_t* const units = dev_units(w);
        const std::vector<uint16_t> x = acts(kInnerShare, 28);
        const uint16_t* const xd = dev(x);
        const auto got = alone("ssm_out", [&](int first, int n) { ssm_out(units, xd + (size_t) first * kInnerShare, n, own, link, nullptr); }, own, kEmbd);
        ssm_out(units, xd, T, own, link, nullptr);
        sent_too("ssm_out", got);
        ssm_out_prompt(units, xd, N, all, nullptr);
        expect(same(host(all, got.size()).data(), got.data(), got.size()), "ssm_out of a prompt: the window's bits");
        report("ssm_out", product_error(kEmbd, kInnerShare, T, [&](int r, int c) { return w.value[(size_t) r * kInnerShare + c]; },
                                        [&](int t, int c) { return (double) granite::kernels::f32_from_f16(x[(size_t) t * kInnerShare + c]); },
                                        [&](int t, int r) { return granite::kernels::f32_from_f16(got[(size_t) t * kEmbd + r]); }, true), 5.2e-7);
        if (g_bench)
            for (const int n : {1, 8}) std::printf("bench ssm_out, %d rows: %.1f us\n", n, time_us([&] { ssm_out(units, xd, n, own, link, nullptr); }));
    }
}

// The dense products of a whole prompt chunk, random bytes for weights.
void prompt_bench() {
    const auto bytes = [](size_t n) {
        std::vector<uint8_t> v(n);
        std::mt19937 rng(1);
        for (uint8_t& b : v) b = (uint8_t) (rng() & 0x3F);   // small numbers in every format
        return dev(v);
    };
    const uint8_t* const w = bytes((size_t) kSsmInRows * kEmbd * 2);
    const uint16_t* const x = reinterpret_cast<const uint16_t*>(bytes((size_t) kChunk * kEmbd * 2));
    Acts a(kChunk, kEmbd);
    a.random(2, true);
    float* const y = alloc<float>((size_t) kChunk * kSsmInRows);
    uint16_t* const own = alloc<uint16_t>((size_t) kChunk * kEmbd);
    const Cells cells{alloc<uint16_t>((size_t) kChunk * kHeadDim), alloc<uint16_t>((size_t) kChunk * kHeadDim)};
    for (const int T : {256, 1024, kChunk}) {
        const auto line = [&](const char* what, double macs, double us) { std::printf("bench %s, a prompt of %d rows: %.0f us, %.0f TMAC/s\n", what, T, us, macs * T * 1e-6 / us); };
        line("ssm_in", (double) kSsmInRows * kEmbd, time_us([&] { ssm_in_prompt(w, x, T, y, nullptr); }, 20));
        line("ssm_out", (double) kInnerShare * kEmbd, time_us([&] { ssm_out_prompt(w, x, T, own, nullptr); }, 20));
        line("attn_in", (double) kAttnRows * kEmbd, time_us([&] { attn_in_prompt(w, a.on, T, y, cells, 0, nullptr); }, 20));
        line("attn_out", (double) kQShare * kEmbd, time_us([&] { attn_out_prompt(w, a.on, T, own, nullptr); }, 20));
    }
}

// A conversation of n positions, with queries from `first` on.
struct Talk {
    int first;
    std::vector<float> q;
    std::vector<uint16_t> k, v;
    Cells cells;
    const float* on;
    Talk(int n, int first, uint32_t seed) : first(first), q(uniform((size_t) (n - first) * kQShare, -3, 3, seed)) {
        for (const float f : uniform((size_t) n * kHeadDim, -3, 3, seed + 1)) k.push_back(granite::kernels::f16_from_f32(f));
        for (const float f : uniform((size_t) n * kHeadDim, -3, 3, seed + 2)) v.push_back(granite::kernels::f16_from_f32(f));
        cells = {dev(k), dev(v)}, on = dev(q);
    }
};

void attention_rows() {
    constexpr int N = 150, kLong = 9000, kLast = 72;   // positions: more than two tiles, and several for each of a window's splits
    float* const scratch = alloc<float>(attention_scratch_floats());
    Acts out(N, kQShare);
    out.blank();
    const auto run = [&](const Talk& of, int pos, int T, int64_t end) {
        const Place* const at = dev(std::vector<Place>{Place{pos, pos}});
        attention(of.on + (size_t) (pos - of.first) * kQShare, of.cells, at, T, end, scratch, out.on, nullptr);
        out.fetch();
    };
    const auto error = [&](const Talk& of, int pos, int T) {   // over the rounding: half a step, and the FP16 operands' own
        double err = 0;
        for (int t = 0; t < T; t += T > 8 ? 7 : 1)
            for (int h = 0; h < kHeadsShare; ++h) {
                const float* const row = &of.q[((size_t) (pos - of.first + t) * kHeadsShare + h) * kHeadDim];
                std::vector<double> p(pos + t + 1), want(kHeadDim, 0.0);
                double top = -1e300, sum = 0;
                for (int i = 0; i <= pos + t; ++i) {
                    for (int d = 0; d < kHeadDim; ++d) p[i] += (double) row[d] * granite::kernels::f32_from_f16(of.k[(size_t) i * kHeadDim + d]);
                    p[i] /= std::sqrt((double) kHeadDim), top = std::max(top, p[i]);
                }
                for (double& e : p) e = std::exp(e - top), sum += e;
                for (int i = 0; i <= pos + t; ++i)
                    for (int d = 0; d < kHeadDim; ++d) want[d] += p[i] / sum * granite::kernels::f32_from_f16(of.v[(size_t) i * kHeadDim + d]);
                for (int d = 0; d < kHeadDim; ++d) {
                    const int c = h * kHeadDim + d;
                    err = std::max(err, std::fabs(out.value(t, c, true) - want[d]) / (0.5 * out.s[(size_t) t * (kQShare / kUnit) + c / kUnit] + 6e-3));
                }
            }
        return err;
    };
    const auto check = [&](const Talk& of, int pos, int T) {
        run(of, pos, T, pos + T);
        const double e = error(of, pos, T);
        char line[160];
        std::snprintf(line, sizeof line, "attention: %d rows from position %d on within %.3f of their rounding", T, pos, e);
        expect(e < 1.0, line);
    };
    // a window's first rows again, two of them in a longer launch
    const auto alone = [&](const Talk& of, int pos) {
        const std::vector<uint8_t> all = out.q;
        const std::vector<float> scales = out.s;
        run(of, pos + 3, 2, pos + 69);
        expect(same(out.q.data(), all.data() + 3 * kQShare, 2 * kQShare) && same(out.s.data(), scales.data() + 3 * (kQShare / kUnit), 2 * (kQShare / kUnit)),
               "attention: two rows alone, the same bits");
    };
    const Talk near(N, 0, 41), far(kLong, kLong - kLast, 51);
    check(near, 0, N);
    check(near, 131, 16), alone(near, 131);
    check(far, kLong - kLast, kLast);
    check(far, kLong - 16, 16), alone(far, kLong - 16);
    if (g_bench) {
        constexpr int64_t P = 262144;
        const Cells cells{alloc<uint16_t>(P * kHeadDim), alloc<uint16_t>(P * kHeadDim)};
        must(cudaMemset(cells.k, 0, P * kHeadDim * 2)), must(cudaMemset(cells.v, 0, P * kHeadDim * 2));
        const float* const queries = dev(uniform((size_t) kChunk * kQShare, -3, 3, 44));
        Acts to(kChunk, kQShare);
        to.blank();
        for (const int pos : {1024, 32768, (int) P - kChunk}) {
            const Place* const at = dev(std::vector<Place>{Place{pos, pos}});
            for (const int T : {1, 8, kChunk})
                std::printf("bench attention, %d rows at %d: %.1f us\n", T, pos, time_us([&] { attention(queries, cells, at, T, pos + T, scratch, to.on, nullptr); }, T > kRows ? 5 : 100));
        }
    }
}

void residual_rows() {
    constexpr int T = 5;
    const std::vector<float> h0 = uniform((size_t) T * kEmbd, -4, 4, 31), norm = uniform(kEmbd, 0.2f, 3, 33);
    std::vector<uint16_t> slots;
    for (const float f : uniform((size_t) T * kSlots * kEmbd, -1, 1, 32)) slots.push_back(granite::kernels::f16_from_f32(f));
    const auto slot = [&](size_t i) { return (double) granite::kernels::f32_from_f16(slots[i]); };
    std::vector<uint16_t> part((size_t) T * kEmbd);
    std::vector<uint32_t> words(part.size() / 2);
    {
        const std::vector<float> f = uniform(part.size(), -3, 3, 34);
        for (size_t i = 0; i < part.size(); ++i) part[i] = granite::kernels::f16_from_f32(f[i]);
        for (size_t i = 0; i < words.size(); ++i) words[i] = ~(part[2 * i] | (uint32_t) part[2 * i + 1] << 16);
    }
    std::vector<uint16_t> embd((size_t) 64 * kEmbd);
    for (size_t i = 0; i < embd.size(); ++i) embd[i] = bf16_bits(std::sin((float) i));
    const std::vector<int32_t> tokens = {5, 0, 63, 17, 5};
    Read r;
    r.norm = dev(norm), r.x = alloc<float>((size_t) T * kEmbd), r.half = alloc<uint16_t>((size_t) T * kEmbd);
    Acts q(T, kEmbd);
    q.blank();
    r.q = q.on;
    Acts tap(2 * T, kEmbd);   // of rows 2 .. , every second place
    tap.blank();
    r.tap = tap.on, r.tap_first = 2, r.tap_ld = 2 * kEmbd;
    // kinds: the embedding, an MoE's slots over the link, a part of its own over the link, both parts here, no update
    const char* const names[] = {"tokens", "slots", "own, linked", "own and other", "none"};
    for (int kind = 0; kind < 5; ++kind) {
        Update u;
        float* const h = dev(h0);
        uint32_t *const from = dev(words), *const to = alloc<uint32_t>(words.size());
        if (kind == 0) u.tokens = dev(tokens), u.embd = dev(embd);
        if (kind == 1) u.slots = dev(slots), u.link = {to, from, nullptr};
        if (kind == 2) u.own = dev(part), u.link = {nullptr, from, nullptr};
        if (kind == 3) u.own = dev(part), u.other = u.own;
        residual(h, u, r, T, nullptr);
        const std::vector<float> hd = host(h, h0.size()), x = host(r.x, h0.size());
        const std::vector<uint16_t> h16 = host(r.half, h0.size());
        q.q = host(r.q.q, q.q.size()), q.s = host(r.q.s, q.s.size());
        double h_err = 0, x_err = 0, q_err = 0;
        bool bits = true;
        for (int t = 0; t < T; ++t) {
            std::vector<double> v(kEmbd);
            double ss = 0;
            for (int c = 0; c < kEmbd; ++c) {
                const size_t i = (size_t) t * kEmbd + c;
                double sum = 0;
                for (int k = 0; k < kSlots; ++k) sum += slot(((size_t) t * kSlots + k) * kEmbd + c);
                const double other = granite::kernels::f32_from_f16(part[i]);
                v[c] = kind == 0 ? bf16_value(embd[(size_t) tokens[t] * kEmbd + c]) : kind == 1 ? h0[i] + half(sum) + other : kind == 4 ? h0[i] : h0[i] + 2 * other;
                h_err = std::max(h_err, std::fabs(hd[i] - v[c]));
                ss += v[c] * v[c];
            }
            const double inv = 1 / std::sqrt(ss / kEmbd + kNormEps);
            for (int c = 0; c < kEmbd; ++c) {
                const size_t i = (size_t) t * kEmbd + c;
                x_err = std::max(x_err, std::fabs(x[i] - v[c] * inv * norm[c]) / (std::fabs(v[c] * inv * norm[c]) + 1e-3));
                bits = bits && h16[i] == granite::kernels::f16_from_f32(x[i]);
                q_err = std::max(q_err, std::fabs(q.value(t, c, true) - x[i]) / q.s[i / kUnit]);
            }
        }
        tap.q = host(r.tap.q, tap.q.size()), tap.s = host(r.tap.s, tap.s.size());
        double tap_err = 0;
        for (int t = 2; t < T; ++t)
            for (int c = 0; c < kEmbd; ++c) tap_err = std::max(tap_err, std::fabs(tap.value(2 * (t - 2), c, true) - hd[(size_t) t * kEmbd + c]) / tap.s[(size_t) (2 * (t - 2)) * (kEmbd / kUnit) + c / kUnit]);
        expect(tap_err < 0.5001, "residual: a drafter's tap within a rounding");
        char line[200];
        std::snprintf(line, sizeof line, "residual, %s: h %.1e, x %.1e, int8 within %.3f of a step", names[kind], h_err, x_err, q_err);
        // a part whose sum lies at a rounding's middle may fall to either side: an FP16 step of a sum of eight in [-1, 1]
        expect(h_err < (kind == 1 ? 4.1e-3 : 1e-6) && (kind == 1 || x_err < 1e-6) && q_err < 0.5001 && bits, line);
        if (u.link.from) {
            const std::vector<uint32_t> left = host(from, words.size());
            expect(std::all_of(left.begin(), left.end(), [](uint32_t w) { return w == 0; }), "residual: the words taken are left empty");
        }
        if (kind == 1) {
            const std::vector<uint32_t> sent = host(to, words.size());
            double err = 0;
            for (size_t i = 0; i < part.size(); ++i) {
                double sum = 0;
                for (int k = 0; k < kSlots; ++k) sum += slot((i / kEmbd * kSlots + k) * kEmbd + i % kEmbd);
                err = std::max(err, std::fabs(granite::kernels::f32_from_f16((uint16_t) (~sent[i / 2] >> (16 * (i % 2)))) - sum));
            }
            expect(err < 2.1e-3, "residual: the card's part leaves for the other one");
            uint16_t* const own = alloc<uint16_t>(part.size());
            slots_sum(u.slots, T, own, nullptr);
            const std::vector<uint16_t> sum = host(own, part.size());
            bool ok = true;
            for (size_t i = 0; i < part.size(); ++i) ok = ok && sum[i] == (uint16_t) (~sent[i / 2] >> (16 * (i % 2)));
            expect(ok, "slots_sum: the part a window sends, the same bits");
        }
    }
    if (g_bench) {
        Update u;
        u.own = dev(part), u.other = u.own;
        float* const h = dev(h0);
        std::printf("bench residual, 1 row: %.1f us\n", time_us([&] { residual(h, u, r, 1, nullptr); }));
    }
}

// The drafter's products and steps.
void draft_products() {
    char line[200];
    const auto of = [](const Matrix& w) { return [&w](int r, int c) { return w.value[(size_t) r * w.cols + c]; }; };
    constexpr int N = 70;   // more than a prompt's pass
    for (const int taps : {5, 6}) {   // the taps' projection: its first tiles are enough
        const Matrix w(Units::Q8_0, 128, taps * kEmbd, 60 + taps);
        Acts x(N, w.cols);
        x.random(70 + taps, true);
        const uint8_t* const wd = dev(w.units);
        float* const y = alloc<float>((size_t) N * w.rows);
        draft_rows(wd, w.rows, w.cols, x.on, N, y, w.rows, nullptr);
        const std::vector<float> all = host(y, (size_t) N * w.rows);
        const double err = product_error(w.rows, w.cols, N, of(w), [&](int t, int c) { return x.value(t, c, true); }, [&](int t, int r) { return (double) all[(size_t) t * w.rows + r]; });
        std::snprintf(line, sizeof line, "draft_rows, %d taps: %d rows within %.1e of their terms", taps, N, err);
        expect(err < 5e-7, line);
        const Act8 from{x.on.q + 60 * w.cols, x.on.s + 60 * (w.cols / kUnit), nullptr};
        draft_rows(wd, w.rows, w.cols, from, 3, y, w.rows, nullptr);
        expect(same(host(y, 3 * w.rows).data(), &all[60 * w.rows], 3 * w.rows), "draft_rows: three rows alone, the same bits");
    }
    {
        const Matrix w(Units::Q8_0, 7 * 256, kEmbd, 66);
        Acts x(20, kEmbd);
        x.random(76, true);
        const uint8_t* const wd = dev(w.units);
        float* const y = alloc<float>((size_t) 20 * w.rows);
        draft_rows(wd, w.rows, kEmbd, x.on, 20, y, w.rows, nullptr);
        const std::vector<float> all = host(y, (size_t) 20 * w.rows);
        const Act8 from{x.on.q + 9 * kEmbd, x.on.s + 9 * (kEmbd / kUnit), nullptr};
        draft_rows(wd, w.rows, kEmbd, from, 8, y, w.rows, nullptr);
        expect(same(host(y, (size_t) 8 * w.rows).data(), &all[(size_t) 9 * w.rows], (size_t) 8 * w.rows), "draft_rows: a window's rows of a prompt, the same bits");
    }
    for (const int cols : {kQShare, 3584}) {
        const Matrix w(Units::Q8_0, kEmbd, cols, 80);
        Acts x(kBlock, cols);
        x.random(81, true);
        uint16_t* const own = alloc<uint16_t>((size_t) kBlock * kEmbd);
        std::vector<uint32_t> none((size_t) kBlock * kEmbd / 2);
        uint32_t* const to = dev(none);
        draft_part(dev(w.units), cols, x.on, kBlock, own, {to, nullptr, nullptr}, nullptr);
        const std::vector<uint16_t> y = host(own, (size_t) kBlock * kEmbd);
        const std::vector<uint32_t> sent = host(to, none.size());
        const double err = product_error(kEmbd, cols, kBlock, of(w), [&](int t, int c) { return x.value(t, c, true); },
                                         [&](int t, int r) { return (double) granite::kernels::f32_from_f16(y[(size_t) t * kEmbd + r]); }, true);
        bool alike = true;
        for (size_t i = 0; i < y.size(); ++i) alike = alike && y[i] == (uint16_t) (~sent[i / 2] >> (16 * (i % 2)));
        std::snprintf(line, sizeof line, "draft_part, %d columns: within %.1e of its terms, and sent as kept", cols, err);
        expect(err < 5e-7 && alike, line);
    }
    {
        const Bf16Matrix w(kConvRows, kEmbd, 90);
        std::vector<uint16_t> x;
        for (const float f : uniform((size_t) kBlock * kEmbd, -3, 3, 91)) x.push_back(bf16_bits(f));
        float* const y = alloc<float>((size_t) kBlock * kConvRows);
        draft_bf16(reinterpret_cast<const uint8_t*>(dev(w.units)), kConvRows, dev(x), kBlock, y, kConvRows, nullptr);
        const std::vector<float> all = host(y, (size_t) kBlock * kConvRows);
        const double err = product_error(kConvRows, kEmbd, kBlock, [&](int r, int c) { return (double) bf16_value(w.bits[(size_t) r * kEmbd + c]); },
                                         [&](int t, int c) { return (double) bf16_value(x[(size_t) t * kEmbd + c]); }, [&](int t, int r) { return (double) all[(size_t) t * kConvRows + r]; });
        std::snprintf(line, sizeof line, "draft_bf16: within %.1e of its terms", err);
        expect(err < 1e-6, line);
    }
}

void draft_steps() {
    constexpr int T = kBlock;
    char line[200];
    const std::vector<float> h0 = uniform((size_t) T * kEmbd, -4, 4, 101), norm = uniform(kEmbd, 0.2f, 3, 102), base = uniform(2 * kEmbd, -1, 1, 103),
                             e = uniform((size_t) T * kConvRows, -0.5f, 0.5f, 104);
    std::vector<uint16_t> part((size_t) T * kEmbd), embd((size_t) 64 * kEmbd);
    std::vector<uint32_t> words(part.size() / 2);
    const std::vector<float> f = uniform(part.size(), -3, 3, 105);
    for (size_t i = 0; i < part.size(); ++i) part[i] = granite::kernels::f16_from_f32(f[i]);
    std::vector<uint16_t> other(part.rbegin(), part.rend());
    for (size_t i = 0; i < words.size(); ++i) words[i] = ~(other[2 * i] | (uint32_t) other[2 * i + 1] << 16);
    for (size_t i = 0; i < embd.size(); ++i) embd[i] = bf16_bits(std::sin((float) i));
    const std::vector<int32_t> tokens = {5, 0, 63, 17, 5, 1, 2, 3};
    Acts q(T, kEmbd), u(T, kEmbd);
    q.blank(), u.blank();
    DraftStep s;
    s.norm = dev(norm), s.eps = 1e-5f, s.x = alloc<float>(h0.size()), s.b = alloc<uint16_t>(h0.size()), s.q = q.on;
    const double top = 0.5 + 1e-3;
    for (const bool first : {true, false}) {
        float* const h = dev(h0);
        uint32_t* const from = dev(words);
        if (first) s.tokens = dev(tokens), s.embd = dev(embd);
        else s.tokens = nullptr, s.own = dev(part), s.link = {nullptr, from, nullptr}, s.e = dev(e), s.base = dev(base);
        draft_step(h, s, T, nullptr);
        const std::vector<float> hd = host(h, h0.size()), x = host(s.x, h0.size());
        const std::vector<uint16_t> b = host(s.b, h0.size());
        q.q = host(s.q.q, q.q.size()), q.s = host(s.q.s, q.s.size());
        double h_err = 0, x_err = 0, q_err = 0;
        bool bits = true;
        for (int t = 0; t < T; ++t) {
            std::vector<double> v(kEmbd);
            double ss = 0;
            const auto z = [&](int row, int c) {
                const size_t i = (size_t) row * kEmbd + c;
                return row < 0 ? 0.0 : (double) granite::kernels::f32_from_f16(part[i]) + granite::kernels::f32_from_f16(other[i]);
            };
            for (int c = 0; c < kEmbd; ++c) {
                const size_t i = (size_t) t * kEmbd + c;
                const float* const mine = &e[(size_t) t * kConvRows + 2 * kConvGroups + c / kConvGroup];
                v[c] = first ? bf16_value(embd[(size_t) tokens[t] * kEmbd + c])
                             : h0[i] + ((double) base[c] + mine[0]) * z(t, c) + ((double) base[kEmbd + c] + mine[kConvGroups]) * z(t - 1, c);
                h_err = std::max(h_err, std::fabs(hd[i] - v[c]));
                ss += v[c] * v[c];
            }
            const double inv = 1 / std::sqrt(ss / kEmbd + s.eps);
            for (int c = 0; c < kEmbd; ++c) {
                const size_t i = (size_t) t * kEmbd + c;
                x_err = std::max(x_err, std::fabs(x[i] - v[c] * inv * norm[c]) / (std::fabs(v[c] * inv * norm[c]) + 1e-1));
                bits = bits && b[i] == bf16_bits(x[i]);
                q_err = std::max(q_err, std::fabs(q.value(t, c, true) - x[i]) / q.s[i / kUnit]);
            }
        }
        std::snprintf(line, sizeof line, "draft_step, %s: h %.1e, x %.1e, int8 within %.3f of a step", first ? "tokens" : "a half's output", h_err, x_err, q_err);
        expect(h_err < 3e-6 && x_err < 3e-6 && q_err < top && bits, line);
        if (!first) {
            const std::vector<uint32_t> left = host(from, words.size());
            expect(std::all_of(left.begin(), left.end(), [](uint32_t w) { return w == 0; }), "draft_step: the words taken are left empty");
        }
    }
    draft_conv(s.x, s.e, s.base, T, u.on, nullptr);
    u.fetch();
    const std::vector<float> x = host(s.x, h0.size());
    double err = 0;
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < kEmbd; ++c) {
            const float* const mine = &e[(size_t) t * kConvRows + c / kConvGroup];
            const double want = ((double) base[c] + mine[0]) * x[(size_t) t * kEmbd + c] + (t ? ((double) base[kEmbd + c] + mine[kConvGroups]) * x[(size_t) (t - 1) * kEmbd + c] : 0.0);
            err = std::max(err, std::fabs(u.value(t, c, true) - want) / u.s[((size_t) t * kEmbd + c) / kUnit]);
        }
    std::snprintf(line, sizeof line, "draft_conv: int8 within %.3f of a step", err);
    expect(err < top, line);
    for (const int width : {kQShare, 3584}) {
        const std::vector<float> y = uniform((size_t) T * 2 * width, -4, 4, 110);
        Acts out(T, width);
        out.blank();
        draft_swiglu(dev(y), width, T, out.on, nullptr);
        out.fetch();
        double off = 0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < width; ++c) {
                const double a = y[(size_t) t * 2 * width + c], g = y[((size_t) t * 2 + 1) * width + c];
                off = std::max(off, std::fabs(out.value(t, c, true) - a / (1 + std::exp(-a)) * g) / out.s[((size_t) t * width + c) / kUnit]);
            }
        std::snprintf(line, sizeof line, "draft_swiglu, %d: int8 within %.3f of a step", width, off);
        expect(off < top, line);
    }
}

void draft_reads() {
    char line[200];
    // two layers of 128 and 192 cells: a context of 100 rows at 90, then a block at 190, whose first positions fall on old cells
    constexpr int kFrom = 90, N = 100, T = kBlock, layers = 2;
    const DraftRope rope(1e7);
    const float eps = 1e-6f;
    const std::vector<float> kv = uniform((size_t) N * layers * 2 * kHeadDim, -3, 3, 120), kn = uniform(layers * kHeadDim, 0.5f, 2, 121), qn = uniform(kHeadDim, 0.5f, 2, 122),
                             y = uniform((size_t) T * kAttnRows, -3, 3, 123);
    DraftRings rings;
    rings.layers = layers, rings.cells[0] = 128, rings.cells[1] = 192;
    for (int l = 0; l < layers; ++l)
        for (uint16_t** p : {&rings.ring[l].k, &rings.ring[l].v}) *p = dev(std::vector<uint16_t>((size_t) rings.cells[l] * kHeadDim));
    draft_context(dev(kv), dev(kn), eps, rope, dev(std::vector<Place>{Place{kFrom, kFrom}}), N, rings, nullptr);
    const Place* const at = dev(std::vector<Place>{Place{kFrom + N, kFrom + N}});
    const auto turned = [&](const float* x, const float* gain, int pos) {
        std::vector<double> v(kHeadDim), o(kHeadDim);
        double ss = 0;
        for (int d = 0; d < kHeadDim; ++d) ss += (double) x[d] * x[d];
        for (int d = 0; d < kHeadDim; ++d) v[d] = x[d] / std::sqrt(ss / kHeadDim + eps) * gain[d];
        for (int d = 0; d < kHeadDim / 2; ++d) {
            const double a = pos * std::pow(1e7, -2.0 * d / kHeadDim), c = std::cos(a), s = std::sin(a);
            o[d] = v[d] * c - v[d + kHeadDim / 2] * s, o[d + kHeadDim / 2] = v[d + kHeadDim / 2] * c + v[d] * s;
        }
        return o;
    };
    float *const q = alloc<float>((size_t) T * kQShare), *const scratch = alloc<float>(attention_scratch_floats());
    Acts out(T, kQShare);
    out.blank();
    for (int l = 0; l < layers; ++l) {
        const float* const gain = &kn[l * kHeadDim];
        draft_heads(dev(y), dev(qn), dev(std::vector<float>(gain, gain + kHeadDim)), eps, rope, at, T, rings.ring[l], rings.cells[l], q, nullptr);
        std::vector<std::vector<double>> keys, values;   // of positions kFrom ..
        for (int p = 0; p < N + T; ++p) {
            const float* const row = p < N ? &kv[((size_t) p * layers + l) * 2 * kHeadDim] : &y[(size_t) (p - N) * kAttnRows + kQShare];
            keys.push_back(turned(row, gain, kFrom + p));
            values.emplace_back(row + kHeadDim, row + 2 * kHeadDim);
        }
        const std::vector<uint16_t> k = host(rings.ring[l].k, (size_t) rings.cells[l] * kHeadDim), v = host(rings.ring[l].v, k.size());
        double kv_err = 0;
        for (int p = std::max(0, N + T - rings.cells[l]); p < N + T; ++p)
            for (int d = 0; d < kHeadDim; ++d) {
                const size_t cell = (size_t) ((kFrom + p) % rings.cells[l]) * kHeadDim + d;
                kv_err = std::max({kv_err, std::fabs(granite::kernels::f32_from_f16(k[cell]) - keys[p][d]), std::fabs(granite::kernels::f32_from_f16(v[cell]) - values[p][d])});
            }
        std::snprintf(line, sizeof line, "draft ring of %d cells: keys and values within %.1e", rings.cells[l], kv_err);
        expect(kv_err < 5e-3, line);
        for (const bool causal : {false, true})
            for (const int floor : {0, kFrom + 60})
                for (const int window : {40, 120}) {
                    draft_attention(q, rings.ring[l], rings.cells[l], at, dev(std::vector<int32_t>{std::max(floor, kFrom)}), window, causal, T, scratch, out.on, nullptr);
                    out.fetch();
                    double err = 0;
                    for (int t = 0; t < T; ++t)
                        for (int h = 0; h < kHeadsShare; ++h) {
                            const std::vector<double> row = turned(&y[(size_t) t * kAttnRows + h * kHeadDim], qn.data(), kFrom + N + t);
                            const int lo = std::max({0, floor - kFrom, N + t - window + 1}), hi = causal ? N + t : N + T - 1;
                            std::vector<double> p(hi + 1), want(kHeadDim);
                            double best = -1e300, sum = 0;
                            for (int i = lo; i <= hi; ++i) {
                                for (int d = 0; d < kHeadDim; ++d) p[i] += row[d] * keys[i][d];
                                p[i] /= std::sqrt((double) kHeadDim), best = std::max(best, p[i]);
                            }
                            for (int i = lo; i <= hi; ++i) sum += p[i] = std::exp(p[i] - best);
                            for (int i = lo; i <= hi; ++i)
                                for (int d = 0; d < kHeadDim; ++d) want[d] += p[i] / sum * values[i][d];
                            for (int d = 0; d < kHeadDim; ++d) {
                                const int c = h * kHeadDim + d;
                                err = std::max(err, std::fabs(out.value(t, c, true) - want[d]) / (0.5 * out.s[(size_t) t * (kQShare / kUnit) + c / kUnit] + 1.5e-2));
                            }
                        }
                    std::snprintf(line, sizeof line, "draft_attention, %d cells, a window of %d from %d%s: within %.3f of its rounding", rings.cells[l], window, floor, causal ? ", causal" : "", err);
                    expect(err < 1.0, line);
                }
    }
}

// A prompt's logits against the window's router.
void router_rows() {
    const granite::kernels::RouterArgs by{kExperts, kEmbd, kUsed, kExpertScale, granite::kernels::RouterGate::Sigmoid};
    const float *const x = dev(uniform((size_t) kChunk * kEmbd, -4, 4, 61)), *const gate = dev(uniform((size_t) kExperts * kEmbd, -0.1f, 0.1f, 62)),
                *const bias = dev(uniform(kExperts, -0.1f, 0.1f, 63));
    float *const logits = alloc<float>((size_t) kChunk * kExperts), *const weights = alloc<float>((size_t) kChunk * kUsed);
    int32_t* const ids = alloc<int32_t>((size_t) kChunk * kUsed);
    granite::kernels::router(x, gate, bias, kChunk, by, logits, ids, weights, nullptr);
    const std::vector<float> want = host(logits, (size_t) kChunk * kExperts);
    float* const parts = alloc<float>((size_t) kRouterParts * kChunk * kExperts);
    for (const int T : {1, 17, 170, 1001, kChunk}) {
        must(cudaMemset(logits, 0xFF, (size_t) kChunk * kExperts * 4));
        router_logits_prompt(x, gate, T, parts, logits, nullptr);
        const std::vector<float> got = host(logits, (size_t) kChunk * kExperts);
        uint32_t past = 0xFFFFFFFFu;
        if (T < kChunk) std::memcpy(&past, &got[(size_t) T * kExperts], 4);
        expect(same(got.data(), want.data(), (size_t) T * kExperts) && past == 0xFFFFFFFFu, "router: the logits of " + std::to_string(T) + " rows of a prompt, a window's bits");
    }
    if (g_bench) {
        std::printf("bench router, %d rows: %.1f us, a window's kernel %.1f us\n", kChunk, time_us([&] { router_logits_prompt(x, gate, kChunk, parts, logits, nullptr); }),
                    time_us([&] { granite::kernels::router(x, gate, bias, kChunk, by, logits, ids, weights, nullptr); }));
    }
}

void draft_picks() {
    constexpr int kSide = kVocab / 2;
    // each half of the vocabulary's lists by the sampler, then a row's likeliest: ties go to the lower id
    std::vector<float> logits = uniform((size_t) 2 * kVocab, -5, 5, 130);
    logits[77] = logits[kSide + 3] = logits[kVocab - 1] = 9.0f;
    granite::kernels::SamplerParams p;
    p.temperature = 1.0f, p.top_k = kDraftTop;
    const int half = granite::kernels::sampler_part_lists(kSide), all = 2 * half;
    int32_t* const lists = alloc<int32_t>((size_t) 2 * all * kDraftTop * 2);
    const float* const d = dev(logits);
    for (int side = 0; side < 2; ++side) granite::kernels::sample_part(d + side * kSide, kVocab, 2, kSide, side * kSide, kVocab, p, lists, all, side * half, nullptr);
    float* const rows = alloc<float>(2 * kDraftStride);
    draft_pick(lists, all, 2, rows, nullptr);
    const std::vector<float> got = host(rows, 2 * kDraftStride);
    bool ok = true;
    for (int t = 0; t < 2; ++t) {
        std::vector<int> id(kVocab);
        std::iota(id.begin(), id.end(), 0);
        const float* const l = &logits[(size_t) t * kVocab];
        std::partial_sort(id.begin(), id.begin() + kDraftTop, id.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
        for (int k = 0; k < kDraftTop; ++k) {
            int32_t bits;
            std::memcpy(&bits, &got[t * kDraftStride + 2 + 2 * k], 4);
            ok = ok && bits == id[k] && got[t * kDraftStride + 3 + 2 * k] == l[id[k]];
        }
    }
    expect(ok, "draft_pick: the likeliest of both halves' lists, in order");
}

}  // namespace

int main(int argc, char** argv) {
    std::set<std::string> want;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--no-bench")) g_bench = false;
        else want.insert(argv[i]);
    }
    const auto section = [&](const char* s, void (*run)()) {
        if (!want.empty() && !want.count(s)) return;
        run();
        release();
    };
    section("load", load);
    section("experts", [] { experts(Units::Q5_1); });
    section("experts", [] { experts(Units::Q5_0); });
    section("router", router_rows);
    section("ssm", ssm);
    section("products", products);
    if (g_bench) section("products", prompt_bench);
    section("attention", attention_rows);
    section("residual", residual_rows);
    section("draft", draft_products);
    section("draft", draft_steps);
    section("draft", draft_reads);
    section("draft", draft_picks);
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail != 0;
}
