// tests/kernels/native_i8row_parity.cpp - the int8-row native MMVQ (kNativeI8Row) and the BF16 MMVF pair against plain
// CPU references (double accumulation) and against each other bitwise:
//
//   - native_i8row_mmvq against the CPU dot of the int8 rows with the q8_1 columns (the very bytes the GPU read) times
//     the row scale, at the dense projections' widths, 1 to 320 columns (each column kernel the launcher picks);
//   - a column's bits the same at every column count (one column against the same column in a window of 2..320);
//   - native_mmvq's kNativeI8Row entry, the weight bytes it reports, the multi-matrix launch, the row-range segments
//     and the fused SwiGLU + down projection against their own calls;
//   - bf16_gemv_fp32_mmvf_pair against two bf16_gemv_fp32_mmvf calls bitwise, and against the CPU.
//
//     native_i8row_parity [--bench]      --bench: more timing iterations
//
// Exit 0 on pass, 1 on a failure, 77 without a GPU.
#include "granite/kernels/bf16_gemv.hpp"
#include "granite/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace bk = granite::kernels;

namespace {

std::mt19937 rng(41);
int failures = 0;
int bench_iters = 50;

std::vector<float> randn(size_t n, float s = 1.f) {
    std::normal_distribution<float> d(0.f, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 16);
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
    cudaMalloc(&p, n * sizeof(T) + 16);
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
double time_us(const std::function<void()>& f) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < bench_iters; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / bench_iters;
}

float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {   // subnormal
            float f = std::ldexp((float) m, -24);
            std::memcpy(&bits, &f, 4);
            bits |= s;
        }
    } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f;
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

// An int8-row plane: codes [n_out][n_in] in [-127, 127], then the FP32 row scales.
struct I8Plane {
    int n_in, n_out;
    std::vector<int8_t> codes;
    std::vector<float> scales;
    std::vector<uint8_t> bytes() const {
        std::vector<uint8_t> b((size_t) n_in * n_out + 4 * (size_t) n_out);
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

// y[c][r] = scale[r] * sum_b d_b(c) * sum_i w[r][32 b + i] * q_b(c)[i], from the q8_1 bytes the GPU read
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

// ---- native_i8row_mmvq ---------------------------------------------------------------------------------------------

void test_i8row(int n_in, int n_out, cudaStream_t st) {
    const int kMaxCols = 320;
    const I8Plane w = make_plane(n_in, n_out);
    const std::vector<uint8_t> wb = w.bytes();
    uint8_t* dw = dev(wb);
    const std::vector<float> x = randn((size_t) kMaxCols * n_in);
    float* dx = dev(x);
    uint8_t* dq = zeros<uint8_t>(bk::native_q8_1_bytes(n_in, kMaxCols));
    bk::native_quantize_q8_1(dx, dq, n_in, kMaxCols, st);
    float* dy = zeros<float>((size_t) kMaxCols * n_out);
    float* dy1 = zeros<float>((size_t) n_out);
    cudaStreamSynchronize(st);
    const std::vector<uint8_t> q81 = host(dq, bk::native_q8_1_bytes(n_in, kMaxCols));
    const size_t col_q = bk::native_q8_1_bytes(n_in, 1);

    // every column alone: the reference bits of each column
    std::vector<float> single((size_t) kMaxCols * n_out);
    for (int c = 0; c < kMaxCols; ++c) {
        bk::native_i8row_mmvq(dw, dq + (size_t) c * col_q, dy1, n_in, n_out, 1, st);
        cudaMemcpyAsync(single.data() + (size_t) c * n_out, dy1, 4 * (size_t) n_out, cudaMemcpyDeviceToHost, st);
    }
    cudaStreamSynchronize(st);
    char what[96];
    {
        const std::vector<double> ref = i8row_ref(w, q81, 8);
        std::snprintf(what, sizeof what, "i8row %d->%d, 1 column vs CPU", n_in, n_out);
        report(what, std::vector<float>(single.begin(), single.begin() + 8 * (size_t) n_out), ref, 2e-6);
    }
    for (int nc : {2, 3, 4, 5, 6, 7, 8, 12, 16, 33, 64, 200, 320}) {
        cudaMemsetAsync(dy, 0xff, 4 * (size_t) kMaxCols * n_out, st);
        bk::native_i8row_mmvq(dw, dq, dy, n_in, n_out, nc, st);
        cudaStreamSynchronize(st);
        const std::vector<float> got = host(dy, (size_t) nc * n_out);
        if (nc == 8 || nc == 320) {
            const std::vector<double> ref = i8row_ref(w, q81, std::min(nc, 16));
            std::snprintf(what, sizeof what, "i8row %d->%d, %d columns vs CPU", n_in, n_out, nc);
            report(what, std::vector<float>(got.begin(), got.begin() + (size_t) std::min(nc, 16) * n_out), ref, 2e-6);
        }
        std::snprintf(what, sizeof what, "  %d columns vs each column alone", nc);
        same_bits(what, got.data(), single.data(), 4 * got.size());
    }
    // the dispatch entry
    {
        expect("native_mmvq_supported(kNativeI8Row)", bk::native_mmvq_supported(bk::kNativeI8Row));
        expect("native_mmvq_weight_bytes(kNativeI8Row)",
               bk::native_mmvq_weight_bytes(bk::kNativeI8Row, n_in, n_out) == wb.size());
        bk::native_mmvq(bk::kNativeI8Row, dw, dq, dy, n_in, n_out, 5, st);
        cudaStreamSynchronize(st);
        const std::vector<float> got = host(dy, (size_t) 5 * n_out);
        same_bits("  native_mmvq(kNativeI8Row) vs native_i8row", got.data(), single.data(), 4 * got.size());
    }
    // timing: the weight bytes a call reads, one column and eight
    for (int nc : {1, 8}) {
        const double us = time_us([&] { bk::native_i8row_mmvq(dw, dq, dy, n_in, n_out, nc, st); });
        std::printf("  i8row %d->%d, %d column%s: %.2f us, %.0f GB/s\n", n_in, n_out, nc, nc > 1 ? "s" : "", us,
                    (double) wb.size() / us / 1e3);
    }
    cudaFree(dw); cudaFree(dx); cudaFree(dq); cudaFree(dy); cudaFree(dy1);
}

// ---- the multi-matrix launch, the segments and the fused SwiGLU + down projection ---------------------------------

void test_multi_segments(cudaStream_t st) {
    const int n_in = 2048, n_ff = 512;
    const I8Plane gate = make_plane(n_in, n_ff), up = make_plane(n_in, n_ff), third = make_plane(n_in, 1024);
    uint8_t *dg = dev(gate.bytes()), *du = dev(up.bytes()), *dt = dev(third.bytes());
    const std::vector<float> x = randn((size_t) 8 * n_in);
    float* dx = dev(x);
    uint8_t* dq = zeros<uint8_t>(bk::native_q8_1_bytes(n_in, 8));
    bk::native_quantize_q8_1(dx, dq, n_in, 8, st);
    float *yg = zeros<float>(8 * n_ff), *yu = zeros<float>(8 * n_ff), *yt = zeros<float>(8 * 1024);
    float *rg = zeros<float>(8 * n_ff), *ru = zeros<float>(8 * n_ff), *rt = zeros<float>(8 * 1024);
    char what[96];
    for (int nc : {1, 2, 3, 4, 5, 6, 7, 8}) {
        bk::native_i8row_mmvq(dg, dq, rg, n_in, n_ff, nc, st);
        bk::native_i8row_mmvq(du, dq, ru, n_in, n_ff, nc, st);
        bk::native_i8row_mmvq(dt, dq, rt, n_in, 1024, nc, st);
        const bk::I8RowMat m[3] = {{dg, yg, n_ff}, {du, yu, n_ff}, {dt, yt, 1024}};
        for (int n : {2, 3}) {
            cudaMemsetAsync(yg, 0xff, 4 * 8 * n_ff, st);
            cudaMemsetAsync(yu, 0xff, 4 * 8 * n_ff, st);
            cudaMemsetAsync(yt, 0xff, 4 * 8 * 1024, st);
            bk::native_i8row_mmvq_multi(m, n, dq, n_in, nc, st);
            cudaStreamSynchronize(st);
            bool same = host(yg, (size_t) nc * n_ff) == host(rg, (size_t) nc * n_ff) &&
                        host(yu, (size_t) nc * n_ff) == host(ru, (size_t) nc * n_ff);
            if (n == 3) same = same && host(yt, (size_t) nc * 1024) == host(rt, (size_t) nc * 1024);
            std::snprintf(what, sizeof what, "i8row multi (%d mats, %d col) vs own calls", n, nc);
            std::printf("%-44s %s\n", what, same ? "bitwise" : "FAIL");
            failures += !same;
        }
    }
    // three row ranges of one matrix: each against its rows copied into a plane of their own
    {
        const int total = 4096;
        const I8Plane big = make_plane(n_in, total);
        uint8_t* db = dev(big.bytes());
        const int row0[3] = {0, 1536, 3072}, nout[3] = {1024, 512, 1024};
        bk::Q80Segments seg;
        seg.n = 3;
        float* ys[3];
        float* yr[3];
        uint8_t* dsub[3];
        for (int i = 0; i < 3; ++i) {
            I8Plane sub{n_in, nout[i], std::vector<int8_t>(big.codes.begin() + (size_t) row0[i] * n_in,
                                                           big.codes.begin() + (size_t) (row0[i] + nout[i]) * n_in),
                        std::vector<float>(big.scales.begin() + row0[i], big.scales.begin() + row0[i] + nout[i])};
            dsub[i] = dev(sub.bytes());
            ys[i] = zeros<float>((size_t) 3 * nout[i]);
            yr[i] = zeros<float>((size_t) 3 * nout[i]);
            seg.row0[i] = row0[i];
            seg.n_out[i] = nout[i];
            seg.ld[i] = 0;
            seg.x[i] = dq + (size_t) i * bk::native_q8_1_bytes(n_in, 1);   // each range its own input
            seg.y[i] = ys[i];
        }
        for (int nc : {1, 2, 3}) {
            bk::native_i8row_mmvq_segments(db, total, seg, n_in, nc, st);
            bool same = true;
            for (int i = 0; i < 3; ++i) {
                bk::native_i8row_mmvq(dsub[i], seg.x[i], yr[i], n_in, nout[i], nc, st);
                cudaStreamSynchronize(st);
                same = same && host(ys[i], (size_t) nc * nout[i]) == host(yr[i], (size_t) nc * nout[i]);
            }
            std::snprintf(what, sizeof what, "i8row segments (3 ranges, %d col) vs own", nc);
            std::printf("%-44s %s\n", what, same ? "bitwise" : "FAIL");
            failures += !same;
        }
        for (int i = 0; i < 3; ++i) { cudaFree(dsub[i]); cudaFree(ys[i]); cudaFree(yr[i]); }
        cudaFree(db);
    }
    // silu(gate) * up into the down projection, against the q8_1 kernel and the projection
    for (const auto& [ff, emb] : {std::pair{512, 2048}, std::pair{4096, 2048}}) {
        const I8Plane down = make_plane(ff, emb);
        uint8_t* dd = dev(down.bytes());
        const std::vector<float> g = randn((size_t) 3 * ff), u = randn((size_t) 3 * ff);
        float *dgv = dev(g), *duv = dev(u), *y = zeros<float>((size_t) 3 * emb), *r = zeros<float>((size_t) 3 * emb);
        uint8_t* dh = zeros<uint8_t>(bk::native_q8_1_bytes(ff, 3));
        expect("native_i8row_swiglu_down_supported", bk::native_i8row_swiglu_down_supported(ff, 3, dd));
        for (int nc : {1, 2, 3}) {
            bk::native_i8row_swiglu_down(dgv, duv, dd, y, ff, emb, nc, st);
            bk::native_swiglu_quantize_q8_1(dgv, duv, dh, ff, nc, st);
            bk::native_i8row_mmvq(dd, dh, r, ff, emb, nc, st);
            cudaStreamSynchronize(st);
            std::snprintf(what, sizeof what, "i8row swiglu_down %d->%d (%d col) vs two", ff, emb, nc);
            const std::vector<float> a = host(y, (size_t) nc * emb), b = host(r, (size_t) nc * emb);
            same_bits(what, a.data(), b.data(), 4 * a.size());
        }
        cudaFree(dd); cudaFree(dgv); cudaFree(duv); cudaFree(y); cudaFree(r); cudaFree(dh);
    }
    cudaFree(dg); cudaFree(du); cudaFree(dt); cudaFree(dx); cudaFree(dq);
    cudaFree(yg); cudaFree(yu); cudaFree(yt); cudaFree(rg); cudaFree(ru); cudaFree(rt);
}

// ---- bf16_gemv_fp32_mmvf_pair --------------------------------------------------------------------------------------

void test_pair(int n0, int n1, cudaStream_t st) {
    const int n_in = 2048, kMaxTok = 24;
    std::vector<uint16_t> w0((size_t) n0 * n_in), w1((size_t) n1 * n_in);
    {
        const std::vector<float> f0 = randn(w0.size(), 0.05f), f1 = randn(w1.size(), 0.05f);
        for (size_t i = 0; i < w0.size(); ++i) w0[i] = float_to_bf16(f0[i]);
        for (size_t i = 0; i < w1.size(); ++i) w1[i] = float_to_bf16(f1[i]);
    }
    const std::vector<float> x = randn((size_t) kMaxTok * n_in);
    uint16_t *dw0 = dev(w0), *dw1 = dev(w1);
    float* dx = dev(x);
    const int ld0 = n0 + 3, ld1 = n1 + 1;   // strided outputs
    float *y0 = zeros<float>((size_t) kMaxTok * ld0), *y1 = zeros<float>((size_t) kMaxTok * ld1);
    float *r0 = zeros<float>(n0), *r1 = zeros<float>(n1);
    // single calls: the reference bits
    std::vector<float> s0((size_t) kMaxTok * n0), s1((size_t) kMaxTok * n1);
    for (int t = 0; t < kMaxTok; ++t) {
        bk::bf16_gemv_fp32_mmvf(dx + (size_t) t * n_in, dw0, r0, n_in, n0, st);
        bk::bf16_gemv_fp32_mmvf(dx + (size_t) t * n_in, dw1, r1, n_in, n1, st);
        cudaMemcpyAsync(s0.data() + (size_t) t * n0, r0, 4 * (size_t) n0, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(s1.data() + (size_t) t * n1, r1, 4 * (size_t) n1, cudaMemcpyDeviceToHost, st);
    }
    cudaStreamSynchronize(st);
    {
        std::vector<double> ref((size_t) 4 * n0);
        for (int t = 0; t < 4; ++t)
            for (int o = 0; o < n0; ++o) {
                double acc = 0;
                for (int i = 0; i < n_in; ++i) acc += (double) bf16_to_float(w0[(size_t) o * n_in + i]) * x[(size_t) t * n_in + i];
                ref[(size_t) t * n0 + o] = acc;
            }
        char what[96];
        std::snprintf(what, sizeof what, "bf16 mmvf (%d rows) vs CPU", n0);
        report(what, std::vector<float>(s0.begin(), s0.begin() + 4 * (size_t) n0), ref, 1e-5);
    }
    bool same = true;
    for (int nt : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 24}) {
        cudaMemsetAsync(y0, 0xff, 4 * (size_t) kMaxTok * ld0, st);
        cudaMemsetAsync(y1, 0xff, 4 * (size_t) kMaxTok * ld1, st);
        bk::bf16_gemv_fp32_mmvf_pair(dx, n_in, dw0, y0, ld0, n0, dw1, y1, ld1, n1, n_in, nt, st);
        cudaStreamSynchronize(st);
        const std::vector<float> a0 = host(y0, (size_t) nt * ld0), a1 = host(y1, (size_t) nt * ld1);
        for (int t = 0; t < nt; ++t) {
            same = same && std::memcmp(a0.data() + (size_t) t * ld0, s0.data() + (size_t) t * n0, 4 * (size_t) n0) == 0;
            same = same && std::memcmp(a1.data() + (size_t) t * ld1, s1.data() + (size_t) t * n1, 4 * (size_t) n1) == 0;
        }
    }
    char what[96];
    std::snprintf(what, sizeof what, "bf16 pair (%d + %d rows, 1..24 tok) vs single", n0, n1);
    std::printf("%-44s %s\n", what, same ? "bitwise" : "FAIL");
    failures += !same;
    for (int nt : {1, 4, 8}) {
        const double us = time_us([&] { bk::bf16_gemv_fp32_mmvf_pair(dx, n_in, dw0, y0, ld0, n0, dw1, y1, ld1, n1, n_in, nt, st); });
        std::printf("  bf16 pair %d + %d rows, %d token%s: %.2f us, %.0f GB/s\n", n0, n1, nt, nt > 1 ? "s" : "", us,
                    2.0 * (n0 + n1) * n_in / us / 1e3);
    }
    cudaFree(dw0); cudaFree(dw1); cudaFree(dx); cudaFree(y0); cudaFree(y1); cudaFree(r0); cudaFree(r1);
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) bench_iters = 500;
    cudaStream_t st;
    cudaStreamCreate(&st);   // ordered after the default stream's memsets
    try {
        test_i8row(2048, 4096, st);
        test_i8row(4096, 2048, st);
        test_i8row(2048, 512, st);
        test_i8row(512, 2048, st);
        test_i8row(256, 2048, st);
        test_i8row(2048, 256, st);
        test_i8row(2048, 259, st);
        test_multi_segments(st);
        test_pair(256, 1, st);
        test_pair(4096, 512, st);
        test_pair(512, 128, st);
        test_pair(11, 4, st);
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
