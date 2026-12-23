// tests/kernels/mmvq_multi_parity.cpp - the Q8_0 products of native_mmvq on synthetic blocks (GPU, no model).
//
//     build/mmvq_multi_parity [--bench]      --bench: time per call at one and at eight columns
//
//   - one column within float rounding of a float64 reference on the same bytes;
//   - every column of a call of 2 to 8 columns bitwise equal to a one-column call on it: a verify window that runs
//     several columns relies on that to produce what greedy decode would. The calls share the Q8_1 bytes, so only the
//     column layouts are under test, on the tensor-core kernel (16-byte aligned blocks) and the one-row one (4-byte);
//   - the segmented launches bitwise equal to a call per range.
//
// The weights are random bytes with each block's fp16 scale a normal value in +-[2^-10, 2^-5): a random scale would put
// inf and NaN in the outputs, and every NaN of the GPU has the same bits whatever produced it. The outputs a comparison
// reads start as different byte patterns, so one that a call does not write cannot compare equal.
#include "granite/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

// a normal fp16 in +-[2^-10, 2^-5): exponent field 5..9 (bias 15), any mantissa, either sign
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

constexpr int BYTES = 34;   // of a Q8_0 block of 32 values, its fp16 scale first

std::size_t q80_bytes(int n_in, int n_out) { return (std::size_t) n_out * (n_in / 32) * BYTES; }

std::vector<uint8_t> q80_weights(std::size_t wbytes, std::mt19937& rng) {
    std::vector<uint8_t> w(wbytes);
    for (auto& v : w) v = (uint8_t) (rng() & 0xff);
    for (std::size_t b = 0; b < wbytes / BYTES; ++b) {
        const uint16_t h = sane_half(rng);
        std::memcpy(&w[b * BYTES], &h, 2);
    }
    return w;
}

std::vector<float> normal(std::size_t n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(n);
    for (auto& v : x) v = nd(rng);
    return x;
}

double half_to_double(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp((double) m, -24) : std::ldexp((double) (m + 1024), e - 25);
    return (h >> 15) ? -v : v;
}

struct Geom {
    int n_in, n_out;
};

// ---- one column, at the draft chain's projection and head shapes and at short rows, against the float64 reference
const Geom ONE_COLUMN[] = {{2560, 12288}, {2560, 40525}, {6144, 2560}, {2560, 512}, {2560, 2048}, {512, 640},
                           {992, 7}, {1024, 130}, {2560, 1}};

bool compare_reference(const Geom& g, cudaStream_t s) {
    namespace k = granite::kernels;
    const std::size_t wbytes = q80_bytes(g.n_in, g.n_out), qcol = k::native_q8_1_bytes(g.n_in);
    std::mt19937 rng(4242u + (unsigned) g.n_in + (unsigned) g.n_out);
    const std::vector<uint8_t> w = q80_weights(wbytes, rng);
    const std::vector<float> x = normal(g.n_in, rng);
    uint8_t *dw = nullptr, *dq = nullptr;
    float *dx = nullptr, *y = nullptr;
    if (!ck(cudaMalloc(&dw, wbytes), "malloc") || !ck(cudaMalloc(&dq, qcol), "malloc") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&y, (std::size_t) g.n_out * 4), "malloc"))
        return false;
    cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(y, 0xff, (std::size_t) g.n_out * 4);
    k::native_quantize_q8_1(dx, dq, g.n_in, 1, s);
    k::native_q8_0_mmvq(dw, dq, y, g.n_in, g.n_out, 1, s);
    std::vector<uint8_t> xq(qcol);
    std::vector<float> a(g.n_out);
    const bool ok_copy = ck(cudaStreamSynchronize(s), "mmvq") &&
                         ck(cudaMemcpy(xq.data(), dq, qcol, cudaMemcpyDeviceToHost), "read") &&
                         ck(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost), "read");
    cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(y);
    if (!ok_copy) return false;
    double worst = 0.0, scale = 0.0;
    bool finite = true;
    const int nb = g.n_in / 32;
    for (int r = 0; r < g.n_out; ++r) {
        double ref = 0.0;
        for (int blk = 0; blk < nb; ++blk) {
            const uint8_t* wb = &w[((std::size_t) r * nb + blk) * BYTES];
            const uint8_t* xb = &xq[(std::size_t) blk * 36];
            uint16_t hw, hx;
            std::memcpy(&hw, wb, 2);
            std::memcpy(&hx, xb, 2);
            long long dot = 0;
            for (int i = 0; i < 32; ++i) dot += (long long) (int8_t) wb[2 + i] * (int8_t) xb[4 + i];
            ref += half_to_double(hw) * half_to_double(hx) * (double) dot;
        }
        finite = finite && std::isfinite(a[r]);
        worst = std::max(worst, std::fabs((double) a[r] - ref));
        scale = std::max(scale, std::fabs(ref));
    }
    const bool ok = finite && worst <= 1e-4 * (scale + 1e-30);
    std::printf("Q8_0 T=1 %5d x %5d: max abs err %.3e of %.3e%s  %s\n", g.n_in, g.n_out, worst, scale,
                finite ? "" : ", non-finite outputs", ok ? "ok" : "FAIL");
    return ok;
}

// ---- 2 to 8 columns against one-column calls
// row tails (n_out % 4, % 16), 16, 31, 32 and more blocks a row: 32 are the fewest the tensor cores take
const Geom SWEEP[] = {{512, 640}, {992, 7}, {1024, 130}, {2048, 512}, {2304, 6552}, {2560, 1001}, {6144, 40}};

// `off`: the weights and the activations that many bytes past a 16-byte boundary
bool compare_columns(const Geom& g, int T, int off, cudaStream_t s) {
    namespace k = granite::kernels;
    const std::size_t wbytes = q80_bytes(g.n_in, g.n_out), qcol = k::native_q8_1_bytes(g.n_in);
    const std::size_t n = (std::size_t) T * g.n_out;
    std::mt19937 rng(1234u + (unsigned) g.n_in * 3u + (unsigned) g.n_out + (unsigned) T);
    const std::vector<uint8_t> w = q80_weights(wbytes, rng);
    const std::vector<float> x = normal((std::size_t) T * g.n_in, rng);
    uint8_t *dw = nullptr, *dq = nullptr;
    float *dx = nullptr, *many = nullptr, *one = nullptr;
    if (!ck(cudaMalloc(&dw, wbytes + 16), "malloc") || !ck(cudaMalloc(&dq, T * qcol + 16), "malloc") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&many, n * 4), "malloc") ||
        !ck(cudaMalloc(&one, n * 4), "malloc"))
        return false;
    cudaMemcpy(dw + off, w.data(), wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(many, 0xff, n * 4);
    cudaMemset(one, 0xfe, n * 4);
    k::native_quantize_q8_1(dx, dq + off, g.n_in, T, s);
    k::native_q8_0_mmvq(dw + off, dq + off, many, g.n_in, g.n_out, T, s);
    for (int j = 0; j < T; ++j)
        k::native_q8_0_mmvq(dw + off, dq + off + (std::size_t) j * qcol, one + (std::size_t) j * g.n_out, g.n_in, g.n_out, 1, s);
    std::vector<float> a(n), b(n);
    const bool ok_copy = ck(cudaStreamSynchronize(s), "mmvq") &&
                         ck(cudaMemcpy(a.data(), many, n * 4, cudaMemcpyDeviceToHost), "read") &&
                         ck(cudaMemcpy(b.data(), one, n * 4, cudaMemcpyDeviceToHost), "read");
    cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(many); cudaFree(one);
    if (!ok_copy) return false;
    long long diff = 0, nonfinite = 0;
    for (std::size_t i = 0; i < n; ++i) {
        diff += std::memcmp(&a[i], &b[i], 4) != 0;
        nonfinite += !std::isfinite(a[i]) || !std::isfinite(b[i]);
    }
    const bool ok = diff == 0 && nonfinite == 0;
    std::printf("Q8_0 T=%d %5d x %5d%s: %lld of %zu differ from the one-column calls, %lld non-finite  %s\n", T, g.n_in,
                g.n_out, off ? " (off-aligned)" : "", diff, n, nonfinite, ok ? "ok" : "FAIL");
    return ok;
}

// ---- native_q8_0_mmvq_segments: row ranges of one matrix with their own inputs in one launch, bitwise against a
// native_q8_0_mmvq call per range, at Inkling 2's attention projection (q 6552 rows, k and v 1056 each, n_in 2304: the q range
// ends inside a 16-row tile) and at T = 1..8 (every kernel the calls take: one-row, columns, multi, tensor cores)
int q80_segments_section(cudaStream_t s) {
    namespace k = granite::kernels;
    std::printf("\n=== Q8_0 segments ===\n");
    constexpr int N_IN = 2304;
    const int rows0[3] = {0, 6552, 7608}, nout[3] = {6552, 1056, 1056}, total = 8664;
    const std::size_t wbytes = q80_bytes(N_IN, total), row_bytes = wbytes / total;
    const std::size_t qcol = k::native_q8_1_bytes(N_IN, 1);
    std::mt19937 rng(777u);
    const std::vector<uint8_t> w = q80_weights(wbytes, rng);
    std::vector<float> x((std::size_t) 3 * 8 * N_IN);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    uint8_t *dw = nullptr, *dq = nullptr;
    float *dx = nullptr, *ya = nullptr, *yb = nullptr;
    const std::size_t ybytes = (std::size_t) 8 * total * 4;
    if (!ck(cudaMalloc(&dw, wbytes), "malloc") || !ck(cudaMalloc(&dq, 3 * 8 * qcol), "malloc") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&ya, ybytes), "malloc") ||
        !ck(cudaMalloc(&yb, ybytes), "malloc"))
        return 1;
    cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    k::native_quantize_q8_1(dx, dq, N_IN, 3 * 8, s);
    int bad = 0;
    for (int T = 1; T <= 8; ++T) {
        cudaMemset(ya, 0xff, ybytes);
        cudaMemset(yb, 0xfe, ybytes);
        k::Q80Segments sg;
        sg.n = 3;
        std::size_t yoff = 0;
        for (int i = 0; i < 3; ++i) {
            sg.row0[i] = rows0[i];
            sg.n_out[i] = nout[i];
            sg.x[i] = dq + (std::size_t) i * 8 * qcol;
            sg.y[i] = ya + yoff;
            k::native_q8_0_mmvq(dw + rows0[i] * row_bytes, sg.x[i], yb + yoff, N_IN, nout[i], T, s);
            yoff += (std::size_t) T * nout[i];
        }
        k::native_q8_0_mmvq_segments(dw, sg, N_IN, T, s);
        std::vector<float> a(yoff), b(yoff);
        if (!ck(cudaStreamSynchronize(s), "segments") || !ck(cudaMemcpy(a.data(), ya, yoff * 4, cudaMemcpyDeviceToHost), "read") ||
            !ck(cudaMemcpy(b.data(), yb, yoff * 4, cudaMemcpyDeviceToHost), "read"))
            return bad + 1;
        long long diff = 0, nonfinite = 0;
        for (std::size_t i = 0; i < yoff; ++i) {
            diff += std::memcmp(&a[i], &b[i], 4) != 0;
            nonfinite += !std::isfinite(a[i]);
        }
        const bool ok = diff == 0 && nonfinite == 0;
        bad += !ok;
        std::printf("Q8_0 segments T=%d (6552 + 1056 + 1056 rows of %d): %lld of %zu differ from a call per range, %lld non-finite  %s\n",
                    T, N_IN, diff, yoff, nonfinite, ok ? "ok" : "FAIL");
        // strided: a card's share of the query side (its twelve heads' q, r, gate and sink rows, the last range shorter
        // than a 16-row tile) with every k and v row, in six segments each written where the calls above wrote it
        for (int card = 0; card < 2; ++card) {
            cudaMemset(ya, 0xff, ybytes);
            const int r0[6] = {1536 * card, 3072 + 192 * card, 3456 + 1536 * card, 6528 + 12 * card, 6552, 7608};
            const int no[6] = {1536, 192, 1536, 12, 1056, 1056};
            const std::size_t base[6] = {0, 0, 0, 0, (std::size_t) T * 6552, (std::size_t) T * (6552 + 1056)};
            k::Q80Segments st;
            st.n = 6;
            for (int i = 0; i < 6; ++i) {
                const int in = i < 4 ? 0 : i - 3;
                st.row0[i] = r0[i];
                st.n_out[i] = no[i];
                st.ld[i] = i < 4 ? 6552 : 0;
                st.x[i] = dq + (std::size_t) in * 8 * qcol;
                st.y[i] = ya + base[i] + (i < 4 ? r0[i] : 0);
            }
            k::native_q8_0_mmvq_segments(dw, st, N_IN, T, s);
            if (!ck(cudaStreamSynchronize(s), "strided segments") ||
                !ck(cudaMemcpy(a.data(), ya, yoff * 4, cudaMemcpyDeviceToHost), "read"))
                return bad + 1;
            long long sdiff = 0, n = 0;
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < T; ++j)
                    for (int r = 0; r < no[i]; ++r) {
                        const std::size_t at = base[i] + (std::size_t) j * (i < 4 ? 6552 : 1056) + (i < 4 ? r0[i] : 0) + r;
                        sdiff += std::memcmp(&a[at], &b[at], 4) != 0;
                        ++n;
                    }
            bad += sdiff != 0;
            std::printf("Q8_0 strided segments T=%d card %d (6 ranges): %lld of %lld differ  %s\n", T, card, sdiff, n,
                        sdiff == 0 ? "ok" : "FAIL");
        }
        // a second output, at the shape of a card's output projection under tensor parallelism (half the input): both
        // outputs the call's bits
        {
            constexpr int OUT_IN = 1536, OUT_ROWS = 2304;
            const std::size_t on = (std::size_t) T * OUT_ROWS;
            cudaMemset(ya, 0xff, ybytes);
            cudaMemset(yb, 0xfe, ybytes);
            k::native_q8_0_mmvq(dw, dq, yb, OUT_IN, OUT_ROWS, T, s);
            k::Q80Segments d;
            d.n = 1;
            d.n_out[0] = OUT_ROWS;
            d.x[0] = dq;
            d.y[0] = ya;
            d.y2[0] = ya + on;
            k::native_q8_0_mmvq_segments(dw, d, OUT_IN, T, s);
            std::vector<float> got(2 * on), want(on);
            if (!ck(cudaStreamSynchronize(s), "second output") ||
                !ck(cudaMemcpy(got.data(), ya, got.size() * 4, cudaMemcpyDeviceToHost), "read") ||
                !ck(cudaMemcpy(want.data(), yb, on * 4, cudaMemcpyDeviceToHost), "read"))
                return bad + 1;
            long long ddiff = 0;
            for (std::size_t i = 0; i < on; ++i)
                ddiff += (std::memcmp(&got[i], &want[i], 4) != 0) + (std::memcmp(&got[on + i], &want[i], 4) != 0);
            bad += ddiff != 0;
            std::printf("Q8_0 segment with a second output T=%d (%d rows of %d): %lld of %zu differ  %s\n", T, OUT_ROWS,
                        OUT_IN, ddiff, 2 * on, ddiff == 0 ? "ok" : "FAIL");
        }
    }
    cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(ya); cudaFree(yb);
    return bad;
}

// ---- --bench: time per call and the weight bytes' rate, the weights cycled past L2. Eight columns run on the tensor
// cores where the blocks are 16-byte aligned; 4 bytes off they take the one-row kernel.
double time_us(const Geom& g, int T, int off, cudaStream_t s) {
    namespace k = granite::kernels;
    const std::size_t stride = (q80_bytes(g.n_in, g.n_out) + 16 + 255) / 256 * 256;   // every copy aligned
    const int copies = std::max<int>(2, (int) ((256u << 20) / stride));
    uint8_t *dw = nullptr, *dq = nullptr;
    float *dx = nullptr, *dy = nullptr;
    if (!ck(cudaMalloc(&dw, stride * copies), "malloc") || !ck(cudaMalloc(&dq, k::native_q8_1_bytes(g.n_in, T) + 16), "malloc") ||
        !ck(cudaMalloc(&dx, (std::size_t) T * g.n_in * 4), "malloc") || !ck(cudaMalloc(&dy, (std::size_t) T * g.n_out * 4), "malloc"))
        return -1;
    cudaMemset(dw, 0x11, stride * copies);
    cudaMemset(dx, 0, (std::size_t) T * g.n_in * 4);
    k::native_quantize_q8_1(dx, dq + off, g.n_in, T, s);
    const auto call = [&](int r) { k::native_q8_0_mmvq(dw + stride * (r % copies) + off, dq + off, dy, g.n_in, g.n_out, T, s); };
    for (int r = 0; r < copies; ++r) call(r);
    const int n = copies * 4;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, s);
    for (int r = 0; r < n; ++r) call(r);
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(dy);
    return 1000.0 * ms / n;
}

void bench(cudaStream_t s) {
    std::printf("\n=== --bench: us per call (weights cycled past L2) ===\n");
    for (const Geom& g : ONE_COLUMN) {
        const double one = time_us(g, 1, 0, s), eight = time_us(g, 8, 0, s), rows = time_us(g, 8, 4, s);
        const double bytes = (double) q80_bytes(g.n_in, g.n_out);
        std::printf("%5d -> %5d (%.1f MB): T=1 %7.2f us %4.0f GB/s, T=8 %7.2f us %4.0f GB/s, T=8 off-aligned %7.2f us\n",
                    g.n_in, g.n_out, bytes / 1e6, one, bytes / one / 1e3, eight, bytes / eight / 1e3, rows);
    }
}

}  // namespace

int main(int argc, char** argv) {
    cudaStream_t s;
    if (!ck(cudaStreamCreate(&s), "stream create")) return 1;
    int bad = 0;
    std::printf("=== one column against the float64 reference ===\n");
    for (const Geom& g : ONE_COLUMN) bad += !compare_reference(g, s);
    std::printf("\n=== 2 to 8 columns against one-column calls ===\n");
    for (const Geom& g : SWEEP)
        for (int T = 2; T <= 8; ++T)
            for (int off : {0, 4}) bad += !compare_columns(g, T, off, s);
    bad += q80_segments_section(s);
    if (argc > 1 && std::string(argv[1]) == "--bench") bench(s);
    std::printf("\nmmvq_multi_parity: %s (%d failures)\n", bad ? "FAILED" : "ok", bad);
    return bad ? 1 : 0;
}
