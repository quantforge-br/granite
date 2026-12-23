// tests/kernels/iq_parity.cpp - the i-quant kernels against gguf-py on generated rows.
//
//     python tools/iq_fixture.py --out <dir> && build/iq_parity <dir>
//
// The fixtures are GENERATED (deterministic) - tools/iq_fixture.py writes each type's raw block
// bytes and the gguf-py dequantized reference (Q2_0, this repository's type 42, is dequantized by
// tools/gguf_writer.py's codec instead - gguf-py has no such type).  Dependencies: python3 with numpy and
// gguf-py.
//
// What is compared, and how: the dequant parity is a MEASURED relative error (sum|got-ref| / sum|ref|) -
// bitwise equality is not claimed and not required; on the generated fixtures it measures 0.00e+00.
#include "granite/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "logs/iq_fixture";
    const char* names[] = {"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_M", "IQ4_NL", "IQ4_XS", "Q2_0", "Q3_K"};
    int failures = 0, missing = 0;
    cudaStream_t s;
    cudaStreamCreate(&s);
    for (const char* nm : names) {
        std::FILE* f = std::fopen((dir + "/" + nm + ".bin").c_str(), "rb");
        std::FILE* g = std::fopen((dir + "/" + nm + ".f32").c_str(), "rb");
        if (!f || !g) {
            std::printf("%-8s missing fixture: %s/%s.bin or %s/%s.f32 - generate the fixtures first with "
                        "python tools/iq_fixture.py --out %s (deterministic; see the tool's --help)\n",
                        nm, dir.c_str(), nm, dir.c_str(), nm, dir.c_str());
            if (f) std::fclose(f);
            if (g) std::fclose(g);
            ++failures;
            ++missing;
            continue;
        }
        int hdr[3];
        if (std::fread(hdr, 4, 3, f) != 3) { std::fprintf(stderr, "short header\n"); std::exit(1); }
        const int type = hdr[0], rows = hdr[1], cols = hdr[2];
        std::vector<uint8_t> raw;
        { uint8_t buf[1 << 16]; size_t n; while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) raw.insert(raw.end(), buf, buf + n); }
        std::vector<float> ref((size_t) rows * cols);
        if (std::fread(ref.data(), 4, ref.size(), g) != ref.size()) { std::fprintf(stderr, "short reference\n"); std::exit(1); }
        std::fclose(f);
        std::fclose(g);
        void* dw = nullptr;
        float* dq = nullptr;
        cudaMalloc(&dw, raw.size());
        cudaMalloc(&dq, ref.size() * 4);
        cudaMemcpy(dw, raw.data(), raw.size(), cudaMemcpyHostToDevice);
        double dq_err = 1.0;   // a type that is not dequantized fails
        if (granite::kernels::iq_supported(type) && ((size_t) rows * cols) % 256 == 0) {
            granite::kernels::iq_dequant_f32(type, dw, (int64_t) rows * cols, dq, s);
            std::vector<float> got(ref.size());
            cudaMemcpy(got.data(), dq, got.size() * 4, cudaMemcpyDeviceToHost);
            double num = 0, den = 0;
            for (size_t i = 0; i < ref.size(); ++i) { num += std::fabs(got[i] - ref[i]); den += std::fabs(ref[i]); }
            dq_err = num / (den + 1e-30);
        }
        const bool ok = dq_err < 1e-6;
        std::printf("%-8s type %2d %4d x %5d  dequant rel %.2e  %s\n", nm, type, rows, cols, dq_err, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
        cudaFree(dw); cudaFree(dq);
    }
    std::printf("iq_parity: %d failures\n", failures);
    // no fixture at all: the generator was skipped (no numpy / vendored gguf-py) - a skip (3), not a failure
    if (missing == (int) (sizeof names / sizeof names[0])) {
        std::printf("iq_parity: no fixtures in %s - skipped\n", dir.c_str());
        return 3;
    }
    return failures ? 1 : 0;
}
