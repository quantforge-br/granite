// tests/kernels/iq_multi_parity.cpp - the IQ kernels, which decode each weight part once for every column / entry, on
// synthetic blocks: against a double reference, and an output against the same one computed alone.
//
//     build/iq_multi_parity            the checks (a ctest; needs the GPU)
//     build/iq_multi_parity --bench    the checks, then the kernels' times
//
// (1) iq_mmvq, every format it takes, ncols 1..8 and 11 (the > 8 split): within float rounding of a double reference
//     built from the GPU's own dequantizer (validated against gguf-py by iq_parity) and the dequantized q8_1 activations.
// (2) native_expert_grouped, every gate/up format with the down formats: groups of 0..11 entries (more than a pass of
//     GRP_NC), unused grid rows (cap_groups > groups), scattered destinations. The gate, up and down products are within
//     the formats' integer rounding of a double reference on ggml's dequantized weights and the GPU's own q8_1 blocks;
//     every entry has the bits it has alone in a call; the rows the call must not write keep theirs.
//
// NVFP4 blocks come in three scale profiles (narrow; pack-like block values with 2e-5..2e-4 tails; pack-like with scale
// bytes 0x7F, 0xFF, bit 7 set, 0 and subnormals), all of which every path must decode alike.
//
// Random bytes are valid codes for every format here (all grid indices are in range); only the fp16 block scales
// are set, small enough that the grouped path's SwiGLU output keeps a finite fp16 q8_1 scale.
#include "granite/ggml/ggml.h"
#include "granite/kernels/f16_bits.hpp"
#include "granite/kernels/iq_kernels.hpp"
#include "granite/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = granite::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 16: return "IQ2_XXS";
        case 19: return "IQ1_S";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 39: return "MXFP4";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 42: return "Q2_0";
        case 40: return "NVFP4";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 2: return "Q4_0";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 || t == 39 || t == 7 || t == 8 || t == 2 ? 32 : t == 42 || t == 40 ? 64 : 256; }
// A UE4M3 sub-block scale byte.  Profile 0: exponent 1..4 (small blocks).  Profile 1: exponent 6..14, block values in
// the hundreds as the packs' are (their tails are 1e-5..1e-4).  Profile 2: profile 1 with the odd bytes mixed in: 0x7F
// (the NaN code, decoded as 0), the sign bit set (ignored), zero and subnormals.
uint8_t nvfp4_scale_byte(int prof, std::mt19937& rng) {
    if (prof == 0) return (uint8_t) (((1 + rng() % 4) << 3) | (rng() & 7));
    const uint8_t v = (uint8_t) (((6 + rng() % 9) << 3) | (rng() & 7));
    if (prof == 1) return v;
    switch (rng() % 8) {
        case 0: return 0x7F;
        case 1: return (uint8_t) (v | 0x80);
        case 2: return 0xFF;
        case 3: return 0x00;
        case 4: return (uint8_t) (rng() & 7);   // subnormal
        default: return v;
    }
}
// The FP32 tail scale: profile 0 in 0.5 .. 2, else log-uniform in 2e-5 .. 2e-4 (what the packs carry).
float nvfp4_tail_scale(int prof, std::mt19937& rng) {
    if (prof == 0) return std::uniform_real_distribution<float>(0.5f, 2.0f)(rng);
    return 2e-5f * std::exp(std::uniform_real_distribution<float>(0.0f, std::log(10.0f))(rng));
}
// The NVFP4 scale profile of the blob being made (-1: a random one per matrix)
int g_nv_profile = -1;
// NVFP4 experts end in {s_gate, s_up, s_down, 0}: FP32 scales
void append_nvfp4_tail(std::vector<uint8_t>& b, std::mt19937& rng) {
    const int prof = g_nv_profile >= 0 ? g_nv_profile : 0;
    const float t[4] = {nvfp4_tail_scale(prof, rng), nvfp4_tail_scale(prof, rng), nvfp4_tail_scale(prof, rng), 0.0f};
    const uint8_t* p = (const uint8_t*) t;
    b.insert(b.end(), p, p + sizeof t);
}


// `rows` rows of `n` values of format t: random bytes, then a finite fp16 scale in every block
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 3);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == 40) {
            // NVFP4: four UE4M3 sub-block scales (profiles in nvfp4_scale_byte)
            const int prof = g_nv_profile >= 0 ? g_nv_profile : (int) (rng() % 3);
            for (int j = 0; j < 4; ++j) w[o + j] = nvfp4_scale_byte(prof, rng);
        } else if (t == 39) {
            // MXFP4: one E8M0 scale byte, 2^-13 .. 2^-6 (the doubled codes reach 12 times that), now and then one
            // of the two denormal codes
            w[o] = (uint8_t) (rng() % 16 == 0 ? rng() % 2 : 115 + rng() % 8);
        } else if (t == 29) {
            // IQ1_M: the fp16 scale is the top nibbles of the four scale words (bytes 48..55); nibble 3 carries the
            // sign and the exponent's top bits: 0x1 / 0x2 (or 0x9 / 0xA) keeps it in 2^-11 .. 2^-3
            const uint8_t nib = (uint8_t) ((sgn(rng) == 0 ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[o + 55] = (uint8_t) ((w[o + 55] & 0x0F) | (nib << 4));
        } else if (t == 12 || t == 13 || t == 7) {
            // K-quants and Q5_1: two fp16 scales {d, dmin} / {d, m}, small so SwiGLU keeps a finite fp16 q8_1 scale
            for (int j = 0; j < 2; ++j) {
                const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | ((2 + byte(rng) % 4) << 10) | man(rng));
                std::memcpy(&w[o + 2 * j], &h, 2);
            }
        } else {
            const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));   // 2^-13 .. 2^-6
            std::memcpy(&w[o], &h, 2);
        }
    }
    return w;
}

std::vector<float> random_x(size_t n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(n);
    for (auto& v : x) v = nd(rng);
    return x;
}

// q8_1 blocks (fp16 scale, fp16 sum, 32 int8) back to floats
std::vector<double> dequant_q8_1(const std::vector<uint8_t>& q, size_t n) {
    std::vector<double> v(n);
    for (size_t b = 0; b < n / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, &q[b * 36], 2);
        const double d = k::f32_from_f16(dh);
        for (int i = 0; i < 32; ++i) v[b * 32 + i] = d * (int8_t) q[b * 36 + 4 + i];
    }
    return v;
}

// ------------------------------------------------------------------------------------------------ (1) iq_mmvq
void check_mmvq(int t, int n_in, int n_out, cudaStream_t s, std::mt19937& rng) {
    const auto w = random_rows(t, n_out, n_in, rng);
    uint8_t* dw = dalloc<uint8_t>(w.size());
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
    // the double reference's weights: the GPU dequantizer (iq_parity checks it against gguf-py)
    float* dwf = dalloc<float>((size_t) n_out * n_in);
    k::iq_dequant_f32(t, dw, (int64_t) n_out * n_in, dwf, s);
    std::vector<float> wf((size_t) n_out * n_in);
    ck(cudaMemcpy(wf.data(), dwf, wf.size() * 4, cudaMemcpyDeviceToHost), "wf");
    const int max_cols = 11;
    const auto x = random_x((size_t) max_cols * n_in, rng);
    float* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    const size_t xq_bytes = (size_t) max_cols * (n_in / 32) * 36;
    uint8_t* dxq = dalloc<uint8_t>(xq_bytes);
    k::quantize_q8_1_rows(dx, max_cols, n_in, dxq, s);
    std::vector<uint8_t> xq(xq_bytes);
    ck(cudaMemcpy(xq.data(), dxq, xq_bytes, cudaMemcpyDeviceToHost), "xq");
    const auto xd = dequant_q8_1(xq, (size_t) max_cols * n_in);
    float* dy = dalloc<float>((size_t) max_cols * n_out);
    std::vector<float> y((size_t) max_cols * n_out);
    const int cols[] = {1, 2, 3, 4, 5, 6, 7, 8, 11};
    int bad = 0;
    double worst = 0.0;
    for (int nc : cols) {
        k::iq_mmvq(t, dw, dxq, dy, n_in, n_out, nc, s);
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "y");
        double num = 0, den = 0;
        bool finite = true;
        for (int c = 0; c < nc; ++c)
            for (int r = 0; r < n_out; ++r) {
                double acc = 0;
                for (int i = 0; i < n_in; ++i) acc += (double) wf[(size_t) r * n_in + i] * xd[(size_t) c * n_in + i];
                const float g = y[(size_t) c * n_out + r];
                finite = finite && std::isfinite(g);
                num += std::fabs(g - acc);
                den += std::fabs(acc);
            }
        const double rel = num / (den + 1e-30);
        worst = std::max(worst, rel);
        if (!finite || !(rel < 1e-2)) {
            std::printf("  %-8s %5d x %5d  ncols %2d: ref rel %.2e%s  FAIL\n", name_of(t), n_out, n_in, nc, rel,
                        finite ? "" : ", non-finite");
            ++bad;
        }
    }
    std::printf("%-8s type %2d  %5d x %5d  iq_mmvq ncols 1..8, 11: %s (ref rel <= %.2e)\n", name_of(t), t, n_out, n_in,
                bad ? "FAIL" : "ok", worst);
    g_fail += bad;
    cudaFree(dw); cudaFree(dwf); cudaFree(dx); cudaFree(dxq); cudaFree(dy);
}

// ---------------------------------------------------------------------------------- (2) native_expert_grouped
struct Grouped {
    k::NativeExpertLayout L;
    int n_groups = 0, n_ent = 0, cap_groups = 0, cap_ent = 0, n_tok = 0;
    std::vector<uint8_t*> blobs;
    std::vector<std::vector<uint8_t>> host;   // the blobs
    std::vector<int32_t> start{0}, tok, dst;
    unsigned long long* dptr = nullptr;
    int32_t *dstart = nullptr, *dn = nullptr, *ddst = nullptr, *dtok = nullptr;
    float* dx = nullptr;
    uint8_t *dxq = nullptr, *dscr = nullptr;
    float* dout = nullptr;
    size_t out_floats = 0;

    Grouped(int gu, int dt, int64_t H, int64_t FF, const std::vector<int>& counts, int tokens, std::mt19937& rng) {
        L = k::native_expert_layout(gu, dt, H, FF);
        n_groups = (int) counts.size();
        cap_groups = n_groups + 2;              // the extra grid rows must exit
        n_tok = tokens;
        for (int c : counts) start.push_back(start.back() + c);
        n_ent = start.back();
        cap_ent = n_ent + 3;
        std::uniform_int_distribution<int> tk(0, tokens - 1);
        for (int e = 0; e < n_ent; ++e) tok.push_back(tk(rng));
        dst.resize(n_ent);
        std::iota(dst.begin(), dst.end(), 0);
        std::shuffle(dst.begin(), dst.end(), rng);
        std::vector<unsigned long long> ptr;
        for (int g = 0; g < n_groups; ++g) {
            // one blob per group: gate rows | up rows (format gu, H values) | down rows (format dt, FF values)
            g_nv_profile = g % 3;   // the narrow, the pack-like, the pack-like with odd scale bytes
            auto b = random_rows(gu, 2 * FF, H, rng);
            const auto d = random_rows(dt, H, FF, rng);
            b.insert(b.end(), d.begin(), d.end());
            if (gu == 40) append_nvfp4_tail(b, rng);
            g_nv_profile = -1;
            if (b.size() != L.bytes) { std::fprintf(stderr, "blob size %zu != %zu\n", b.size(), L.bytes); std::exit(2); }
            uint8_t* db = dalloc<uint8_t>(b.size());
            ck(cudaMemcpy(db, b.data(), b.size(), cudaMemcpyHostToDevice), "blob");
            blobs.push_back(db);
            ptr.push_back((unsigned long long) db);
            host.push_back(std::move(b));
        }
        dptr = dalloc<unsigned long long>(cap_groups);
        dstart = dalloc<int32_t>(cap_groups + 1);
        dn = dalloc<int32_t>(1);
        ddst = dalloc<int32_t>(cap_ent);
        dtok = dalloc<int32_t>(cap_ent);
        ck(cudaMemcpy(dptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(dstart, start.data(), start.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(dn, &n_groups, 4, cudaMemcpyHostToDevice), "n");
        if (n_ent) {
            ck(cudaMemcpy(ddst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "dst");
            ck(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "tok");
        }
        const auto x = random_x((size_t) tokens * H, rng);
        dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        dxq = dalloc<uint8_t>((size_t) tokens * (H / 32) * 36);
        dscr = dalloc<uint8_t>(k::native_expert_scratch_bytes(cap_ent, FF));
        out_floats = (size_t) cap_ent * H;
        dout = dalloc<float>(out_floats);
    }
    ~Grouped() {
        for (auto* b : blobs) cudaFree(b);
        cudaFree(dptr); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
        cudaFree(dx); cudaFree(dxq); cudaFree(dscr); cudaFree(dout);
    }
    void quantize(cudaStream_t s) { k::native_quantize_q8_1(dx, dxq, (int) L.n_embd, n_tok, s); }
    void run(cudaStream_t s) {
        k::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, cap_groups, cap_ent, dxq, dscr, dout, s);
    }
    template<typename T>
    static std::vector<T> read(const T* p, size_t n) {
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
        return v;
    }
};

// sum |got - want| / sum |want| over a matrix's sampled rows
struct Rel {
    double num = 0, den = 0;
    void add(double got, double want) { num += std::fabs(got - want); den += std::fabs(want); }
    double rel() const { return num / (den + 1e-30); }
};

void check_grouped(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng) {
    // 0..11 entries per group: one pass, a partial pass and two passes of GRP_NC
    Grouped G(gu, dt, H, FF, {1, 3, 4, 5, 0, 8, 2, 11, 1}, 8, rng);
    const k::NativeExpertLayout& L = G.L;
    G.quantize(s);
    ck(cudaMemset(G.dout, 0xFF, G.out_floats * 4), "memset");   // NaN rows: must stay NaN where nothing writes
    G.run(s);
    ck(cudaStreamSynchronize(s), "sync");
    const auto out = Grouped::read(G.dout, G.out_floats);
    // the scratch: gate, up and a third fp32 plane of cap_ent x n_ff (256-byte aligned each), then the hidden q8_1 blocks
    const size_t plane = ((size_t) G.cap_ent * FF * 4 + 255) & ~(size_t) 255;
    const auto gate = Grouped::read((const float*) G.dscr, (size_t) G.n_ent * FF);
    const auto up = Grouped::read((const float*) (G.dscr + plane), (size_t) G.n_ent * FF);
    const auto hd = dequant_q8_1(Grouped::read(G.dscr + 3 * plane, (size_t) G.n_ent * (FF / 32) * 36), (size_t) G.n_ent * FF);
    const auto xd = dequant_q8_1(Grouped::read(G.dxq, (size_t) G.n_tok * (H / 32) * 36), (size_t) G.n_tok * H);

    bool finite = true;
    size_t stray = 0;   // the rows past the entries keep their fill
    for (size_t i = 0; i < out.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, &out[i], 4);
        if (i < (size_t) G.n_ent * H) finite = finite && std::isfinite(out[i]);
        else stray += bits != 0xFFFFFFFFu;
    }

    Rel rel[3];   // gate, up, down: every seventh row
    std::vector<float> w((size_t) std::max(H, FF));
    for (int g = 0; g < G.n_groups; ++g) {
        const uint8_t* b = G.host[(size_t) g].data();
        float tail[3] = {1.0f, 1.0f, 1.0f};
        if (gu == 40) std::memcpy(tail, b + L.bytes - k::kNvfp4Tail, sizeof tail);
        const auto product = [&](int m, int64_t n, const double* act, float got) {
            double sum = 0;
            for (int64_t i = 0; i < n; ++i) sum += (double) w[(size_t) i] * act[i];
            rel[m].add(got, sum * tail[m]);
        };
        for (int m = 0; m < 3; ++m) {
            const int type = m < 2 ? gu : dt;
            const int64_t rows = m < 2 ? FF : H, n = m < 2 ? H : FF;
            const uint8_t* mat = b + (m == 0 ? 0 : m == 1 ? L.up_off : L.down_off);
            for (int64_t r = g % 7; r < rows; r += 7) {
                const uint8_t* row = mat + (size_t) r * k::iq_row_bytes(type, n);
                ggml_get_type_traits((ggml_type) type)->to_float(row, w.data(), n);
                for (int e = G.start[(size_t) g]; e < G.start[(size_t) g + 1]; ++e)
                    product(m, n, m < 2 ? &xd[(size_t) G.tok[(size_t) e] * H] : &hd[(size_t) e * FF],
                            m < 2 ? (m ? up : gate)[(size_t) e * FF + r] : out[(size_t) G.dst[(size_t) e] * H + r]);
            }
        }
    }

    // each entry alone: one group of one entry
    size_t differ = 0;
    const int one[2] = {0, 1};
    ck(cudaMemcpy(G.dstart, one, 8, cudaMemcpyHostToDevice), "start");
    ck(cudaMemcpy(G.dn, &one[1], 4, cudaMemcpyHostToDevice), "n");
    ck(cudaMemcpy(G.ddst, &one[0], 4, cudaMemcpyHostToDevice), "dst");
    for (int g = 0; g < G.n_groups; ++g)
        for (int e = G.start[(size_t) g]; e < G.start[(size_t) g + 1]; ++e) {
            const unsigned long long p = (unsigned long long) G.blobs[(size_t) g];
            ck(cudaMemcpy(G.dptr, &p, 8, cudaMemcpyHostToDevice), "ptr");
            ck(cudaMemcpy(G.dtok, &G.tok[(size_t) e], 4, cudaMemcpyHostToDevice), "tok");
            G.run(s);
            ck(cudaStreamSynchronize(s), "sync");
            const auto a = Grouped::read(G.dout, (size_t) H);
            differ += std::memcmp(a.data(), &out[(size_t) G.dst[(size_t) e] * H], (size_t) H * 4) != 0;
        }

    const double worst = std::max({rel[0].rel(), rel[1].rel(), rel[2].rel()});
    const bool ok = finite && stray == 0 && differ == 0 && worst < 1e-2;
    std::printf("%-8s/%-7s %5lld x %4lld  native_expert_grouped, %d groups, %d entries: gate %.1e up %.1e down %.1e of the "
                "reference  %s\n", name_of(gu), name_of(dt), (long long) H, (long long) FF, G.n_groups, G.n_ent,
                rel[0].rel(), rel[1].rel(), rel[2].rel(), ok ? "ok" : "FAIL");
    if (!ok) {
        std::printf("  %zu of %d entries differ from the entry alone, %zu stray writes%s\n", differ, G.n_ent, stray,
                    finite ? "" : ", non-finite outputs");
        ++g_fail;
    }
}

// ------------------------------------------------------------------------------------------------ --bench
float time_ms(cudaStream_t s, int it, const auto& fn) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    fn();
    cudaEventRecord(e0, s);
    for (int i = 0; i < it; ++i) fn();
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench");
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / it;
}

void bench(cudaStream_t s, std::mt19937& rng) {
    std::printf("\n--bench: microseconds per call, idle GPU assumed\n");
    const int n_in = 2560, n_out = 8192, it = 200;
    for (int t : {16, 17, 18, 21, 22, 29, 12, 13, 7, 8}) {
        const auto w = random_rows(t, n_out, n_in, rng);
        uint8_t* dw = dalloc<uint8_t>(w.size());
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
        const auto x = random_x((size_t) 8 * n_in, rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        uint8_t* dxq = dalloc<uint8_t>((size_t) 8 * (n_in / 32) * 36);
        k::quantize_q8_1_rows(dx, 8, n_in, dxq, s);
        float* dy = dalloc<float>((size_t) 8 * n_out);
        std::printf("%-8s iq_mmvq %d x %d:", name_of(t), n_out, n_in);
        for (int nc = 1; nc <= 8; ++nc) {
            const float us = 1e3f * time_ms(s, it, [&] { k::iq_mmvq(t, dw, dxq, dy, n_in, n_out, nc, s); });
            std::printf("  %d: %.1f", nc, us);
        }
        std::printf("\n");
        cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy);
    }
    // the verify window's shape: 2560 x 640 experts, 16 groups of m entries each
    // (GB/s: the 16 experts' bytes once per call)
    for (auto [gu, dt] : {std::pair<int, int>{16, 42}, {17, 42}, {18, 42}, {21, 42}, {22, 42}, {29, 42}, {40, 40},
                          {12, 7}, {12, 8}, {13, 8}, {8, 8}, {21, 8}, {23, 8}}) {   // NVFP4, Q4_K_XL, Q8_0, i-quant pairs
        std::printf("%-8s/%-5s grouped, 16 groups of m entries:", name_of(gu), name_of(dt));
        std::string gbs;
        for (int m : {1, 2, 3, 4, 8}) {
            Grouped G(gu, dt, 2560, 640, std::vector<int>(16, m), 8, rng);
            G.quantize(s);
            const float us = 1e3f * time_ms(s, 50, [&] { G.run(s); });
            std::printf("  m=%d: %.1f", m, us);
            char b[32];
            std::snprintf(b, sizeof b, " %.0f", 16.0 * (double) G.L.bytes / (us * 1e3));
            gbs += b;
        }
        std::printf("   GB/s:%s\n", gbs.c_str());
    }
    // Qwen4-35B-A3B's experts (2048 x 512) and a card's half under tensor parallelism: 8 groups (its top 8), NVFP4
    // against the same experts as Q4_0
    for (int64_t ff : {512, 256})
        for (int t : {40, 2}) {
            std::printf("%-8s/%-5s 2048 x %3lld grouped, 8 groups of m entries:", name_of(t), name_of(t), (long long) ff);
            std::string gbs;
            for (int m : {1, 2, 4, 8}) {
                Grouped G(t, t, 2048, ff, std::vector<int>(8, m), 8, rng);
                G.quantize(s);
                const float us = 1e3f * time_ms(s, 200, [&] { G.run(s); });
                std::printf("  m=%d: %.2f", m, us);
                char b[32];
                std::snprintf(b, sizeof b, " %.0f", 8.0 * (double) G.L.bytes / (us * 1e3));
                gbs += b;
            }
            std::printf("   GB/s:%s\n", gbs.c_str());
        }
}

// both q8_1 activation quantizers (quantize_q8_1_rows and native_quantize_q8_1) against a host transcription
// of the formula: every finite block bit for bit; a block whose sum (or scale) overflows fp16 is stored
// finite (the largest half, its sign), with its values in the int8 range.
void check_q8_1_finite(cudaStream_t s, std::mt19937& rng) {
    const int n = 2560, rows = 3, nb = n / 32;
    std::vector<float> x = random_x((size_t) rows * n, rng);
    for (int i = 0; i < 32; ++i) x[(size_t) 5 * 32 + i] = 3000.0f;                  // sum 96,000: overflowed
    for (int i = 0; i < 32; ++i) x[(size_t) 9 * 32 + i] = i == 3 ? -70000.0f : 0.5f;   // sum -69,984.5
    for (int i = 0; i < 32; ++i) x[(size_t) 13 * 32 + i] = 2000.0f + i;            // sum 64,496: finite, kept
    x[(size_t) n + 40] = 2.0e7f;                                                    // amax / 127 overflowed too
    float* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    uint8_t* dq = dalloc<uint8_t>((size_t) rows * nb * 36);
    for (int path = 0; path < 2; ++path) {
        if (path == 0) k::quantize_q8_1_rows(dx, rows, n, dq, s);
        else k::native_quantize_q8_1(dx, dq, n, rows, s);
        ck(cudaStreamSynchronize(s), "quantize");
        std::vector<uint8_t> got((size_t) rows * nb * 36);
        ck(cudaMemcpy(got.data(), dq, got.size(), cudaMemcpyDeviceToHost), "q");
        int same = 0, clamped = 0, bad = 0;
        for (int b = 0; b < rows * nb; ++b) {
            const float* v = x.data() + (size_t) b * 32;
            float lane[32], amax = 0.0f;
            for (int i = 0; i < 32; ++i) { lane[i] = v[i]; amax = std::max(amax, std::fabs(v[i])); }
            for (int o = 16; o > 0; o >>= 1) {   // the warp's butterfly: every lane ends with the same sum
                float nx[32];
                for (int i = 0; i < 32; ++i) nx[i] = lane[i] + lane[i ^ o];
                std::memcpy(lane, nx, sizeof lane);
            }
            const float d = amax / 127.0f, sum = lane[0];
            const uint8_t* g = got.data() + (size_t) b * 36;
            uint16_t gd, gs;
            std::memcpy(&gd, g, 2);
            std::memcpy(&gs, g + 2, 2);
            const uint16_t od = k::f16_from_f32(d), os = k::f16_from_f32(sum);
            const bool finite_before = (od & 0x7c00) != 0x7c00 && (os & 0x7c00) != 0x7c00;
            if (finite_before) {
                uint8_t want[36];
                std::memcpy(want, &od, 2);
                std::memcpy(want + 2, &os, 2);
                for (int i = 0; i < 32; ++i)   // CUDA's roundf: half away from zero, as std::round
                    want[4 + i] = (uint8_t) (int8_t) (amax == 0.0f ? 0.0f : std::round(v[i] / d));
                // native_mmvq.cu is built with --use_fast_math (its divisions are approximate): there the sum must be
                // the same bits, the scale within one fp16 step and each value within one step
                bool near = path == 1 && gs == os && std::abs((int) gd - (int) od) <= 1;
                for (int i = 0; near && i < 32; ++i) near = std::abs((int) (int8_t) g[4 + i] - (int) (int8_t) want[4 + i]) <= 1;
                if (std::memcmp(want, g, 36) == 0 || near) ++same;
                else { ++bad; std::printf("  q8_1 path %d block %d: changed although it was finite\n", path, b); }
            } else {
                const float fd = k::f32_from_f16(gd), fs = k::f32_from_f16(gs);
                bool ok = std::isfinite(fd) && std::isfinite(fs) && fd > 0.0f &&
                          ((os & 0x7c00) != 0x7c00 ? gs == os : std::fabs(fs) == 65504.0f && (fs < 0) == (sum < 0));
                for (int i = 0; i < 32; ++i) ok = ok && (int8_t) g[4 + i] >= -127;
                if (ok) ++clamped;
                else { ++bad; std::printf("  q8_1 path %d block %d: d %g sum %g not finite and clamped\n", path, b, fd, fs); }
            }
        }
        std::printf("q8_1 finite (%s): %d finite blocks as before, %d overflowed blocks clamped finite%s\n",
                    path == 0 ? "quantize_q8_1_rows" : "native_quantize_q8_1", same, clamped, bad ? "  FAIL" : "");
        g_fail += bad + (clamped != 3);
    }
    cudaFree(dx);
    cudaFree(dq);
}

}  // namespace

int main(int argc, char** argv) {
    const bool do_bench = argc > 1 && std::string(argv[1]) == "--bench";
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(18);
    for (int t : {16, 17, 18, 20, 21, 22, 23, 29, 42, 40, 12, 13, 7, 8}) {
        check_mmvq(t, 2560, 67, s, rng);   // the model's n_embd; 67 rows: a partial block of 4 rows
        check_mmvq(t, 1024, 5, s, rng);
    }
    for (int gu : {16, 17, 18, 19, 21, 22, 23, 29, 42}) {
        for (int dt : {20, 39, 42}) check_grouped(gu, dt, 2560, 640, s, rng);   // the model's shape
        check_grouped(gu, 23, 1024, 512, s, rng);                           // IQ4_XS down needs n_ff % 256 == 0
    }
    for (auto [gu, dt] : {std::pair<int, int>{12, 7}, {12, 8}, {13, 8}, {13, 7}, {8, 8},
                          {21, 8}, {23, 8}}) {   // the Q4_K_XL and Q8_0 pairs, i-quant gate/up with Q8_0 down
        check_grouped(gu, dt, 2560, 640, s, rng);
        check_grouped(gu, dt, 1024, 512, s, rng);
    }
    // the GSQ files' layers: their gate/up formats over IQ4_NL, MXFP4 and Q2_0 down, at Inkling 2 Mini's n_ff 1152
    // and at 576, a card's half of an expert under tensor parallelism
    for (int gu : {17, 18, 21, 22, 23})
        for (int dt : {20, 39, 42})
            for (int64_t ff : {1152, 576}) check_grouped(gu, dt, 2304, ff, s, rng);
    check_grouped(40, 40, 2560, 640, s, rng);                               // NVFP4: its own pair, with the scale tail
    check_grouped(40, 40, 1024, 512, s, rng);
    for (int64_t ff : {512, 256}) check_grouped(40, 40, 2048, ff, s, rng);   // Qwen4-35B-A3B's experts and a card's half
    for (int64_t ff : {512, 256}) check_grouped(2, 2, 2048, ff, s, rng);     // the same as Q4_0 (a GPTQ checkpoint's)
    // 5120-value rows of the grid formats (five whole passes a row), over n_ff 2304
    for (auto [gu, dt] : {std::pair<int, int>{19, 19}, {16, 16}, {17, 17}, {16, 22}, {29, 29}, {40, 40}})
        check_grouped(gu, dt, 5120, 2304, s, rng);
    check_q8_1_finite(s, rng);
    if (do_bench) bench(s, rng);
    std::printf("iq_multi_parity: %d failures\n", g_fail);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
