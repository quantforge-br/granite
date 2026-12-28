// src/models/qwen4exp/kernels/ple_parity.cpp - a decode window's inputs and its per-layer n-gram embedding (PLE) against
// plain CPU references (double accumulation) at the model's geometry: the n-gram hash (known answers, the rival readings
// it must be told apart from, EOS and missing predecessors, the image token), the IQ4_NL row decode, the table read from
// a GGUF into pinned RAM and through the file mapping, the device gather from host and card ranges, the key and value
// projections, the PLE window after its projections (one conversation and segments of several) and the prompt path, the
// Q8_0 token rows and their stream broadcast, and the mapped int32 segment copy. Every kernel is checked for a row's bits
// not depending on the rows beside it, and timed. With a pack path as the first argument, its constants and rows are read
// too. Exit 77 without a GPU.
#include "granite/artifact/gguf_reader.hpp"
#include "granite/core/model_file.hpp"
#include "granite/kernels/bf16_gemv.hpp"
#include "granite/kernels/f16_bits.hpp"
#include "granite/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "granite/models/qwen4exp/kernels/ple.hpp"
#include "granite/models/qwen4exp/kernels/ple_dev.hpp"
#include "granite/models/qwen4exp/kernels/window_inputs.hpp"
#include "models/qwen4exp/ngram.hpp"

#include "ple_hash_vectors.inc"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace granite::models::qwen4exp;
namespace bk = granite::kernels;

namespace {

constexpr int N = NG_N_EMBD, H = NG_HC, D = NG_HC_DIM, HIST = NG_HIST, HD = PLE_HEAD_DIM, NH = PLE_N_HEADS;
constexpr int kImageToken = 248056;
constexpr uint64_t kPackRows = 160003584ull;
std::mt19937 rng(29);
int failures = 0;
cudaStream_t st = nullptr;

// the model's constants, as its pack states them
PleConsts pack_consts() {
    PleConsts c{};
    const uint64_t mult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    const uint64_t vocab[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
    const uint64_t offset[16] = {0,         10000019,  20000098,  30000201,  40000322,  50000461,
                                 60000602,  70000771,  80000960,  90001183,  100001412, 110001659,
                                 120001912, 130002173, 140002444, 150002747};
    std::memcpy(c.mult, mult, sizeof mult);
    std::memcpy(c.vocab, vocab, sizeof vocab);
    std::memcpy(c.offset, offset, sizeof offset);
    c.eos = PLE_EOS_TOKEN_ID;
    return c;
}
PleConsts vector_consts() {
    PleConsts c{};
    std::memcpy(c.mult, ple_vectors::kMult, sizeof c.mult);
    std::memcpy(c.vocab, ple_vectors::kVocab, sizeof c.vocab);
    std::memcpy(c.offset, ple_vectors::kOffset, sizeof c.offset);
    c.eos = ple_vectors::kEos;
    return c;
}
bool same_consts(const PleConsts& a, const PleConsts& b) {
    return std::memcmp(a.mult, b.mult, sizeof a.mult) == 0 && std::memcmp(a.vocab, b.vocab, sizeof a.vocab) == 0 &&
           std::memcmp(a.offset, b.offset, sizeof a.offset) == 0 && a.eos == b.eos;
}

std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
// The default stream still runs a small copy's DMA and a memset when the call returns, and `st` does not wait for that stream: the helpers
// wait for the card, so that a kernel on `st` finds its input whole.
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 16);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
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
    cudaDeviceSynchronize();
    return p;
}

void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    bool finite = got.size() == ref.size();   // std::max drops a NaN difference, so every value is checked on its own
    for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
        finite = finite && std::isfinite(got[i]) && std::isfinite(ref[i]);
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = rel <= tol && finite && std::isfinite(max_abs);
    std::printf("%-34s max abs %.3e  max rel %.3e  %s\n", what, max_abs, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}
void same_bits(const char* what, const void* a, const void* b, size_t bytes) {
    const bool ok = std::memcmp(a, b, bytes) == 0;
    std::printf("%-34s %s\n", what, ok ? "bitwise" : "FAIL");
    failures += !ok;
}
template <class T> void same_bits(const char* what, const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) {
        std::printf("%-34s FAIL (sizes %zu and %zu)\n", what, a.size(), b.size());
        ++failures;
        return;
    }
    same_bits(what, a.data(), b.data(), a.size() * sizeof(T));
}
void check(const char* what, bool ok, const char* yes = "ok") {
    std::printf("%-34s %s\n", what, ok ? yes : "FAIL");
    failures += !ok;
}
template <class F> double time_us(F&& f, int iters = 200) {
    for (int i = 0; i < 10; ++i) f();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, st);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(b, st);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 1000.0 * ms / iters;
}
void timing(const char* what, double us) { std::printf("%-34s %8.2f us\n", what, us); }

uint16_t bf16_round(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
double bf16_value(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- the hash

// predecessors of stream position i, oldest first, TOKEN_NULL before the stream starts
void prev_of(const std::vector<int32_t>& seq, int i, int32_t* p) {
    p[0] = i >= 2 ? seq[(size_t) i - 2] : TOKEN_NULL;
    p[1] = i >= 1 ? seq[(size_t) i - 1] : TOKEN_NULL;
}
std::vector<int32_t> prevs_of(const std::vector<int32_t>& seq, int i0, int n) {
    std::vector<int32_t> p((size_t) n * 2);
    for (int i = 0; i < n; ++i) prev_of(seq, i0 + i, &p[(size_t) i * 2]);
    return p;
}

// row indices from contexts a caller builds (ctx[0] the token, ctx[1] one back, ctx[2] two back), with the mixing and
// the reduction a rival may change
std::vector<uint32_t> rows_from(const PleConsts& c, int T, const std::function<void(int, int64_t*)>& ctx_of,
                                bool sum = false, bool mask = false) {
    std::vector<uint32_t> out((size_t) T * NH);
    for (int i = 0; i < T; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx_of(i, ctx);
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            uint64_t m = 0;
            for (int j = 0; j < n; ++j) {
                const uint64_t p = (uint64_t) ctx[j] * c.mult[j];
                m = sum ? m + p : (m ^ p);
            }
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = (n - 2) * HEADS_PER_NGRAM + g;
                out[(size_t) i * NH + h] = (uint32_t) ((mask ? (m & (c.vocab[h] - 1)) : m % c.vocab[h]) + c.offset[h]);
            }
        }
    }
    return out;
}
// the context read the way the reference does, `back(i, s)` giving the predecessor s positions back; `cuts` decides
// which values cut the context, `store_first` stores a cutting value before the cut applies (a rival)
std::function<void(int, int64_t*)> ctx_reader(const int32_t* tokens, std::function<int32_t(int, int)> back, int32_t eos,
                                              std::function<bool(int32_t)> cuts = nullptr, bool store_first = false) {
    if (!cuts) cuts = [eos](int32_t t) { return t < 0 || t == eos; };
    return [=](int i, int64_t* ctx) {
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            const int32_t t = cut ? TOKEN_NULL : back(i, s);
            if (store_first) {
                ctx[s] = cut ? eos : t;
                cut = cut || cuts(t);
            } else {
                cut = cut || cuts(t);
                ctx[s] = cut ? eos : t;
            }
        }
    };
}
size_t differ(const std::vector<uint32_t>& a, const uint32_t* b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return d;
}

void test_hash() {
    namespace v = ple_vectors;
    const PleConsts vc = vector_consts();
    for (const v::HashCase& hc : v::kHashCases) {
        std::vector<uint32_t> got((size_t) hc.n_tokens * NH);
        ngram_rows(hc.tokens, hc.prev, hc.n_tokens, vc, got.data());
        char what[64];
        std::snprintf(what, sizeof what, "hash: %s", hc.name);
        check(what, differ(got, hc.rows) == 0, "exact");
    }
    // each rival reading gives indices in range, so only the known answers can tell it apart
    auto oldest_first = [](const int32_t* prev) {
        return [prev](int i, int s) { return prev[i * 2 + (2 - s)]; };
    };
    auto newest_first = [](const int32_t* prev) {
        return [prev](int i, int s) { return prev[i * 2 + (s - 1)]; };
    };
    auto observable = [](const char* what, const std::vector<uint32_t>& rival, const v::HashCase& hc) {
        const size_t d = differ(rival, hc.rows);
        std::printf("%-34s %s (%zu of %zu rows differ)\n", what, d ? "observable" : "FAIL", d, rival.size());
        failures += d == 0;
    };
    {
        const v::HashCase& hc = v::kHashCases[0];
        const auto ctx = ctx_reader(hc.tokens, oldest_first(hc.prev), vc.eos);
        observable("rival: sum, not xor", rows_from(vc, hc.n_tokens, ctx, true), hc);
        observable("rival: mask, not modulo", rows_from(vc, hc.n_tokens, ctx, false, true), hc);
        observable("rival: predecessors newest first",
                   rows_from(vc, hc.n_tokens, ctx_reader(hc.tokens, newest_first(hc.prev), vc.eos)), hc);
        check("hash: the rival frame reproduces", differ(rows_from(vc, hc.n_tokens, ctx), hc.rows) == 0, "exact");
    }
    {
        const v::HashCase& hc = v::kHashCases[1];
        observable("rival: EOS stored before the cut",
                   rows_from(vc, hc.n_tokens, ctx_reader(hc.tokens, oldest_first(hc.prev), vc.eos, nullptr, true)), hc);
    }
    {
        const v::HashCase& hc = v::kHashCases[3];
        const int32_t eos = vc.eos;
        observable("rival: token 0 read as missing",
                   rows_from(vc, hc.n_tokens,
                             ctx_reader(hc.tokens, oldest_first(hc.prev), eos,
                                        [eos](int32_t t) { return t <= 0 || t == eos; })),
                   hc);
    }

    // the model's constants: the offsets are the running sum of the head sizes, and the heads fit the table
    const PleConsts pc = pack_consts();
    uint64_t run = 0;
    bool sums = true;
    for (int h = 0; h < NH; ++h) {
        sums = sums && pc.offset[h] == run;
        run += pc.vocab[h];
    }
    check("pack consts: offsets, rows", sums && run <= kPackRows);

    // a stream read straight off, against ngram_rows given each token's predecessors oldest first: the first positions
    // (no predecessors), EOS one and two back, token 0, the image token and the last vocabulary id
    const std::vector<int32_t> seq = {kImageToken, 1, 248044, 0, 248319, 12345, kImageToken, kImageToken, 7, 248044,
                                      248044, 99999, 0, 0, 5, kImageToken, 248044, 3, 4, 248318};
    const int L = (int) seq.size();
    const std::vector<int32_t> prev = prevs_of(seq, 0, L);
    std::vector<uint32_t> got((size_t) L * NH);
    ngram_rows(seq.data(), prev.data(), L, pc, got.data());
    const auto stream_ctx = ctx_reader(seq.data(), [&seq](int i, int s) { return i - s >= 0 ? seq[(size_t) (i - s)] : TOKEN_NULL; },
                                       pc.eos);
    const std::vector<uint32_t> want = rows_from(pc, L, stream_ctx);
    check("hash: stream, model constants", got == want, "exact");
    bool in_range = true;
    for (uint32_t r : got) in_range = in_range && r < kPackRows;
    check("hash: rows inside the table", in_range);
    const auto image_cuts = ctx_reader(seq.data(), [&seq](int i, int s) { return i - s >= 0 ? seq[(size_t) (i - s)] : TOKEN_NULL; },
                                       pc.eos, [&pc](int32_t t) { return t < 0 || t == pc.eos || t == kImageToken; });
    const size_t d = differ(rows_from(pc, L, image_cuts), got.data());
    std::printf("%-34s %s (%zu of %zu rows differ from a cut)\n", "hash: image token is an ordinary id",
                d ? "observable" : "FAIL", d, got.size());
    failures += d == 0;
}

// ---- IQ4_NL

const int kCodebook[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

std::vector<uint8_t> random_table(size_t rows, int block = 18) {
    std::vector<uint8_t> b(rows * (HD / 32) * block);
    std::normal_distribution<float> sd(0.f, 0.002f);
    std::uniform_int_distribution<int> byte(0, 255);
    for (size_t r = 0; r < rows; ++r)
        for (int k = 0; k < HD / 32; ++k) {
            uint8_t* blk = &b[(r * (HD / 32) + k) * block];
            const uint16_t d = bk::f16_from_f32(sd(rng));
            std::memcpy(blk, &d, 2);
            for (int j = 0; j < block - 2; ++j) blk[2 + j] = (uint8_t) byte(rng);
        }
    return b;
}
// a row decoded in double; `interleaved` reads byte j as values 2j and 2j + 1 (a rival)
void ref_iq4nl_row(const uint8_t* row, double* out, bool interleaved = false) {
    for (int k = 0; k < HD / 32; ++k) {
        const uint8_t* blk = row + (size_t) k * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const double d = bk::f32_from_f16(dbits);
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = blk[2 + j];
            if (interleaved) {
                out[k * 32 + 2 * j] = d * kCodebook[q & 15];
                out[k * 32 + 2 * j + 1] = d * kCodebook[q >> 4];
            } else {
                out[k * 32 + j] = d * kCodebook[q & 15];
                out[k * 32 + j + 16] = d * kCodebook[q >> 4];
            }
        }
    }
}

void test_iq4nl() {
    const size_t rows = 64;
    const std::vector<uint8_t> b = random_table(rows);
    std::vector<float> got(rows * HD);
    std::vector<double> ref(rows * HD), rival(rows * HD);
    for (size_t r = 0; r < rows; ++r) {
        iq4nl_dequant_row(&b[r * PLE_ROW_BYTES], &got[r * HD]);
        ref_iq4nl_row(&b[r * PLE_ROW_BYTES], &ref[r * HD]);
        ref_iq4nl_row(&b[r * PLE_ROW_BYTES], &rival[r * HD], true);
    }
    report("iq4nl_dequant_row", got, ref, 0.0);
    size_t d = 0;
    for (size_t i = 0; i < ref.size(); ++i) d += ref[i] != rival[i];
    std::printf("%-34s %s (%zu of %zu values differ)\n", "rival: interleaved nibbles", d ? "observable" : "FAIL", d,
                ref.size());
    failures += d == 0;
    bool codes = true;
    for (int c = 0; c < 16; ++c) codes = codes && iq4nl_code(c) == kCodebook[c];
    check("iq4nl_code", codes, "exact");
}

// ---- the table in a GGUF

struct GgufWriter {
    std::vector<uint8_t> b;
    template <class T> void put(T v) {
        const uint8_t* p = (const uint8_t*) &v;
        b.insert(b.end(), p, p + sizeof v);
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void u64s(const char* key, const uint64_t* v, int n) {
        str(key);
        put<uint32_t>(9);    // array
        put<uint32_t>(10);   // of u64
        put<uint64_t>((uint64_t) n);
        for (int i = 0; i < n; ++i) put<uint64_t>(v[i]);
    }
};
// a GGUF holding a small tensor and then the table, so the table's offset in the data is not 0; returns the table's
// offset in the file
uint64_t write_table_gguf(const std::string& path, const PleConsts& c, const std::vector<uint8_t>& table,
                          uint64_t n_rows) {
    GgufWriter w;
    w.put<uint32_t>(0x46554747u);   // "GGUF"
    w.put<uint32_t>(3);
    w.put<uint64_t>(2);
    w.put<uint64_t>(4);
    w.u64s("qwen4exp.ple.layer_multipliers", c.mult, NGRAM_SIZE);
    w.u64s("qwen4exp.ple.head_vocab_sizes", c.vocab, NH);
    w.u64s("qwen4exp.ple.head_offsets", c.offset, NH);
    w.str("qwen4exp.ple.eos_token_id");
    w.put<uint32_t>(4);   // u32
    w.put<uint32_t>((uint32_t) c.eos);
    w.str("dummy.weight");
    w.put<uint32_t>(1);
    w.put<uint64_t>(32);
    w.put<uint32_t>(0);   // F32
    w.put<uint64_t>(0);
    w.str("per_layer_token_embd.weight");
    w.put<uint32_t>(2);
    w.put<uint64_t>((uint64_t) HD);
    w.put<uint64_t>(n_rows);
    w.put<uint32_t>(table.size() == n_rows * PLE_ROW_BYTES ? 20 : 8);
    w.put<uint64_t>(128);
    while (w.b.size() % 32) w.b.push_back(0);
    const uint64_t data_start = w.b.size();
    w.b.resize(w.b.size() + 128, 0);
    w.b.insert(w.b.end(), table.begin(), table.end());
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return 0;
    const bool ok = std::fwrite(w.b.data(), 1, w.b.size(), f) == w.b.size();
    std::fclose(f);
    return ok ? data_start + 128 : 0;
}

// the rows of `rows` (token-major, 16 per token) decoded from the table's bytes in double
std::vector<double> ref_gather(const std::vector<uint8_t>& table, uint64_t n_rows, const std::vector<uint32_t>& rows) {
    std::vector<double> out(rows.size() * HD, 0.0);
    const size_t stride = table.size() / n_rows;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= n_rows) continue;
        const auto* row = table.data() + rows[i] * stride;
        if (stride == PLE_ROW_BYTES) ref_iq4nl_row(row, &out[i * HD]);
        else for (int j = 0; j < HD; ++j) {
            const auto* b = row + (j / 32) * 34;
            out[i * HD + j] = (double) bk::f32_from_f16(b[0] | (b[1] << 8)) * (int8_t) b[2 + j % 32];
        }
    }
    return out;
}

void test_table_and_dev(int block) {
    // a small table and head sizes whose last head runs past it, so some rows read as zeros
    const uint64_t n_rows = 65536;
    PleConsts c = pack_consts();
    const uint64_t primes[16] = {4093, 4099, 4111, 4127, 4129, 4133, 4139, 4153,
                                 4157, 4159, 4177, 4201, 4211, 4217, 4219, 4229};
    uint64_t run = 0;
    for (int h = 0; h < NH; ++h) {
        c.vocab[h] = primes[h];
        c.offset[h] = run;
        run += primes[h];
    }
    const std::vector<uint8_t> table = random_table(n_rows, block);
    const std::string path = (std::filesystem::temp_directory_path() / "granite_ple_parity_table.gguf").string();
    const uint64_t table_off = write_table_gguf(path, c, table, n_rows);
    if (table_off == 0) {
        check("table: write the test GGUF", false);
        return;
    }
    {
        PleConsts got{};
        std::string e;
        try {
            granite::GgufFile g(path);
            e = ple_consts_from_meta(g, got);
        } catch (const std::exception& x) {
            e = x.what();
        }
        check("ple_consts_from_meta", e.empty() && same_consts(got, c), "exact");
    }

    PleTable ram, mm;
    std::string err;
    const bool ram_ok = ram.open(path, err, {});
    if (!ram_ok) std::printf("  ram open: %s\n", err.c_str());
    const bool mm_ok = mm.open(path, err, {PleIo::Mmap, nullptr});
    if (!mm_ok) std::printf("  mmap open: %s\n", err.c_str());
    check("PleTable::open (RAM, mapped file)", ram_ok && mm_ok && ram.rows() == n_rows && mm.rows() == n_rows);
    if (!ram_ok || !mm_ok) return;

    // a stream with EOS, token 0 and the image token; the window starts at its first token
    std::uniform_int_distribution<int32_t> tok(0, (int32_t) kVocab - 1);
    std::vector<int32_t> seq(96);
    for (auto& t : seq) t = tok(rng);
    seq[5] = PLE_EOS_TOKEN_ID;
    seq[9] = 0;
    seq[13] = kImageToken;
    seq[20] = PLE_EOS_TOKEN_ID;
    seq[21] = PLE_EOS_TOKEN_ID;
    const int L = (int) seq.size();
    const std::vector<int32_t> prev = prevs_of(seq, 0, L);
    std::vector<uint32_t> rows((size_t) L * NH);
    ngram_rows(seq.data(), prev.data(), L, c, rows.data());
    size_t outside = 0;
    for (uint32_t r : rows) outside += r >= n_rows;

    std::vector<float> g_ram(rows.size() * HD), g_mm(rows.size() * HD);
    const bool gr = ram.gather_rows(rows.data(), (size_t) L, g_ram.data(), err);
    const bool gm = mm.gather_rows(rows.data(), (size_t) L, g_mm.data(), err);
    check("gather_rows", gr && gm);
    char what[64];
    std::snprintf(what, sizeof what, "gather_rows RAM (%zu rows zero)", outside);
    report(what, g_ram, ref_gather(table, n_rows, rows), 0.0);
    check("gather_rows: rows past the table", outside > 0);   // the zero rows are exercised
    same_bits("gather_rows mapped file vs RAM", g_mm, g_ram);
    {
        std::vector<float> one(HD), want(HD);
        ram.read_row((uint32_t) n_rows, one.data());
        bool z = true;
        for (float x : one) z = z && x == 0.0f && !std::signbit(x);
        ram.read_row(rows[3], one.data());
        std::memcpy(want.data(), &g_ram[3 * HD], HD * sizeof(float));
        check("read_row: past the end, a row", z && one == want);
    }
    mm.prefetch_rows(rows.data(), (size_t) L);
    {
        const auto t0 = std::chrono::steady_clock::now();
        const int iters = 2000;
        for (int i = 0; i < iters; ++i) ram.gather_rows(rows.data(), 8, g_ram.data(), err);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        timing("host gather_rows, 8 tokens", us / iters);
    }

    // the device gather from the pinned table
    PleHostView view;
    PleDev pd;
    std::string why;
    const bool viewed = ram.host_view(view);
    const bool got_dev = viewed && ple_dev_get(view, c, pd, why);
    if (!got_dev) std::printf("  ple_dev_get: %s\n", why.c_str());
    check("ple_dev_get (table pinned, mapped)", got_dev);
    PleHostView none;
    check("host_view: none for a mapped file", !mm.host_view(none));
    if (!got_dev) return;
    int32_t* prev2_h = nullptr;
    int32_t* prev2_d = nullptr;
    cudaHostAlloc((void**) &prev2_h, 64, cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**) &prev2_d, prev2_h, 0);
    int32_t* d_seq = dev(seq);
    float* d_out = zeros<float>((size_t) 8 * N);
    float* d_one = zeros<float>((size_t) 8 * N);
    check("finish staging the input", cudaDeviceSynchronize() == cudaSuccess);
    auto verify = [&](const PleDev& layout) {
        bool all_same = true, all_inv = true;
        for (int p0 : {0, 1, 2, 17, 40, 88}) {
            prev_of(seq, p0, prev2_h);
            ple_dev_gather(layout, d_seq + p0, prev2_d, 8, d_out, st);
            cudaStreamSynchronize(st);
            const std::vector<float> got = host(d_out, (size_t) 8 * N);
            all_same = all_same && std::memcmp(got.data(), &g_mm[(size_t) p0 * N], (size_t) 8 * N * sizeof(float)) == 0;
            for (int t = 0; t < 8; ++t) {   // a window of one row at a time, its predecessors slid along
                prev_of(seq, p0 + t, prev2_h);
                ple_dev_gather(layout, d_seq + p0 + t, prev2_d, 1, d_one + (size_t) t * N, st);
                cudaStreamSynchronize(st);
            }
            const auto singles = host(d_one, (size_t) 8 * N);
            all_inv = all_inv && std::memcmp(singles.data(), got.data(), got.size() * sizeof(float)) == 0;
        }
        check("ple_dev_gather vs host gather", all_same, "bitwise");
        check("ple_dev_gather 1 row vs 8", all_inv, "bitwise");
    };
    verify(pd);
    // Place both card slices on the test device so a single card also covers the address translation.
    // Exercise both transitions, table ends and invalid rows, including a table with no host rows.
    if (block == 34) {
        const size_t width = PLE_Q8_ROW_BYTES;
        for (uint64_t n : {1ull, 27193ull, 32768ull}) {
            PleTable tail;
            PleDev split{};
            if (2 * n < n_rows) {
                PleHostView v;
                const bool loaded = tail.open(path, err, {PleIo::Ram, nullptr, 2 * n}) &&
                                    tail.rows() == n_rows - 2 * n && tail.host_view(v) && ple_dev_get(v, c, split, why);
                check("PLE suffix starts at card boundary", loaded);
                if (!loaded) continue;
            }
            split.n_rows = n_rows;
            split.consts = c;
            split.row_bytes = PLE_Q8_ROW_BYTES;
            split.per_card = n;
            uint8_t* a = dev(std::vector<uint8_t>(table.begin(), table.begin() + n * width));
            uint8_t* b = dev(std::vector<uint8_t>(table.begin() + n * width, table.begin() + 2 * n * width));
            check("finish staging both card slices", cudaDeviceSynchronize() == cudaSuccess);
            split.card[0] = a;
            split.card[1] = b;
            verify(split);
            if (n == 27193) {
                prev_of(seq, 40, prev2_h);
                timing("split PLE, 8 rows", time_us([&] { ple_dev_gather(split, d_seq + 40, prev2_d, 8, d_out, st); }));
            }
            const uint64_t edge[] = {0, n - 1, n, 2 * n - 1, 2 * n, n_rows - 1, n_rows, n_rows + 1};
            std::vector<float> boundary(N);
            for (int h = 0; h < NH; ++h) {
                split.consts.vocab[h] = 1;
                split.consts.offset[h] = edge[h % 8];
                mm.read_row((uint32_t) edge[h % 8], boundary.data() + h * HD);
            }
            ple_dev_gather(split, d_seq, prev2_d, 1, d_out, st);
            cudaStreamSynchronize(st);
            same_bits("split PLE first and last rows", host(d_out, N), boundary);
            cudaFree(b);
            cudaFree(a);
        }
        PleTable last;
        check("reject suffix beyond table", !last.open(path, err, {PleIo::Ram, nullptr, n_rows}));
        check("one-row mapped suffix", last.open(path, err, {PleIo::Mmap, nullptr, n_rows - 1}) && last.rows() == 1);
        std::vector<float> only(HD), expected(HD);
        last.read_row(0, only.data());
        mm.read_row((uint32_t) n_rows - 1, expected.data());
        same_bits("mapped suffix vs whole table", only, expected);
        auto rejected = [&](PleDev d) {
            try {
                ple_dev_gather(d, d_seq, prev2_d, 1, d_out, st);
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        PleDev bad = pd;
        bad.per_card = 1;
        check("reject missing card rows", rejected(bad));
        bad.card[0] = bad.card[1] = pd.rows;
        bad.rows = nullptr;
        check("reject missing host suffix", rejected(bad));
        bad.per_card = n_rows / 2 + 1;
        check("reject oversized card ranges", rejected(bad));
    }
    prev_of(seq, 40, prev2_h);
    timing("ple_dev_gather, 8 rows", time_us([&] { ple_dev_gather(pd, d_seq + 40, prev2_d, 8, d_out, st); }));
    timing("ple_dev_gather, 1 row", time_us([&] { ple_dev_gather(pd, d_seq + 40, prev2_d, 1, d_out, st); }));
    cudaFree(d_seq);
    cudaFree(d_out);
    cudaFree(d_one);
    cudaFreeHost(prev2_h);
    ram.close();
    mm.close();
    std::filesystem::remove(path);
}

// ---- the key and value projections

void test_projections() {
    const int T = 11;   // past one multi-row launch
    const std::vector<float> emb = randn((size_t) T * N);
    const std::vector<float> kf = randn((size_t) D * N, 0.02f), vf = randn((size_t) N * N, 0.02f);
    std::vector<uint16_t> kw(kf.size()), vw(vf.size());
    std::transform(kf.begin(), kf.end(), kw.begin(), bf16_round);
    std::transform(vf.begin(), vf.end(), vw.begin(), bf16_round);
    float* d_emb = dev(emb);
    uint16_t* d_kw = dev(kw);
    uint16_t* d_vw = dev(vw);
    float* d_key = zeros<float>((size_t) T * D);
    float* d_key1 = zeros<float>((size_t) T * D);
    float* d_val = zeros<float>((size_t) T * N);
    float* d_val1 = zeros<float>((size_t) T * N);
    PleWeights w;
    w.key_bf16 = d_kw;
    w.value_bf16 = d_vw;
    ple_key_rows(d_emb, T, w, d_key, st);
    for (int t0 = 0; t0 < T; t0 += 8)
        bk::bf16_gemv_fp32_mmvf_multi(d_emb + (size_t) t0 * N, N, d_vw, d_val + (size_t) t0 * N, N, N, N, std::min(8, T - t0), st);
    for (int t = 0; t < T; ++t) {
        ple_key_rows(d_emb + (size_t) t * N, 1, w, d_key1 + (size_t) t * D, st);
        bk::bf16_gemv_fp32_mmvf_multi(d_emb + (size_t) t * N, N, d_vw, d_val1 + (size_t) t * N, N, N, N, 1, st);
    }
    cudaStreamSynchronize(st);
    std::vector<double> rk((size_t) T * D), rv((size_t) T * N);
    for (int t = 0; t < T; ++t) {
        for (int o = 0; o < D; ++o) {
            double s = 0;
            for (int i = 0; i < N; ++i) s += (double) emb[(size_t) t * N + i] * bf16_value(kw[(size_t) o * N + i]);
            rk[(size_t) t * D + o] = s;
        }
        for (int o = 0; o < N; ++o) {
            double s = 0;
            for (int i = 0; i < N; ++i) s += (double) emb[(size_t) t * N + i] * bf16_value(vw[(size_t) o * N + i]);
            rv[(size_t) t * N + o] = s;
        }
    }
    const std::vector<float> key = host(d_key, (size_t) T * D), val = host(d_val, (size_t) T * N);
    report("ple_key_rows (11 rows)", key, rk, 1e-5);
    report("value projection (multi gemv)", val, rv, 1e-5);
    same_bits("ple_key_rows 1 row vs 11", host(d_key1, (size_t) T * D), key);
    same_bits("value projection 1 row vs 8", host(d_val1, (size_t) T * N), val);
    timing("ple_key_rows, 8 rows", time_us([&] { ple_key_rows(d_emb, 8, w, d_key, st); }));
    timing("ple_key_rows, 1 row", time_us([&] { ple_key_rows(d_emb, 1, w, d_key, st); }));
    timing("value projection, 8 rows",
           time_us([&] { bk::bf16_gemv_fp32_mmvf_multi(d_emb, N, d_vw, d_val, N, N, N, 8, st); }));
    bool threw = false;
    try {
        ple_key_rows(d_emb, 0, w, d_key, st);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check("ple_key_rows: no rows throws", threw);
    for (void* p : {(void*) d_emb, (void*) d_kw, (void*) d_vw, (void*) d_key, (void*) d_key1, (void*) d_val, (void*) d_val1})
        cudaFree(p);
}

// ---- the PLE window

struct WinIn {
    int T = 8;
    std::vector<float> R, bo, inject, key, value, history;   // history: HIST rows per channel
};
struct NormsHost {
    std::vector<float> nk, nq, nc;
    std::vector<uint16_t> conv;
};
WinIn random_window(int T) {
    WinIn in;
    in.T = T;
    in.R = randn((size_t) T * D);
    in.bo = randn((size_t) T * N);
    in.inject = randn((size_t) T * H);
    in.key = randn((size_t) T * D);
    in.value = randn((size_t) T * N);
    in.history = randn((size_t) HIST * D);
    return in;
}
// the window's arithmetic in double, rows in order; `pending` applies the pending residual write first
void ref_window(const WinIn& in, const NormsHost& w, bool pending, std::vector<double>& R, std::vector<double>& snap,
                std::vector<double>& hist) {
    const int T = in.T;
    R.assign(in.R.begin(), in.R.end());
    std::vector<double> gated((size_t) T * D), norm((size_t) T * D);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            const size_t row = (size_t) t * D + (size_t) h * N;
            if (pending) {
                const double wgt = 2.0 / (1.0 + std::exp(-(double) in.inject[(size_t) t * H + h] / H));
                for (int c = 0; c < N; ++c) R[row + c] += (double) in.bo[(size_t) t * N + c] * wgt;
            }
            double sk = 0, sq = 0;
            for (int c = 0; c < N; ++c) {
                sk += (double) in.key[row + c] * in.key[row + c];
                sq += R[row + c] * R[row + c];
            }
            sk = 1.0 / std::sqrt(sk / N + NG_RMS_EPS);
            sq = 1.0 / std::sqrt(sq / N + NG_RMS_EPS);
            double s = 0;
            for (int c = 0; c < N; ++c)
                s += (sk * in.key[row + c] * w.nk[(size_t) h * N + c]) * (sq * R[row + c] * w.nq[(size_t) h * N + c]);
            s /= std::sqrt((double) N);
            const double sign = (s > 0) - (s < 0);
            const double g = 1.0 / (1.0 + std::exp(-sign * std::sqrt(std::max(std::fabs(s), 1e-6))));
            double sg = 0;
            for (int c = 0; c < N; ++c) {
                gated[row + c] = in.value[(size_t) t * N + c] * g;
                sg += gated[row + c] * gated[row + c];
            }
            sg = 1.0 / std::sqrt(sg / N + NG_RMS_EPS);
            for (int c = 0; c < N; ++c) norm[row + c] = sg * gated[row + c] * w.nc[(size_t) h * N + c];
        }
    snap.assign((size_t) T * HIST * D, 0.0);
    hist.assign((size_t) HIST * D, 0.0);
    for (int c = 0; c < D; ++c) {
        double hc[HIST], wk[4];
        for (int r = 0; r < HIST; ++r) hc[r] = in.history[(size_t) c * HIST + r];
        for (int k = 0; k < 4; ++k) wk[k] = bk::f32_from_f16(w.conv[(size_t) c * 4 + k]);
        for (int t = 0; t < T; ++t) {
            double sum = 0;
            for (int k = 0; k < 4; ++k) {
                const int p = t - 9 + 3 * k;
                sum += (p >= 0 ? norm[(size_t) p * D + c] : hc[9 + p]) * wk[k];
            }
            R[(size_t) t * D + c] += gated[(size_t) t * D + c] + sum / (1.0 + std::exp(-sum));
            for (int r = 0; r < HIST; ++r) {
                const int p = t - (HIST - 1) + r;
                snap[(size_t) t * HIST * D + (size_t) c * HIST + r] = p >= 0 ? norm[(size_t) p * D + c] : hc[t + 1 + r];
            }
        }
        for (int r = 0; r < HIST; ++r) hist[(size_t) c * HIST + r] = snap[(size_t) (T - 1) * HIST * D + (size_t) c * HIST + r];
    }
}

struct WinDev {
    int T;
    float *R, *bo, *inject, *key, *value, *history, *snap, *scratch;
    WinDev(const WinIn& in, int history_slots = 1) : T(in.T) {
        R = dev(in.R);
        bo = dev(in.bo);
        inject = dev(in.inject);
        key = dev(in.key);
        value = dev(in.value);
        history = zeros<float>((size_t) history_slots * HIST * D);
        cudaMemcpy(history, in.history.data(), in.history.size() * sizeof(float), cudaMemcpyHostToDevice);
        snap = zeros<float>((size_t) T * HIST * D);
        scratch = zeros<float>((size_t) 2 * T * D);
    }
    ~WinDev() {
        for (float* p : {R, bo, inject, key, value, history, snap, scratch}) cudaFree(p);
    }
    // rows t0 .. t0 + n of the window, over `hist`
    PleWindowArgs args(int t0, int n, float* hist) const {
        PleWindowArgs a;
        a.R = R + (size_t) t0 * D;
        a.block_out = bo + (size_t) t0 * N;
        a.inject = inject + (size_t) t0 * H;
        a.key = key + (size_t) t0 * D;
        a.value = value + (size_t) t0 * N;
        a.history = hist;
        a.hist_snap = snap + (size_t) t0 * HIST * D;
        a.scratch = scratch;
        a.T = n;
        return a;
    }
};

void test_window() {
    const int T = 8;
    NormsHost wh;
    wh.nk = randn(D, 0.1f, 1.f);
    wh.nq = randn(D, 0.1f, 1.f);
    wh.nc = randn(D, 0.1f, 1.f);
    const std::vector<float> cf = randn((size_t) D * 4, 0.3f);
    wh.conv.resize(cf.size());
    std::transform(cf.begin(), cf.end(), wh.conv.begin(), [](float f) { return bk::f16_from_f32(f); });
    PleWeights w;
    float* d_nk = dev(wh.nk);
    float* d_nq = dev(wh.nq);
    float* d_nc = dev(wh.nc);
    uint16_t* d_conv = dev(wh.conv);
    w.norm_key = d_nk;
    w.norm_query = d_nq;
    w.norm_conv = d_nc;
    w.conv1d_f16 = d_conv;

    const WinIn in = random_window(T);
    std::vector<double> rR, rSnap, rHist;
    ref_window(in, wh, true, rR, rSnap, rHist);
    WinDev a(in);
    native_ple_window(a.args(0, T, a.history), w, st);
    cudaStreamSynchronize(st);
    const std::vector<float> R8 = host(a.R, (size_t) T * D), S8 = host(a.snap, (size_t) T * HIST * D),
                             H8 = host(a.history, (size_t) HIST * D);
    report("native_ple_window R", R8, rR, 2e-5);
    report("native_ple_window history snaps", S8, rSnap, 2e-5);
    report("native_ple_window history", H8, rHist, 2e-5);

    {   // one row at a time, the history carried between the windows
        WinDev b(in);
        for (int t = 0; t < T; ++t) native_ple_window(b.args(t, 1, b.history), w, st);
        cudaStreamSynchronize(st);
        same_bits("window 1 row vs 8: R", host(b.R, (size_t) T * D), R8);
        same_bits("window 1 row vs 8: snaps", host(b.snap, (size_t) T * HIST * D), S8);
        same_bits("window 1 row vs 8: history", host(b.history, (size_t) HIST * D), H8);
    }
    {   // two conversations in one window: rows 0..2 and 3..7, each history at its first row's slot
        const std::vector<float> histB = randn((size_t) HIST * D);
        WinDev s(in, T);
        std::vector<float> slots((size_t) T * HIST * D, 1234.5f);
        std::copy(in.history.begin(), in.history.end(), slots.begin());
        std::copy(histB.begin(), histB.end(), slots.begin() + (size_t) 3 * HIST * D);
        cudaMemcpy(s.history, slots.data(), slots.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        PleWindowArgs sa = s.args(0, T, s.history);
        sa.segs.n = 2;
        sa.segs.row0[0] = 0;
        sa.segs.row0[1] = 3;
        sa.segs.row0[2] = T;
        native_ple_window(sa, w, st);
        WinDev sep(in);
        float* hB = dev(histB);
        native_ple_window(sep.args(0, 3, sep.history), w, st);
        native_ple_window(sep.args(3, T - 3, hB), w, st);
        cudaStreamSynchronize(st);
        same_bits("window segments: R", host(s.R, (size_t) T * D), host(sep.R, (size_t) T * D));
        same_bits("window segments: snaps", host(s.snap, (size_t) T * HIST * D), host(sep.snap, (size_t) T * HIST * D));
        std::vector<float> want = slots;
        const std::vector<float> hA = host(sep.history, (size_t) HIST * D), hBo = host(hB, (size_t) HIST * D);
        std::copy(hA.begin(), hA.end(), want.begin());
        std::copy(hBo.begin(), hBo.end(), want.begin() + (size_t) 3 * HIST * D);
        same_bits("window segments: history slots", host(s.history, slots.size()), want);
        cudaFree(hB);
        bool threw = false;
        sa.segs.row0[1] = 0;   // an empty segment
        try {
            native_ple_window(sa, w, st);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check("window: bad segments throw", threw);
    }
    {   // the prompt path: the window's arithmetic without the pending write
        WinIn z = in;
        std::fill(z.bo.begin(), z.bo.end(), 0.0f);
        WinDev wz(z);
        native_ple_window(wz.args(0, T, wz.history), w, st);
        WinDev pb(in);
        float* qn = zeros<float>((size_t) T * D);
        float* gate = zeros<float>((size_t) T * H);
        native_ple_postops_batch(pb.key, pb.R, pb.value, pb.history, w, qn, gate, T, st);
        cudaStreamSynchronize(st);
        std::vector<double> bR, bSnap, bHist;
        ref_window(in, wh, false, bR, bSnap, bHist);
        const std::vector<float> PR = host(pb.R, (size_t) T * D), PH = host(pb.history, (size_t) HIST * D);
        report("native_ple_postops_batch R", PR, bR, 2e-5);
        report("native_ple_postops_batch history", PH, bHist, 2e-5);
        same_bits("batch vs window (no pending): R", PR, host(wz.R, (size_t) T * D));
        same_bits("batch vs window: history", PH, host(wz.history, (size_t) HIST * D));
        cudaFree(qn);
        cudaFree(gate);
    }
    {
        WinDev t(in);
        timing("native_ple_window, 8 rows", time_us([&] { native_ple_window(t.args(0, 8, t.history), w, st); }));
        timing("native_ple_window, 1 row", time_us([&] { native_ple_window(t.args(0, 1, t.history), w, st); }));
    }
    for (void* p : {(void*) d_nk, (void*) d_nq, (void*) d_nc, (void*) d_conv}) cudaFree(p);
}

// ---- the token rows and their streams

void test_embedding() {
    const int V = 4096, T = 8;
    const size_t row_bytes = (size_t) N / 32 * 34;
    std::vector<uint8_t> table((size_t) V * row_bytes);
    std::normal_distribution<float> sd(0.f, 0.001f);
    std::uniform_int_distribution<int> q(-128, 127);
    for (int r = 0; r < V; ++r)
        for (int k = 0; k < N / 32; ++k) {
            uint8_t* blk = &table[(size_t) r * row_bytes + (size_t) k * 34];
            const uint16_t d = bk::f16_from_f32(sd(rng));
            std::memcpy(blk, &d, 2);
            for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) (int8_t) q(rng);
        }
    std::vector<int32_t> toks(T);
    std::uniform_int_distribution<int32_t> tok(0, V - 1);
    for (auto& t : toks) t = tok(rng);
    toks[3] = toks[6];   // a repeated token
    uint8_t* d_table = dev(table);
    int32_t* d_toks = dev(toks);
    float* x = zeros<float>((size_t) T * N);
    float* x1 = zeros<float>((size_t) T * N);
    float* R = zeros<float>((size_t) T * D);
    float* R1 = zeros<float>((size_t) T * D);
    embed_rows(d_table, d_toks, T, N, x, st);
    broadcast_streams(x, R, N, H, T, st);
    for (int t = 0; t < T; ++t) {
        embed_rows(d_table, d_toks + t, 1, N, x1 + (size_t) t * N, st);
        broadcast_streams(x1 + (size_t) t * N, R1 + (size_t) t * D, N, H, 1, st);
    }
    cudaStreamSynchronize(st);
    std::vector<double> rx((size_t) T * N), rR((size_t) T * D);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < N / 32; ++k) {
            const uint8_t* blk = &table[(size_t) toks[t] * row_bytes + (size_t) k * 34];
            uint16_t dbits;
            std::memcpy(&dbits, blk, 2);
            const double d = bk::f32_from_f16(dbits);
            for (int j = 0; j < 32; ++j) rx[(size_t) t * N + k * 32 + j] = d * (int8_t) blk[2 + j];
        }
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < H; ++s)
            for (int i = 0; i < N; ++i) rR[(size_t) t * D + (size_t) s * N + i] = rx[(size_t) t * N + i];
    const std::vector<float> X = host(x, (size_t) T * N), RR = host(R, (size_t) T * D);
    report("embed_rows Q8_0", X, rx, 0.0);
    report("broadcast_streams", RR, rR, 0.0);
    same_bits("token rows 1 vs 8", host(x1, (size_t) T * N), X);
    same_bits("broadcast_streams 1 vs 8", host(R1, (size_t) T * D), RR);
    timing("embed_rows + broadcast, 8 rows", time_us([&] {
               embed_rows(d_table, d_toks, T, N, x, st);
               broadcast_streams(x, R, N, H, T, st);
           }));
    for (void* p : {(void*) d_table, (void*) d_toks, (void*) x, (void*) x1, (void*) R, (void*) R1}) cudaFree(p);
}

// ---- the pack

void test_pack(const std::string& path) {
    granite::core::ModelFile mf;
    std::string err;
    if (!mf.open(path, err) || !mf.load_meta(err) || !mf.register_gguf_view(err)) {
        std::printf("  pack: %s\n", err.c_str());
        check("pack: open", false);
        return;
    }
    PleConsts got{};
    uint64_t abs_off = 0;
    size_t stride = PLE_ROW_BYTES;
    try {
        granite::GgufFile g(path);
        err = ple_consts_from_meta(g, got);
        if (const granite::TensorInfo* t = g.find("per_layer_token_embd.weight")) {
            abs_off = g.data_start() + t->offset;
            if (t->type == 8) stride = PLE_Q8_ROW_BYTES;
        }
    } catch (const std::exception& x) {
        err = x.what();
    }
    if (!err.empty()) std::printf("  pack consts: %s\n", err.c_str());
    check("pack: ple_consts_from_meta", err.empty() && same_consts(got, pack_consts()), "exact");
    PleTable mm;
    const bool opened = mm.open(path, err, {PleIo::Mmap, nullptr});
    if (!opened) std::printf("  pack table: %s\n", err.c_str());
    check("pack: table rows", opened && mm.rows() == kPackRows && abs_off != 0);
    if (!opened || abs_off == 0) return;
    const std::vector<int32_t> seq = {kImageToken, 1, 248044, 0, 248319, 12345, kImageToken, kImageToken, 7, 248044,
                                      248044, 99999, 0, 0, 5, kImageToken, 248044, 3, 4, 248318, 151643, 42};
    const int L = (int) seq.size();
    const std::vector<int32_t> prev = prevs_of(seq, 0, L);
    std::vector<uint32_t> rows((size_t) L * NH);
    ngram_rows(seq.data(), prev.data(), L, got, rows.data());
    std::vector<float> g_mm((size_t) L * N);
    mm.gather_rows(rows.data(), (size_t) L, g_mm.data(), err);
    std::vector<float> want((size_t) L * N);
    const granite::core::FileRange file(path);
    bool read_ok = true, nonzero = true;
    std::vector<uint8_t> buf(stride);
    for (size_t i = 0; i < rows.size() && read_ok; ++i) {
        read_ok = granite::core::read_range_at(file, abs_off + (uint64_t) rows[i] * stride, buf.data(), stride, err);
        const auto ref = ref_gather(buf, 1, {0});
        std::copy(ref.begin(), ref.end(), want.begin() + i * HD);
        double l1 = 0;
        for (int j = 0; j < HD; ++j) l1 += std::fabs(want[i * HD + j]);
        nonzero = nonzero && l1 > 0 && std::isfinite(l1);
    }
    check("pack: rows read from the file", read_ok && nonzero);
    same_bits("pack: gather_rows vs file bytes", g_mm, want);
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    cudaSetDevice(0);
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    test_hash();
    test_iq4nl();
    test_table_and_dev(18);
    test_table_and_dev(34);
    test_projections();
    test_window();
    test_embedding();
    if (argc > 1) test_pack(argv[1]);
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("CUDA error: %s\n", cudaGetErrorString(e));
        ++failures;
    }
    std::printf("qwen4exp_ple_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
