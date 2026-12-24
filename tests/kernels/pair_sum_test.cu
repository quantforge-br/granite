// tests/kernels/pair_sum_test.cu - pair_sum on the first two cards: every sum bit for bit against the host's a + b on
// both cards, over runs of exchanges of mixed widths enqueued without a host sync (the receive buffers alternate by
// parity); pair_sum_half against the host's sum of the shares rounded to FP16, the same with a kernel that trades the
// shares as LL words in place of most of them, and the same from a CUDA graph replayed many times; pair_sum_half_local of
// two shares on one card against the same sum; every FP16 value through an LL word; and one-sided exchanges of both kinds
// that must fall through and set the abort word. Then µs per exchange, launched and from a graph, per width. Exit 77
// without two cards that pair_cards accepts.
#include "granite/core/card_pair.hpp"
#include "granite/kernels/pair_sum.hpp"
#include "granite/kernels/peer_exchange.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace bk = granite::kernels;

namespace {

constexpr int kWidth = 2048;
constexpr int64_t kMaxN = 64 * kWidth;
constexpr int kRun = 256;      // exchanges in one run
constexpr int kGraph = 72;     // exchanges in one graph (a decode step's)
constexpr int kReplays = 200;

int fails = 0;
bool ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
    ++fails;
    return false;
}

struct Card {
    int dev = 0;
    cudaStream_t s = nullptr;
    float* y = nullptr;
    float* recv[2] = {};
    uint32_t* ll[2] = {};
    float* src = nullptr;   // the shares of a run, kMaxN apart
    float* out = nullptr;   // the sums of a run, kMaxN apart
};

int64_t width_of(int k) {
    static const int64_t ns[] = {kWidth, 4, 3072, 3840, 4096, 4100, 2 * kWidth, kWidth + 4, 8 * kWidth, 16 * kWidth, 3 * kWidth, 64 * kWidth, 1028};
    return ns[k % (int) (sizeof(ns) / sizeof(ns[0]))];
}

bk::PairSum args(const Card (&c)[2], const granite::core::PairWords& w, int card, int64_t n, int parity) {
    bk::PairSum a;
    a.y = c[card].y;
    a.recv = c[card].recv[parity];
    a.peer_recv = c[1 - card].recv[parity];
    a.n = n;
    a.x = w.of(card);
    a.sent = w.sent(card);
    a.arrivals = w.arrivals(card);
    return a;
}

// The exchange as a kernel that needs the sum makes it: every thread sends the words of its values, then takes the other
// card's words of the same values, adds the two and clears them.
struct Trade {
    float* y = nullptr;
    uint32_t *mine = nullptr, *peer = nullptr;   // the card's buffer, the other card's
    uint32_t* abort = nullptr;
    int64_t n = 0;                               // a multiple of 8
};
__global__ void trade_kernel(Trade t) {
    const int64_t first = 8 * ((int64_t) blockIdx.x * blockDim.x + threadIdx.x), step = 8 * (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = first; i < t.n; i += step) {
        const float* v = t.y + i;
        bk::ll_send(t.peer + i / 2, make_uint4(bk::ll_word(v[0], v[1]), bk::ll_word(v[2], v[3]), bk::ll_word(v[4], v[5]), bk::ll_word(v[6], v[7])));
    }
    __syncthreads();
    for (int64_t i = first; i < t.n; i += step) {
        float v[8];
        bk::ll_take(t.mine + i / 2, v, t.abort);
        *reinterpret_cast<uint4*>(t.mine + i / 2) = make_uint4(0u, 0u, 0u, 0u);
        for (int j = 0; j < 8; ++j) t.y[i + j] = bk::half_value(bk::half_bits(t.y[i + j])) + v[j];
    }
}

void trade(const Card (&c)[2], const granite::core::PairWords& w, int card, int64_t n, int buffer) {
    Trade t;
    t.y = c[card].y;
    t.mine = c[card].ll[buffer];
    t.peer = c[1 - card].ll[buffer];
    t.abort = w.of(card).abort;
    t.n = n;
    trade_kernel<<<8, 256, 0, c[card].s>>>(t);
}

// Exchanges [0, count) of a run: each card's share from src, the sum to out. Both cards' launches interleaved by the host.
// With `half`, every one is pair_sum_half; with `words` too, three in four whose width allows it are trades.
void enqueue(Card (&c)[2], const granite::core::PairWords& w, int count, int64_t (*n_of)(int), bool half = false,
             bool words = false) {
    int trades = 0;
    for (int k = 0; k < count; ++k) {
        const bool as_words = words && k % 4 != 0 && n_of(k) % 8 == 0;
        for (int d = 0; d < 2; ++d) {
            cudaSetDevice(c[d].dev);
            const int64_t n = n_of(k);
            cudaMemcpyAsync(c[d].y, c[d].src + (int64_t) k * kMaxN, n * 4, cudaMemcpyDeviceToDevice, c[d].s);
            const bk::PairSum a = args(c, w, d, n, k & 1);
            if (as_words) trade(c, w, d, n, trades & 1);
            else if (half) bk::pair_sum_half(a, c[d].s);
            else bk::pair_sum(a, c[d].s);
            cudaMemcpyAsync(c[d].out + (int64_t) k * kMaxN, c[d].y, n * 4, cudaMemcpyDeviceToDevice, c[d].s);
        }
        trades += as_words;
    }
}

// The nearest FP16 to f (ties to even), the finite range's ends for what lies past them.
float half_round(float f) {
    const float a = std::min(std::fabs(f), 65504.0f);
    if (a < 0x1p-14f) return std::copysign(std::nearbyint(a * 0x1p24f) * 0x1p-24f, f);   // subnormal: steps of 2^-24
    int e = 0;
    (void) std::frexp(a, &e);
    const float step = std::ldexp(1.0f, e - 11);   // eleven significant bits
    return std::copysign(std::nearbyint(a / step) * step, f);
}

// Every sum of a run on both cards against the host's; with `half`, the host's sum of the shares rounded to FP16.
bool check(Card (&c)[2], const std::vector<float> (&share)[2], int count, int64_t (*n_of)(int), const char* what,
           bool half = false) {
    std::vector<float> got[2];
    for (int d = 0; d < 2; ++d) {
        got[d].resize((size_t) count * kMaxN);
        cudaSetDevice(c[d].dev);
        if (!ok(cudaStreamSynchronize(c[d].s), what) ||
            !ok(cudaMemcpy(got[d].data(), c[d].out, got[d].size() * 4, cudaMemcpyDeviceToHost), what))
            return false;
    }
    for (int k = 0; k < count; ++k)
        for (int64_t i = 0; i < n_of(k); ++i) {
            const size_t at = (size_t) k * kMaxN + (size_t) i;
            const float want = half ? half_round(share[0][at]) + half_round(share[1][at]) : share[0][at] + share[1][at];
            for (int d = 0; d < 2; ++d)
                if (std::memcmp(&got[d][at], &want, 4) != 0) {
                    std::printf("FAIL %s: exchange %d (n %lld) card %d element %lld: %.9g, want %.9g\n", what, k, (long long) n_of(k), d,
                                (long long) i, got[d][at], want);
                    ++fails;
                    return false;
                }
        }
    return true;
}

// Every FP16 bit pattern through a word, beside another one: the values come back, a NaN as a NaN, an infinity as the finite
// range's end, and no word is empty.
__global__ void words_out_kernel(uint32_t* peer) {
    const int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    uint32_t w[4];
    for (int j = 0; j < 4; ++j) {
        const uint32_t h = i + j, g = h >= 0xfc00u ? h : h * 40503u & 0xffffu;
        w[j] = bk::ll_word(bk::half_value(h), bk::half_value(g));
    }
    bk::ll_send(peer + i, make_uint4(w[0], w[1], w[2], w[3]));
}
__global__ void words_in_kernel(uint32_t* mine, uint32_t* wrong, uint32_t* abort) {
    const int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    float v[8];
    bk::ll_take(mine + i, v, abort);
    *reinterpret_cast<uint4*>(mine + i) = make_uint4(0u, 0u, 0u, 0u);
    for (int j = 0; j < 8; ++j) {
        const uint32_t h = i + j / 2, g = h >= 0xfc00u ? h : h * 40503u & 0xffffu;
        const float in = bk::half_value(j % 2 ? g : h), want = isinf(in) ? copysignf(65504.0f, in) : in;
        if (want != want ? v[j] == v[j] : __float_as_uint(v[j]) != __float_as_uint(want)) atomicAdd(wrong, 1u);
    }
}

void test_words(Card (&c)[2], const granite::core::PairWords& w) {
    uint32_t wrong = 0;
    cudaSetDevice(0);
    words_out_kernel<<<64, 256, 0, c[0].s>>>(c[1].ll[0]);
    cudaSetDevice(1);
    auto* const count = reinterpret_cast<uint32_t*>(c[1].y);
    ok(cudaMemsetAsync(count, 0, 4, c[1].s), "clear the count");
    words_in_kernel<<<64, 256, 0, c[1].s>>>(c[1].ll[0], count, w.of(1).abort);
    ok(cudaMemcpyAsync(&wrong, count, 4, cudaMemcpyDeviceToHost, c[1].s), "the count");
    ok(cudaStreamSynchronize(c[1].s), "words");
    if (w.aborted() || wrong != 0) {
        std::printf("FAIL LL words: %u values differ%s\n", wrong, w.aborted() ? ", a word never came" : "");
        ++fails;
    } else std::printf("ok   LL words: every FP16 value comes back\n");
}

}  // namespace

int main(int argc, char** argv) {
    const bool checks_only = argc == 2 && std::strcmp(argv[1], "--check-only") == 0;
    if (argc != 1 && !checks_only) return 2;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
        std::printf("SKIP: needs two cards\n");
        return 77;
    }
    if (const std::string why = granite::core::pair_cards(0, 1); !why.empty()) {
        std::printf("SKIP: cards 0 and 1 cannot pair: %s\n", why.c_str());
        return 77;
    }
    granite::core::PairWords words;
    const int devs[2] = {0, 1};
    if (std::string err; !words.init(devs, err)) {
        std::printf("FAIL %s\n", err.c_str());
        return 1;
    }
    Card c[2];
    std::vector<float> share[2];
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-4.f, 4.f);
    for (int d = 0; d < 2; ++d) {
        c[d].dev = d;
        share[d].resize((size_t) kRun * kMaxN);
        for (float& v : share[d]) v = u(rng);
        // past FP16's range, below its normals, a tie between two of its values
        const float odd[] = {1e6f, -1e6f, 65520.0f, 3e-6f, -4.5e-8f, 0.0f, 1.0f + 0x1p-11f, -(1.0f + 3 * 0x1p-11f)};
        std::copy(std::begin(odd), std::end(odd), share[d].begin() + 8 * d);
        cudaSetDevice(d);
        ok(cudaStreamCreateWithFlags(&c[d].s, cudaStreamNonBlocking), "stream");
        ok(cudaMalloc(&c[d].y, kMaxN * 4), "alloc");
        for (float*& r : c[d].recv) ok(cudaMalloc(&r, kMaxN * 4), "alloc");
        for (uint32_t*& r : c[d].ll) ok(cudaMalloc(&r, kMaxN * 2), "alloc") && ok(cudaMemset(r, 0, kMaxN * 2), "clear");
        ok(cudaMalloc(&c[d].src, (size_t) kRun * kMaxN * 4), "alloc");
        ok(cudaMalloc(&c[d].out, (size_t) kRun * kMaxN * 4), "alloc");
        ok(cudaMemcpy(c[d].src, share[d].data(), share[d].size() * 4, cudaMemcpyHostToDevice), "upload");
    }
    if (fails) return 1;

    test_words(c, words);

    // runs of mixed widths, no host sync inside a run
    for (int run = 0; run < 4 && !fails; ++run) {
        enqueue(c, words, kRun, width_of);
        check(c, share, kRun, width_of, "launched run");
    }
    if (!fails) std::printf("ok   %d launched exchanges of mixed widths: both cards hold the host's a + b bit for bit\n", 4 * kRun);
    for (int run = 0; run < 2 && !fails; ++run) {
        enqueue(c, words, kRun, width_of, true);
        check(c, share, kRun, width_of, "launched run of FP16 shares", true);
    }
    if (!fails) std::printf("ok   %d exchanges of FP16 shares: both cards hold the host's sum of the rounded shares bit for bit\n", 2 * kRun);
    for (int run = 0; run < 4 && !fails; ++run) {
        enqueue(c, words, kRun, width_of, true, true);
        check(c, share, kRun, width_of, "launched run with LL words", true);
    }
    if (!fails) std::printf("ok   %d exchanges of FP16 shares, most of them as LL words: the same sums\n", 4 * kRun);
    // the same sum of two shares on one card
    if (!fails) {
        const int64_t n = kMaxN;
        cudaSetDevice(0);
        ok(cudaMemcpyAsync(c[0].y, share[0].data(), (size_t) n * 4, cudaMemcpyHostToDevice, c[0].s), "local upload");
        ok(cudaMemcpyAsync(c[0].out, share[1].data(), (size_t) n * 4, cudaMemcpyHostToDevice, c[0].s), "local upload");
        bk::pair_sum_half_local(c[0].y, c[0].out, n, c[0].s);
        std::vector<float> got((size_t) n);
        ok(cudaMemcpyAsync(got.data(), c[0].y, (size_t) n * 4, cudaMemcpyDeviceToHost, c[0].s), "local download");
        ok(cudaStreamSynchronize(c[0].s), "local sum");
        int64_t bad = -1;
        for (int64_t i = 0; i < n && bad < 0; ++i) {
            const float want = half_round(share[0][(size_t) i]) + half_round(share[1][(size_t) i]);
            if (std::memcmp(&got[(size_t) i], &want, 4) != 0) bad = i;
        }
        if (bad >= 0) {
            std::printf("FAIL pair_sum_half_local: element %lld\n", (long long) bad);
            ++fails;
        } else std::printf("ok   pair_sum_half_local: the sum of the rounded shares on one card, bit for bit\n");
    }

    // a graph of a decode step's exchanges at one width, replayed: the counts and the parity carry across replays, and
    // the LL buffers alternate across them too (24 trades a replay)
    const auto one_row = [](int) -> int64_t { return kWidth; };
    cudaGraphExec_t exec[2] = {};
    for (int d = 0; d < 2 && !fails; ++d) {
        cudaSetDevice(d);
        cudaGraph_t g = nullptr;
        ok(cudaStreamBeginCapture(c[d].s, cudaStreamCaptureModeThreadLocal), "capture");
        for (int k = 0; k < kGraph; ++k) {
            cudaMemcpyAsync(c[d].y, c[d].src + (int64_t) k * kMaxN, kWidth * 4, cudaMemcpyDeviceToDevice, c[d].s);
            if (k % 3 == 1) trade(c, words, d, kWidth, k / 3 & 1);
            else bk::pair_sum_half(args(c, words, d, kWidth, k & 1), c[d].s);
            cudaMemcpyAsync(c[d].out + (int64_t) k * kMaxN, c[d].y, kWidth * 4, cudaMemcpyDeviceToDevice, c[d].s);
        }
        ok(cudaStreamEndCapture(c[d].s, &g), "end capture");
        ok(cudaGraphInstantiate(&exec[d], g, 0), "instantiate");
        cudaGraphDestroy(g);
    }
    for (int r = 0; r < kReplays && !fails; ++r) {
        for (int d = 0; d < 2; ++d) {
            cudaSetDevice(d);
            ok(cudaGraphLaunch(exec[d], c[d].s), "replay");
        }
        if (r % 50 == 49) check(c, share, kGraph, one_row, "graph replay", true);
    }
    if (!fails) std::printf("ok   %d graph replays of %d exchanges: the same sums every replay\n", kReplays, kGraph);

    if (checks_only) return fails ? 1 : 0;
    // µs per exchange
    for (const int rows : {1, 4, 8, 16, 64}) {
        if (fails) break;
        const int64_t n = (int64_t) rows * kWidth;
        const int iters = 2000;
        for (int warm = 0; warm < 2; ++warm) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < iters; ++k)
                for (int d = 0; d < 2; ++d) {
                    cudaSetDevice(d);
                    bk::pair_sum(args(c, words, d, n, k & 1), c[d].s);
                }
            for (int d = 0; d < 2; ++d) {
                cudaSetDevice(d);
                ok(cudaStreamSynchronize(c[d].s), "bench");
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            if (warm) std::printf("bench rows %2d (%6.1f KiB a card): %6.2f us per exchange launched, %5.2f GB/s each way\n", rows,
                                  n * 4 / 1024.0, us, n * 4 / us / 1e3);
        }
    }
    for (const int64_t n : {2048, 3072, 3840, 4096, 64 * kWidth}) {
        if (fails) break;
        const int iters = 2000;
        for (int warm = 0; warm < 2; ++warm) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < iters; ++k)
                for (int d = 0; d < 2; ++d) {
                    cudaSetDevice(d);
                    bk::pair_sum_half(args(c, words, d, n, k & 1), c[d].s);
                }
            for (int d = 0; d < 2; ++d) {
                cudaSetDevice(d);
                ok(cudaStreamSynchronize(c[d].s), "bench");
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            if (warm) std::printf("bench %6lld values as FP16 (%6.1f KiB a card): %6.2f us per exchange launched\n", (long long) n, n * 2 / 1024.0, us);
        }
    }
    {
        double best = 1e30;
        for (int r = 0; r < 20 && !fails; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int d = 0; d < 2; ++d) {
                cudaSetDevice(d);
                cudaGraphLaunch(exec[d], c[d].s);
            }
            for (int d = 0; d < 2; ++d) {
                cudaSetDevice(d);
                ok(cudaStreamSynchronize(c[d].s), "graph bench");
            }
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (!fails) std::printf("bench rows  1 from a graph (with its two copies an exchange): %6.2f us per exchange\n", best / kGraph);
    }
    if (words.aborted()) {
        std::printf("FAIL the abort word is set after the exchanges\n");
        ++fails;
    }

    // one card alone: its wait passes its bound, sets the abort word and falls through; a trade's, then pair_sum's
    if (!fails) {
        cudaSetDevice(0);
        trade(c, words, 0, kWidth, 0);
        ok(cudaStreamSynchronize(c[0].s), "one-sided trade");
        if (!words.aborted()) {
            std::printf("FAIL a one-sided trade did not set the abort word\n");
            ++fails;
        } else {
            std::printf("ok   a one-sided trade falls through and sets the abort word\n");
        }
        *(volatile uint32_t*) words.of(0).abort = 0;   // mapped host memory
    }
    if (!fails) {
        cudaSetDevice(0);
        bk::pair_sum(args(c, words, 0, kWidth, 0), c[0].s);
        ok(cudaStreamSynchronize(c[0].s), "one-sided");
        if (!words.aborted()) {
            std::printf("FAIL a one-sided exchange did not set the abort word\n");
            ++fails;
        } else {
            std::printf("ok   a one-sided exchange falls through and sets the abort word\n");
        }
    }
    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        if (exec[d]) cudaGraphExecDestroy(exec[d]);
        cudaFree(c[d].y);
        for (float* r : c[d].recv) cudaFree(r);
        for (uint32_t* r : c[d].ll) cudaFree(r);
        cudaFree(c[d].src);
        cudaFree(c[d].out);
        cudaStreamDestroy(c[d].s);
    }
    std::printf("%s\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}
