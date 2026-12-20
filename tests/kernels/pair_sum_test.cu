// tests/kernels/pair_sum_test.cu - pair_sum on the first two cards: every sum bit for bit against the host's a + b on
// both cards, over runs of exchanges of mixed widths enqueued without a host sync (the receive buffers alternate by
// parity), the same with pair_send's LL words and a receiving kernel (ll_receive) in place of every other pair_sum, the
// same from a CUDA graph replayed many times with an odd count of LL exchanges in it (the counts, and so the LL
// buffers' parity, live on the cards), and one-sided exchanges of both kinds that must fall through and set the abort
// word; pair_sum_half against the host's sum of the shares rounded to FP16, and pair_sum_half_local of the two shares on
// one card against the same sum. Then µs per exchange, launched and from a
// graph, per width. Exit 77 without two cards that pair_cards accepts.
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
constexpr int kGraph = 70;     // exchanges in one graph (a decode step's)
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
    uint2* ll[2] = {};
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
    for (int p = 0; p < 2; ++p) a.peer_ll[p] = c[1 - card].ll[p];
    return a;
}

// A share's receive after pair_send: every thread polls the LL words of its pairs and adds them; the last block to
// arrive counts the exchange.
struct Receive {
    uint32_t* sent = nullptr;
    uint32_t* arrivals = nullptr;
    uint32_t* abort = nullptr;
    float* y = nullptr;
    uint2* ll[2] = {};
    int64_t n = 0;
};
__global__ void receive_kernel(Receive r) {
    const uint32_t flag = *(volatile const uint32_t*) r.sent + 1;
    uint2* const in = r.ll[flag & 1];
    for (int64_t i = 2 * ((int64_t) blockIdx.x * blockDim.x + threadIdx.x); i < r.n; i += 2 * (int64_t) gridDim.x * blockDim.x) {
        float v[2];
        const auto slot = bk::ll_slot(in, i, r.n);
        bk::ll_receive<1>(slot, v, r.abort);
        *reinterpret_cast<uint2*>(slot.data) = make_uint2(0, 0);
        *reinterpret_cast<uint2*>(slot.data + slot.extra) = make_uint2(0, 0);
        r.y[i] += v[0];
        r.y[i + 1] += v[1];
    }
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(r.arrivals, 1u) == gridDim.x - 1) {
        *r.arrivals = 0;
        *r.sent = flag;
    }
}

void receive(const Card (&c)[2], const granite::core::PairWords& w, int card, int64_t n) {
    Receive r;
    r.sent = w.sent(card);
    r.arrivals = w.arrivals(card);
    r.abort = w.of(card).abort;
    r.y = c[card].y;
    for (int p = 0; p < 2; ++p) r.ll[p] = c[card].ll[p];
    r.n = n;
    receive_kernel<<<8, 256, 0, c[card].s>>>(r);
}

// Exchanges [0, count) of a run: each card's share from src, the sum to out. Both cards' launches interleaved by the host.
// With `split`, three exchanges in four use pair_send and the receive; with `half`, every one is pair_sum_half.
void enqueue(Card (&c)[2], const granite::core::PairWords& w, int count, int64_t (*n_of)(int), bool split = false,
             bool half = false) {
    for (int k = 0; k < count; ++k)
        for (int d = 0; d < 2; ++d) {
            cudaSetDevice(c[d].dev);
            const int64_t n = n_of(k);
            cudaMemcpyAsync(c[d].y, c[d].src + (int64_t) k * kMaxN, n * 4, cudaMemcpyDeviceToDevice, c[d].s);
            const bk::PairSum a = args(c, w, d, n, k & 1);
            if (half) {
                bk::pair_sum_half(a, c[d].s);
            } else if (split && (k % 4 != 0)) {
                bk::pair_send(a, c[d].s);
                receive(c, w, d, n);
            } else {
                bk::pair_sum(a, c[d].s);
            }
            cudaMemcpyAsync(c[d].out + (int64_t) k * kMaxN, c[d].y, n * 4, cudaMemcpyDeviceToDevice, c[d].s);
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

// Exercise the companion word without doing any floating-point arithmetic on the NaN bit pattern.
__global__ void receive_bits(uint2* ll, uint32_t* out, uint32_t* abort) {
    const int i = threadIdx.x * 8;
    float v[8];
    bk::ll_receive<4>(bk::ll_slot(ll, i, 256), v, abort);
    for (int j = 0; j < 8; ++j) out[i + j] = __float_as_uint(v[j]);
}

void test_bits(Card (&c)[2], const granite::core::PairWords& w) {
    uint32_t data[256], got[256];
    std::mt19937 rng(37);
    for (auto& x : data) x = rng();
    data[0] = 0u;
    data[1] = 0x80000000u;
    data[2] = 0x7f800000u;
    data[3] = 0xff800000u;
    for (int i : {4, 21, 126, 127, 128, 255}) data[i] = bk::kLlEscape;
    cudaSetDevice(0);
    ok(cudaMemcpyAsync(c[0].y, data, sizeof data, cudaMemcpyHostToDevice, c[0].s), "bits upload");
    bk::pair_send(args(c, w, 0, 256, 1), c[0].s);
    cudaSetDevice(1);
    receive_bits<<<1, 32, 0, c[1].s>>>(c[1].ll[1], reinterpret_cast<uint32_t*>(c[1].y), w.of(1).abort);
    ok(cudaMemcpyAsync(got, c[1].y, sizeof got, cudaMemcpyDeviceToHost, c[1].s), "bits download");
    ok(cudaStreamSynchronize(c[1].s), "bits receive");
    if (w.aborted() || std::memcmp(data, got, sizeof got)) {
        std::printf("FAIL LL bit patterns\n");
        ++fails;
    } else std::printf("ok   LL bit patterns, including escape, signed zero and infinities\n");
    ok(cudaMemset(c[1].ll[1], 0, 2 * sizeof got), "clear bits");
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
        for (uint2*& r : c[d].ll) ok(cudaMalloc(&r, kMaxN * 8), "alloc") && ok(cudaMemset(r, 0, kMaxN * 8), "clear");
        ok(cudaMalloc(&c[d].src, (size_t) kRun * kMaxN * 4), "alloc");
        ok(cudaMalloc(&c[d].out, (size_t) kRun * kMaxN * 4), "alloc");
        ok(cudaMemcpy(c[d].src, share[d].data(), share[d].size() * 4, cudaMemcpyHostToDevice), "upload");
    }
    if (fails) return 1;

    test_bits(c, words);

    // runs of mixed widths, no host sync inside a run
    for (int run = 0; run < 4 && !fails; ++run) {
        enqueue(c, words, kRun, width_of);
        check(c, share, kRun, width_of, "launched run");
    }
    if (!fails) std::printf("ok   %d launched exchanges of mixed widths: both cards hold the host's a + b bit for bit\n", 4 * kRun);
    for (int run = 0; run < 4 && !fails; ++run) {
        enqueue(c, words, kRun, width_of, true);
        check(c, share, kRun, width_of, "launched run with pair_send");
    }
    if (!fails) std::printf("ok   %d exchanges, three in four pair_send's LL words and their receive: the same sums\n", 4 * kRun);
    for (int run = 0; run < 2 && !fails; ++run) {
        enqueue(c, words, kRun, width_of, false, true);
        check(c, share, kRun, width_of, "launched run of FP16 shares", true);
    }
    if (!fails) std::printf("ok   %d exchanges of FP16 shares: both cards hold the host's sum of the rounded shares bit for bit\n", 2 * kRun);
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

    // a graph of a decode step's exchanges at one width, replayed: the counts and the parity carry across replays, the
    // LL buffers' too (23 LL exchanges a replay)
    const auto one_row = [](int) -> int64_t { return kWidth; };
    cudaGraphExec_t exec[2] = {};
    for (int d = 0; d < 2 && !fails; ++d) {
        cudaSetDevice(d);
        cudaGraph_t g = nullptr;
        ok(cudaStreamBeginCapture(c[d].s, cudaStreamCaptureModeThreadLocal), "capture");
        for (int k = 0; k < kGraph; ++k) {
            cudaMemcpyAsync(c[d].y, c[d].src + (int64_t) k * kMaxN, kWidth * 4, cudaMemcpyDeviceToDevice, c[d].s);
            if (k % 3 == 1) {
                bk::pair_send(args(c, words, d, kWidth, k & 1), c[d].s);
                receive(c, words, d, kWidth);
            } else {
                bk::pair_sum(args(c, words, d, kWidth, k & 1), c[d].s);
            }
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
        if (r % 50 == 49) check(c, share, kGraph, one_row, "graph replay");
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

    // one card alone: its wait passes its bound, sets the abort word and falls through; the LL receive, then pair_sum's
    if (!fails) {
        cudaSetDevice(0);
        receive(c, words, 0, kWidth);
        ok(cudaStreamSynchronize(c[0].s), "one-sided LL");
        if (!words.aborted()) {
            std::printf("FAIL a one-sided LL receive did not set the abort word\n");
            ++fails;
        } else {
            std::printf("ok   a one-sided LL receive falls through and sets the abort word\n");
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
        for (uint2* r : c[d].ll) cudaFree(r);
        cudaFree(c[d].src);
        cudaFree(c[d].out);
        cudaStreamDestroy(c[d].s);
    }
    std::printf("%s\n", fails ? "FAILED" : "PASS");
    return fails ? 1 : 0;
}
