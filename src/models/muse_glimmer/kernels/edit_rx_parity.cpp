// Replay the edited norm with the old share in place. Only send the next one once the kernel has published its own count.
// Use the manual muse_glimmer_run_edit_rx target for a process timeout even inside a blocking launch.
#include "granite/models/muse_glimmer/kernels.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>

namespace {
using namespace granite::models::muse_glimmer;
using Clock = std::chrono::steady_clock;
constexpr int E = 6656, N = kRows * E;
constexpr uint32_t first = 37;

[[noreturn]] void fail(const char* why) {
    std::printf("edit receive: %s\n", why);
    std::fflush(stdout);
    std::_Exit(1);  // no driver teardown with an outstanding wait
}
void check(cudaError_t status) {
    if (status != cudaSuccess) fail(cudaGetErrorString(status));
}
bool pending(cudaEvent_t event) {
    const auto status = cudaEventQuery(event);
    if (status == cudaErrorNotReady) return true;
    check(status);
    return false;
}
void wait(cudaEvent_t event, Clock::time_point deadline) {
    do {
        if (Clock::now() >= deadline) fail("stream did not make progress");
    } while (pending(event));
}

struct Device {
    alignas(16) uint32_t meet[meet_bytes() / 4];
    float h[N], update[N], gain[E], post[E], edit[E];
    uint32_t frag[N / 4];
    float sum[N / kWGroup], scale[kRows];
    uint32_t sent, base;
};
struct Host {
    uint32_t published, abort;
    alignas(64) uint32_t observed;
    alignas(64) uint16_t part[N];
};

struct Trial {
    const int rows;
    Device* d;
    std::unique_ptr<Device> data = std::make_unique<Device>();
    Host *host, *mapped;
    uint32_t* box;
    uint16_t* recv;
    cudaStream_t receiver, producer;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t done, copied;

    explicit Trial(int rows) : rows(rows) {
        check(cudaStreamCreateWithFlags(&receiver, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
        check(cudaHostAlloc(&host, sizeof(Host), cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(&mapped, host, 0));
        host->published = data->sent = first;
        host->abort = 0;
        check(cudaMalloc(&d, sizeof(Device)));
        check(cudaMalloc(&box, sizeof(first)));
        check(cudaMalloc(&recv, window_bytes(rows, E)));
        check(cudaMemset(recv, 0, window_bytes(rows, E)));
        check(cudaMemcpy(box, &first, sizeof(first), cudaMemcpyHostToDevice));
        std::fill_n(data->gain, E, 1.0f);
        std::fill_n(data->post, E, 1.0f);
        data->edit[0] = 1.0f;
        check(cudaMemcpy(d, data.get(), sizeof(Device), cudaMemcpyHostToDevice));
        check(cudaDeviceSynchronize());

        const PeerPart link{recv, {&d->sent, box, &mapped->published, &mapped->abort}, &d->sent, 1, &d->base};
        check(cudaStreamBeginCapture(receiver, cudaStreamCaptureModeRelaxed));
        residual_norm_quant(d->h, d->update, d->post, 1e-8f, d->gain, 1e-5f, rows, E, {d->frag, d->sum, d->scale},
                            receiver, d->edit, 2.0f, nullptr, link, d->meet);
        check(cudaStreamEndCapture(receiver, &graph));
        check(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    }
    ~Trial() {
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        check(cudaEventDestroy(done));
        check(cudaEventDestroy(copied));
        check(cudaStreamDestroy(receiver));
        check(cudaStreamDestroy(producer));
        check(cudaFree(recv));
        check(cudaFree(box));
        check(cudaFree(d));
        check(cudaFreeHost(host));
    }

    void prepare(uint32_t round) {
        data->base = first + round;
        std::fill_n(host->part, window_bytes(rows, E) / 2, round ? 0xbc00u : 0x3c00u);  // FP16 -1 or +1
        check(cudaMemcpyAsync(&d->base, &data->base, sizeof(data->base), cudaMemcpyHostToDevice, receiver));
        check(cudaMemsetAsync(d->h, 0, sizeof(d->h), receiver));
    }

    void producer_progress(Clock::time_point deadline) {
        check(cudaEventRecord(copied, producer));
        wait(copied, deadline);
    }

    void exchange() {
        const auto want = data->base + 1;
        const auto deadline = Clock::now() + std::chrono::seconds(1);
        check(cudaGraphLaunch(exec, receiver));
        check(cudaEventRecord(done, receiver));
        while (std::atomic_ref(host->published).load(std::memory_order_acquire) != want)
            if (Clock::now() >= deadline || !pending(done)) fail("missing publication for this base");
        // Require an independent transfer to finish with the old count and the graph still active.
        host->observed = 0;
        check(cudaMemcpyAsync(&host->observed, box, sizeof(host->observed), cudaMemcpyDeviceToHost, producer));
        producer_progress(deadline);
        if (host->observed != data->base || !pending(done)) fail("cannot confirm a pending receiver with the old count");
        check(cudaMemcpyAsync(recv, host->part, window_bytes(rows, E), cudaMemcpyHostToDevice, producer));
        producer_progress(deadline);
        if (!pending(done)) fail("receiver finished before notification");
        if (cuStreamWriteValue32(producer, (CUdeviceptr) box, want, CU_STREAM_WRITE_VALUE_DEFAULT) != CUDA_SUCCESS)
            fail("cannot publish the incoming count");
        producer_progress(deadline);
        wait(done, deadline);
    }

    void verify(uint32_t round) {
        const uint32_t want = first + round + 1;
        uint32_t received = 0;
        check(cudaMemcpy(&received, box, sizeof(received), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(data.get(), d, sizeof(Device), cudaMemcpyDeviceToHost));
        if (host->abort || host->published != want || data->base + 1 != want || data->sent != want || received != want)
            fail("exchange counts or abort");
        for (int t = 0; t < kRows; ++t)
            if (data->meet[t * 128] != (t < rows ? 4 * (round + 1) : 0)) fail("edited split did not meet as expected");
        // The edit negates column zero. Every magnitude stays one, so a stale or mixed share changes a residual bit.
        for (int i = 0; i < rows * E; ++i) {
            const float sign = round ? -1.0f : 1.0f;
            const float expected = i % E == 0 ? -sign : sign;
            if (data->h[i] != expected) {
                std::printf("T=%d count=%u row=%d col=%d got=%g expected=%g\n", rows, want, i / E, i % E, data->h[i], expected);
                fail("stale or incorrect share");
            }
        }
        std::printf("T=%d count=%u: %d residual values matched\n", rows, want, rows * E);
    }
};
}  // namespace

int main() try {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (!prop.canMapHostMemory || !prop.asyncEngineCount) fail("cannot test mapped publication and concurrent copy");
    for (int rows : {7, 9}) {
        Trial trial(rows);
        for (uint32_t i : {0u, 1u}) {
            trial.prepare(i);
            trial.exchange();
            trial.verify(i);
        }
    }
    return 0;
} catch (const std::exception& e) {
    fail(e.what());
}
