// src/core/stage_clock.cu - see include/granite/core/stage_clock.hpp.
#include "granite/core/stage_clock.hpp"

#include "granite/core/on_device.hpp"
#include "granite/log.hpp"

#include <cuda_runtime.h>

namespace granite::core {

namespace {

__device__ __forceinline__ void stage_stamp_dev(unsigned long long* at) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *at = t;
}

__global__ void stage_stamp_kernel(unsigned long long* at) { stage_stamp_dev(at); }

}  // namespace

StageClock::~StageClock() { release(); }

void StageClock::release() {
    for (Card& c : cards_) {
        OnDevice on(c.device);
        if (c.dev) cudaFree(c.dev);
    }
    cards_.clear();
}

bool StageClock::init(const std::vector<int>& devices, const std::vector<std::string>& names, const std::vector<bool>& waits,
                      int max_stamps, std::string& err) {
    max_ = max_stamps;
    for (int d : devices) {
        Card c;
        c.device = d;
        OnDevice on(d);
        if (cudaMalloc((void**) &c.dev, (size_t) max_stamps * sizeof(unsigned long long)) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot allocate the profile's stamps on CUDA" + std::to_string(d);
            release();
            return false;
        }
        c.host.resize((size_t) max_stamps);
        c.totals = std::make_unique<StageTotals>(names, waits);
        cards_.push_back(std::move(c));
    }
    return true;
}

void StageClock::record(int key) {
    recording_ = key;
    layouts_[key].assign(cards_.size(), {});
}

void StageClock::stamp(int c, int stage, void* stream) {
    if (recording_ < 0) return;
    std::vector<int>& lay = layouts_[recording_][(size_t) c];
    if ((int) lay.size() >= max_) return;
    stage_stamp_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(cards_[(size_t) c].dev + lay.size());
    lay.push_back(stage);
}

void StageClock::collect(int key, int rows, const char* who, int every) {
    const auto it = layouts_.find(key);
    if (it == layouts_.end()) return;
    for (size_t c = 0; c < cards_.size(); ++c) {
        Card& k = cards_[c];
        const std::vector<int>& lay = it->second[c];
        OnDevice on(k.device);
        if (lay.empty() || cudaMemcpy(k.host.data(), k.dev, lay.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess)
            continue;
        k.totals->add(k.host.data(), lay.data(), (int) lay.size(), rows);
    }
    if (every > 0 && !cards_.empty() && cards_[0].totals->windows >= every) report(who);
}

void StageClock::report(const char* who) {
    for (Card& c : cards_) {
        if (c.totals->windows == 0) continue;
        granite::log::info(who, "profile CUDA%d: %s", c.device, c.totals->line().c_str());
        c.totals->clear();
    }
}

}  // namespace granite::core
