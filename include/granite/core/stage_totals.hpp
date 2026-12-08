// include/granite/core/stage_totals.hpp - one card's stage times over the windows a --profile run collected: each
// window is a run of device stamps (ns), the first opening it and each later one closing the stage it names.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace granite::core {

struct StageTotals {
    std::vector<std::string> names;   ///< the stages, by index
    std::vector<bool> waits;          ///< the stages whose time is mostly a wait for another card
    std::vector<double> ns;           ///< each stage's time, summed over the windows
    std::vector<uint64_t> wait_ns;    ///< every wait stage's single times, for its percentiles
    double window_ns = 0;             ///< first to last stamp, summed
    int64_t windows = 0, rows = 0;

    StageTotals(std::vector<std::string> n, std::vector<bool> w) : names(std::move(n)), waits(std::move(w)), ns(names.size()) {}

    /// A window of `rows` rows: stamps t[0..n), stage[i] the stage stamp i closes (stage[0] is not read).
    void add(const uint64_t* t, const int* stage, int n, int r) {
        if (n < 2) return;
        for (int i = 1; i < n; ++i) {
            const uint64_t d = t[i] >= t[i - 1] ? t[i] - t[i - 1] : 0;
            const int s = stage[i];
            if (s < 0 || s >= (int) ns.size()) continue;
            ns[(size_t) s] += (double) d;
            if (waits[(size_t) s]) wait_ns.push_back(d);
        }
        window_ns += (double) (t[n - 1] >= t[0] ? t[n - 1] - t[0] : 0);
        ++windows;
        rows += r;
    }

    void clear() {
        std::fill(ns.begin(), ns.end(), 0.0);
        wait_ns.clear();
        window_ns = 0;
        windows = rows = 0;
    }

    /// One line: the windows, their mean rows and time, each stage's ms a window and share, then the wait stages'
    /// single times' median and 99th percentile.
    std::string line() {
        if (windows == 0) return "no windows";
        const double w = (double) windows;
        char buf[160];
        std::snprintf(buf, sizeof buf, "%lld windows, %.2f rows, %.3f ms a window:", (long long) windows, (double) rows / w,
                      window_ns / w / 1e6);
        std::string out = buf;
        for (size_t s = 0; s < ns.size(); ++s) {
            if (ns[s] <= 0) continue;
            std::snprintf(buf, sizeof buf, " %s %.3f (%.1f%%)", names[s].c_str(), ns[s] / w / 1e6,
                          window_ns > 0 ? 100.0 * ns[s] / window_ns : 0.0);
            out += (out.back() == ':' ? "" : ",") + std::string(buf);
        }
        if (!wait_ns.empty()) {
            std::sort(wait_ns.begin(), wait_ns.end());
            const auto at = [&](double q) { return (double) wait_ns[std::min(wait_ns.size() - 1, (size_t) (q * (double) wait_ns.size()))]; };
            std::snprintf(buf, sizeof buf, "; a wait stage p50 %.1f us, p99 %.1f us", at(0.50) / 1e3, at(0.99) / 1e3);
            out += buf;
        }
        return out;
    }
};

}  // namespace granite::core
