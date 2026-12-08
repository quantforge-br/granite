// include/granite/core/stage_totals.hpp: a --profile run's stamps added up into one line a card.
#include "granite/core/stage_totals.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void has(const std::string& line, const std::string& want, const char* what) {
    const bool ok = line.find(want) != std::string::npos;
    std::printf("stage_totals %-48s %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) {
        std::printf("   line %s\n   want %s\n", line.c_str(), want.c_str());
        ++failures;
    }
}

}  // namespace

int main() {
    using granite::core::StageTotals;
    StageTotals t({"embed", "read", "mixer"}, {false, true, false});
    // window 1, 4 rows: opens at 1000 ns, embed 10 us, read 20 us, mixer 70 us
    const uint64_t a[] = {1000, 11000, 31000, 101000};
    const int sa[] = {-1, 0, 1, 2};
    t.add(a, sa, 4, 4);
    // window 2, 2 rows: embed 10 us, read 40 us, mixer 50 us
    const uint64_t b[] = {5000, 15000, 55000, 105000};
    const int sb[] = {-1, 0, 1, 2};
    t.add(b, sb, 4, 2);
    const std::string line = t.line();
    has(line, "2 windows, 3.00 rows, 0.100 ms a window:", "windows, mean rows, mean window time");
    has(line, " embed 0.010 (10.0%)", "a stage's ms a window and share");
    has(line, ", read 0.030 (30.0%), mixer 0.060 (60.0%)", "stages in their order");
    has(line, "; a wait stage p50 40.0 us, p99 40.0 us", "the wait stages' single times");
    t.clear();
    has(t.line(), "no windows", "a cleared count has no windows");
    const uint64_t one[] = {7};
    const int s1[] = {-1};
    t.add(one, s1, 1, 1);
    has(t.line(), "no windows", "a window of one stamp is not counted");
    return failures == 0 ? 0 : 1;
}
