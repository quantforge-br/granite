// tests/platform/read_ring_test.cpp - platform::ReadRing on a scratch file: every read's bytes and tag, a read past the end, and a
// ring that is dropped while its reads are on their way.
#include "granite/platform/file.hpp"
#include "granite/platform/read_ring.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

using granite::platform::ReadRing;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) ++failures, std::printf("FAIL %s\n", what);
    };
    const std::string path = (std::filesystem::temp_directory_path() / ("read_ring_test-" + std::to_string(std::random_device{}()))).string();
    std::vector<char> data(1 << 20);
    std::mt19937 rng(3);
    for (char& c : data) c = (char) rng();
    std::ofstream(path, std::ios::binary).write(data.data(), (std::streamsize) data.size());
    const int fd = granite::platform::open_fd_utf8(path);
    check(fd >= 0, "the file opens");
    constexpr uint32_t kDepth = 64, kBytes = 512;
    std::vector<char> got((size_t) kDepth * kBytes);
    std::vector<ReadRing::Done> done;
    std::string err;
    {
        ReadRing ring;
        if (!ring.open(fd, kDepth, err)) {
            std::printf("%s: skipped\n", err.c_str());   // a container may refuse the call
            std::filesystem::remove(path);
            return 0;
        }
        check(ring.queued() == 0 && ring.running() == 0 && ring.take(false, done, err) && done.empty(), "a new ring is empty");
        for (int round = 0; round < 50; ++round) {
            uint64_t from[kDepth];
            for (uint32_t i = 0; i < kDepth; ++i) {
                from[i] = rng() % (data.size() - kBytes);
                ring.queue(from[i], kBytes, &got[(size_t) i * kBytes], i);
            }
            check(ring.queued() == kDepth, "the reads wait for submit");
            std::vector<int> times(kDepth, 0);
            bool same = true;
            while (ring.queued() + ring.running() != 0) {
                if (!ring.submit(err) || !ring.take(true, done, err)) {
                    same = false;
                    break;
                }
                same = same && !done.empty();
                for (const auto& d : done) {
                    same = same && d.tag < kDepth && d.bytes == kBytes && ++times[d.tag] == 1 &&
                           std::memcmp(&got[d.tag * kBytes], &data[from[d.tag]], kBytes) == 0;
                }
            }
            for (const int n : times) same = same && n == 1;
            check(same, "each read's bytes come once, under its tag");
        }
        ring.queue(data.size() - 100, kBytes, got.data(), 7);
        check(ring.submit(err) && ring.take(true, done, err) && done.size() == 1 && done[0].bytes == 100, "a read over the end is short");
        for (uint32_t i = 0; i < kDepth; ++i) ring.queue((uint64_t) i * kBytes, kBytes, &got[(size_t) i * kBytes], i);
        check(ring.submit(err) && !ring.broken(), "reads on their way when the ring goes");
    }
    bool same = true;
    for (uint32_t i = 0; i < kDepth; ++i) same = same && std::memcmp(&got[(size_t) i * kBytes], &data[(size_t) i * kBytes], kBytes) == 0;
    check(same, "have ended by then");
    granite::platform::close_fd(fd);
    std::filesystem::remove(path);
    std::printf("read ring: %d failures\n", failures);
    return failures != 0;
}
