// include/granite/platform/read_ring.hpp - many reads of a file on their way at once (Linux's io_uring), for data that lies in small
// pieces at random places: a drive serves hundreds of those together in the time of a few one after another.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace granite::platform {

/// One thread at a time. A read's memory stays the ring's until the read is done.
class ReadRing {
public:
    ReadRing();
    ~ReadRing();
    ReadRing(const ReadRing&) = delete;
    ReadRing& operator=(const ReadRing&) = delete;

    /// For at most `depth` reads at a time of `fd`, which stays the caller's. False with `err` when the system has no ring to give.
    bool open(int fd, uint32_t depth, std::string& err);

    /// Queues a read of `bytes` at `offset`; submit() hands the queued ones to the system. The caller keeps count of `depth`.
    void queue(uint64_t offset, uint32_t bytes, void* to, uint64_t tag);
    /// False with `err` when the ring itself fails, and no read can be asked for any more. The system may leave some of the reads queued
    /// while others are on their way: a later submit() hands those over.
    bool submit(std::string& err);

    struct Done {
        uint64_t tag;
        int64_t bytes;   ///< read, or below 0 an errno negated
    };
    /// The reads that are done since the last call, in `out`; `block`: waits for one. False as submit().
    bool take(bool block, std::vector<Done>& out, std::string& err);

    size_t queued() const;   ///< not handed over yet
    size_t running() const;  ///< handed over, not taken as done
    bool broken() const;     ///< submit() or take() has failed

private:
    struct State;
    std::unique_ptr<State> s_;
};

}  // namespace granite::platform
