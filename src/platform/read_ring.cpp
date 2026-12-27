// src/platform/read_ring.cpp - see read_ring.hpp.
#include "granite/platform/read_ring.hpp"

#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>

namespace granite::platform {
namespace {

uint32_t load(const uint32_t* p) { return std::atomic_ref<const uint32_t>(*p).load(std::memory_order_acquire); }
void store(uint32_t* p, uint32_t v) { std::atomic_ref<uint32_t>(*p).store(v, std::memory_order_release); }

struct Area {   // memory shared with the kernel
    void* p = MAP_FAILED;
    size_t bytes = 0;
    ~Area() { if (p != MAP_FAILED) munmap(p, bytes); }
    bool map(int fd, size_t n, off_t what) {
        bytes = n;
        p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, what);
        return p != MAP_FAILED;
    }
    uint32_t* at(uint32_t offset) const { return reinterpret_cast<uint32_t*>(static_cast<char*>(p) + offset); }
};

}  // namespace

struct ReadRing::State {
    int file = -1, fd = -1;
    Area queue, entries;
    uint32_t *sq_tail = nullptr, *sq_array = nullptr, *cq_head = nullptr, *cq_tail = nullptr;
    uint32_t sq_mask = 0, cq_mask = 0;
    const io_uring_cqe* cqes = nullptr;
    uint32_t queued = 0;
    size_t running = 0;
    bool broken = false;

    ~State() { if (fd >= 0) close(fd); }
    bool fail(std::string& err) {
        err = std::string("io_uring: ") + std::strerror(errno);
        broken = true;
        return false;
    }
};

ReadRing::ReadRing() = default;
ReadRing::~ReadRing() {
    std::vector<Done> done;
    std::string ignored;
    while (s_ && s_->running != 0 && !s_->broken) take(true, done, ignored);
}

bool ReadRing::open(int fd, uint32_t depth, std::string& err) {
    auto s = std::make_unique<State>();
    io_uring_params p{};
    s->file = fd;
    s->fd = (int) syscall(__NR_io_uring_setup, depth, &p);
    if (s->fd < 0) return s->fail(err);
    if (!(p.features & IORING_FEAT_SINGLE_MMAP)) {
        err = "io_uring: this kernel's is too old";
        return false;
    }
    const size_t sq = p.sq_off.array + p.sq_entries * sizeof(uint32_t), cq = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    if (!s->queue.map(s->fd, std::max(sq, cq), IORING_OFF_SQ_RING) || !s->entries.map(s->fd, p.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES))
        return s->fail(err);
    const Area& q = s->queue;
    s->sq_tail = q.at(p.sq_off.tail), s->sq_array = q.at(p.sq_off.array), s->sq_mask = *q.at(p.sq_off.ring_mask);
    s->cq_head = q.at(p.cq_off.head), s->cq_tail = q.at(p.cq_off.tail), s->cq_mask = *q.at(p.cq_off.ring_mask);
    s->cqes = reinterpret_cast<const io_uring_cqe*>(q.at(p.cq_off.cqes));
    s_ = std::move(s);
    return true;
}

void ReadRing::queue(uint64_t offset, uint32_t bytes, void* to, uint64_t tag) {
    State& s = *s_;
    const uint32_t tail = *s.sq_tail, at = tail & s.sq_mask;
    io_uring_sqe& e = static_cast<io_uring_sqe*>(s.entries.p)[at];
    e = {};
    e.opcode = IORING_OP_READ;
    e.fd = s.file;
    e.off = offset;
    e.addr = (uint64_t) (uintptr_t) to;
    e.len = bytes;
    e.user_data = tag;
    s.sq_array[at] = at;
    store(s.sq_tail, tail + 1);
    ++s.queued;
}

bool ReadRing::submit(std::string& err) {
    State& s = *s_;
    while (s.queued != 0) {
        const long took = syscall(__NR_io_uring_enter, s.fd, s.queued, 0, 0, nullptr, 0);
        if (took > 0) {
            s.queued -= (uint32_t) took, s.running += (size_t) took;
        } else if (took == 0 || errno == EAGAIN || errno == EBUSY) {   // no room now: the rest goes once a read is done
            if (s.running != 0) return true;
            if (took == 0) errno = EIO;
            return s.fail(err);
        } else if (errno != EINTR) {
            return s.fail(err);
        }
    }
    return true;
}

bool ReadRing::take(bool block, std::vector<Done>& out, std::string& err) {
    State& s = *s_;
    out.clear();
    uint32_t head = *s.cq_head;
    while (block && head == load(s.cq_tail))
        if (syscall(__NR_io_uring_enter, s.fd, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 && errno != EINTR) return s.fail(err);
    for (const uint32_t tail = load(s.cq_tail); head != tail; ++head) {
        const io_uring_cqe& c = s.cqes[head & s.cq_mask];
        out.push_back({c.user_data, c.res});
        --s.running;
    }
    store(s.cq_head, head);
    return true;
}

size_t ReadRing::queued() const { return s_ ? s_->queued : 0; }
size_t ReadRing::running() const { return s_ ? s_->running : 0; }
bool ReadRing::broken() const { return s_ && s_->broken; }

}  // namespace granite::platform
