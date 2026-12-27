// src/models/hy_v4_flash/engram.cpp - see engram.hpp.
#include "models/hy_v4_flash/engram.hpp"

#include "granite/artifact/gguf_reader.hpp"
#include "granite/platform/file.hpp"

#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>

namespace granite::models::hy_v4_flash {
namespace {

constexpr uint32_t kDepth = 512;                 // reads on their way: what the drive's rate still grows with
constexpr size_t kBlock = 512, kSlot = 4096;     // a read starts and ends on a drive block; a slot has room for any
constexpr size_t kRowBytes = kEngramWidth * sizeof(uint16_t);

uint32_t load(const uint32_t* p) { return std::atomic_ref<const uint32_t>(*p).load(std::memory_order_acquire); }
void store(uint32_t* p, uint32_t v) { std::atomic_ref<uint32_t>(*p).store(v, std::memory_order_release); }

}  // namespace

struct EngramTable::Ring {
    struct Area {                                // memory shared with the kernel
        void* p = MAP_FAILED;
        size_t bytes = 0;
        ~Area() { if (p != MAP_FAILED) munmap(p, bytes); }
        bool map(int fd, size_t n, off_t what) {
            bytes = n;
            p = mmap(nullptr, n, PROT_READ | PROT_WRITE, fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED | MAP_POPULATE, fd, what);
            return p != MAP_FAILED;
        }
        uint32_t* at(uint32_t offset) const { return reinterpret_cast<uint32_t*>(static_cast<char*>(p) + offset); }
    };
    int file = -1, fd = -1;
    uint64_t data = 0, rows = 0;
    Area queue, entries, slots;
    uint32_t *sq_tail = nullptr, *sq_array = nullptr, *cq_head = nullptr, *cq_tail = nullptr;
    uint32_t sq_mask = 0, cq_mask = 0;
    const io_uring_cqe* cqes = nullptr;

    struct Want {
        uint32_t row, at;                        // a table row, and which of the caller's it is
    };
    std::vector<Want> want;                      // by row, so that equal ones are one read
    std::vector<uint32_t> free;                  // slots
    uint32_t first[kDepth] = {};                 // the want a slot's read answers first
    size_t next = 0, busy = 0;                   // the first want not asked for; the reads the kernel has
    uint32_t queued = 0;                         // the reads it has not taken yet
    bool broken = false;                         // the ring itself fails: no read can be asked for any more
    uint16_t* out = nullptr;

    ~Ring() {
        std::string ignored;
        while (busy != 0 && !broken) collect(ignored, true);
        if (fd >= 0) close(fd);
        if (file >= 0) platform::close_fd(file);
    }
    uint64_t place(uint32_t row) const { return data + (uint64_t) row * kRowBytes; }

    bool setup(std::string& err) {
        io_uring_params p{};
        fd = (int) syscall(__NR_io_uring_setup, kDepth, &p);
        const size_t sq = p.sq_off.array + p.sq_entries * sizeof(uint32_t), cq = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        if (fd < 0 || !(p.features & IORING_FEAT_SINGLE_MMAP) || !queue.map(fd, std::max(sq, cq), IORING_OFF_SQ_RING) ||
            !entries.map(fd, p.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES) || !slots.map(-1, kDepth * kSlot, 0)) {
            err = std::string("io_uring: ") + std::strerror(errno);
            return false;
        }
        sq_tail = queue.at(p.sq_off.tail), sq_array = queue.at(p.sq_off.array), sq_mask = *queue.at(p.sq_off.ring_mask);
        cq_head = queue.at(p.cq_off.head), cq_tail = queue.at(p.cq_off.tail), cq_mask = *queue.at(p.cq_off.ring_mask);
        cqes = reinterpret_cast<const io_uring_cqe*>(queue.at(p.cq_off.cqes));
        for (uint32_t i = 0; i < kDepth; ++i) free.push_back(i);
        return true;
    }
    bool fail(std::string& err) {
        err = std::string("the n-gram table: ") + std::strerror(errno);
        broken = true;
        return false;
    }
    bool left() const { return next < want.size() || queued != 0; }
    /// Hands the kernel as many of the reads left as there are slots.
    bool submit(std::string& err) {
        uint32_t tail = *sq_tail;
        while (next < want.size() && !free.empty()) {
            const uint32_t slot = free.back();
            free.pop_back();
            first[slot] = (uint32_t) next;
            const uint64_t from = place(want[next].row), start = from / kBlock * kBlock;
            io_uring_sqe& e = static_cast<io_uring_sqe*>(entries.p)[tail & sq_mask];
            e = {};
            e.opcode = IORING_OP_READ;
            e.fd = file;
            e.off = start;
            e.addr = (uint64_t) (uintptr_t) (static_cast<char*>(slots.p) + slot * kSlot);
            e.len = (uint32_t) ((from + kRowBytes - start + kBlock - 1) / kBlock * kBlock);
            e.user_data = slot;
            sq_array[tail & sq_mask] = tail & sq_mask;
            ++tail, ++queued;
            for (const uint32_t row = want[next].row; next < want.size() && want[next].row == row;) ++next;
        }
        store(sq_tail, tail);
        while (queued != 0) {
            const long took = syscall(__NR_io_uring_enter, fd, queued, 0, 0, nullptr, 0);
            if (took > 0) {
                queued -= (uint32_t) took, busy += (size_t) took;
            } else if (took == 0 || errno == EAGAIN || errno == EBUSY) {   // no room now: the rest goes once a read is done
                if (busy != 0) return true;
                if (took == 0) errno = EIO;
                return fail(err);
            } else if (errno != EINTR) {
                return fail(err);
            }
        }
        return true;
    }
    /// Takes the reads that are done, `block`: at least one. False when one failed.
    bool collect(std::string& err, bool block) {
        uint32_t head = *cq_head;
        while (block && head == load(cq_tail))
            if (syscall(__NR_io_uring_enter, fd, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 && errno != EINTR) return fail(err);
        bool ok = true;
        for (const uint32_t tail = load(cq_tail); head != tail; ++head) {
            const io_uring_cqe& c = cqes[head & cq_mask];
            const uint32_t slot = (uint32_t) c.user_data;
            const uint64_t from = place(want[first[slot]].row) % kBlock;
            if (c.res < (int32_t) (from + kRowBytes)) {
                err = std::string("the n-gram table: ") + (c.res < 0 ? std::strerror(-c.res) : "it ends early");
                ok = false;
            } else {
                const char* const got = static_cast<const char*>(slots.p) + slot * kSlot + from;
                for (size_t i = first[slot]; i < want.size() && want[i].row == want[first[slot]].row; ++i)
                    std::memcpy(out + (size_t) want[i].at * kEngramWidth, got, kRowBytes);
            }
            free.push_back(slot), --busy;
        }
        store(cq_head, head);
        return ok;
    }
};

EngramTable::EngramTable() = default;
EngramTable::~EngramTable() = default;

bool EngramTable::open(const std::string& path, uint64_t rows, std::string& err) try {
    auto r = std::make_unique<Ring>();
    const GgufFile g(path);
    const TensorInfo* t = g.find("per_layer_token_embd.weight");
    if (!t || t->type != 30 || t->shape.size() != 2 || t->shape[0] != (uint64_t) kEngramWidth || t->shape[1] != rows) {
        err = path + ": not the n-gram table of this model";
        return false;
    }
    r->data = g.data_start() + t->offset, r->rows = rows;
    const int plain = platform::open_fd_utf8(path);
    r->file = plain < 0 ? -1 : platform::open_unbuffered(plain);
    if (plain >= 0) platform::close_fd(plain);
    if (r->file < 0) {
        err = path + ": the drive takes no direct reads";
        return false;
    }
    if (!r->setup(err)) return false;
    ring_ = std::move(r);
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool EngramTable::start(const uint32_t* rows, size_t n, uint16_t* out, std::string& err) {
    Ring& r = *ring_;
    if (r.broken) {
        err = "the n-gram table: its reads have failed";
        return false;
    }
    if ((r.busy != 0 || r.left()) && !wait(err)) return false;
    r.want.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (rows[i] >= r.rows) {
            err = "a row past the n-gram table's end";
            r.want.clear(), r.next = 0;
            return false;
        }
        r.want[i] = {rows[i], (uint32_t) i};
    }
    std::sort(r.want.begin(), r.want.end(), [](const Ring::Want& a, const Ring::Want& b) { return a.row < b.row; });
    r.next = 0, r.out = out;
    return r.submit(err);
}

bool EngramTable::wait(std::string& err) {
    Ring& r = *ring_;
    bool ok = !r.broken;
    // after a failed read the others still end, those the kernel has not taken among them: their slots are theirs until then
    while (!r.broken && (r.busy != 0 || r.left())) {
        if (r.busy != 0 && !r.collect(err, true)) ok = false, r.next = r.want.size();
        if (!r.broken && r.left() && !r.submit(err)) ok = false;
    }
    return ok && !r.broken;
}

}  // namespace granite::models::hy_v4_flash
