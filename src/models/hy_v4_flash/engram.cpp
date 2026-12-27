// src/models/hy_v4_flash/engram.cpp - see engram.hpp.
#include "models/hy_v4_flash/engram.hpp"

#include "granite/artifact/gguf_reader.hpp"
#include "granite/platform/file.hpp"
#include "granite/platform/read_ring.hpp"

#include <algorithm>
#include <cstring>
#include <new>
#include <numeric>

namespace granite::models::hy_v4_flash {
namespace {

constexpr uint32_t kDepth = 512;                 // reads on their way: what the drive's rate still grows with
constexpr size_t kBlock = 512, kSlot = 4096;     // a read starts and ends on a drive block; a slot has room for any
constexpr size_t kRowBytes = kEngramWidth * sizeof(uint16_t);

}  // namespace

struct EngramTable::Reader {
    struct Free {
        void operator()(char* p) const { ::operator delete[](p, std::align_val_t(kSlot)); }
    };
    int file = -1;
    uint64_t data = 0, rows = 0;
    std::unique_ptr<char[], Free> slots{static_cast<char*>(::operator new[](kDepth * kSlot, std::align_val_t(kSlot)))};
    platform::ReadRing ring;                     // before `slots` goes, its reads have ended

    struct Want {
        uint32_t row, at;                        // a table row, and which of the caller's it is
    };
    std::vector<Want> want;                      // part after part, each by row, so that equal ones are one read
    size_t part = 1;                             // the caller's rows in a part
    std::vector<size_t> missing;                 // of each part, how many are not there yet
    std::vector<uint32_t> free;                  // slots
    uint32_t first[kDepth] = {};                 // the want a slot's read answers first
    size_t next = 0;                             // the first want not asked for
    uint16_t* out = nullptr;
    std::vector<platform::ReadRing::Done> done;

    ~Reader() {
        if (file >= 0) platform::close_fd(file);
    }
    uint64_t place(uint32_t row) const { return data + (uint64_t) row * kRowBytes; }
    /// The end of the wants that the read of want `i` answers.
    size_t same(size_t i) const {
        const Want w = want[i];
        while (i < want.size() && want[i].row == w.row && want[i].at / part == w.at / part) ++i;
        return i;
    }
    bool left() const { return next < want.size() || ring.queued() != 0; }
    bool busy() const { return ring.running() != 0; }
    bool fail(const std::string& why, std::string& err) const {
        err = "the n-gram table: " + why;
        return false;
    }
    /// Hands the system as many of the reads left as there are slots.
    bool submit(std::string& err) {
        while (next < want.size() && !free.empty()) {
            const uint32_t slot = free.back();
            free.pop_back();
            first[slot] = (uint32_t) next;
            const uint64_t from = place(want[next].row), start = from / kBlock * kBlock;
            ring.queue(start, (uint32_t) ((from + kRowBytes - start + kBlock - 1) / kBlock * kBlock), slots.get() + slot * kSlot, slot);
            next = same(next);
        }
        std::string why;
        return ring.submit(why) || fail(why, err);
    }
    /// Takes the reads that are done, one at least. False when one failed.
    bool collect(std::string& err) {
        std::string why;
        if (!ring.take(true, done, why)) return fail(why, err);
        bool ok = true;
        for (const auto& d : done) {
            const uint32_t slot = (uint32_t) d.tag;
            const uint64_t from = place(want[first[slot]].row) % kBlock;
            if (d.bytes < (int64_t) (from + kRowBytes)) {
                ok = fail(d.bytes < 0 ? std::strerror((int) -d.bytes) : "it ends early", err);
            } else {
                const char* const got = slots.get() + slot * kSlot + from;
                for (size_t i = first[slot], end = same(i); i < end; ++i) {
                    std::memcpy(out + (size_t) want[i].at * kEngramWidth, got, kRowBytes);
                    --missing[want[i].at / part];
                }
            }
            free.push_back(slot);
        }
        return ok;
    }
};

EngramTable::EngramTable() = default;
EngramTable::~EngramTable() = default;

bool EngramTable::open(const std::string& path, uint64_t rows, std::string& err) try {
    auto r = std::make_unique<Reader>();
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
    if (!r->ring.open(r->file, kDepth, err)) return false;
    for (uint32_t i = 0; i < kDepth; ++i) r->free.push_back(i);
    reader_ = std::move(r);
    // the first rows lie over every place a read can start at: a drive with larger blocks refuses some
    std::vector<uint32_t> first((size_t) std::min<uint64_t>(rows, kSlot / kRowBytes + 1));
    std::iota(first.begin(), first.end(), 0u);
    std::vector<uint16_t> got(first.size() * kEngramWidth);
    if (read(first.data(), first.size(), got.data(), err)) return true;
    err = path + ": the drive does not take direct reads of " + std::to_string(kBlock) + " bytes (" + err + ")";
    reader_.reset();
    return false;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool EngramTable::start(const uint32_t* rows, size_t n, size_t part, uint16_t* out, std::string& err) {
    Reader& r = *reader_;
    if (r.ring.broken()) {
        err = "the n-gram table: its reads have failed";
        return false;
    }
    if ((r.busy() || r.left()) && !wait(err)) return false;
    part = std::max<size_t>(part, 1);
    r.want.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (rows[i] >= r.rows) {
            err = "a row past the n-gram table's end";
            r.want.clear(), r.next = 0;
            return false;
        }
        r.want[i] = {rows[i], (uint32_t) i};
    }
    std::sort(r.want.begin(), r.want.end(), [&](const Reader::Want& a, const Reader::Want& b) {
        const size_t p = a.at / part, q = b.at / part;
        return p != q ? p < q : a.row < b.row;
    });
    r.next = 0, r.out = out, r.part = part;
    r.missing.assign((n + part - 1) / part, part);
    if (n % part) r.missing.back() = n % part;
    return r.submit(err);
}

bool EngramTable::wait_part(size_t p, std::string& err) {
    Reader& r = *reader_;
    for (size_t i = 0; i <= p && i < r.missing.size(); ++i)
        while (r.missing[i] != 0 && !r.ring.broken()) {
            if (!r.collect(err) || (r.left() && !r.submit(err))) {
                std::string later;   // the first failure is the one to tell
                wait(later);
                return false;
            }
        }
    return !r.ring.broken();
}

bool EngramTable::wait(std::string& err) {
    Reader& r = *reader_;
    bool ok = !r.ring.broken();
    // after a failed read the others still end, those the kernel has not taken among them: their slots are theirs until then
    while (!r.ring.broken() && (r.busy() || r.left())) {
        if (r.busy() && !r.collect(err)) ok = false, r.next = r.want.size();
        if (!r.ring.broken() && r.left() && !r.submit(err)) ok = false;
    }
    return ok && !r.ring.broken();
}

}  // namespace granite::models::hy_v4_flash
