// src/models/hy_v4_flash/engram.hpp - the n-gram table: the rows a token's last n-grams name, and their reads from the drive.
//
// The table is larger than the memory of the machine, and a row is 192 bytes at a random place. So the reads go past the
// system's cache, many at once, a drive block or two each (granite/platform/read_ring.hpp).
#pragma once

#include "granite/models/hy_v4_flash/geometry.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace granite::models::hy_v4_flash {

/// How tokens name rows: the numbers of the pack's metadata.
struct EngramHash {
    std::vector<int32_t> token_map;                              ///< a token's id among the table's; below 0: no n-gram
    int32_t pad = 0;                                             ///< the token before the first; itself without n-grams
    uint64_t mult[kEngramLayers][kNgram] = {};
    uint64_t size[kEngramLayers][kEngramRows] = {}, first[kEngramLayers][kEngramRows] = {};
    uint64_t table = 0;                                          ///< the rows of the table

    /// The table's rows of n-gram layer `e` for `token`, which follows `prev1`, which follows `prev2`; below 0: before the
    /// text's first token, or a place without a token. False for a token without n-grams, whose rows are the pad's.
    bool rows(int e, int32_t token, int32_t prev1, int32_t prev2, uint32_t* out) const {
        const auto id = [&](int32_t t) { return t < 0 || (size_t) t >= token_map.size() ? -1 : token_map[(size_t) t]; };
        const uint64_t none = (uint64_t) token_map[(size_t) pad];
        const int32_t own = id(token), before[kNgram - 1] = {id(prev1), id(prev2)};
        uint64_t h = (own < 0 ? none : (uint64_t) own) * mult[e][0];
        for (int o = 1; o < kNgram; ++o) {
            h ^= (before[o - 1] < 0 ? none : (uint64_t) before[o - 1]) * mult[e][o];
            for (int k = (o - 1) * kNgramHeads; k < o * kNgramHeads; ++k) out[k] = (uint32_t) (h % size[e][k] + first[e][k]);
        }
        return own >= 0 && token != pad;
    }
};

/// The table's file (a GGUF with one BF16 tensor), read by one thread at a time.
class EngramTable {
public:
    EngramTable();
    ~EngramTable();
    EngramTable(const EngramTable&) = delete;
    EngramTable& operator=(const EngramTable&) = delete;

    /// False with `err` when the file is not a table of `rows` rows.
    bool open(const std::string& path, uint64_t rows, std::string& err);
    /// Starts reading rows[0 .. n) into out[i * kEngramWidth ..], one part of `part` rows after the other. `out` stays the
    /// table's until wait() returns. False with `err` when the drive refuses.
    bool start(const uint32_t* rows, size_t n, size_t part, uint16_t* out, std::string& err);
    /// Until the rows of start()'s parts 0 .. p are there. Reads go on only in here and in wait().
    bool wait_part(size_t p, std::string& err);
    /// Until every row of start() is there.
    bool wait(std::string& err);
    bool read(const uint32_t* rows, size_t n, uint16_t* out, std::string& err) { return start(rows, n, n, out, err) && wait(err); }

private:
    struct Reader;
    std::unique_ptr<Reader> reader_;
};

}  // namespace granite::models::hy_v4_flash
