// src/models/hy_v4_flash/engram_test.cpp - the n-gram table's rows against the release's rule worked out by hand, and their
// reads against a small table's bytes: rows on both sides of a drive block, equal ones, more than the ring holds at once.
#include "models/hy_v4_flash/engram.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>

using namespace granite::models::hy_v4_flash;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) ++failures, std::printf("FAIL %s\n", what);
}

void test_hash() {
    EngramHash h;
    h.token_map = {5, -1, 9, 2};
    h.pad = 3;
    for (int e = 0; e < kEngramLayers; ++e) {
        for (int i = 0; i < kNgram; ++i) h.mult[e][i] = 0x9e3779b97f4a7c15ull * (uint64_t) (3 * e + i + 1);
        for (int k = 0; k < kEngramRows; ++k) h.size[e][k] = 1000003 + 2 * k, h.first[e][k] = 2000000ull * (e * kEngramRows + k);
    }
    const auto want = [&](int e, uint64_t a, uint64_t b, uint64_t c, int k) {
        const uint64_t two = a * h.mult[e][0] ^ b * h.mult[e][1], three = two ^ c * h.mult[e][2];
        return (uint32_t) ((k < kNgramHeads ? two : three) % h.size[e][k] + h.first[e][k]);
    };
    const struct { int32_t t, p1, p2; uint64_t a, b, c; bool valid; } cases[] = {
        {0, 2, 0, 5, 9, 5, true}, {0, -1, -1, 5, 2, 2, true},      // before the first token: the pad's id
        {2, 1, 0, 9, 2, 5, true}, {1, 0, 2, 2, 5, 9, false},       // a token outside the table
        {-1, 0, 2, 2, 5, 9, false}, {4, 0, 2, 2, 5, 9, false},
        {3, 0, 2, 2, 5, 9, false}};                                // the pad
    for (const auto& c : cases)
        for (int e = 0; e < kEngramLayers; ++e) {
            uint32_t got[kEngramRows];
            bool same = h.rows(e, c.t, c.p1, c.p2, got) == c.valid;
            for (int k = 0; k < kEngramRows; ++k) same = same && got[k] == want(e, c.a, c.b, c.c, k);
            check(same, "a token's rows");
        }
}

void put(std::string& s, const void* p, size_t n) { s.append(static_cast<const char*>(p), n); }
template <class T>
void put(std::string& s, T v) { put(s, &v, sizeof v); }

void test_reads() {
    constexpr uint64_t kRows = 20000;
    const std::string path = (std::filesystem::path(GRANITE_TEST_DIR) / "hy_v4_flash_engram_test.gguf").string();
    std::vector<uint16_t> table(kRows * kEngramWidth);
    std::mt19937 rng(5);
    for (uint16_t& v : table) v = (uint16_t) rng();
    std::string head;
    const std::string name = "per_layer_token_embd.weight";
    put(head, "GGUF", 4), put(head, (uint32_t) 3), put(head, (uint64_t) 1), put(head, (uint64_t) 0);
    put(head, (uint64_t) name.size()), head += name;
    put(head, (uint32_t) 2), put(head, (uint64_t) kEngramWidth), put(head, kRows), put(head, (uint32_t) 30), put(head, (uint64_t) 0);
    head.resize((head.size() + 31) / 32 * 32);
    {
        std::ofstream f(path, std::ios::binary);
        f.write(head.data(), (std::streamsize) head.size());
        f.write(reinterpret_cast<const char*>(table.data()), (std::streamsize) (table.size() * 2));
    }
    std::string err;
    {
        EngramTable t;
        check(!EngramTable().open(path, kRows + 1, err), "a table of another size is refused");
        if (!t.open(path, kRows, err)) {
            std::printf("%s\n", err.c_str());
            check(false, "the table opens");
        } else {
            for (const size_t n : {(size_t) 0, (size_t) 1, (size_t) 64, (size_t) 5000}) {
                std::vector<uint32_t> rows(n);
                for (size_t i = 0; i < n; ++i) rows[i] = i % 7 == 3 ? rows[i / 2] : (uint32_t) (rng() % kRows);
                if (n > 1) rows[0] = 0, rows[1] = kRows - 1;
                std::vector<uint16_t> got(n * kEngramWidth + 1, 0xabcd);
                bool same = t.read(rows.data(), n, got.data(), err) && got.back() == 0xabcd;
                for (size_t i = 0; i < n; ++i)
                    same = same && std::memcmp(&got[i * kEngramWidth], &table[(size_t) rows[i] * kEngramWidth], kEngramWidth * 2) == 0;
                check(same, "the rows read are the table's");
                // a part is there before the next is waited for
                std::fill(got.begin(), got.end(), (uint16_t) 0);
                const size_t part = n / 4 + 1;
                same = t.start(rows.data(), n, part, got.data(), err);
                for (size_t i = 0; i < n; ++i) {
                    if (i % part == 0) same = same && t.wait_part(i / part, err);
                    same = same && std::memcmp(&got[i * kEngramWidth], &table[(size_t) rows[i] * kEngramWidth], kEngramWidth * 2) == 0;
                }
                check(same && t.wait(err), "each part is there once it was waited for");
            }
            const uint32_t past = kRows;
            uint16_t one[kEngramWidth];
            check(!t.read(&past, 1, one, err), "a row past the end is refused");
            const uint32_t last = kRows - 1;
            check(t.read(&last, 1, one, err) && std::memcmp(one, &table[(size_t) last * kEngramWidth], sizeof one) == 0, "and the next read goes on");
            std::filesystem::resize_file(path, head.size() + kRows / 2 * kEngramWidth * 2);
            std::vector<uint32_t> rows(3000);
            std::vector<uint16_t> got(rows.size() * kEngramWidth);
            for (uint32_t& r : rows) r = (uint32_t) (rng() % kRows);
            check(!t.read(rows.data(), rows.size(), got.data(), err), "a table cut short is an error");
            const uint32_t early = 7;
            check(t.read(&early, 1, one, err) && std::memcmp(one, &table[(size_t) early * kEngramWidth], sizeof one) == 0, "after which reads go on");
        }
    }
    std::filesystem::remove(path);
}

}  // namespace

int main() {
    test_hash();
    test_reads();
    std::printf("hy_v4_flash n-gram table: %d failures\n", failures);
    return failures != 0;
}
