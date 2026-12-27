// src/models/hy_v4_flash/pretok.cpp - see pretok.hpp.
#include "models/hy_v4_flash/pretok.hpp"

#include "unicode_flags.hpp"

namespace granite::models::hy_v4_flash {
namespace {

using namespace program::tokenizer;
constexpr uint16_t kPunctSymbol = 0x20 | 0x40;   // the table's \p{P} and \p{S}

struct Text {
    std::vector<uint32_t> cp;
    std::vector<uint16_t> fl;
    std::vector<size_t> at;   // the byte offset of each code point, then the size

    bool is(size_t i, uint16_t flags) const { return (fl[i] & flags) != 0; }
    bool newline(size_t i) const { return cp[i] == '\r' || cp[i] == '\n'; }
    bool ascii_punct(size_t i) const { return cp[i] < 0x80 && is(i, kPunctSymbol); }
    bool ascii_letter(size_t i) const { return (cp[i] | 0x20) >= 'a' && (cp[i] | 0x20) <= 'z'; }
    bool cjk(size_t i) const {
        const uint32_t c = cp[i];
        return (c >= 0x4E00 && c <= 0x9FA5) || (c >= 0x3040 && c <= 0x30FF);
    }
};

// The end of what the third expression matches at i, in a text that ends at `end`; i itself for no match.
size_t word(const Text& t, size_t i, size_t end) {
    const auto run = [&](size_t j, auto&& holds) {
        while (j < end && holds(j)) ++j;
        return j;
    };
    if (t.ascii_punct(i)) {
        const size_t j = run(i + 1, [&](size_t k) { return t.ascii_letter(k); });
        if (j > i + 1) return j;
    }
    const auto letter = [&](size_t k) { return t.is(k, kLetter | kMark); };
    // the optional first character may itself be a mark: the run then goes on from it, or it alone is the run
    const bool lead = !t.newline(i) && !t.is(i, kLetter | kPunctSymbol);
    if (lead || letter(i)) {
        const size_t j = run(i + 1, letter);
        if (j > i + 1 || letter(i)) return j;
    }
    const auto symbol = [&](size_t k) { return t.is(k, kPunctSymbol); };
    const size_t first = t.cp[i] == ' ' ? i + 1 : i;
    if (first < end && symbol(first)) return run(run(first, symbol), [&](size_t k) { return t.newline(k); });
    const size_t blank = run(i, [&](size_t k) { return t.is(k, kWhitespace); });
    if (blank == i) return i;
    for (size_t j = blank; j > i; --j)
        if (t.newline(j - 1)) return j;
    return blank == end || blank == i + 1 ? blank : blank - 1;
}

}  // namespace

void pretok(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    const auto* s = reinterpret_cast<const uint8_t*>(text);
    const uint16_t* table = cpt_flag_table();
    Text t;
    for (size_t i = 0, len = 0; i < size; i += len) {
        const uint32_t c = decode_cp(s, size, i, len);
        t.cp.push_back(c);
        t.fl.push_back(table[c]);
        t.at.push_back(i);
    }
    t.at.push_back(size);
    const size_t n = t.cp.size();
    for (size_t i = 0; i < n;) {
        size_t j = i;
        if (t.is(i, kNumber)) {
            while (j < n && j < i + 3 && t.is(j, kNumber)) ++j;
            ends.push_back(t.at[i = j]);
        } else if (t.cjk(i)) {
            while (j < n && t.cjk(j)) ++j;
            ends.push_back(t.at[i = j]);
        } else {
            while (j < n && !t.is(j, kNumber) && !t.cjk(j)) ++j;
            // what no expression matches is a piece too, up to the next match
            for (size_t k = i; k < j;) {
                const size_t e = word(t, k, j);
                if (e == k) { ++k; continue; }
                if (i < k) ends.push_back(t.at[k]);
                ends.push_back(t.at[i = k = e]);
            }
            if (i < j) ends.push_back(t.at[i = j]);
        }
    }
}

}  // namespace granite::models::hy_v4_flash
