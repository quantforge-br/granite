// tests/program/tokenizer_test.cpp - the C++ tokenizer: a synthetic vocabulary (always), and, given a pack's tokenizer
// directory and a golden file made by tokenizer_parity.py, exact ids against the reference tokenizer.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>

#include "granite/program/tokenizer.hpp"
#include "pretok_cased.hpp"
#include "unicode_flags.hpp"

// The Qwen pre-tokenizer is shared (the tokenizer library).
namespace granite::program::tokenizer { void pretok_qwen35(const char* text, size_t size, std::vector<size_t>& ends); }

using granite::program::Tokenizer;

namespace {
using PreTok = void (*)(const char*, size_t, std::vector<size_t>&);
constexpr PreTok kQwen35 = granite::program::tokenizer::pretok_qwen35;
}  // namespace

namespace {

int failures = 0;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

std::string read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// the byte alphabet spelling of a raw string, UTF-8
std::string spell(const std::string& raw) {
    std::string out;
    uint32_t next = 256;
    uint32_t map[256];
    for (int b = 0; b < 256; ++b) {
        const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        map[b] = plain ? (uint32_t) b : next++;
    }
    for (unsigned char c : raw) {
        const uint32_t cp = map[c];
        if (cp < 0x80) out += (char) cp;
        else { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
    }
    return out;
}

void synthetic() {
    // vocabulary: the 256 byte tokens, then merges a+b, ab+c, b+c, aa, then specials
    std::string vocab = "{", merges, types;
    std::vector<std::string> toks;
    for (int b = 0; b < 256; ++b) toks.push_back(spell(std::string(1, (char) b)));
    const char* extra[] = {"ab", "abc", "bc", "aa", "aaa"};
    for (const char* e : extra) toks.push_back(e);
    toks.push_back("<|ctl|>");
    toks.push_back("<usr>");
    toks.push_back("[sys]");
    toks.push_back("z<");
    // the token types: <|ctl|>, [sys], z< and the bytes of `controls` are control tokens, <usr> a user-defined one
    const auto types_with = [&](const std::string& controls) {
        std::string out = "[";
        for (size_t i = 0; i < toks.size(); ++i) {
            const bool control = i == 261 || i >= 263 || (i < 256 && controls.find((char) i) != std::string::npos);
            out += (i ? "," : "") + std::string(control ? "3" : i == 262 ? "4" : "1");
        }
        return out + "]";
    };
    for (size_t i = 0; i < toks.size(); ++i) {
        std::string key;
        for (char c : toks[i]) { if (c == '"' || c == '\\') key += '\\'; key += c; }
        vocab += (i ? "," : "") + std::string("\"") + key + "\":" + std::to_string(i);
    }
    vocab += "}";
    types = types_with("");
    merges = "b c\na b\nab c\na a\naa a";   // ranks: bc 0, ab 1, abc 2, aa 3, aaa 4
    Tokenizer t;
    std::string err;
    t.set_pretokenize(kQwen35);
    CHECK(t.load(vocab, merges, types, err));
    std::vector<int32_t> ids;
    CHECK(t.encode("abc", false, {}, ids, err));
    // lowest rank first: b+c (0) beats a+b (1), so a, bc
    CHECK((ids == std::vector<int32_t>{'a', 258}));
    // the winning merge is the last pair of a 2-byte and of a 3-byte piece
    CHECK(t.encode("ab", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{256}));
    CHECK(t.encode("bc", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{258}));
    CHECK(t.encode("aab", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 256}));
    CHECK(t.encode("xbc", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 258}));
    CHECK(t.encode("aaa", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{260}));
    CHECK(t.encode("aaaa", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{259, 259}));
    // a long run takes the heap path and must equal the rescanning path piece by piece
    std::string longw(200, 'a');
    CHECK(t.encode(longw, false, {}, ids, err));
    size_t total = 0;
    for (int32_t id : ids) total += t.token_bytes(id).size();
    CHECK(total == 200);
    CHECK(t.encode("x<|ctl|>y<usr>", false, {}, ids, err));
    CHECK(ids.back() == 262 && std::find(ids.begin(), ids.end(), 261) == ids.end());
    CHECK(t.encode("x<|ctl|>y<usr>", true, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 261, 'y', 262}));
    CHECK(t.encode("x<|ctl|>y", true, {{1, 8}}, ids, err));
    CHECK(std::find(ids.begin(), ids.end(), 261) == ids.end());
    // a literal that starts in a plain span is text, and one that starts after the span inside it is read
    CHECK(t.encode("z<usr>", true, {{0, 1}}, ids, err));
    CHECK((ids == std::vector<int32_t>{'z', 262}));
    // one that ends in a plain span is text too, and an empty span holds nothing back
    CHECK(t.encode("x<|ctl|>y", true, {{6, 9}}, ids, err));
    CHECK(std::find(ids.begin(), ids.end(), 261) == ids.end());
    CHECK(t.encode("x<|ctl|>y", true, {{0, 1}, {4, 4}, {8, 9}}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 261, 'y'}));
    CHECK(t.encode("", true, {}, ids, err) && ids.empty());
    // the same piece twice: the memo returns the same ids
    CHECK(t.encode("abcabc abcabc", false, {}, ids, err));
    CHECK(t.encode("abcabc abcabc", false, {}, ids, err));
    // ignore_merges: a piece that is an entry is that token (abc, which the merges build as a, bc); others still merge
    Tokenizer whole;
    whole.set_pretokenize(kQwen35);
    whole.set_ignore_merges(true);
    CHECK(whole.load(vocab, merges, types, err));
    CHECK(whole.encode("abc", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{257}));
    CHECK(whole.encode("abcx", false, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 258, 'x'}));
    CHECK(whole.encode("x<|ctl|>y", true, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 261, 'y'}));
    // literals of a few first bytes and of more than kFewFirsts: a near miss stays text, as does a first byte that ends
    // the text
    for (const char* controls : {"", "~", "~#$%"}) {
        Tokenizer f;
        f.set_pretokenize(kQwen35);
        CHECK(f.load(vocab, merges, types_with(controls), err));
        CHECK(f.encode("x<u[s<|c~<usr>[sys]<", true, {}, ids, err));
        CHECK((ids == std::vector<int32_t>{'x', '<', 'u', '[', 's', '<', '|', 'c', '~', 262, 263, '<'}));
        CHECK(f.encode("[sy<usr", true, {}, ids, err));
        CHECK((ids == std::vector<int32_t>{'[', 's', 'y', '<', 'u', 's', 'r'}));
    }
    // a long span between literals keeps its tokens for the next text: the ids are those of a tokenizer that kept none
    const auto fresh = [&](const std::string& text, bool special) {
        Tokenizer f;
        std::string e;
        std::vector<int32_t> out;
        f.set_pretokenize(kQwen35);
        CHECK(f.load(vocab, merges, types, e));
        CHECK(f.encode(text, special, {}, out, e));
        return out;
    };
    std::string body;
    for (int i = 0; i < 3000; ++i) body += i % 7 ? "abc bc " : "aaa x ";
    const std::string turn = "x<|ctl|>" + body + "<|ctl|>y";
    std::string edited = turn, later = turn + "abc<|ctl|>" + body;
    edited[turn.size() / 2] = 'q';
    for (const std::string& text : {turn, turn, later, edited, "xx" + turn, turn, body, later}) {
        CHECK(t.encode(text, true, {}, ids, err));
        CHECK(ids == fresh(text, true));
        CHECK(t.encode("abc", true, {}, ids, err));   // a short text between two long ones changes nothing
    }
    CHECK(t.encode(turn, false, {}, ids, err));
    CHECK(ids == fresh(turn, false));
    std::string bad;
    CHECK(!t.load("{\"a\":1", "", "[]", bad));
    CHECK(!t.load("{\"a\":0}", "", "[1", bad) && bad == "token_type.json: unterminated");
    for (const char* id : {"-1", "4000000000", "18446744073709551617"})   // the last is 1 in 64 bits
        CHECK(!t.load(std::string("{\"a\":0,\"b\":") + id + "}", "", "[]", bad));
}

// An added token keeps its literal text, which may be the bytes that an ordinary token spells: text is that one, whatever
// their order, and the literal is the added one.
void added_token_bytes() {
    const std::string e = "\xc3\xa9";
    std::string vocab = "{", types = "[";
    for (int b = 0; b < 256; ++b) {
        const std::string key = spell(std::string(1, (char) b));
        vocab += '"' + (key == "\"" || key == "\\" ? "\\" + key : key) + "\":" + std::to_string(b) + ",";
        types += "1,";
    }
    vocab += '"' + e + e + "\":256,\"" + spell(e) + "\":257,\"" + spell(e + e) + "\":258}";
    types += "3,1,1]";
    const std::string merges = spell("\xc3") + " " + spell("\xa9") + "\n" + spell(e) + " " + spell(e);
    for (const bool ignore_merges : {false, true}) {
        Tokenizer t;
        std::string err;
        std::vector<int32_t> ids;
        t.set_pretokenize(kQwen35);
        t.set_ignore_merges(ignore_merges);
        CHECK(t.load(vocab, merges, types, err));
        CHECK(t.encode(e + e, false, {}, ids, err));
        CHECK((ids == std::vector<int32_t>{258}));
        CHECK(t.encode(e + e, true, {}, ids, err));
        CHECK((ids == std::vector<int32_t>{256}));
    }
}

// digit runs in threes from their end or from their start, or a digit a piece; a run of any length is read once
void digit_runs() {
    const auto pieces = [](const std::string& text, bool right, size_t most = 3) {
        granite::program::tokenizer::CasedSplit how;
        how.right_digits = right;
        how.max_digits = most;
        std::vector<size_t> ends;
        granite::program::tokenizer::pretok_cased(text.data(), text.size(), ends, how);
        return ends;
    };
    using Ends = std::vector<size_t>;
    CHECK((pieces("1", true) == Ends{1}) && (pieces("123", true) == Ends{3}) && (pieces("1234", true) == Ends{1, 4}));
    CHECK((pieces("12345678x1", true) == Ends{2, 5, 8, 9, 10}) && (pieces("12345678x1", false) == Ends{3, 6, 8, 9, 10}));
    CHECK((pieces("1\xd9\xa2" "34", true) == Ends{1, 5}));   // a digit of two bytes
    CHECK((pieces("123x1", false, 1) == Ends{1, 2, 3, 4, 5}) && (pieces("1\xd9\xa2" "34", false, 1) == Ends{1, 3, 4, 5}));
    const Ends longest = pieces(std::string(1000001, '7'), true);
    CHECK(longest.size() == 333334 && longest[0] == 2 && longest[1] == 5 && longest.back() == 1000001);
}

// The split a pack's tokenizer.json names, as its model's adapter registers it; Qwen's for the others.
template <bool Contractions, bool RightDigits, int MaxDigits>
void cased(const char* text, size_t size, std::vector<size_t>& ends) {
    granite::program::tokenizer::pretok_cased(text, size, ends, {Contractions, RightDigits, MaxDigits});
}
void split_of(const std::string& tokenizer_json, Tokenizer& t) {
    const auto named = [&](const char* pre) { return tokenizer_json.find(std::string("\"pre\": \"") + pre + '"') != std::string::npos; };
    PreTok split = nullptr;
    if (named("inkling2") || named("muse_glimmer")) split = cased<true, false, 3>;
    else if (named("mistral5")) split = cased<false, true, 3>;
    else if (named("nemotron_h")) split = cased<false, false, 1>;
    t.set_pretokenize(split ? split : kQwen35);
    t.set_ignore_merges(split != nullptr);
}

int parity(const std::string& dir, const std::string& golden) {
    Tokenizer t;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    split_of(read_all(dir + "/tokenizer.json"), t);
    if (!t.load(read_all(dir + "/vocab.json"), read_all(dir + "/merges.txt"), read_all(dir + "/token_type.json"), err)) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "load %.0f ms, %zu tokens\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), t.vocab_size());
    const std::string g = read_all(golden);
    size_t pos = 0, cases = 0, bad = 0;
    while (pos < g.size()) {
        const size_t nl = g.find('\n', pos);
        char name[512];
        int special = 0, nplain = 0;
        unsigned long nbytes = 0, nids = 0;
        if (std::sscanf(g.c_str() + pos, "CASE %511s %d %lu %lu %d", name, &special, &nbytes, &nids, &nplain) != 5) {
            std::fprintf(stderr, "golden: bad header at %zu\n", pos);
            return 1;
        }
        pos = nl + 1;
        const std::string text = g.substr(pos, nbytes);
        pos += nbytes + 1;
        const size_t sl = g.find('\n', pos);
        std::vector<Tokenizer::Span> plain;
        {
            std::string spans = g.substr(pos, sl - pos);
            size_t p = 0;
            while (p < spans.size()) {
                size_t a = 0, b = 0;
                int used = 0;
                if (std::sscanf(spans.c_str() + p, "%zu:%zu%n", &a, &b, &used) != 2) break;
                plain.push_back({a, b});
                p += (size_t) used;
                if (p < spans.size() && spans[p] == ',') ++p;
            }
        }
        pos = sl + 1;
        const size_t il = g.find('\n', pos);
        std::vector<int32_t> want;
        {
            const char* p = g.c_str() + pos;
            const char* end = g.c_str() + il;
            while (p < end) {
                char* e = nullptr;
                want.push_back((int32_t) std::strtol(p, &e, 10));
                p = e < end && *e == ',' ? e + 1 : e;
                if (e == p && p < end) break;
            }
        }
        pos = il + 1;
        std::vector<int32_t> got;
        ++cases;
        const bool ok = t.encode(text, special != 0, plain, got, err);
        std::string back;
        for (int32_t id : got) back += t.token_bytes(id);
        if (!ok || got != want || back != text) {
            ++bad;
            size_t d = 0;
            while (d < got.size() && d < want.size() && got[d] == want[d]) ++d;
            std::fprintf(stderr, "MISMATCH %s: got %zu ids, want %zu, first difference at %zu%s%s\n", name, got.size(),
                         want.size(), d, ok ? "" : ", error: ", ok ? "" : err.c_str());
            if (back != text) std::fprintf(stderr, "  round trip differs\n");
        }
    }
    std::fprintf(stderr, "%zu cases, %zu mismatches\n", cases, bad);
    return bad == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    synthetic();
    added_token_bytes();
    digit_runs();
    if (failures) return 1;
    if (argc >= 3) return parity(argv[1], argv[2]);
    std::printf("tokenizer_test: synthetic checks passed\n");
    return 0;
}
